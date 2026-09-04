# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "peptdeep[hla]==1.4.2",
#     "torch==2.11.0",
#     "pandas==2.3.3",
#     "pyarrow==25.0.1",
#     "typer==0.24.1",
#     "loguru==0.7.3",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
# ///
"""Generate a DIA spectral library from an extended FASTA.

Run via ``uv run --script`` so uv provisions the locked environment declared in the PEP 723 header
above. ``peptdeep`` pins ``numpy<2`` on Python 3.11 and cannot share the repository's Python 3.13 /
numpy 2 environment, so this step runs in its own uv-managed environment (CUDA torch included).

Two modes are supported:

``hla``
    Reference proteins are filtered by HLA/MHC binding prediction and spectra are predicted with
    the HLA peptdeep models. AlphaNovo peptides skip the binding filter and are included on length.

``tryptic``
    The whole extended FASTA (reference proteins and the appended AlphaNovo peptide entries) is
    tryptically digested together and spectra are predicted with the generic peptdeep models. Each
    AlphaNovo entry is a single-peptide "protein", so its intact sequence survives when it has no
    more than ``missed_cleavages`` internal cleavage sites, matching the established DIA-NN behaviour.

The library is written with one row per fragment either as a TSV through alphabase's
``translate_to_tsv`` or as a single zstd-compressed parquet file in the column layout of DIA-NN's own
``report_lib.parquet`` export, the only parquet layout DIA-NN reads.

Standalone script — submitted as a SLURM GPU job by dia_search.py.
"""

import sys
import time
from enum import StrEnum
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import typer
from alphabase.spectral_library.base import SpecLibBase
from alphabase.spectral_library.translate import mask_fragment_intensity_by_mz_, speclib_to_single_df, translate_to_tsv
from loguru import logger
from peptdeep.hla.hla_class1 import HLA1_Binding_Classifier
from peptdeep.hla.hla_utils import load_prot_df
from peptdeep.pretrained_models import ModelManager
from peptdeep.protein.fasta import PredictSpecLibFasta

app = typer.Typer(add_completion=False)

LOG_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
)


def configure_logging(log_path: Path | None = None, level: str = "INFO") -> None:
    """Route loguru output to stdout and optionally to a 50 MB rotating file.

    Inlined (not imported from ``alphanovo.utils.logging``) so this script stays self-contained for
    ``uv run --script``: the peptdeep environment does not install the ``alphanovo`` package.
    """
    logger.remove()
    logger.add(sys.stdout, level=level, format=LOG_FORMAT)
    if log_path is not None:
        logger.add(log_path, level=level, rotation="50 MB")


ALPHANOVO_MARKER = "alphanovo"
TRYPTIC_FIX_MODS = ["Carbamidomethyl@C"]
PRECURSOR_MZ_MIN = 300.0
PRECURSOR_MZ_MAX = 1800.0

# Fragment selection mirrors the defaults of alphabase's translate_to_tsv so both formats hold the
# same rows: fragments outside the m/z window are zeroed before the top-k pick, and the k kept per
# precursor are then thresholded on relative intensity.
TRANSLATE_BATCH_PRECURSORS = 100_000
FRAGMENT_MZ_MIN = 200.0
FRAGMENT_MZ_MAX = 2000.0
FRAGMENTS_PER_PRECURSOR = 12
FRAGMENT_INTENSITY_MIN = 0.01
TRANSLATE_LOG_EVERY_BATCHES = 10

# DIA-NN reads parquet libraries only in the layout of its own report_lib.parquet export and rejects
# the generic TSV headers, so translated rows are mapped onto that layout. Columns a predicted
# library cannot fill (library q-values, fragment scores, decoy, terminus and quantification flags)
# carry the values DIA-NN's export holds for plain target entries.
LIBRARY_SCHEMA = pa.schema(
    [
        pa.field(name, dtype, nullable=False)
        for name, dtype in (
            ("Precursor.Id", pa.string()),
            ("Modified.Sequence", pa.string()),
            ("Stripped.Sequence", pa.string()),
            ("Precursor.Charge", pa.int64()),
            ("Proteotypic", pa.int64()),
            ("Decoy", pa.int64()),
            ("N.Term", pa.int64()),
            ("C.Term", pa.int64()),
            ("RT", pa.float32()),
            ("IM", pa.float32()),
            ("Q.Value", pa.float32()),
            ("Peptidoform.Q.Value", pa.float32()),
            ("PTM.Site.Confidence", pa.float32()),
            ("PG.Q.Value", pa.float32()),
            ("Precursor.Mz", pa.float32()),
            ("Product.Mz", pa.float32()),
            ("Relative.Intensity", pa.float32()),
            ("Fragment.Type", pa.string()),
            ("Fragment.Charge", pa.int64()),
            ("Fragment.Series.Number", pa.int64()),
            ("Fragment.Loss.Type", pa.string()),
            ("Fragment.Score", pa.float32()),
            ("Exclude.From.Quant", pa.int64()),
            ("Protein.Ids", pa.string()),
            ("Protein.Group", pa.string()),
            ("Protein.Names", pa.string()),
            ("Genes", pa.string()),
            ("Flags", pa.int64()),
        )
    ]
)
LIBRARY_CONSTANTS = {
    "Proteotypic": 1,
    "Decoy": 0,
    "N.Term": 0,
    "C.Term": 0,
    "Q.Value": 0.0,
    "Peptidoform.Q.Value": 0.0,
    "PTM.Site.Confidence": 1.0,
    "PG.Q.Value": 0.0,
    "Fragment.Score": 0.0,
    "Exclude.From.Quant": 0,
    "Protein.Names": "",
    "Flags": 0,
}


class LibraryFormat(StrEnum):
    """File format of the exported DIA-NN library."""

    TSV = "tsv"
    PARQUET = "parquet"


def _diann_library_table(frame: pd.DataFrame) -> pa.Table:
    """Map one batch translated by ``speclib_to_single_df`` onto ``LIBRARY_SCHEMA``.

    The alphabase modified sequence is delimited by ``_`` at both termini; DIA-NN's layout drops the
    delimiters and keys each precursor by modified sequence followed by charge.
    """
    modified = frame["ModifiedPeptide"].str.strip("_")
    charge = frame["PrecursorCharge"].astype("int64")
    columns = {
        "Precursor.Id": modified + charge.astype(str),
        "Modified.Sequence": modified,
        "Stripped.Sequence": frame["StrippedPeptide"],
        "Precursor.Charge": charge,
        "RT": frame["RT"],
        "IM": frame["IonMobility"],
        "Precursor.Mz": frame["PrecursorMz"],
        "Product.Mz": frame["FragmentMz"],
        "Relative.Intensity": frame["RelativeIntensity"],
        "Fragment.Type": frame["FragmentType"],
        "Fragment.Charge": frame["FragmentCharge"].astype("int64"),
        "Fragment.Series.Number": frame["FragmentNumber"],
        "Fragment.Loss.Type": frame["FragmentLossType"],
        "Protein.Ids": frame["ProteinID"],
        "Protein.Group": frame["ProteinID"],
        "Genes": frame["Genes"],
    }
    arrays = [
        pa.array(columns[field.name], type=field.type)
        if field.name in columns
        else pa.repeat(pa.scalar(LIBRARY_CONSTANTS[field.name], type=field.type), len(frame))
        for field in LIBRARY_SCHEMA
    ]
    return pa.Table.from_arrays(arrays, schema=LIBRARY_SCHEMA)


def translate_to_parquet(speclib: SpecLibBase, path: Path) -> None:
    """Write the library as one parquet file in DIA-NN's layout, one row group per precursor batch.

    Follows ``alphabase.spectral_library.translate.translate_to_tsv`` step for step: the fragment
    m/z window is applied once to the shared fragment tables, precursors are translated in slices of
    ``TRANSLATE_BATCH_PRECURSORS`` through ``speclib_to_single_df``, and every slice becomes one row
    group of a single file. Writing happens in the calling process, so the exploded rows never leave
    the process and no per-row text formatting is needed.

    Parameters
    ----------
    speclib : alphabase.spectral_library.base.SpecLibBase
        Predicted library with precursor, fragment m/z and fragment intensity tables.
    path : pathlib.Path
        Destination parquet file; an existing file is replaced.
    """
    mask_fragment_intensity_by_mz_(
        speclib._fragment_mz_df,
        speclib._fragment_intensity_df,
        FRAGMENT_MZ_MIN,
        FRAGMENT_MZ_MAX,
    )
    batch_lib = SpecLibBase()
    batch_lib._fragment_intensity_df = speclib._fragment_intensity_df
    batch_lib._fragment_mz_df = speclib._fragment_mz_df
    precursor_df = speclib._precursor_df
    starts = range(0, len(precursor_df), TRANSLATE_BATCH_PRECURSORS)
    rows = 0
    translate_seconds = 0.0
    write_seconds = 0.0
    with pq.ParquetWriter(path, LIBRARY_SCHEMA, compression="zstd") as writer:
        for batch_index, start in enumerate(starts):
            batch_lib._precursor_df = precursor_df.iloc[start : start + TRANSLATE_BATCH_PRECURSORS]
            tick = time.perf_counter()
            frame = speclib_to_single_df(
                batch_lib,
                translate_mod_dict=None,
                keep_k_highest_fragments=FRAGMENTS_PER_PRECURSOR,
                min_frag_mz=0,
                max_frag_mz=0,
                min_frag_intensity=FRAGMENT_INTENSITY_MIN,
                min_frag_nAA=0,
                verbose=False,
            )
            translate_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            table = _diann_library_table(frame)
            writer.write_table(table, row_group_size=len(table))
            write_seconds += time.perf_counter() - tick
            rows += len(frame)
            if (batch_index + 1) % TRANSLATE_LOG_EVERY_BATCHES == 0:
                logger.info(
                    "  {}/{} batches: {:,} rows ({:.0f}s translating, {:.0f}s writing)",
                    batch_index + 1,
                    len(starts),
                    rows,
                    translate_seconds,
                    write_seconds,
                )
    logger.info(
        "  Wrote {:,} rows in {} row groups ({:.0f}s translating, {:.0f}s writing)",
        rows,
        len(starts),
        translate_seconds,
        write_seconds,
    )


def export_library(speclib: SpecLibBase, path: Path, output_format: LibraryFormat) -> None:
    """Write the predicted library to ``path`` in the requested format.

    Parameters
    ----------
    speclib : alphabase.spectral_library.base.SpecLibBase
        Predicted library with protein names already appended.
    path : pathlib.Path
        Destination file.
    output_format : LibraryFormat
        ``tsv`` uses alphabase's ``translate_to_tsv``; ``parquet`` uses ``translate_to_parquet``.
    """
    if output_format is LibraryFormat.TSV:
        translate_to_tsv(speclib=speclib, tsv=str(path))
    else:
        translate_to_parquet(speclib, path)


def load_fasta_split(
    fasta_path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load FASTA and split into reference proteins vs alphanovo peptides.

    Detects alphanovo entries by checking for "alphanovo" anywhere in the
    header line, matching both old (``>alphanovo_peptide_N``) and current
    (``>a|alphanovo_N|alphanovo_N``) formats.
    """
    reference_entries: list[dict[str, str]] = []
    alphanovo_entries: list[dict[str, str]] = []

    current_header: str | None = None
    current_seq: list[str] = []

    with open(fasta_path) as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if stripped.startswith(">"):
                if current_header is not None:
                    seq = "".join(current_seq)
                    entry = {"header": current_header, "sequence": seq}
                    if ALPHANOVO_MARKER in current_header:
                        alphanovo_entries.append(entry)
                    else:
                        reference_entries.append(entry)
                current_header = stripped[1:]
                current_seq = []
            else:
                current_seq.append(stripped)

        if current_header is not None:
            seq = "".join(current_seq)
            entry = {"header": current_header, "sequence": seq}
            if ALPHANOVO_MARKER in current_header:
                alphanovo_entries.append(entry)
            else:
                reference_entries.append(entry)

    return reference_entries, alphanovo_entries


def _build_hla_speclib(  # noqa: PLR0913
    reference_entries: list[dict[str, str]],
    alphanovo_entries: list[dict[str, str]],
    output_dir: Path,
    output_name: str,
    output_format: LibraryFormat,
    hla_threshold: float,
    binding_model: Path | None,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    device: str,
    ref_binders_path: Path | None,
) -> None:
    """Generate an HLA spectral library with a binding filter on reference proteins."""
    if ref_binders_path is not None:
        ref_binders = pd.read_parquet(ref_binders_path)
        logger.info(f"Steps 1-2 skipped: loaded {len(ref_binders):,} cached reference binders from {ref_binders_path}")
        return _finish_hla_speclib(
            ref_binders,
            alphanovo_entries,
            output_dir,
            output_name,
            output_format,
            min_len,
            max_len,
            charge_min,
            charge_max,
            device,
        )

    logger.info("Step 1: Processing reference proteins with binding filter...")
    temp_ref_fasta = output_dir / "temp_reference_only.fasta"
    with open(temp_ref_fasta, "w") as f:
        f.writelines(f">{entry['header']}\n{entry['sequence']}\n" for entry in reference_entries)

    ref_fasta_df = load_prot_df(str(temp_ref_fasta))
    logger.info(f"  Loaded {len(ref_fasta_df)} reference proteins")

    logger.info("Step 2: Running binding prediction on reference proteins...")
    hla_model = HLA1_Binding_Classifier(device=device)
    if binding_model is not None:
        hla_model.load(str(binding_model))
        logger.info(f"  Loaded custom binding model: {binding_model}")
    else:
        hla_model.load_pretrained_hla_model()
        logger.info("  Loaded human HLA pretrained model")
    hla_model.min_peptide_length = min_len
    hla_model.max_peptide_length = max_len

    ref_binders = hla_model.predict_from_proteins(ref_fasta_df, prob_threshold=hla_threshold)
    logger.info(f"  Found {len(ref_binders):,} predicted binders from reference")

    temp_ref_fasta.unlink()

    return _finish_hla_speclib(
        ref_binders,
        alphanovo_entries,
        output_dir,
        output_name,
        output_format,
        min_len,
        max_len,
        charge_min,
        charge_max,
        device,
    )


def _finish_hla_speclib(  # noqa: PLR0913
    ref_binders: pd.DataFrame,
    alphanovo_entries: list[dict[str, str]],
    output_dir: Path,
    output_name: str,
    output_format: LibraryFormat,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    device: str,
) -> None:
    """Combine reference binders with AlphaNovo peptides and predict the library.

    Split out so a cached binder table can replace the reference binding-prediction
    pass, which dominates runtime and depends only on the reference FASTA and the
    binding threshold.

    Parameters
    ----------
    ref_binders : pd.DataFrame
        Reference binder peptides, with at least a ``sequence`` column.
    alphanovo_entries : list[dict[str, str]]
        Appended prediction records, each with ``header`` and ``sequence``.
    output_dir : Path
        Directory receiving the exported library.
    output_name : str
        Filename for the exported library.
    output_format : LibraryFormat
        File format of the exported library.
    min_len, max_len : int
        Inclusive peptide length bounds.
    charge_min, charge_max : int
        Inclusive precursor charge bounds.
    device : str
        Device for the spectral prediction models.
    """
    logger.info("Step 3: Processing AlphaNovo peptides (no binding filter)...")
    alphanovo_peptides = []
    for entry in alphanovo_entries:
        seq = entry["sequence"]
        if min_len <= len(seq) <= max_len:
            alphanovo_peptides.append(
                {
                    "sequence": seq,
                    "nAA": len(seq),
                    "start_pos": 0,
                    "stop_pos": len(seq),
                    "HLA_prob_pred": 1.0,
                }
            )

    alphanovo_df = pd.DataFrame(alphanovo_peptides)
    logger.info(f"  AlphaNovo peptides in length range ({min_len}-{max_len}aa): {len(alphanovo_df):,}")

    logger.info("Step 4: Combining reference binders + AlphaNovo peptides...")
    combined_df = pd.concat([ref_binders, alphanovo_df], ignore_index=True)
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["sequence"])
    logger.info(f"  Combined: {before_dedup:,} -> {len(combined_df):,} unique peptides (after dedup)")

    logger.info("Step 5: Loading spectral prediction models...")
    model_mgr = ModelManager(device=device)
    model_mgr.load_installed_models(model_type="HLA")
    model_mgr.use_predicted_charge_in_speclib = False

    logger.info("Step 6: Preparing spectral library...")
    combined_df["protein_id"] = [str(i) for i in range(len(combined_df))]
    combined_df["protein_idxes"] = combined_df["protein_id"].astype("U")
    combined_df["full_name"] = combined_df["protein_id"]
    combined_df["gene_org"] = combined_df["protein_id"]
    combined_df["gene_name"] = combined_df["protein_id"]
    combined_df["is_prot_nterm"] = False
    combined_df["is_prot_cterm"] = False

    speclib = PredictSpecLibFasta(
        model_manager=model_mgr,
        precursor_charge_min=charge_min,
        precursor_charge_max=charge_max,
        fix_mods=[],
    )

    speclib.protein_df = combined_df[["sequence", "protein_id", "nAA", "full_name", "gene_org", "gene_name"]].copy()
    speclib.precursor_df = combined_df[
        [
            "sequence",
            "protein_idxes",
            "start_pos",
            "stop_pos",
            "nAA",
            "HLA_prob_pred",
            "is_prot_nterm",
            "is_prot_cterm",
        ]
    ].copy()

    logger.info("Step 7: Adding modifications and charges...")
    speclib.add_modifications()
    speclib.add_charge()

    logger.info(f"Step 8: Predicting RT/CCS/MS2 for {len(speclib.precursor_df):,} precursors...")
    speclib.predict_all()

    logger.info(f"Step 9: Exporting to DIA-NN {output_format} format...")
    output_path = output_dir / output_name
    speclib.append_protein_name()
    export_library(speclib, output_path, output_format)

    logger.info(f"Done! Library saved to: {output_path}")
    logger.info(f"Total precursors: {len(speclib.precursor_df):,}")


def _build_tryptic_speclib(  # noqa: PLR0913
    fasta: Path,
    output_dir: Path,
    output_name: str,
    output_format: LibraryFormat,
    protease: str,
    missed_cleavages: int,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    var_mods: list[str],
    max_var_mods: int,
    device: str,
) -> None:
    """Generate a tryptic spectral library by digesting the whole extended FASTA.

    Reference proteins and the appended AlphaNovo peptide entries are digested together in a single
    peptdeep pass, matching the established DIA-NN behaviour (``--cut K*,R*``): each AlphaNovo entry
    is a single-peptide "protein", so its intact sequence is kept whenever it has no more than
    ``missed_cleavages`` internal cleavage sites, and is otherwise represented by its tryptic
    fragments.
    """
    logger.info("Step 1: Loading generic spectral prediction models...")
    model_mgr = ModelManager(device=device)
    model_mgr.load_installed_models(model_type="generic")
    model_mgr.use_predicted_charge_in_speclib = False

    speclib = PredictSpecLibFasta(
        model_manager=model_mgr,
        protease=protease,
        max_missed_cleavages=missed_cleavages,
        peptide_length_min=min_len,
        peptide_length_max=max_len,
        precursor_charge_min=charge_min,
        precursor_charge_max=charge_max,
        precursor_mz_min=PRECURSOR_MZ_MIN,
        precursor_mz_max=PRECURSOR_MZ_MAX,
        fix_mods=TRYPTIC_FIX_MODS,
        var_mods=var_mods,
        max_var_mod_num=max_var_mods,
    )

    logger.info("Step 2: Digesting extended FASTA ({}, <= {} missed cleavages)...", protease, missed_cleavages)
    speclib.import_and_process_fasta(fasta_files=[str(fasta)])
    logger.info("  Tryptic precursors: {:,}", len(speclib.precursor_df))

    logger.info("Step 3: Predicting RT/CCS/MS2 for {:,} precursors...", len(speclib.precursor_df))
    speclib.predict_all()

    logger.info("Step 4: Exporting to DIA-NN {} format...", output_format)
    speclib.append_protein_name()
    output_path = output_dir / output_name
    export_library(speclib, output_path, output_format)

    logger.info("Done! Library saved to: {}", output_path)
    logger.info("Total precursors: {:,}", len(speclib.precursor_df))


@app.command()
def main(  # noqa: PLR0913
    fasta: Path = typer.Option(..., help="Path to extended FASTA (reference + alphanovo)"),
    output_dir: Path = typer.Option(..., help="Output directory for spectral library"),
    output_name: str = typer.Option(None, help="Output filename (default: speclib.<output-format>)"),
    output_format: LibraryFormat = typer.Option(LibraryFormat.TSV, help="Library file format: 'tsv' or 'parquet'"),
    mode: str = typer.Option("hla", help="Spectral-library mode: 'hla' or 'tryptic'"),
    hla_threshold: float = typer.Option(0.9, help="[hla] Binding probability threshold for reference proteins"),
    binding_model: Path = typer.Option(
        None, help="[hla] Custom binding model weights (e.g. mouse MHC). Default: human HLA pretrained"
    ),
    protease: str = typer.Option("trypsin", help="[tryptic] Protease used to digest reference proteins"),
    missed_cleavages: int = typer.Option(1, help="[tryptic] Maximum missed cleavages"),
    var_mods: str = typer.Option(
        "Oxidation@M,Acetyl@Protein_N-term", help="[tryptic] Comma-separated peptdeep variable modifications"
    ),
    max_var_mods: int = typer.Option(1, help="[tryptic] Maximum variable modifications per peptide"),
    min_len: int = typer.Option(8, help="Minimum peptide length"),
    max_len: int = typer.Option(14, help="Maximum peptide length"),
    charge_min: int = typer.Option(1, help="Minimum charge state"),
    charge_max: int = typer.Option(3, help="Maximum charge state"),
    device: str = typer.Option("cuda", help="Device for model inference"),
    ref_binders: Path = typer.Option(
        None,
        help="[hla] Parquet of precomputed reference binder peptides. Skips the reference "
        "binding-prediction pass, which is the dominant cost and depends only on the "
        "reference FASTA and the binding threshold.",
    ),
) -> None:
    """Generate a DIA spectral library from an extended FASTA."""
    if mode not in ("hla", "tryptic"):
        raise typer.BadParameter(f"mode must be 'hla' or 'tryptic', got {mode!r}")
    if output_name is None:
        output_name = f"speclib.{output_format}"

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "generate_speclib.log")

    logger.info("Configuration:")
    logger.info(f"  Mode: {mode}")
    logger.info(f"  FASTA: {fasta}")
    logger.info(f"  Output: {output_dir / output_name} ({output_format})")
    logger.info(f"  Peptide length: {min_len}-{max_len}")
    logger.info(f"  Charge range: {charge_min}-{charge_max}")
    logger.info(f"  Device: {device}")

    if mode == "hla":
        logger.info("Loading and splitting FASTA...")
        reference_entries, alphanovo_entries = load_fasta_split(fasta)
        logger.info(f"  Reference proteins: {len(reference_entries):,}")
        logger.info(f"  AlphaNovo peptides: {len(alphanovo_entries):,}")
        logger.info(f"  Binding threshold: {hla_threshold}")
        logger.info(f"  Binding model: {binding_model or 'human HLA pretrained'}")
        _build_hla_speclib(
            reference_entries,
            alphanovo_entries,
            output_dir,
            output_name,
            output_format,
            hla_threshold,
            binding_model,
            min_len,
            max_len,
            charge_min,
            charge_max,
            device,
            ref_binders,
        )
    else:
        parsed_var_mods = [mod.strip() for mod in var_mods.split(",") if mod.strip()]
        logger.info(f"  Protease: {protease} ({missed_cleavages} missed cleavages)")
        logger.info(f"  Fixed mods: {TRYPTIC_FIX_MODS}")
        logger.info(f"  Variable mods (<= {max_var_mods}): {parsed_var_mods}")
        _build_tryptic_speclib(
            fasta,
            output_dir,
            output_name,
            output_format,
            protease,
            missed_cleavages,
            min_len,
            max_len,
            charge_min,
            charge_max,
            parsed_var_mods,
            max_var_mods,
            device,
        )


if __name__ == "__main__":
    app()
