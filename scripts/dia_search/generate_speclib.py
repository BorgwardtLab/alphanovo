# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "peptdeep[hla]==1.4.2",
#     "torch==2.11.0",
#     "pandas==2.3.3",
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
    the HLA peptdeep models. AlphaNovo peptides skip the binding filter and are included intact
    when they satisfy the peptide-length bounds.

``tryptic``
    Only reference proteins are tryptically digested. AlphaNovo additions are included intact,
    regardless of internal cleavage sites or a leading methionine.
    Spectra are predicted with the generic peptdeep models.

Standalone script — submitted as a SLURM GPU job by dia_search.py.
"""

import sys
from pathlib import Path

import pandas as pd
import typer
from alphabase.spectral_library.translate import mod_to_unimod_dict
from loguru import logger
from peptdeep.hla.hla_class1 import HLA1_Binding_Classifier
from peptdeep.hla.hla_utils import load_prot_df
from peptdeep.pretrained_models import ModelManager
from peptdeep.protein.fasta import PredictSpecLibFasta
from peptdeep.spec_lib.translate import translate_to_tsv
from peptide_inputs import APPENDED_PREFIX, prepare_tryptic_library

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


TRYPTIC_FIX_MODS = ["Carbamidomethyl@C"]
PRECURSOR_MZ_MIN = 300.0
PRECURSOR_MZ_MAX = 1800.0


def load_fasta_split(
    fasta_path: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load FASTA and split into reference proteins vs appended peptides.

    Appended entries are the ``>a|{prefix}_{n}|{prefix}_{n}`` headers written by
    ``extend_fasta``.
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
                    if current_header.startswith(APPENDED_PREFIX):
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
            if current_header.startswith(APPENDED_PREFIX):
                alphanovo_entries.append(entry)
            else:
                reference_entries.append(entry)

    return reference_entries, alphanovo_entries


def _build_hla_speclib(  # noqa: PLR0913, PLR0915
    reference_entries: list[dict[str, str]],
    alphanovo_entries: list[dict[str, str]],
    output_dir: Path,
    output_name: str,
    hla_threshold: float,
    binding_model: Path | None,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    device: str,
) -> None:
    """Filter reference proteins by HLA binding and add intact AlphaNovo peptides."""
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

    logger.info("Step 3: Processing intact AlphaNovo peptides (no digestion or binding filter)...")
    alphanovo_peptides = [
        {
            "sequence": entry["sequence"],
            "nAA": len(entry["sequence"]),
            "start_pos": 0,
            "stop_pos": len(entry["sequence"]),
            "HLA_prob_pred": 1.0,
        }
        for entry in alphanovo_entries
        if min_len <= len(entry["sequence"]) <= max_len
    ]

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

    logger.info("Step 9: Exporting to DIA-NN TSV format...")
    output_path = output_dir / output_name
    speclib.append_protein_name()
    translate_to_tsv(speclib=speclib, tsv=str(output_path))

    logger.info(f"Done! Library saved to: {output_path}")
    logger.info(f"Total precursors: {len(speclib.precursor_df):,}")


def _build_tryptic_speclib(  # noqa: PLR0913
    fasta: Path,
    output_dir: Path,
    output_name: str,
    protease: str,
    missed_cleavages: int,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    var_mods: list[str],
    max_var_mods: int,
    appended_forms: Path | None,
    device: str,
) -> None:
    """Digest reference proteins natively and add intact appended peptides.

    Internal cleavage sites never fragment or exclude appended peptides, and
    leading methionines are retained. Reference digestion and modification rules
    are unchanged. With ``appended_forms``, appended peptides enter only in the
    listed modified forms. Modifications are written as UniMod accessions so
    DIA-NN reads every library modification without name declarations.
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

    logger.info(
        "Step 2: Digesting reference proteins ({}, <= {} missed cleavages) and adding intact AlphaNovo peptides...",
        protease,
        missed_cleavages,
    )
    forms = None if appended_forms is None else pd.read_csv(appended_forms, sep="\t", dtype=str, keep_default_na=False)
    unformed = prepare_tryptic_library(speclib, fasta, min_len=min_len, max_len=max_len, appended_forms=forms)
    if unformed:
        raise ValueError(f"{len(unformed):,} appended sequences have no listed form, e.g. {sorted(unformed)[:5]}")
    logger.info("  Reference + AlphaNovo precursors: {:,}", len(speclib.precursor_df))

    logger.info("Step 3: Predicting RT/CCS/MS2 for {:,} precursors...", len(speclib.precursor_df))
    speclib.predict_all()

    logger.info("Step 4: Exporting to DIA-NN TSV format...")
    speclib.append_protein_name()
    output_path = output_dir / output_name
    translate_to_tsv(speclib=speclib, tsv=str(output_path), translate_mod_dict=mod_to_unimod_dict)

    logger.info("Done! Library saved to: {}", output_path)
    logger.info("Total precursors: {:,}", len(speclib.precursor_df))


@app.command()
def main(  # noqa: PLR0913
    fasta: Path = typer.Option(..., help="Path to extended FASTA (reference + alphanovo)"),
    output_dir: Path = typer.Option(..., help="Output directory for spectral library"),
    output_name: str = typer.Option("speclib.tsv", help="Output filename"),
    mode: str = typer.Option("hla", help="Spectral-library mode: 'hla' or 'tryptic'"),
    hla_threshold: float = typer.Option(0.9, help="[hla] Binding probability threshold for reference proteins"),
    binding_model: Path = typer.Option(
        None, help="[hla] Custom binding model weights (e.g. mouse MHC). Default: human HLA pretrained"
    ),
    protease: str = typer.Option("trypsin", help="[tryptic] Protease used to digest reference proteins"),
    missed_cleavages: int = typer.Option(1, help="[tryptic] Maximum missed cleavages for reference proteins"),
    var_mods: str = typer.Option(
        "Oxidation@M,Acetyl@Protein_N-term", help="[tryptic] Comma-separated peptdeep variable modifications"
    ),
    max_var_mods: int = typer.Option(1, help="[tryptic] Maximum variable modifications per peptide"),
    appended_forms: Path = typer.Option(
        None, help="[tryptic] TSV of appended-peptide forms (sequence, mods, mod_sites); replaces their mod expansion"
    ),
    min_len: int = typer.Option(8, help="Minimum peptide length"),
    max_len: int = typer.Option(14, help="Maximum peptide length"),
    charge_min: int = typer.Option(1, help="Minimum charge state"),
    charge_max: int = typer.Option(3, help="Maximum charge state"),
    device: str = typer.Option("cuda", help="Device for model inference"),
) -> None:
    """Generate a DIA library with reference-only digestion and intact AlphaNovo additions."""
    if mode not in ("hla", "tryptic"):
        raise typer.BadParameter(f"mode must be 'hla' or 'tryptic', got {mode!r}")
    if mode == "hla" and appended_forms is not None:
        raise typer.BadParameter("--appended-forms applies to tryptic mode only")

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "generate_speclib.log")

    logger.info("Configuration:")
    logger.info(f"  Mode: {mode}")
    logger.info(f"  FASTA: {fasta}")
    logger.info(f"  Output: {output_dir / output_name}")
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
            hla_threshold,
            binding_model,
            min_len,
            max_len,
            charge_min,
            charge_max,
            device,
        )
    else:
        parsed_var_mods = [mod.strip() for mod in var_mods.split(",") if mod.strip()]
        logger.info(f"  Protease: {protease} ({missed_cleavages} missed cleavages)")
        logger.info(f"  Fixed mods: {TRYPTIC_FIX_MODS}")
        logger.info(f"  Variable mods (<= {max_var_mods}): {parsed_var_mods}")
        logger.info(f"  Appended forms: {appended_forms or 'library modification rules'}")
        _build_tryptic_speclib(
            fasta,
            output_dir,
            output_name,
            protease,
            missed_cleavages,
            min_len,
            max_len,
            charge_min,
            charge_max,
            parsed_var_mods,
            max_var_mods,
            appended_forms,
            device,
        )


if __name__ == "__main__":
    app()
