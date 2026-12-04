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
    the HLA peptdeep models. Appended peptides and reference forms skip the binding filter and
    are included intact when they satisfy the peptide-length bounds.

``tryptic``
    Only reference proteins are tryptically digested. Appended peptides are included intact,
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
from peptdeep.settings import update_global_settings
from peptdeep.spec_lib.translate import translate_to_tsv
from peptide_inputs import FORM_COLUMNS, load_fasta_split, prepare_hla_library, prepare_tryptic_library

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


def _read_forms(path: Path | None) -> pd.DataFrame | None:
    return None if path is None else pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _write_reference_forms(
    placed: pd.DataFrame, references: pd.DataFrame, output_dir: Path, output_name: str, source: str
) -> None:
    placed_path = output_dir / f"{Path(output_name).stem}.reference_forms.tsv"
    placed.to_csv(placed_path, sep="\t", index=False)
    logger.info(
        "  Reference forms: {:,} listed, {:,} in the library, {:,} of them outside the {}, written to {}",
        len(references[FORM_COLUMNS].drop_duplicates()),
        len(placed),
        int((~placed["in_digest"]).sum()),
        source,
        placed_path,
    )


def _build_hla_speclib(  # noqa: PLR0913
    reference_proteins: dict[str, dict],
    appended_entries: list[dict],
    output_dir: Path,
    output_name: str,
    hla_threshold: float,
    binding_model: Path | None,
    min_len: int,
    max_len: int,
    charge_min: int,
    charge_max: int,
    appended_forms: Path | None,
    reference_forms: Path | None,
    device: str,
) -> None:
    """Filter reference proteins by HLA binding and add intact appended peptides and reference forms.

    With ``appended_forms``, appended peptides enter only in the listed modified forms. With
    ``reference_forms``, the forms ``extend_fasta`` explains predictions by enter as written,
    without the binding filter, on the reference proteins that contain them, and the forms in the
    library are written beside it as ``<output stem>.reference_forms.tsv``. Modifications are
    written as UniMod accessions, as in tryptic mode.
    """
    logger.info("Step 1: Processing reference proteins with binding filter...")
    ref_fasta_df = load_prot_df(reference_proteins)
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

    logger.info("Step 3: Processing intact appended peptides (no digestion or binding filter)...")
    appended_peptides = [
        {"sequence": entry["sequence"], "nAA": len(entry["sequence"])}
        for entry in appended_entries
        if min_len <= len(entry["sequence"]) <= max_len
    ]

    appended_df = pd.DataFrame(appended_peptides, columns=["sequence", "nAA"])
    logger.info(f"  Appended peptides in length range ({min_len}-{max_len}aa): {len(appended_df):,}")

    logger.info("Step 4: Loading spectral prediction models...")
    model_mgr = ModelManager(device=device)
    model_mgr.load_installed_models(model_type="HLA")
    model_mgr.use_predicted_charge_in_speclib = False

    logger.info("Step 5: Adding modifications, listed forms and charges...")
    speclib = PredictSpecLibFasta(
        model_manager=model_mgr,
        precursor_charge_min=charge_min,
        precursor_charge_max=charge_max,
        fix_mods=[],
    )
    references = _read_forms(reference_forms)
    placed = prepare_hla_library(
        speclib,
        ref_binders,
        appended_df,
        ref_fasta_df,
        min_len=min_len,
        max_len=max_len,
        appended_forms=_read_forms(appended_forms),
        reference_forms=references,
    )
    logger.info("  Binder + appended + reference-form precursors: {:,}", len(speclib.precursor_df))
    if references is not None:
        _write_reference_forms(placed, references, output_dir, output_name, "binders")

    logger.info(f"Step 6: Predicting RT/CCS/MS2 for {len(speclib.precursor_df):,} precursors...")
    speclib.predict_all()

    logger.info("Step 7: Exporting to DIA-NN TSV format...")
    output_path = output_dir / output_name
    speclib.append_protein_name()
    translate_to_tsv(speclib=speclib, tsv=str(output_path), translate_mod_dict=mod_to_unimod_dict)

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
    reference_forms: Path | None,
    device: str,
) -> None:
    """Digest reference proteins natively and add reference forms and intact appended peptides.

    Internal cleavage sites never fragment or exclude appended peptides, and
    leading methionines are retained. Reference digestion and modification rules
    are unchanged. With ``appended_forms``, appended peptides enter only in the
    listed modified forms. With ``reference_forms``, the forms ``extend_fasta`` explains
    predictions by also enter on the reference proteins that contain them, and the forms in
    the library are written beside it as ``<output stem>.reference_forms.tsv``. Modifications
    are written as UniMod accessions so DIA-NN reads every library modification without
    name declarations.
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
        "Step 2: Digesting reference proteins ({}, <= {} missed cleavages) and adding intact appended peptides...",
        protease,
        missed_cleavages,
    )
    references = _read_forms(reference_forms)
    placed = prepare_tryptic_library(
        speclib,
        fasta,
        min_len=min_len,
        max_len=max_len,
        appended_forms=_read_forms(appended_forms),
        reference_forms=references,
    )
    logger.info("  Reference + appended precursors: {:,}", len(speclib.precursor_df))
    if references is not None:
        _write_reference_forms(placed, references, output_dir, output_name, "digestion")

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
    fasta: Path = typer.Option(..., help="Path to extended FASTA (reference + appended entries)"),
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
    appended_forms: Path | None = typer.Option(
        None, help="TSV of appended-peptide forms (sequence, mods, mod_sites); replaces their mod expansion"
    ),
    reference_forms: Path | None = typer.Option(
        None, help="TSV of reference forms from extend_fasta (sequence, mods, mod_sites), added as written"
    ),
    min_len: int = typer.Option(8, help="Minimum peptide length"),
    max_len: int = typer.Option(14, help="Maximum peptide length"),
    charge_min: int = typer.Option(1, help="Minimum charge state"),
    charge_max: int = typer.Option(3, help="Maximum charge state"),
    batch_size_ms2: int = typer.Option(512, min=1, help="GPU batch size for MS2 prediction"),
    batch_size_rt_ccs: int = typer.Option(1024, min=1, help="GPU batch size for RT/CCS prediction"),
    device: str = typer.Option("cuda", help="Device for model inference"),
) -> None:
    """Generate a DIA library with reference-only digestion and intact appended peptides."""
    update_global_settings(
        {"model_mgr": {"predict": {"batch_size_ms2": batch_size_ms2, "batch_size_rt_ccs": batch_size_rt_ccs}}}
    )
    if mode not in ("hla", "tryptic"):
        raise typer.BadParameter(f"mode must be 'hla' or 'tryptic', got {mode!r}")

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
        reference_proteins, appended_entries = load_fasta_split([str(fasta)])
        logger.info(f"  Reference proteins: {len(reference_proteins):,}")
        logger.info(f"  Appended peptides: {len(appended_entries):,}")
        logger.info(f"  Binding threshold: {hla_threshold}")
        logger.info(f"  Binding model: {binding_model or 'human HLA pretrained'}")
        logger.info(f"  Appended forms: {appended_forms or 'library modification rules'}")
        logger.info(f"  Reference forms: {reference_forms or 'none'}")
        _build_hla_speclib(
            reference_proteins,
            appended_entries,
            output_dir,
            output_name,
            hla_threshold,
            binding_model,
            min_len,
            max_len,
            charge_min,
            charge_max,
            appended_forms,
            reference_forms,
            device,
        )
    else:
        parsed_var_mods = [mod.strip() for mod in var_mods.split(",") if mod.strip()]
        logger.info(f"  Protease: {protease} ({missed_cleavages} missed cleavages)")
        logger.info(f"  Fixed mods: {TRYPTIC_FIX_MODS}")
        logger.info(f"  Variable mods (<= {max_var_mods}): {parsed_var_mods}")
        logger.info(f"  Appended forms: {appended_forms or 'library modification rules'}")
        logger.info(f"  Reference forms: {reference_forms or 'none'}")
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
            reference_forms,
            device,
        )


if __name__ == "__main__":
    app()
