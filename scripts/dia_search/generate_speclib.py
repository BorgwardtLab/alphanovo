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
from dataclasses import dataclass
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
from peptide_inputs import FORM_COLUMNS, HLAInputs, LibraryForms, TrypticInputs, load_fasta_split, prepare_library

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


@dataclass(frozen=True, slots=True)
class LibrarySpec:
    """Shared input, output, precursor-range, and form settings for spectral library generation."""

    fasta: Path
    output_dir: Path
    output_name: str
    min_len: int
    max_len: int
    charge_min: int
    charge_max: int
    appended_forms: Path | None
    reference_forms: Path | None
    device: str


@dataclass(frozen=True, slots=True)
class HLAConfig:
    """HLA binding-filter settings for reference proteins."""

    threshold: float
    binding_model: Path | None


@dataclass(frozen=True, slots=True)
class TrypticConfig:
    """Digestion and variable-modification settings for tryptic reference proteins."""

    protease: str
    missed_cleavages: int
    var_mods: tuple[str, ...]
    max_var_mods: int


def _read_forms(path: Path | None) -> pd.DataFrame | None:
    return None if path is None else pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _write_reference_forms(placed: pd.DataFrame, references: pd.DataFrame, spec: LibrarySpec, source: str) -> None:
    placed_path = spec.output_dir / f"{Path(spec.output_name).stem}.reference_forms.tsv"
    placed.to_csv(placed_path, sep="\t", index=False)
    logger.info(
        "  Reference forms: {:,} listed, {:,} in the library, {:,} of them outside the {}, written to {}",
        len(references[FORM_COLUMNS].drop_duplicates()),
        len(placed),
        int((~placed["in_digest"]).sum()),
        source,
        placed_path,
    )


def _load_model_manager(device: str, model_type: str) -> ModelManager:
    logger.info("Loading {} spectral prediction models...", model_type)
    model_mgr = ModelManager(device=device)
    model_mgr.load_installed_models(model_type=model_type)
    model_mgr.use_predicted_charge_in_speclib = False
    return model_mgr


def _setup_hla_speclib(spec: LibrarySpec, config: HLAConfig) -> tuple[PredictSpecLibFasta, HLAInputs]:
    """Filter reference proteins by HLA binding and configure an HLA library."""
    logger.info("Loading and splitting FASTA...")
    reference_proteins, appended_entries = load_fasta_split([str(spec.fasta)])
    logger.info(f"  Reference proteins: {len(reference_proteins):,}")
    logger.info(f"  Appended peptides: {len(appended_entries):,}")

    ref_fasta_df = load_prot_df(reference_proteins)
    logger.info("Running binding prediction on {} reference proteins...", len(ref_fasta_df))
    hla_model = HLA1_Binding_Classifier(device=spec.device)
    if config.binding_model is not None:
        hla_model.load(str(config.binding_model))
        logger.info(f"  Loaded custom binding model: {config.binding_model}")
    else:
        hla_model.load_pretrained_hla_model()
        logger.info("  Loaded human HLA pretrained model")
    hla_model.min_peptide_length = spec.min_len
    hla_model.max_peptide_length = spec.max_len

    ref_binders = hla_model.predict_from_proteins(ref_fasta_df, prob_threshold=config.threshold)
    logger.info(f"  Found {len(ref_binders):,} predicted binders from reference")

    appended_peptides = [
        {"sequence": entry["sequence"], "nAA": len(entry["sequence"])}
        for entry in appended_entries
        if spec.min_len <= len(entry["sequence"]) <= spec.max_len
    ]
    appended_df = pd.DataFrame(appended_peptides, columns=["sequence", "nAA"])
    logger.info(f"  Appended peptides in length range ({spec.min_len}-{spec.max_len}aa): {len(appended_df):,}")

    speclib = PredictSpecLibFasta(
        model_manager=_load_model_manager(spec.device, "HLA"),
        precursor_charge_min=spec.charge_min,
        precursor_charge_max=spec.charge_max,
        fix_mods=[],
    )
    return speclib, HLAInputs(ref_binders, appended_df, ref_fasta_df)


def _setup_tryptic_speclib(spec: LibrarySpec, config: TrypticConfig) -> tuple[PredictSpecLibFasta, TrypticInputs]:
    """Configure a tryptic library and its extended FASTA input."""
    speclib = PredictSpecLibFasta(
        model_manager=_load_model_manager(spec.device, "generic"),
        protease=config.protease,
        max_missed_cleavages=config.missed_cleavages,
        peptide_length_min=spec.min_len,
        peptide_length_max=spec.max_len,
        precursor_charge_min=spec.charge_min,
        precursor_charge_max=spec.charge_max,
        precursor_mz_min=PRECURSOR_MZ_MIN,
        precursor_mz_max=PRECURSOR_MZ_MAX,
        fix_mods=TRYPTIC_FIX_MODS,
        var_mods=list(config.var_mods),
        max_var_mod_num=config.max_var_mods,
    )
    logger.info(
        "Digesting reference proteins ({}, <= {} missed cleavages) and adding intact appended peptides...",
        config.protease,
        config.missed_cleavages,
    )
    return speclib, TrypticInputs(spec.fasta)


def _build_speclib(spec: LibrarySpec, config: HLAConfig | TrypticConfig) -> None:
    """Populate a spectral library for the selected mode, predict spectra, and export DIA-NN TSV.

    With ``spec.appended_forms``, appended peptides enter only in the listed modified forms. With
    ``spec.reference_forms``, the forms ``extend_fasta`` explains predictions by enter as written
    on the reference proteins that contain them, and the forms in the library are written beside
    it as ``<output stem>.reference_forms.tsv``. Modifications are written as UniMod accessions so
    DIA-NN reads every library modification without name declarations.
    """
    forms = LibraryForms(
        min_len=spec.min_len,
        max_len=spec.max_len,
        appended=_read_forms(spec.appended_forms),
        reference=_read_forms(spec.reference_forms),
    )

    inputs: HLAInputs | TrypticInputs
    if isinstance(config, HLAConfig):
        speclib, inputs = _setup_hla_speclib(spec, config)
        source = "binders"
    else:
        speclib, inputs = _setup_tryptic_speclib(spec, config)
        source = "digestion"

    placed = prepare_library(speclib, inputs, forms)
    logger.info("  Prepared precursors: {:,}", len(speclib.precursor_df))
    if forms.reference is not None:
        _write_reference_forms(placed, forms.reference, spec, source)

    logger.info("Predicting RT/CCS/MS2 for {:,} precursors...", len(speclib.precursor_df))
    speclib.predict_all()

    logger.info("Exporting to DIA-NN TSV format...")
    speclib.append_protein_name()
    output_path = spec.output_dir / spec.output_name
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

    spec = LibrarySpec(
        fasta=fasta,
        output_dir=output_dir,
        output_name=output_name,
        min_len=min_len,
        max_len=max_len,
        charge_min=charge_min,
        charge_max=charge_max,
        appended_forms=appended_forms,
        reference_forms=reference_forms,
        device=device,
    )

    logger.info("Configuration:")
    logger.info(f"  Mode: {mode}")
    logger.info(f"  FASTA: {spec.fasta}")
    logger.info(f"  Output: {spec.output_dir / spec.output_name}")
    logger.info(f"  Peptide length: {spec.min_len}-{spec.max_len}")
    logger.info(f"  Charge range: {spec.charge_min}-{spec.charge_max}")
    logger.info(f"  Device: {spec.device}")
    logger.info(f"  Appended forms: {spec.appended_forms or 'library modification rules'}")
    logger.info(f"  Reference forms: {spec.reference_forms or 'none'}")

    config: HLAConfig | TrypticConfig
    if mode == "hla":
        config = HLAConfig(threshold=hla_threshold, binding_model=binding_model)
        logger.info(f"  Binding threshold: {config.threshold}")
        logger.info(f"  Binding model: {config.binding_model or 'human HLA pretrained'}")
    else:
        parsed_var_mods = tuple(mod.strip() for mod in var_mods.split(",") if mod.strip())
        config = TrypticConfig(
            protease=protease,
            missed_cleavages=missed_cleavages,
            var_mods=parsed_var_mods,
            max_var_mods=max_var_mods,
        )
        logger.info(f"  Protease: {config.protease} ({config.missed_cleavages} missed cleavages)")
        logger.info(f"  Fixed mods: {TRYPTIC_FIX_MODS}")
        logger.info(f"  Variable mods (<= {config.max_var_mods}): {list(config.var_mods)}")

    _build_speclib(spec, config)


if __name__ == "__main__":
    app()
