"""Generate HLA immunopeptide spectral library from extended FASTA.

Reference proteins are filtered by HLA/MHC binding prediction.
AlphaNovo peptides (already validated from MS data) skip the binding filter
and are included based on length alone.

Standalone script — submitted as a SLURM GPU job by dia_search.py.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger
from peptdeep.hla.hla_class1 import HLA1_Binding_Classifier
from peptdeep.hla.hla_utils import load_prot_df
from peptdeep.pretrained_models import ModelManager
from peptdeep.protein.fasta import PredictSpecLibFasta
from peptdeep.spec_lib.translate import translate_to_tsv

from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)

ALPHANOVO_MARKER = "alphanovo"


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


@app.command()
def main(  # noqa: PLR0913, PLR0915
    fasta: Path = typer.Option(..., help="Path to extended FASTA (reference + alphanovo)"),
    output_dir: Path = typer.Option(..., help="Output directory for spectral library"),
    output_name: str = typer.Option("speclib.tsv", help="Output filename"),
    hla_threshold: float = typer.Option(0.9, help="Binding probability threshold for reference proteins"),
    binding_model: Path = typer.Option(
        None, help="Custom binding model weights (e.g. mouse MHC). Default: human HLA pretrained"
    ),
    min_len: int = typer.Option(8, help="Minimum peptide length"),
    max_len: int = typer.Option(14, help="Maximum peptide length"),
    charge_min: int = typer.Option(1, help="Minimum charge state"),
    charge_max: int = typer.Option(3, help="Maximum charge state"),
    device: str = typer.Option("cuda", help="Device for model inference"),
) -> None:
    """Generate spectral library with binding filter on reference only."""
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "generate_speclib.log")

    logger.info("Configuration:")
    logger.info(f"  FASTA: {fasta}")
    logger.info(f"  Output: {output_dir / output_name}")
    logger.info(f"  Binding threshold: {hla_threshold}")
    logger.info(f"  Binding model: {binding_model or 'human HLA pretrained'}")
    logger.info(f"  Peptide length: {min_len}-{max_len}")
    logger.info(f"  Charge range: {charge_min}-{charge_max}")
    logger.info(f"  Device: {device}")

    logger.info("Step 1: Loading and splitting FASTA...")
    reference_entries, alphanovo_entries = load_fasta_split(fasta)
    logger.info(f"  Reference proteins: {len(reference_entries):,}")
    logger.info(f"  AlphaNovo peptides: {len(alphanovo_entries):,}")

    logger.info("Step 2: Processing reference proteins with binding filter...")
    temp_ref_fasta = output_dir / "temp_reference_only.fasta"
    with open(temp_ref_fasta, "w") as f:
        f.writelines(f">{entry['header']}\n{entry['sequence']}\n" for entry in reference_entries)

    ref_fasta_df = load_prot_df(str(temp_ref_fasta))
    logger.info(f"  Loaded {len(ref_fasta_df)} reference proteins")

    logger.info("Step 3: Running binding prediction on reference proteins...")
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

    logger.info("Step 4: Processing AlphaNovo peptides (no binding filter)...")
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

    logger.info("Step 5: Combining reference binders + AlphaNovo peptides...")
    combined_df = pd.concat([ref_binders, alphanovo_df], ignore_index=True)
    before_dedup = len(combined_df)
    combined_df = combined_df.drop_duplicates(subset=["sequence"])
    logger.info(f"  Combined: {before_dedup:,} -> {len(combined_df):,} unique peptides (after dedup)")

    logger.info("Step 6: Loading spectral prediction models...")
    model_mgr = ModelManager(device=device)
    model_mgr.load_installed_models(model_type="HLA")
    model_mgr.use_predicted_charge_in_speclib = False

    logger.info("Step 7: Preparing spectral library...")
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

    logger.info("Step 8: Adding modifications and charges...")
    speclib.add_modifications()
    speclib.add_charge()

    logger.info(f"Step 9: Predicting RT/CCS/MS2 for {len(speclib.precursor_df):,} precursors...")
    speclib.predict_all()

    logger.info("Step 10: Exporting to DIA-NN TSV format...")
    output_path = output_dir / output_name
    speclib.append_protein_name()
    translate_to_tsv(speclib=speclib, tsv=str(output_path))

    logger.info(f"Done! Library saved to: {output_path}")
    logger.info(f"Total precursors: {len(speclib.precursor_df):,}")


if __name__ == "__main__":
    app()
