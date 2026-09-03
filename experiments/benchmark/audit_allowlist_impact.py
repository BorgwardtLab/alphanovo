"""Measure what widening the parser allow-list does to an existing cell's competitor denominator.

Competitor ground truth is read from each cell's MGF and passed through
:class:`~alphanovo.utils.converters.modification_parser.ModificationParser`. A PSM whose
modifications do not all resolve is dropped **whole**, so the size of the allow-list directly sets
the denominator every competitor is scored against.

The allow-list was 18 hand-written entries; it is now derived from the model alphabet. This reports,
per species, how many ground-truth spectra the old list discarded and the new one retains. A
non-zero delta means published competitor metrics for that cell move, and the direction is always
"more spectra retained" -- the old list could only ever drop rows the new one keeps.

The legacy list is reproduced verbatim below rather than read from git so the audit is a single
self-contained run.
"""

import json
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.converters.modification_parser import Modification, ModificationConfig
from experiments.benchmark.registry import load_datasets
from experiments.benchmark.staging import normalize_species
from external_model_evals.external_model_helpers import extract_aa_sequence_and_mod_details, extract_spectrum_info

app = typer.Typer(add_completion=False, help=__doc__)

CFG = Path(__file__).parent / "config"

#: The 18 entries the parser carried before the alphabet-derived list replaced it.
LEGACY_ALLOWED_MODIFICATIONS: tuple[Modification, ...] = (
    Modification(residue="M", mass_shift=15.995, name="Oxidation@M"),
    Modification(residue="N", mass_shift=0.984, name="Deamidated@N"),
    Modification(residue="Q", mass_shift=0.984, name="Deamidated@Q"),
    Modification(residue="R", mass_shift=0.984, name="Deamidated@R"),
    Modification(residue="C", mass_shift=57.021, name="Carbamidomethyl@C"),
    Modification(residue="S", mass_shift=79.966, name="Phospho@S"),
    Modification(residue="T", mass_shift=79.966, name="Phospho@T"),
    Modification(residue="Y", mass_shift=79.966, name="Phospho@Y"),
    Modification(residue="S", mass_shift=203.079, name="HexNAc@S"),
    Modification(residue="T", mass_shift=203.079, name="HexNAc@T"),
    Modification(residue="K", mass_shift=114.043, name="GG@K"),
    Modification(residue="K", mass_shift=42.011, name="Acetyl@K"),
    Modification(residue="K", mass_shift=14.016, name="Methyl@K"),
    Modification(residue="R", mass_shift=14.016, name="Methyl@R"),
    Modification(residue="Q", mass_shift=-17.027, name="Gln->pyro-Glu@Q^Any_N-term"),
    Modification(residue="E", mass_shift=-18.011, name="Glu->pyro-Glu@E^Any_N-term"),
    Modification(residue=None, mass_shift=42.011, name="Acetyl@Any_N-term", position=0),
    Modification(residue=None, mass_shift=43.006, name="Carbamyl@Any_N-term", position=0),
)


def _retained(sequences: list[str], *, accept_malformed_pyroglu: bool) -> int:
    """Count ground-truth sequences whose every modification resolves under the active allow-list."""
    _, _, _, parse_failed = extract_aa_sequence_and_mod_details(
        sequences, accept_malformed_pyroglu=accept_malformed_pyroglu
    )
    return sum(not failed for failed in parse_failed)


@app.command()
def audit(
    cell_key: str = typer.Argument(..., help="Registered dataset cell"),
    out: Path | None = typer.Option(None, help="Write the per-species report as JSON here"),
    accept_malformed_pyroglu: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--accept-malformed-pyroglu",
        help="Match the cell's scoring policy for legacy terminal pyro-Glu encodings.",
    ),
) -> None:
    """Report per-species ground-truth retention under the legacy and alphabet-derived allow-lists."""
    cell = load_datasets(CFG / "datasets.yaml")[cell_key]
    alphabet_list = ModificationConfig.ALLOWED_MODIFICATIONS

    rows = []
    for mgf in sorted(cell.mgf_dir.glob("*.mgf")):
        species = normalize_species(mgf.name)
        sequences, _, _ = extract_spectrum_info(str(mgf))

        ModificationConfig.ALLOWED_MODIFICATIONS = LEGACY_ALLOWED_MODIFICATIONS
        legacy = _retained(sequences, accept_malformed_pyroglu=accept_malformed_pyroglu)
        ModificationConfig.ALLOWED_MODIFICATIONS = alphabet_list
        widened = _retained(sequences, accept_malformed_pyroglu=accept_malformed_pyroglu)

        rows.append(
            {
                "species": species,
                "spectra": len(sequences),
                "retained_legacy": legacy,
                "retained_alphabet": widened,
                "recovered": widened - legacy,
            }
        )
        logger.info(f"{cell_key}/{species}: {legacy:,} -> {widened:,} of {len(sequences):,} (+{widened - legacy:,})")

    report = {
        "cell": cell_key,
        "mgf_dir": str(cell.mgf_dir),
        "accept_malformed_pyroglu": accept_malformed_pyroglu,
        "legacy_entries": len(LEGACY_ALLOWED_MODIFICATIONS),
        "alphabet_entries": len(alphabet_list),
        "spectra": sum(row["spectra"] for row in rows),
        "retained_legacy": sum(row["retained_legacy"] for row in rows),
        "retained_alphabet": sum(row["retained_alphabet"] for row in rows),
        "recovered": sum(row["recovered"] for row in rows),
        "per_species": rows,
    }
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    typer.echo(json.dumps({k: v for k, v in report.items() if k != "per_species"}, indent=1))


if __name__ == "__main__":
    app()
