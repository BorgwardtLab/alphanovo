"""Extract the selected plasma precursor in the trustability raw-data environment."""

import json
from pathlib import Path

import typer

from experiments.trustability.dia_evidence import write_exemplar


def main(evidence_dir: Path) -> None:
    """Write chromatograms and fragment evidence alongside the selected CDR alignment."""
    example = json.loads((evidence_dir / "example.json").read_text())
    write_exemplar(
        evidence_dir / "mini_report.parquet",
        Path(example["raw"]),
        (example["dia_sequence"], example["dia_charge"]),
        evidence_dir,
        pep=example["dia_pep"],
    )


if __name__ == "__main__":
    typer.run(main)
