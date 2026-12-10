"""Extract the Figure 4 CDR example in the trustability raw-data environment.

The observation written by ``select_cdr_example`` is extracted from its Thermo raw file into the
same directory, where the figure reads the chromatograms and fragment table.
"""

import json
from pathlib import Path

import typer
from alphadia.raw_data.alpharaw_wrapper import Thermo

from experiments.trustability.dia_evidence import write_exemplar


def main(evidence_dir: Path) -> None:
    """Extract the selected example's chromatograms and fragment evidence into ``evidence_dir``."""
    example = json.loads((evidence_dir / "example.json").read_text())
    raw = Path(example["raw"])
    write_exemplar(
        evidence_dir / "mini_report.parquet",
        raw,
        (example["dia_sequence"], example["dia_charge"], example["dia_pep"]),
        evidence_dir,
        data=Thermo(str(raw)),
    )


if __name__ == "__main__":
    typer.run(main)
