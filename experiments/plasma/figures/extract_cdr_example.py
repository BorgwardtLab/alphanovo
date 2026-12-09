"""Extract the CDR example candidates in the trustability raw-data environment and choose one.

Every candidate collected by ``select_cdr_example`` is extracted from its Thermo raw file, which is
loaded once for all of its candidates, and ranked by
:func:`experiments.plasma.figures.cdr_candidates.candidate_evidence`.
``candidate_evidence.tsv`` records the ranking, and the chosen candidate's files are copied beside
it, where the figure reads them.
"""

import json
import shutil
from collections import defaultdict
from pathlib import Path

import typer
from alphadia.raw_data.alpharaw_wrapper import Thermo

from experiments.plasma.figures.cdr_candidates import CANDIDATES, candidate_evidence
from experiments.trustability.dia_evidence import write_exemplar

SELECTED_FILES = (
    "example.json",
    "mini_report.parquet",
    "panel_f_dia_xic.csv",
    "panel_f_dia_fragments.csv",
    "panel_f_dia_evidence_receipt.json",
)


def main(evidence_dir: Path) -> None:
    """Extract every candidate, then copy the chosen candidate's evidence into ``evidence_dir``."""
    candidates = sorted(path for path in (evidence_dir / CANDIDATES).iterdir() if path.is_dir())
    by_raw = defaultdict(list)
    for candidate in candidates:
        example = json.loads((candidate / "example.json").read_text())
        by_raw[Path(example["raw"])].append((candidate, example))
    for raw, group in by_raw.items():
        data = Thermo(str(raw))
        for candidate, example in group:
            write_exemplar(
                candidate / "mini_report.parquet",
                raw,
                (example["dia_sequence"], example["dia_charge"], example["dia_pep"]),
                candidate,
                data=data,
            )
        del data
    ranking = candidate_evidence(candidates)
    ranking.to_csv(evidence_dir / "candidate_evidence.tsv", sep="\t", index=False)
    chosen = evidence_dir / CANDIDATES / ranking.candidate.iloc[0]
    for name in SELECTED_FILES:
        shutil.copy2(chosen / name, evidence_dir / name)


if __name__ == "__main__":
    typer.run(main)
