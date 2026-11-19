import sys
from pathlib import Path

from pyprojroot import find_root, has_file

SCRIPTS = find_root(has_file("pyproject.toml"), start=Path(__file__).parent) / "experiments/plasma/scripts"
for stage in (
    "03_airr_references",
    "04_peptide_provenance",
    "05_ig_annotation",
    "06_paper_figures",
    "06_paper_figures/cdr_example",
):
    sys.path.insert(0, str(SCRIPTS / stage))
