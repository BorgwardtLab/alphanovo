"""Read the executable notebook as the source for both study pages."""

import json
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[1]
NOTEBOOK = "AlphaNovo.ipynb"
FIGURES = ROOT / "assets"
INPUTS = PROJECT / "dist/inputs"
FIELDS = {
    "sample": ("Input files", "hla/*.csv.gz"),
    "run": ("Output", "results/unknown"),
    "digest": ("Input files", "iss/*.csv.gz"),
    "search": ("Search table", "data/peptides.txt"),
    "report": ("Output", "results/iss"),
}
SLOT = re.compile(r"{{([a-z]+)}}")
CELLS = {cell.id: cell for cell in nbformat.read(ROOT.parent / NOTEBOOK, 4).cells}


def field_text(name: str, kind: str) -> str:
    value = FIELDS[name][1]
    return json.dumps(value) if kind == "python" else value


def section(name: str, kind: str, text: str) -> tuple[str, str]:
    """Mark file paths in the commands and Python expressions that use them."""
    if name in {"discover", "discover-digest", "counts", "new"} or name.startswith("plot-"):
        for field in FIELDS:
            text = text.replace(field_text(field, kind), "{{" + field + "}}")
    return kind, text


def read_guide() -> dict[str, tuple[str, str]]:
    """Use cell IDs to place the prose, commands and saved outputs on the pages."""
    sections = {}
    downloads = {"acquisition": "get-unknown", "raw-intro": "get-bruker"}
    for key, cell in CELLS.items():
        text = cell.source
        if cell.cell_type == "code":
            if cell.execution_count is None:
                raise ValueError(f"Run the notebook before building the Space. Cell {key} has no execution count.")
            sections[key] = section(key, "python", text)
            continue
        if text.startswith("<details>"):
            text = text.split("</summary>", 1)[1].removesuffix("</details>").strip()
        if key == "aligned":
            text = text.split("\n\n", 1)[1]
        if key in downloads:
            text, command = text.rsplit("\n\n```bash\n", 1)
            sections[downloads[key]] = ("bash", command.removesuffix("\n```"))
        if key.startswith("plot-") or key in {"get-vep", "discover", "discover-digest"}:
            language, code = text.removeprefix("```").removesuffix("\n```").split("\n", 1)
            sections[key] = section(key, language, code)
        else:
            sections[key] = ("markdown", text)
    return sections


GUIDE = read_guide()
