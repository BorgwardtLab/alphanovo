# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "beautifulsoup4==4.15.0", "markdown-it-py==4.4.0", "pygments==2.21.1", "huggingface-hub==1.7.2",
#   "nbformat==5.11.1", "nbclient==0.11.0", "ipykernel==7.4.0", "pandas==3.1.2", "biopython==1.89", "pyteomics==5.0.2",
# ]
# ///
"""Run the notebook's study analyses and build the Hugging Face Space."""

import argparse
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import nbformat
from bundles import FILES, unpack
from guide import CELLS, NOTEBOOK, PROJECT, ROOT
from nbclient import NotebookClient
from walk import COLAB_URL, gallery, space, try_page


def card(*, live: bool) -> str:
    settings = "sdk: docker\napp_port: 7860" if live else "sdk: static\napp_file: index.html"
    mode = (
        "Run AlphaNovo on an example or upload an MGF file with up to 16 spectra."
        if live
        else "Select a saved AlphaNovo prediction to inspect the measured spectrum and the predicted fragment ions."
    )
    return f"""---
title: AlphaNovo
emoji: 🔬
colorFrom: blue
colorTo: purple
{settings}
short_description: Explore peptide sequences from two proteomics studies
models:
  - MannLabs/alphanovo
tags:
  - proteomics
  - mass-spectrometry
  - de-novo-sequencing
---

# AlphaNovo

{mode} Download the spectra, predictions and fragment tables from **Example spectra**.

- Identify a cell line from one Thermo run in [PXD006939](https://www.ebi.ac.uk/pride/archive/projects/PXD006939).
- Compare de novo sequences with the published MaxQuant results and trace a tau peptide across six astronaut muscle biopsies in [PXD028435](https://www.ebi.ac.uk/pride/archive/projects/PXD028435).

[Try AlphaNovo in Colab]({COLAB_URL}) or download [the notebook](AlphaNovo.ipynb) for Jupyter.
Choose **Run all** to install AlphaNovo and sequence three measured spectra. You can also supply your own file.
The full studies use [saved reports](AlphaNovo-examples.zip).

Both studies use [AlphaNovo](https://github.com/MannLabs/alphanovo) and UniProt release 2026_04.
The HLA references come from [IPD-IMGT/HLA](https://www.ebi.ac.uk/ipd/imgt/hla/download/) under its
[Attribution-NoDerivs licence](https://www.ebi.ac.uk/ipd/imgt/hla/licence/).
The pages embed [Mona Sans](https://github.com/github/mona-sans) under the SIL Open Font License 1.1.
"""


def run_studies(archive: Path) -> None:
    """Rebuild the tables from the reports without installing or running the model."""
    ids = list(CELLS)
    analysis = ids[ids.index("examples") :]
    notebook = nbformat.v4.new_notebook(cells=[CELLS[key] for key in ["imports", *analysis]])
    with TemporaryDirectory() as work:
        copyfile(archive, Path(work) / archive.name)
        client = NotebookClient(notebook, kernel_name="python3", record_timing=False)
        client.execute(cwd=work, env=dict(os.environ, TMPDIR=work))
    CELLS.update((cell.id, cell) for cell in notebook.cells)


def build(*, live: bool) -> Path:
    """Keep live jobs and Python dependencies out of the static site."""
    dest = PROJECT / "dist" / ("space-docker" if live else "space")
    examples = unpack("examples")
    assets = unpack("assets")
    run_studies(examples)
    (dest / "examples").mkdir(exist_ok=True, parents=True)
    for path in sorted((FILES / "examples").glob("*.hdf")):
        copyfile(path, dest / "examples" / path.name)
    if live:
        for filename in ("app.py", "engine.py", "render.py", "Dockerfile"):
            copyfile(ROOT / filename, dest / filename)
    else:
        (dest / "assets").mkdir(exist_ok=True)
        copyfile(FILES / "assets/tau-map.png", dest / "assets/tau-map.png")
        copyfile(assets, dest / assets.name)
    copyfile(examples, dest / examples.name)
    copyfile(ROOT.parent / NOTEBOOK, dest / NOTEBOOK)
    (dest / "README.md").write_text(card(live=live))
    (dest / "index.html").write_text(gallery(live=live))
    (dest / "sample.html").write_text(space(digest=False))
    (dest / "digest.html").write_text(space(digest=True))
    (dest / "try.html").write_text(try_page(live=live))
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", action="store_true", help="Include the live inference server.")
    print(build(live=parser.parse_args().docker))
