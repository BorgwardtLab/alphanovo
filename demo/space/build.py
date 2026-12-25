# /// script
# requires-python = ">=3.12"
# dependencies = ["beautifulsoup4==4.15.0", "markdown-it-py==4.4.0", "nbformat==5.11.1", "pygments==2.21.1"]
# ///
"""Render both studies from the executed notebook and package a Hugging Face Space."""

import argparse
from hashlib import file_digest
from pathlib import Path
from shutil import copyfile
from zipfile import ZIP_DEFLATED, ZipFile

from guide import NOTEBOOK, PROJECT, ROOT
from walk import COLAB_URL, PACKS, REPLAY, gallery, space, try_page

CHECKSUMS = {
    "HLA": "27aba37986b466d2731c3abb64906950565ef7877d18e7e6673c566e255f530b",
    "ISS": "5274088a1b935650e8c5eca0e9c8a453d54941b9bb36cff80116317aa9f476aa",
}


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
- Find a peptide that distinguishes two forms of tau in astronaut muscle and compare two enzymes across six biopsies in [PXD028435](https://www.ebi.ac.uk/pride/archive/projects/PXD028435).

[Try AlphaNovo in Colab]({COLAB_URL}) or download [the notebook](AlphaNovo.ipynb) for Jupyter.
Choose **Run all** to install AlphaNovo and sequence three measured spectra. You can also supply your own file.
The full studies use [saved reports](AlphaNovo-examples.zip).

Both studies use [AlphaNovo](https://github.com/MannLabs/alphanovo) and UniProt release 2026_04.
The HLA references come from [IPD-IMGT/HLA](https://www.ebi.ac.uk/ipd/imgt/hla/download/) under its
[Attribution-NoDerivs licence](https://www.ebi.ac.uk/ipd/imgt/hla/licence/).
The pages embed [Mona Sans](https://github.com/github/mona-sans) under the SIL Open Font License 1.1.
"""


def study_archive(path: Path) -> None:
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as bundle:
        for folder in ("data", "results", "figures"):
            for src in sorted((ROOT / "study" / folder).rglob("*")):
                if src.is_file() and not src.name.startswith("."):
                    bundle.write(src, src.relative_to(ROOT.parent))
        bundle.write(ROOT / "study/README.md", "space/study/README.md")


def build(*, live: bool) -> Path:
    """Keep live jobs and Python dependencies out of the static site."""
    dest = PROJECT / "dist" / ("space-docker" if live else "space")
    (dest / "examples").mkdir(exist_ok=True, parents=True)
    for path in sorted((ROOT / "examples").glob("*.hdf")):
        copyfile(path, dest / "examples" / path.name)
    if live:
        for filename in ("app.py", "engine.py", "render.py", "Dockerfile"):
            copyfile(ROOT / filename, dest / filename)
    if any(p.exists() for p in PACKS.values()) and not REPLAY:
        raise ValueError("Provide both study input archives in dist/inputs or leave it empty.")
    if REPLAY:
        for key, archive in PACKS.items():
            with archive.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != CHECKSUMS[key]:
                    raise ValueError(f"Unexpected study archive {archive}")
            copyfile(archive, dest / archive.name)
    study_archive(dest / "AlphaNovo-examples.zip")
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
