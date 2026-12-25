# /// script
# requires-python = ">=3.12"
# dependencies = ["fsspec[http]==2026.9.0", "py7zr==1.1.4", "tenacity>=9"]
# ///
"""Download the original AlphaNovo example acquisitions from PRIDE."""

import argparse
import csv
import hashlib
import lzma
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import BinaryIO

import fsspec
import py7zr
from tenacity import retry, stop_after_attempt, wait_fixed

PRIDE = "https://ftp.ebi.ac.uk/pride-archive"
ISS = f"{PRIDE}/2023/03/PXD028435/Raw_Astronauts.7z"
DATA = Path("data")
STUDY = Path(__file__).resolve().parent / "study/data"
HLA_SHA1 = "b859d505a5bd76d516cfceda6f495a9e3ecca95a"


@contextmanager
def remote(url: str) -> Iterator[BinaryIO]:
    """Retry individual range requests so a broken transfer does not restart an acquisition."""
    with fsspec.open(
        url, "rb", block_size=16 * 1024**2, cache_type="readahead", client_kwargs={"trust_env": True}, timeout=120
    ) as source:
        source.cache.fetcher = retry(stop=stop_after_attempt(8), wait=wait_fixed(4), reraise=True)(source.cache.fetcher)
        yield source


def thermo() -> None:
    """Download the run under its blinded name and verify the checksum deposited with PRIDE."""
    name = (STUDY / "original_name.txt").read_text().strip()
    DATA.mkdir(exist_ok=True)
    target = DATA / "unknown.raw"
    part = target.with_suffix(".raw.part")
    if target.exists():
        raise FileExistsError(target)
    print("Downloading the Thermo run from PXD006939", flush=True)
    with remote(f"{PRIDE}/2017/12/PXD006939/{name}") as source, part.open("ab") as output:
        source.seek(output.tell())
        copyfileobj(source, output, length=1024**2)
    with part.open("rb") as file:
        if hashlib.file_digest(file, "sha1").hexdigest() != HLA_SHA1:
            raise ValueError(f"PRIDE checksum mismatch. Delete {part} and retry.")
    part.rename(target)


def runs(*, remaining: bool) -> list[str]:
    """Select the first landing run per astronaut, or the remaining 28 acquisitions."""
    with lzma.open(STUDY / "PXD028435_community_annotated.sdrf.tsv.xz", "rt") as table:
        rows = csv.DictReader(table, delimiter="\t")
        names = sorted(r["assay name"] for r in rows if r["characteristics[sample type]"] == "study sample")
    first = [name for name in names if name.endswith(("_4383", "_4386"))]
    if len(first) != 2 or len(names) != 30:
        raise ValueError("Check the run identifiers in the PXD028435 sample sheet.")
    return [name for name in names if name not in first] if remaining else first


def bruker(*, remaining: bool) -> None:
    """Extract the two analysis files in each acquisition with HTTP range requests."""
    destination = Path("remaining") if remaining else DATA
    destination.mkdir(exist_ok=True)
    if not remaining:
        search = DATA / "peptides.txt"
        contents = lzma.decompress((STUDY / "peptides.txt.xz").read_bytes())
        if search.exists() and search.read_bytes() != contents:
            raise FileExistsError(f"Keep the existing {search} and run the example in a fresh directory.")
        if not search.exists():
            search.write_bytes(contents)
    with remote(ISS) as source:
        for name in runs(remaining=remaining):
            folder = destination / (name + ".d")
            if folder.exists():
                if all((folder / f).is_file() for f in ("analysis.tdf", "analysis.tdf_bin")):
                    continue
                raise FileExistsError(f"Incomplete acquisition at {folder}. Move it aside and retry.")
            print(f"Downloading {name}.d", flush=True)
            files = [f"Raw Astronauts/{folder.name}/{member}" for member in ("analysis.tdf", "analysis.tdf_bin")]
            source.seek(0)
            with TemporaryDirectory(dir=destination) as stage, py7zr.SevenZipFile(source) as archive:
                if not set(files).issubset(archive.getnames()):
                    raise ValueError(f"PRIDE archive is missing {name}")
                archive.extract(path=stage, targets=files)
                (Path(stage) / "Raw Astronauts" / folder.name).rename(folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["hla", "iss", "remaining"])
    args = parser.parse_args()
    if args.study == "hla":
        thermo()
    else:
        bruker(remaining=args.study == "remaining")
