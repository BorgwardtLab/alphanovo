#!/usr/bin/env python3
"""Download the 10 datasets used in the Winnow paper (arXiv:2509.24952v2).

Downloads raw mass spectrometry files from PRIDE, PanoramaWeb, and Figshare,
plus the corresponding UniProt FASTA proteomes. Organises everything into the
standard benchmark layout expected by the pipeline::

    data/<dataset>/
    ├── raw_data/       # Thermo .raw files
    └── *.fasta         # UniProtKB proteome

Datasets
--------
1. hela_single_shot      — PRIDE PXD044934  (Human, HeLa)
2. hepg2                 — PRIDE PXD019483 + PXD014877  (Human, HepG2)
3. wound_exudates        — PanoramaWeb PXD025748  (Human)
4. herceptin             — Figshare 21394143  (Monoclonal antibody)
5. immunopeptidomics_1   — PRIDE PXD006939  (Human, HLA)
6. immunopeptidomics_2   — PRIDE PXD023064  (Human, HLA)
7. c_elegans             — PRIDE PXD019483 + PXD014877  (C. elegans)
8. scalindua_brodae      — PRIDE PXD044934  (Marine bacterium)
9. hela_degradome        — PRIDE PXD044934  (Human, semi-tryptic)
10. snake_venomics       — PRIDE PXD036161  (Venomous species)

Sources per the Winnow paper (Section 5, Data availability):
- PXD044934 (InstaNovo): HeLa Single Shot, HeLa Degradome, Scalindua Brodae
- PXD019483 + PXD014877 (kingdoms of life): HepG2 and C. elegans
- PXD025748 (PanoramaWeb): Wound Exudates
- PXD036161: Snake Venomics
- PXD006939: Immunopeptidomics-1
- PXD023064: Immunopeptidomics-2
- Figshare 21394143: Herceptin

PXD044934 ships as a single deposit; after downloading, files are sorted into
per-dataset directories based on filename patterns. The FASTA files in this
deposit can also be reused.

Usage
-----
    # Download everything (requires pridepy, requests):
    uv run python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download-all

    # Download a single dataset:
    uv run python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download --dataset hela_single_shot

    # List datasets and their status:
    uv run python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py status

    # Download only FASTA files:
    uv run python experiments/new_benchmark/01_data_preparation/download_winnow_datasets.py download-fastas
"""

from __future__ import annotations

import dataclasses
import json
import shutil
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Annotated

import requests
import typer
from loguru import logger
from rich.console import Console
from rich.table import Table

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "03_calibration"
if str(_CALIBRATION_DIR) not in sys.path:
    sys.path.insert(0, str(_CALIBRATION_DIR))

from common import DATA_ROOT  # noqa: E402

console = Console()
app = typer.Typer(help="Download Winnow benchmark datasets.")


@dataclasses.dataclass(frozen=True)
class WinnowDataset:
    """Metadata for a single Winnow dataset."""

    name: str
    organism: str
    pride_accession: str | None
    figshare_id: str | None
    panorama_url: str | None
    uniprot_proteome: str | None
    uniprot_taxon_id: int | None
    spectra_count: int
    notes: str = ""


SNAKE_VENOMICS_SPECIES: dict[str, str] = {
    "Hh": "Hemachatus haemachatus",
    "Na": "Naja annulifera",
    "Nan": "Naja anchietae",
    "Nas": "Naja ashei",
    "Nh": "Naja haje",
    "Nka": "Naja katiensis",
    "Nm": "Naja melanoleuca",
    "Nmo": "Naja mossambica",
    "Nn": "Naja nubiae",
    "Nni": "Naja nigricincta",
    "Nnv": "Naja nigricollis",
    "Np": "Naja pallida",
    "Ns": "Naja senegalensis",
    "Nu": "Naja nivea",
    "Bar": "Bitis arietans",
    "Eo": "Echis ocellatus",
    "Bg": "Bitis gabonica",
    "Bn": "Bitis nasicornis",
    "Br": "Bitis rhinoceros",
    "Cc": "Cerastes cerastes",
    "Da": "Dendroaspis angusticeps",
    "Dj": "Dendroaspis jamesoni",
    "Dp": "Dendroaspis polylepis",
    "Dv": "Dendroaspis viridis",
    "El": "Echis leucogaster",
    "Ep": "Echis pyramidum",
}

SERPENTES_TAXON_ID = 8570

WINNOW_DATASETS: list[WinnowDataset] = [
    WinnowDataset(
        name="hela_single_shot",
        organism="Homo sapiens (HeLa)",
        pride_accession="PXD044934",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=46_409,
        notes="Part of InstaNovo deposit. Single-shot HeLa proteome.",
    ),
    WinnowDataset(
        name="hepg2",
        organism="Homo sapiens (HepG2)",
        pride_accession="PXD019483",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=1_259_452,
        notes="Also uses PXD014877. Proteome of kingdoms of life study.",
    ),
    WinnowDataset(
        name="wound_exudates",
        organism="Homo sapiens",
        pride_accession=None,
        figshare_id=None,
        panorama_url=(
            "https://panoramaweb.org/_webdav/Panorama%20Public/2022/"
            "adKeller%20-%20SureQuant_biomarker_analysis/%40files/RawFiles/IS_PRM_SureQuant"
        ),
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=105_591,
        notes="PanoramaWeb (PXD025748). Downloaded via WebDAV with guest auth.",
    ),
    WinnowDataset(
        name="herceptin",
        organism="Monoclonal antibody",
        pride_accession=None,
        figshare_id="21394143",
        panorama_url=None,
        uniprot_proteome=None,
        uniprot_taxon_id=None,
        spectra_count=58_609,
        notes="Figshare only. Antibody de novo sequencing evaluation.",
    ),
    WinnowDataset(
        name="immunopeptidomics_1",
        organism="Homo sapiens (HLA)",
        pride_accession="PXD006939",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=404_062,
        notes="HLA ligandome, interferon-gamma remodeling.",
    ),
    WinnowDataset(
        name="immunopeptidomics_2",
        organism="Homo sapiens (HLA)",
        pride_accession="PXD023064",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=100_853,
        notes="Held-out evaluation dataset.",
    ),
    WinnowDataset(
        name="c_elegans",
        organism="Caenorhabditis elegans",
        pride_accession="PXD019483",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000001940",
        uniprot_taxon_id=6239,
        spectra_count=883_187,
        notes="Kingdoms of life study (also PXD014877). Held-out evaluation dataset.",
    ),
    WinnowDataset(
        name="scalindua_brodae",
        organism="Candidatus Scalindua brodae",
        pride_accession="PXD044934",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000030695",
        uniprot_taxon_id=1234394,
        spectra_count=26_103,
        notes="Part of InstaNovo deposit. Marine bacterium.",
    ),
    WinnowDataset(
        name="hela_degradome",
        organism="Homo sapiens (HeLa, degradome)",
        pride_accession="PXD044934",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome="UP000005640",
        uniprot_taxon_id=9606,
        spectra_count=206_163,
        notes="Part of InstaNovo deposit. GluC semi-tryptic peptides.",
    ),
    WinnowDataset(
        name="snake_venomics",
        organism="26 elapid and viper species (Serpentes)",
        pride_accession="PXD036161",
        figshare_id=None,
        panorama_url=None,
        uniprot_proteome=None,
        uniprot_taxon_id=SERPENTES_TAXON_ID,
        spectra_count=600_955,
        notes=(
            "26 sub-Saharan African elapids and vipers. "
            "Uses all Swiss-Prot + TrEMBL Serpentes sequences (taxon 8570) as the FASTA database."
        ),
    ),
]

DATASET_BY_NAME: dict[str, WinnowDataset] = {d.name: d for d in WINNOW_DATASETS}

INSTANOVO_PXD044934_FILE_PATTERNS: dict[str, list[str]] = {
    "hela_single_shot": ["Hela_QC"],
    "scalindua_brodae": ["Sbrodae"],
    "hela_degradome": ["GluC", "Ctrl"],
}

INSTANOVO_PXD044934_FASTA_PATTERNS: dict[str, list[str]] = {
    "hela_single_shot": ["human"],
    "scalindua_brodae": ["brodae", "stuttgartiensis", "rubra", "profunda"],
}


def _dataset_dir(name: str) -> Path:
    return DATA_ROOT / name


def _raw_data_dir(name: str) -> Path:
    d = _dataset_dir(name) / "raw_data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ensure_pridepy() -> None:
    try:
        import pridepy  # noqa: F401
    except ImportError:
        logger.error("pridepy is not installed. Run: pip install pridepy")
        raise SystemExit(1)


def download_from_pride(
    accession: str,
    output_dir: Path,
    file_extension: str = ".raw",
    protocol: str = "ftp",
) -> None:
    """Download files from PRIDE using pridepy.

    Parameters
    ----------
    accession
        PRIDE accession (e.g. PXD044934).
    output_dir
        Local directory to save files.
    file_extension
        Only download files matching this extension.
    protocol
        Transfer protocol: "ftp", "aspera", or "globus".
    """
    _ensure_pridepy()
    from pridepy.files.files import Files

    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Listing files for {} via streaming API ...", accession)
    files_client = Files()
    files = files_client.get_all_raw_file_list(accession)

    raw_files = [f for f in files if f.get("fileName", "").lower().endswith(file_extension.lower())]
    logger.info("Found {} {} files in {}", len(raw_files), file_extension, accession)

    if not raw_files:
        logger.warning("No {} files found in {}", file_extension, accession)
        return

    existing = {p.name for p in output_dir.iterdir()}
    to_download = [f for f in raw_files if f["fileName"] not in existing]
    logger.info("{} files already present, {} to download", len(raw_files) - len(to_download), len(to_download))

    if not to_download:
        logger.info("All files already downloaded for {}", accession)
        return

    files_client.download_all_raw_files(
        accession,
        str(output_dir),
        skip_if_downloaded_already=True,
        protocol=protocol,
        aspera_maximum_bandwidth="200M",
        checksum_check=False,
    )


def download_from_figshare(article_id: str, output_dir: Path) -> None:
    """Download all files from a Figshare article.

    Parameters
    ----------
    article_id
        Figshare article ID (e.g. "21394143").
    output_dir
        Local directory to save files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://api.figshare.com/v2/articles/{article_id}"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    article = resp.json()

    files = article.get("files", [])
    logger.info("Found {} files in Figshare article {}", len(files), article_id)

    for f in files:
        fname = f["name"]
        url = f["download_url"]
        dest = output_dir / fname

        if dest.exists():
            logger.info("  Skipping {} (already exists)", fname)
            continue

        logger.info("  Downloading {} ({:.1f} MB) ...", fname, f.get("size", 0) / 1e6)
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest, "wb") as fout:
                for chunk in r.iter_content(chunk_size=8192 * 16):
                    fout.write(chunk)

    logger.info("Figshare download complete: {}", output_dir)


def download_fasta_from_uniprot(
    proteome_id: str,
    taxon_id: int,
    output_dir: Path,
) -> Path:
    """Download a reference proteome FASTA from UniProt.

    Parameters
    ----------
    proteome_id
        UniProt proteome ID (e.g. UP000005640).
    taxon_id
        NCBI taxonomy ID (e.g. 9606 for human).
    output_dir
        Directory to save the FASTA.

    Returns
    -------
    Path
        Path to the downloaded FASTA file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"uniprotkb_{proteome_id}_{taxon_id}.fasta"
    dest = output_dir / fname

    if dest.exists():
        logger.info("FASTA already exists: {}", dest)
        return dest

    url = f"https://rest.uniprot.org/uniprotkb/stream?format=fasta&query=(proteome:{proteome_id})"
    logger.info("Downloading FASTA for {} (taxon {}) ...", proteome_id, taxon_id)
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192 * 16):
                f.write(chunk)

    size_mb = dest.stat().st_size / 1e6
    logger.info("Saved FASTA ({:.1f} MB): {}", size_mb, dest)
    return dest


def download_fasta_from_uniprot_taxonomy(
    taxon_id: int,
    output_dir: Path,
) -> Path:
    """Download all UniProt sequences for a taxonomy ID.

    Used for multi-species datasets like snake venomics where individual
    reference proteomes are not available. Downloads both Swiss-Prot and
    TrEMBL entries for the entire taxonomic group.

    Parameters
    ----------
    taxon_id
        NCBI taxonomy ID (e.g. 8570 for Serpentes).
    output_dir
        Directory to save the FASTA.

    Returns
    -------
    Path
        Path to the downloaded FASTA file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    fname = f"uniprotkb_taxonomy_{taxon_id}.fasta"
    dest = output_dir / fname

    if dest.exists():
        logger.info("FASTA already exists: {}", dest)
        return dest

    url = f"https://rest.uniprot.org/uniprotkb/stream?format=fasta&query=(taxonomy_id:{taxon_id})"
    logger.info("Downloading FASTA for taxonomy {} ...", taxon_id)
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192 * 16):
                f.write(chunk)

    size_mb = dest.stat().st_size / 1e6
    logger.info("Saved FASTA ({:.1f} MB): {}", size_mb, dest)
    return dest


def download_from_panoramaweb(
    webdav_url: str,
    output_dir: Path,
    file_extension: str = ".raw",
) -> None:
    """Download files from a PanoramaWeb WebDAV directory.

    Uses PROPFIND with guest credentials to list files, then downloads each
    one individually via GET.

    Parameters
    ----------
    webdav_url
        Full WebDAV URL to the directory containing the files.
    output_dir
        Local directory to save files.
    file_extension
        Only download files matching this extension.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Listing files from PanoramaWeb: {} ...", webdav_url)
    resp = requests.request(
        "PROPFIND",
        webdav_url + "/",
        headers={"Depth": "1"},
        auth=("guest", ""),
        timeout=60,
    )
    resp.raise_for_status()

    root = ET.fromstring(resp.content)
    ns = {"D": "DAV:"}
    all_hrefs = [
        el.text
        for el in root.findall(".//D:response/D:href", ns)
        if el.text is not None and el.text.lower().endswith(file_extension.lower())
    ]
    filenames = [urllib.parse.unquote(href.split("/")[-1]) for href in all_hrefs]
    logger.info("Found {} {} files on PanoramaWeb", len(filenames), file_extension)

    if not filenames:
        logger.warning("No {} files found at {}", file_extension, webdav_url)
        return

    existing = {p.name for p in output_dir.iterdir()}
    to_download = [f for f in filenames if f not in existing]
    logger.info(
        "{} files already present, {} to download",
        len(filenames) - len(to_download),
        len(to_download),
    )

    for i, fname in enumerate(to_download, 1):
        dest = output_dir / fname
        encoded = urllib.parse.quote(fname)
        url = f"{webdav_url}/{encoded}"
        logger.info("[{}/{}] Downloading {} ...", i, len(to_download), fname)
        with requests.get(url, auth=("guest", ""), stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dest, "wb") as fout:
                for chunk in r.iter_content(chunk_size=8192 * 16):
                    fout.write(chunk)

    logger.info("PanoramaWeb download complete: {}", output_dir)


def sort_instanovo_files(staging_dir: Path) -> None:
    """Sort files downloaded from PXD044934 into per-dataset directories.

    The InstaNovo deposit contains files for 3 Winnow datasets (HeLa single
    shot, Scalindua brodae, HeLa degradome) plus other experiments. This
    function copies .raw and .fasta files into the appropriate dataset
    directories based on filename patterns.

    Parameters
    ----------
    staging_dir
        Directory containing all files downloaded from PXD044934.
    """
    raw_files = sorted(staging_dir.glob("*.raw")) + sorted(staging_dir.glob("*.RAW"))
    if not raw_files:
        logger.warning("No .raw files found in {}", staging_dir)
        return

    moved = 0
    unmatched = []
    for raw_file in raw_files:
        matched = False
        for dataset_name, patterns in INSTANOVO_PXD044934_FILE_PATTERNS.items():
            if any(pat.lower() in raw_file.name.lower() for pat in patterns):
                dest_dir = _raw_data_dir(dataset_name)
                dest = dest_dir / raw_file.name
                if not dest.exists():
                    raw_file.rename(dest)
                    moved += 1
                matched = True
                break
        if not matched:
            unmatched.append(raw_file.name)

    logger.info("Sorted {} .raw files from PXD044934", moved)

    fasta_files = sorted(staging_dir.glob("*.fasta"))
    for fasta_file in fasta_files:
        for dataset_name, patterns in INSTANOVO_PXD044934_FASTA_PATTERNS.items():
            if any(pat.lower() in fasta_file.name.lower() for pat in patterns):
                dest = _dataset_dir(dataset_name) / fasta_file.name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(fasta_file, dest)
                    logger.info("Copied FASTA {} -> {}", fasta_file.name, dataset_name)

    if unmatched:
        logger.warning(
            "{} .raw files did not match any Winnow dataset: {}",
            len(unmatched),
            unmatched[:5],
        )
        unmatched_path = staging_dir / "unmatched_files.json"
        unmatched_path.write_text(json.dumps(unmatched, indent=2))
        logger.info("Full list of unmatched files saved to {}", unmatched_path)


def _download_dataset(ds: WinnowDataset, protocol: str = "ftp") -> None:
    """Download a single dataset's raw files."""
    raw_dir = _raw_data_dir(ds.name)

    if ds.panorama_url:
        download_from_panoramaweb(ds.panorama_url, raw_dir)
    elif ds.pride_accession and ds.pride_accession != "PXD044934":
        download_from_pride(ds.pride_accession, raw_dir, protocol=protocol)
    elif ds.pride_accession == "PXD044934":
        staging = DATA_ROOT / "_staging_pxd044934"
        staging.mkdir(parents=True, exist_ok=True)
        existing_staging = list(staging.glob("*.raw")) + list(staging.glob("*.RAW"))
        existing_target = list(raw_dir.glob("*.raw")) + list(raw_dir.glob("*.RAW"))
        if not existing_staging and not existing_target:
            logger.info(
                "PXD044934 contains multiple datasets. Downloading to staging area: {}",
                staging,
            )
            download_from_pride("PXD044934", staging, protocol=protocol)
        sort_instanovo_files(staging)
    elif ds.figshare_id:
        download_from_figshare(ds.figshare_id, raw_dir)

    if ds.uniprot_proteome and ds.uniprot_taxon_id:
        download_fasta_from_uniprot(
            ds.uniprot_proteome,
            ds.uniprot_taxon_id,
            _dataset_dir(ds.name),
        )
    elif ds.uniprot_taxon_id and not ds.uniprot_proteome:
        download_fasta_from_uniprot_taxonomy(
            ds.uniprot_taxon_id,
            _dataset_dir(ds.name),
        )


@app.command()
def status() -> None:
    """Show download status for all Winnow datasets."""
    table = Table(title="Winnow Dataset Status")
    table.add_column("Dataset", style="bold")
    table.add_column("Organism")
    table.add_column("Source")
    table.add_column("Expected Spectra", justify="right")
    table.add_column(".raw files", justify="right")
    table.add_column("FASTA", justify="center")
    table.add_column("Status", justify="center")

    for ds in WINNOW_DATASETS:
        ds_dir = _dataset_dir(ds.name)
        raw_dir = ds_dir / "raw_data"

        raw_count = 0
        if raw_dir.exists():
            raw_count = len(list(raw_dir.glob("*.raw")) + list(raw_dir.glob("*.RAW")))

        fasta_files = list(ds_dir.glob("*.fasta")) if ds_dir.exists() else []
        has_fasta = "yes" if fasta_files else "no"

        if ds.pride_accession:
            source = ds.pride_accession
        elif ds.figshare_id:
            source = f"figshare:{ds.figshare_id}"
        elif ds.panorama_url:
            source = f"panorama:{ds.panorama_url}"
        else:
            source = "unknown"

        if raw_count > 0 and fasta_files:
            status_str = "[green]ready[/green]"
        elif raw_count > 0:
            status_str = "[yellow]no fasta[/yellow]"
        else:
            status_str = "[red]missing[/red]"

        table.add_row(
            ds.name,
            ds.organism,
            source,
            f"{ds.spectra_count:,}",
            str(raw_count),
            has_fasta,
            status_str,
        )

    console.print(table)


@app.command()
def download(
    dataset: Annotated[str, typer.Option(help="Dataset name to download")],
    protocol: Annotated[str, typer.Option(help="PRIDE download protocol")] = "ftp",
) -> None:
    """Download a single Winnow dataset."""
    if dataset not in DATASET_BY_NAME:
        logger.error("Unknown dataset: {}. Choose from: {}", dataset, list(DATASET_BY_NAME))
        raise typer.Exit(1)
    _download_dataset(DATASET_BY_NAME[dataset], protocol=protocol)


@app.command()
def download_all(
    protocol: Annotated[str, typer.Option(help="PRIDE download protocol")] = "ftp",
    skip_pxd044934: Annotated[bool, typer.Option(help="Skip the large PXD044934 deposit (4 datasets)")] = False,
) -> None:
    """Download all 10 Winnow datasets."""
    for ds in WINNOW_DATASETS:
        if skip_pxd044934 and ds.pride_accession == "PXD044934":
            logger.info("Skipping {} (PXD044934)", ds.name)
            continue
        logger.info("=== Downloading: {} ===", ds.name)
        _download_dataset(ds, protocol=protocol)
    status()


@app.command()
def download_fastas() -> None:
    """Download only the FASTA proteome files for all datasets."""
    for ds in WINNOW_DATASETS:
        if ds.uniprot_proteome and ds.uniprot_taxon_id:
            download_fasta_from_uniprot(
                ds.uniprot_proteome,
                ds.uniprot_taxon_id,
                _dataset_dir(ds.name),
            )
        elif ds.uniprot_taxon_id and not ds.uniprot_proteome:
            download_fasta_from_uniprot_taxonomy(
                ds.uniprot_taxon_id,
                _dataset_dir(ds.name),
            )
        else:
            logger.info("Skipping {} (no UniProt proteome or taxonomy defined)", ds.name)


@app.command()
def sort_staging() -> None:
    """Sort PXD044934 staging files into per-dataset directories.

    Use this after manually downloading PXD044934 files to the staging area.
    """
    staging = DATA_ROOT / "_staging_pxd044934"
    if not staging.exists():
        logger.error("Staging directory does not exist: {}", staging)
        raise typer.Exit(1)
    sort_instanovo_files(staging)


WINNOW_HF_REPO = "InstaDeepAI/winnow-ms-datasets"
WINNOW_HF_FILES: list[str] = [
    "general_train.parquet",
    "general_train_beams.csv",
    "general_test.parquet",
    "general_test_beams.csv",
    "general_val.parquet",
    "general_val_beams.csv",
    "helaqc_labelled.parquet",
    "helaqc_labelled_beams.csv",
    "helaqc_raw_less_train.parquet",
    "helaqc_raw_less_train_beams.csv",
    "celegans_labelled.parquet",
    "celegans_labelled_beams.csv",
    "celegans_raw.parquet",
    "celegans_raw_beams.csv",
    "immuno2_labelled.parquet",
    "immuno2_labelled_beams.csv",
    "immuno2_raw.parquet",
    "immuno2_raw_beams.csv",
]


def download_from_huggingface(
    repo_id: str,
    filenames: list[str],
    output_dir: Path,
) -> None:
    """Download files from a Hugging Face dataset repository.

    Parameters
    ----------
    repo_id
        Hugging Face dataset repository ID (e.g. "InstaDeepAI/winnow-ms-datasets").
    filenames
        List of filenames to download.
    output_dir
        Local directory to save files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base_url = f"https://huggingface.co/datasets/{repo_id}/resolve/main"

    for i, fname in enumerate(filenames, 1):
        dest = output_dir / fname
        if dest.exists():
            logger.info("[{}/{}] Skipping {} (already exists)", i, len(filenames), fname)
            continue

        url = f"{base_url}/{fname}"
        logger.info("[{}/{}] Downloading {} ...", i, len(filenames), fname)
        with requests.get(url, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(dest, "wb") as fout:
                for chunk in r.iter_content(chunk_size=8192 * 16):
                    fout.write(chunk)

    logger.info("Hugging Face download complete: {}", output_dir)


@app.command()
def download_splits() -> None:
    """Download Winnow paper train/val/test splits from Hugging Face.

    Downloads parquet files (spectrum metadata + MS/MS inputs) and CSV files
    (InstaNovo beam predictions) from InstaDeepAI/winnow-ms-datasets.
    """
    output_dir = DATA_ROOT / "winnow_splits"
    logger.info("Downloading Winnow splits to {} ...", output_dir)
    download_from_huggingface(WINNOW_HF_REPO, WINNOW_HF_FILES, output_dir)


if __name__ == "__main__":
    app()
