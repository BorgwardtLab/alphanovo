"""Install versioned local reference collections without uploading sample data."""

import hashlib
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Iterator
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import requests
from Bio.SeqUtils import seq1
from loguru import logger
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from alphanovo.discovery.antibodies import is_antibody_annotation
from alphanovo.discovery.index import INDEX_VERSION, Protein, build_index
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence

UNIPROT = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase"
HUMAN = "reference_proteomes/Eukaryota/UP000005640/UP000005640_9606"
CONTAMINANTS = Path(__file__).resolve().parents[1] / "contaminants"
NCBI = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
ANTIBODIES = "txid9606[Organism:noexp] AND (immunoglobulin[Title] OR antibody[Title])"


class Collection(StrEnum):
    DEFAULT = "default"
    ANTIBODIES = "antibodies"
    UNIPROTKB = "uniprotkb"


def cache_root() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (cache if cache.is_absolute() else Path.home() / ".cache") / "alphanovo" / "references"


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fasta_records(files: dict[str, Path]) -> Iterator[Protein]:
    for source, path in files.items():
        records = read_fasta_records(path)
        first = next(records, None)
        if first is None:
            raise ValueError(f"No FASTA records in {path}")
        yield Protein(source, *first)
        for header, sequence in records:
            yield Protein(source, header, sequence)


def _with_variants(proteins: Iterator[Protein], path: Path) -> Iterator[Protein]:
    """Index each human substitution separately. Record the site that a hit must span."""
    changes = defaultdict(list)
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 6 and fields[2].startswith("VAR_"):
            changes[fields[1]].append((fields[2], fields[3], fields[5]))
    if not changes:
        raise ValueError("No UniProt missense annotations found")
    for protein in proteins:
        yield protein
        if protein.source != "Swiss-Prot":
            continue
        accession = protein.header.split("|")[1]
        for variant, change, dbsnp in changes.get(accession, []):
            match = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", change)
            if not match:
                raise ValueError(f"Unknown variant {variant} {change}")
            original, position, alternate = match.groups()
            site = int(position)
            sequence = protein.sequence
            if sequence[site - 1] != seq1(original):
                raise ValueError(f"Swiss-Prot residue mismatch for {variant}")
            if normalize_peptide_sequence(seq1(original)) == normalize_peptide_sequence(seq1(alternate)):
                continue
            mutated = sequence[: site - 1] + seq1(alternate) + sequence[site:]
            yield Protein("Humsavar", f"{variant} {change} {dbsnp} {protein.header}", mutated, site)


def _release() -> str:
    response = requests.get(f"{UNIPROT}/complete/reldate.txt", timeout=30)
    response.raise_for_status()
    match = re.search(r"Knowledgebase Release (\d{4}_\d+)", response.text)
    if not match:
        raise ValueError("Could not identify the UniProt release")
    return match[1]


def _uniprot(directory: Path, collection: Collection, release: str) -> tuple[Iterator[Protein], dict[str, str]]:
    sources = {"Swiss-Prot": "complete/uniprot_sprot.fasta.gz"}
    if collection == Collection.UNIPROTKB:
        sources["TrEMBL"] = "complete/uniprot_trembl.fasta.gz"
    else:
        sources.update(
            {
                "Isoforms": "complete/uniprot_sprot_varsplic.fasta.gz",
                "Human": f"{HUMAN}.fasta.gz",
                "Human additional": f"{HUMAN}_additional.fasta.gz",
                "Humsavar": "variants/humsavar.txt",
            }
        )
    files = {}
    for label, remote in sources.items():
        logger.info(f"Downloading {remote} for UniProt {release}")
        path = directory / Path(remote).name
        with requests.get(f"{UNIPROT}/{remote}", stream=True, timeout=120) as response, path.open("wb") as file:
            response.raise_for_status()
            for chunk in response.iter_content(1024 * 1024):
                file.write(chunk)
        files[label] = path
    if _release() != release:
        raise ValueError("UniProt changed during installation. Please retry.")
    if collection == Collection.DEFAULT:
        files["cRAP"] = CONTAMINANTS / "crap_ccp.fasta"
        files["Hao"] = CONTAMINANTS / "haogroup_universal.fasta"
    manifest = {"UniProt": release, **{name: checksum(path) for name, path in files.items()}}
    variants = files.pop("Humsavar", None)
    records = fasta_records(files)
    return (_with_variants(records, variants) if variants else records), manifest


def _antibodies(path: Path, session: requests.Session) -> Iterator[Protein]:
    """Retrieve a human Protein snapshot, then exclude antibody targets and receptors."""
    response = session.get(
        f"{NCBI}/esearch.fcgi",
        timeout=60,
        params={
            "db": "protein",
            "retmode": "json",
            "term": ANTIBODIES,
            "usehistory": "y",
            "retmax": 0,
        },
    )
    response.raise_for_status()
    result = response.json()["esearchresult"]
    batch = 5000
    count = int(result["count"])
    for start in range(0, count, batch):
        logger.info(f"Downloading NCBI antibody records {start + 1}-{min(start + batch, count)} of {count}")
        time.sleep(0.4)
        response = session.get(
            f"{NCBI}/efetch.fcgi",
            timeout=120,
            params={
                "db": "protein",
                "retmode": "text",
                "rettype": "fasta",
                "retstart": start,
                "retmax": batch,
                "query_key": result["querykey"],
                "WebEnv": result["webenv"],
            },
        )
        response.raise_for_status()
        path.write_bytes(response.content)
        records = list(read_fasta_records(path))
        if len(records) != min(batch, count - start):
            raise ValueError(f"Incomplete NCBI response at record {start + 1}")
        for header, sequence in records:
            if is_antibody_annotation(header.partition(" ")[2]):
                yield Protein("NCBI antibodies", header, sequence)


def install(collection: Collection, *, update: bool = False) -> Path:
    root = cache_root() / collection
    current = root / "current"
    if not update and current.is_file():
        return root / current.read_text().strip()
    root.mkdir(exist_ok=True, parents=True)
    antibodies = collection == Collection.ANTIBODIES
    release = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") if antibodies else _release()
    output = root / f"{release}-v{INDEX_VERSION}"
    with tempfile.TemporaryDirectory(dir=root) as temp, requests.Session() as session:
        staging = Path(temp)
        if not output.exists():
            if antibodies:
                retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
                session.mount(NCBI, HTTPAdapter(max_retries=retry))
                records = _antibodies(staging / "ncbi.fasta", session)
                sources = {"NCBI query": ANTIBODIES, "retrieved": release}
            else:
                records, sources = _uniprot(staging, collection, release)
            build_index(output, records, sources)
        pointer = staging / "current"
        pointer.write_text(output.name)
        pointer.replace(current)
    return output
