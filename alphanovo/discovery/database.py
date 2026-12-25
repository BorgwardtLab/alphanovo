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
# Both catalogues publish versioned files, so the pair of versions names the snapshot.
GENCODE_ORFS = "https://ftp.ebi.ac.uk/pub/databases/gencode/riboseq_orfs/phase2"
NUORFDB = "https://proteomics.broadinstitute.org/nuORFdb/nuORFdb_v1.2/PA_nuORFdb_v1.2_protein.fasta"
NONCANONICAL = "gencode-phase2-nuorfdb-v1.2"
# Suggested order for reporting a peptide found in several catalogues: curated canonical proteins,
# then unreviewed ones, contaminants, single substitutions, antibodies and finally Ribo-seq ORFs.
CATALOGUE_RANKING = (
    "Swiss-Prot",
    "Isoforms",
    "Human",
    "Human additional",
    "TrEMBL",
    "cRAP",
    "Hao",
    "Humsavar",
    "NCBI antibodies",
    "GENCODE Ribo-seq ORFs",
    "nuORFdb",
)


class Collection(StrEnum):
    DEFAULT = "default"
    ANTIBODIES = "antibodies"
    UNIPROTKB = "uniprotkb"
    NONCANONICAL = "noncanonical"


def cache_root() -> Path:
    cache = Path(os.environ.get("XDG_CACHE_HOME", ""))
    return (cache if cache.is_absolute() else Path.home() / ".cache") / "alphanovo" / "references"


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download(session: requests.Session, url: str, path: Path) -> Path:
    logger.info(f"Downloading {url}")
    with session.get(url, stream=True, timeout=120) as response, path.open("wb") as file:
        response.raise_for_status()
        for chunk in response.iter_content(1024 * 1024):
            file.write(chunk)
    return path


def fasta_records(files: dict[str, Path]) -> Iterator[Protein]:
    for source, path in files.items():
        found = False
        for header, sequence in read_fasta_records(path):
            found = True
            yield Protein(source, header, sequence)
        if not found:
            raise ValueError(f"No FASTA records in {path}")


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
            original, site, alternate = seq1(match[1]), int(match[2]), seq1(match[3])
            sequence = protein.sequence
            if sequence[site - 1] != original:
                raise ValueError(f"Swiss-Prot residue mismatch for {variant}")
            if normalize_peptide_sequence(original) == normalize_peptide_sequence(alternate):
                continue
            mutated = sequence[: site - 1] + alternate + sequence[site:]
            yield Protein("Humsavar", f"{variant} {change} {dbsnp} {protein.header}", mutated, site)


def _release() -> str:
    response = requests.get(f"{UNIPROT}/complete/reldate.txt", timeout=30)
    response.raise_for_status()
    match = re.search(r"Knowledgebase Release (\d{4}_\d+)", response.text)
    if not match:
        raise ValueError("Could not identify the UniProt release")
    return match[1]


def _uniprot(
    directory: Path, session: requests.Session, collection: Collection, release: str
) -> tuple[Iterator[Protein], dict[str, str]]:
    sources = {"Swiss-Prot": "complete/uniprot_sprot.fasta.gz"}
    if collection == Collection.UNIPROTKB:
        sources["TrEMBL"] = "complete/uniprot_trembl.fasta.gz"
    else:
        sources["Isoforms"] = "complete/uniprot_sprot_varsplic.fasta.gz"
        sources["Human"] = f"{HUMAN}.fasta.gz"
        sources["Human additional"] = f"{HUMAN}_additional.fasta.gz"
        sources["Humsavar"] = "variants/humsavar.txt"
    files = {}
    for label, remote in sources.items():
        files[label] = _download(session, f"{UNIPROT}/{remote}", directory / Path(remote).name)
    if _release() != release:
        raise ValueError("UniProt changed during installation. Please retry.")
    if collection == Collection.DEFAULT:
        files["cRAP"] = CONTAMINANTS / "crap_ccp.fasta"
        files["Hao"] = CONTAMINANTS / "haogroup_universal.fasta"
    manifest = {"UniProt": release, **{name: checksum(path) for name, path in files.items()}}
    variants = files.pop("Humsavar", None)
    records = fasta_records(files)
    return (_with_variants(records, variants) if variants else records), manifest


def _noncanonical(directory: Path, session: requests.Session) -> tuple[Iterator[Protein], dict[str, str]]:
    """Ribo-seq ORFs outside the canonical annotation: the GENCODE Phase II consensus and nuORFdb."""
    orfs = "Ribo-seq_ORFs.comprehensive.faa"
    gencode = _download(session, f"{GENCODE_ORFS}/{orfs}", directory / orfs)
    digests = _download(session, f"{GENCODE_ORFS}/MD5SUM", directory / "MD5SUM").read_text().split()
    published = dict(zip(digests[1::2], digests[::2], strict=True))
    with gencode.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != published[f"./{orfs}"]:
            raise ValueError(f"{orfs} does not match the GENCODE MD5SUM. Please retry.")
    files = {"GENCODE Ribo-seq ORFs": gencode, "nuORFdb": _download(session, NUORFDB, directory / Path(NUORFDB).name)}
    return fasta_records(files), {"release": NONCANONICAL, **{label: checksum(path) for label, path in files.items()}}


def _antibodies(path: Path, session: requests.Session) -> Iterator[Protein]:
    """Retrieve a human Protein snapshot, then exclude antibody targets and receptors."""
    query = {"db": "protein", "retmode": "json", "term": ANTIBODIES, "usehistory": "y", "retmax": 0}
    response = session.get(f"{NCBI}/esearch.fcgi", params=query, timeout=60)
    response.raise_for_status()
    result = response.json()["esearchresult"]
    batch = 5000
    count = int(result["count"])
    history = {"query_key": result["querykey"], "WebEnv": result["webenv"]}
    fetch = {"db": "protein", "retmode": "text", "rettype": "fasta", "retmax": batch, **history}
    for start in range(0, count, batch):
        logger.info(f"Downloading NCBI antibody records {start + 1}-{min(start + batch, count)} of {count}")
        time.sleep(0.4)
        response = session.get(f"{NCBI}/efetch.fcgi", params={**fetch, "retstart": start}, timeout=120)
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
    match collection:
        case Collection.ANTIBODIES:
            release = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        case Collection.NONCANONICAL:
            release = NONCANONICAL
        case _:
            release = _release()
    output = root / f"{release}-v{INDEX_VERSION}"
    with tempfile.TemporaryDirectory(dir=root) as temp, requests.Session() as session:
        # The EBI and NCBI servers intermittently refuse connections.
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        session.mount("https://", HTTPAdapter(max_retries=retry))
        staging = Path(temp)
        if not output.exists():
            match collection:
                case Collection.ANTIBODIES:
                    records = _antibodies(staging / "ncbi.fasta", session)
                    sources = {"NCBI query": ANTIBODIES, "retrieved": release}
                case Collection.NONCANONICAL:
                    records, sources = _noncanonical(staging, session)
                case _:
                    records, sources = _uniprot(staging, session, collection, release)
            build_index(output, records, sources)
        pointer = staging / "current"
        pointer.write_text(output.name)
        pointer.replace(current)
    return output
