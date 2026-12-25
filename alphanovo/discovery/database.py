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
from alphanovo.discovery.index import INDEX_VERSION, Protein, build_index, read_manifest
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence

UNIPROT = "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase"
HUMAN = "reference_proteomes/Eukaryota/UP000005640/UP000005640_9606"
HUMAN_FASTA = f"{HUMAN}.fasta.gz"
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
    root = cache if cache.is_absolute() else Path.home() / ".cache"
    return (root / "alphanovo" / "references").resolve()


def report_path(path: Path) -> Path:
    """Keep the collection and release in reports without including the user's cache directory."""
    root = cache_root()
    return path.relative_to(root) if path.is_relative_to(root) else path


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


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


def protein_accession(header: str) -> str:
    """Extract a protein identifier without dropping UniProt isoform suffixes.

    Parameters
    ----------
    header : str
        FASTA header without the leading greater-than sign.

    Returns
    -------
    str
        The accession for Swiss-Prot and TrEMBL entries, otherwise the first token.
    """
    identifier = header.split(maxsplit=1)[0]
    if identifier.startswith(("sp|", "tr|")):
        return identifier.split("|")[1]
    return identifier


def parse_substitution(variant: str, change: str) -> tuple[str, int, str]:
    """Decode a Humsavar protein substitution.

    Parameters
    ----------
    variant : str
        UniProt variant identifier.
    change : str
        Protein substitution in three-letter notation.

    Returns
    -------
    tuple of str, int, str
        Reference residue, one-based position and alternate residue.

    Example
    -------
    >>> from alphanovo.discovery.database import parse_substitution
    >>> parse_substitution("VAR_032830", "p.Ile290Val")
    ('I', 290, 'V')
    """
    match = re.fullmatch(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})", change)
    if not match:
        raise ValueError(f"Unknown variant {variant} {change}")
    return seq1(match[1]), int(match[2]), seq1(match[3])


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
        accession = protein_accession(protein.header)
        for variant, change, dbsnp in changes.get(accession, []):
            original, site, alternate = parse_substitution(variant, change)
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


def human_fasta() -> Path:
    """Return the primary human proteome from the active default collection."""
    directory = install(Collection.DEFAULT)
    sources = read_manifest(directory)["sources"]
    path = directory / Path(HUMAN_FASTA).name
    if not path.is_file():
        # Older indexes recorded the checksum but discarded the original FASTA.
        with tempfile.TemporaryDirectory(dir=directory) as temp, _download_session() as session:
            download = _download(session, f"{UNIPROT}/{HUMAN_FASTA}", Path(temp) / path.name)
            if checksum(download) != sources["Human"]:
                raise ValueError(
                    "The human FASTA has changed. Run 'alphanovo db update' or use --fasta with your original file."
                )
            download.replace(path)
    return path


def _uniprot(
    directory: Path, session: requests.Session, collection: Collection, release: str
) -> tuple[Iterator[Protein], dict[str, str]]:
    sources = {"Swiss-Prot": "complete/uniprot_sprot.fasta.gz"}
    if collection == Collection.UNIPROTKB:
        sources["TrEMBL"] = "complete/uniprot_trembl.fasta.gz"
    else:
        sources["Isoforms"] = "complete/uniprot_sprot_varsplic.fasta.gz"
        sources["Human"] = HUMAN_FASTA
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
    with tempfile.TemporaryDirectory(dir=root) as temp, _download_session() as session:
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
            snapshot = staging / "index"
            build_index(snapshot, records, sources)
            if "Human" in sources:
                primary = staging / Path(HUMAN_FASTA).name
                primary.rename(snapshot / primary.name)
            snapshot.rename(output)
        pointer = staging / "current"
        pointer.write_text(output.name)
        pointer.replace(current)
    return output
