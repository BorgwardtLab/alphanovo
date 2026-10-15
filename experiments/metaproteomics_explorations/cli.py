"""Metaproteomics exploration pipeline.

Match high-confidence AlphaNovo de novo peptides from stool metaproteomics
samples against a broad gut protein reference (MGnify UHGP-90) plus human and
contaminant partitions. A fast Rust pass (Peter's fasta_extractor) does exact
I/L peptide-to-protein matching. Two descriptive rescue layers then search the
residual: anchor bags preserve ambiguity stated by the model, while generalized
mass equivalence tests every remaining peptide. Per-sample summaries partition
rows as microbial, human, contaminant, shared, unmatched, or unsearchable.

All heavy artifacts (downloaded FASTAs, shards, match tables, plots) live under
``--output-root`` (default shared ``outputs/metaproteomics_explorations``) and are never committed.

Subcommands form the pipeline, wired together by the SLURM scripts in ``slurm/``:

    download        fetch + extract UHGP-90, human, cRAP into ``reference/``
    prepare-shards  split each partition into record-aligned shards for the bag sweep
    make-decoy      shuffled shards, size-matched, for the descriptive controls
    match-rust      exact/I-L peptide->protein via fasta_extractor, per source
    merge           join rust exact hits onto predictions (exact layer)
    mass-sweep      match one source/arm under generalized mass equivalence
    fold-bags       fold anchor-bag matches above a minimum anchor length
    fold-mass       fold mass matches into rows left after exact and bags
    summarize       per-sample stats, source breakdown, descriptive controls, plots

"""

import gzip
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import tarfile
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir

import matplotlib as mpl

from experiments.metaproteomics_explorations.artifact_paths import OUTPUT_ROOT

mpl.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.cli import extend_fasta as extend_fasta_cli
from alphanovo.utils import fasta_mapping
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
)
from alphanovo.utils.figures.figure import create_figure, save_figure
from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions, find_mass_equivalent_matches
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import file_relations
from experiments.metaproteomics_explorations.manuscript import CLASS_COLORS, MIN_LENGTH, MIN_RESOLVED, MIN_SCORE

PREDICTION_SUFFIX = "_predictions.csv"
PREDICTION_PEPTIDE_COLUMN = PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
PREDICTION_BAG_COLUMN = PREDICTION_COLUMN_BAGS
PREDICTION_MODIFIED_COLUMN = PREDICTION_COLUMN_PEPTIDE_MODIFIED
PREDICTION_REQUIRED_COLUMNS = frozenset(
    {
        PREDICTION_COLUMN_BAGS,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_SCORE,
    }
)
BAG_BRACKET_PATTERN = r"\[[^\]]*\]"
RESIDUE_PATTERN = r"[A-Z]"
PEPTIDE_SEQUENCE_PATTERN = RESIDUE_PATTERN + "+"

DEFAULT_OUTPUT_ROOT = OUTPUT_ROOT / "metaproteomics_explorations"
DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files/alphanovo_inference_2026_07_03"
)
FASTA_EXTRACTOR_BIN = Path(
    "/fs/pool/pool-mann-projects/Peter/FastaLake/rust/fasta_extractor_v2/target/release/fasta_extractor"
)

UHGP90_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/metagenomics/mgnify_genomes/human-gut/v2.0.2/protein_catalogue/uhgp-90.tar.gz"
)
HUMAN_URL = (
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/"
    "reference_proteomes/Eukaryota/UP000005640/UP000005640_9606.fasta.gz"
)
CRAP_URL = "ftp://ftp.thegpm.org/fasta/cRAP/crap.fasta"

TARGET_SOURCES = ("microbial", "human", "contaminant")
SOURCE_ATTRIBUTION_CATEGORIES = ("microbial", "human", "contaminant", "shared", "unmatched", "unsearchable")
SHARED_SOURCE_COLOR = "#7f3c8d"


def source_attribution(frame: pd.DataFrame) -> pd.Series:
    """Partition rows by reference source without hiding overlaps between partitions."""
    required = {*TARGET_SOURCES, "searchable"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"source attribution is missing columns: {missing}")
    matches = frame[list(TARGET_SOURCES)].isin([True])
    match_count = matches.sum(axis=1)
    attribution = pd.Series("unmatched", index=frame.index, dtype="object", name="source")
    for source in TARGET_SOURCES:
        attribution.loc[matches[source] & match_count.eq(1)] = source
    attribution.loc[match_count.ge(2)] = "shared"
    attribution.loc[match_count.eq(0) & ~frame["searchable"].isin([True])] = "unsearchable"
    return attribution


def _refresh_mapping_flags(frame: pd.DataFrame) -> None:
    """Set the mapping union independently of the diagnostic first-route label."""
    frame["rescue_any"] = frame[[f"rescue_{source}" for source in TARGET_SOURCES]].any(axis=1)
    frame["matched_any"] = frame["exact_any"] | frame["rescue_any"]
    source_union = frame[list(TARGET_SOURCES)].any(axis=1)
    if not frame["matched_any"].equals(source_union):
        raise RuntimeError("mapping union disagrees with source-specific matches")


# Anchor thresholds reported for the production rescue. They are descriptive operating
# points from one sweep, not selected and independently validated thresholds.
ANCHOR_LADDER = (0, 4, 6, 8, 10, 12)

app = typer.Typer(add_completion=False, help=__doc__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_identity(path: Path) -> dict[str, str | int]:
    """Return a content identity that also detects path replacement."""
    if not path.is_file():
        raise FileNotFoundError(f"required provenance input is missing: {path}")
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(path),
    }


def _validate_file_identity(identity: dict, label: str) -> None:
    path = Path(str(identity.get("path", "")))
    if _file_identity(path) != identity:
        raise ValueError(f"stale or mixed artifact: {label} identity changed: {path}")


def _json_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="metaproteomics-json-") as directory:
        temporary = Path(directory) / path.name
        temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
        file_relations._publish(temporary, path)


def _prediction_identities(predictions_dir: Path) -> list[dict[str, str | int]]:
    paths = sorted(predictions_dir.glob("*_predictions.csv"))
    if not paths:
        raise FileNotFoundError(f"no *_predictions.csv files in {predictions_dir}")
    return [_file_identity(path) for path in paths]


def _reference_manifest_identity(output_root: Path) -> dict[str, str | int]:
    return _file_identity(_reference_dir(output_root) / "MANIFEST.json")


def _curl(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest`` with resume; fail loudly on error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl not found on PATH")
    logger.info(f"Downloading {url} -> {dest}")
    subprocess.run(  # noqa: S603
        [curl, "-fSL", "--retry", "5", "--retry-delay", "10", "-C", "-", "-o", str(dest), url],
        check=True,
    )


def _reference_dir(output_root: Path) -> Path:
    return output_root / "reference"


def _shards_dir(output_root: Path) -> Path:
    return _reference_dir(output_root) / "shards"


@app.command()
def download(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Fetch and extract UHGP-90, human reference, and cRAP into ``reference/``."""
    ref = _reference_dir(output_root)
    raw = ref / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    uhgp_tar = raw / "uhgp-90.tar.gz"
    human_gz = raw / "UP000005640_9606.fasta.gz"
    _curl(UHGP90_URL, uhgp_tar)
    _curl(HUMAN_URL, human_gz)

    microbial_faa = ref / "microbial.faa"
    if not microbial_faa.exists():
        logger.info(f"Extracting uhgp-90.faa from {uhgp_tar}")
        with tarfile.open(uhgp_tar, "r:gz") as tar:
            member = tar.getmember("uhgp-90/uhgp-90.faa")
            src = tar.extractfile(member)
            if src is None:
                raise RuntimeError(f"could not extract {member.name} from {uhgp_tar}")
            with TemporaryDirectory(prefix="metaproteomics-reference-download-") as directory:
                temporary = Path(directory) / microbial_faa.name
                with src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1 << 22)
                file_relations._publish(temporary, microbial_faa)

    human_faa = ref / "human.faa"
    logger.info(f"Decompressing {human_gz} -> {human_faa}")
    with TemporaryDirectory(prefix="metaproteomics-reference-download-") as directory:
        temporary = Path(directory) / human_faa.name
        with gzip.open(human_gz, "rb") as src, temporary.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
        file_relations._publish(temporary, human_faa)

    crap_faa = ref / "contaminant.faa"
    _curl(CRAP_URL, crap_faa)

    manifest = {
        "uhgp90": {"url": UHGP90_URL, "version": "v2.0.2", "sha256": _sha256(uhgp_tar)},
        "human": {"url": HUMAN_URL, "sha256": _sha256(human_gz)},
        "contaminant": {"url": CRAP_URL, "sha256": _sha256(crap_faa)},
        "partitions": {s: str(ref / f"{s}.faa") for s in TARGET_SOURCES},
    }
    _write_json_atomic(ref / "MANIFEST.json", manifest)
    logger.info(f"Wrote {ref / 'MANIFEST.json'}")
    for s in TARGET_SOURCES:
        logger.info(f"{s}: {ref / f'{s}.faa'} ({(ref / f'{s}.faa').stat().st_size / 1e9:.2f} GB)")


def _iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Stream FASTA records, including gzip files, using each header's first token as its id."""
    current_id: str | None = None
    sequence: list[str] = []
    with fasta_mapping._open_fasta(path) as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    yield current_id, "".join(sequence)
                current_id = line[1:].split(maxsplit=1)[0]
                sequence = []
            else:
                sequence.append(line)
    if current_id is not None:
        yield current_id, "".join(sequence)


def _write_shards(records: Iterable[tuple[str, str]], out_dir: Path, n_shards: int, prefix: str) -> list[Path]:
    """Round-robin protein records into ``n_shards`` FASTA files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{prefix}_{i:04d}.faa" for i in range(n_shards)]
    with ExitStack() as stack:
        handles = [stack.enter_context(open(path, "w")) for path in paths]
        for index, (protein_id, sequence) in enumerate(records):
            handle = handles[index % n_shards]
            handle.write(f">{protein_id}\n{sequence}\n")
    return paths


def _verify_staged_shards(
    staging_root: Path,
    shard_specs: list[tuple[str, str, int]],
    written_paths: list[Path],
) -> None:
    expected = {
        staging_root / label / f"{label}_{shard_index:04d}.faa"
        for _source, label, shard_count in shard_specs
        for shard_index in range(shard_count)
    }
    actual = {path for path in staging_root.rglob("*") if path.is_file()}
    if set(written_paths) != expected:
        raise RuntimeError("shard writer returned an unexpected file set")
    if actual != expected:
        raise RuntimeError(f"staged shard file set differs from the declaration: expected {expected}, found {actual}")


def _rollback_shard_directories(
    shards: Path,
    staging_root: Path,
    swapped: list[tuple[str, bool]],
) -> None:
    backup_root = staging_root / ".backup"
    for label, had_live_directory in reversed(swapped):
        live = shards / label
        staged = staging_root / label
        backup = backup_root / label
        if not live.is_dir():
            raise RuntimeError(f"cannot roll back missing live shard directory: {live}")
        live.replace(staged)
        if had_live_directory:
            if not backup.is_dir():
                raise RuntimeError(f"cannot roll back missing shard backup: {backup}")
            backup.replace(live)


def _swap_shard_directories(
    shards: Path,
    staging_root: Path,
    labels: list[str],
) -> list[tuple[str, bool]]:
    backup_root = staging_root / ".backup"
    backup_root.mkdir()
    for label in labels:
        live = shards / label
        staged = staging_root / label
        if not staged.is_dir():
            raise RuntimeError(f"staged shard directory is missing: {staged}")
        if live.exists() and not live.is_dir():
            raise RuntimeError(f"shard output path is not a directory: {live}")
    swapped: list[tuple[str, bool]] = []
    try:
        for label in labels:
            live = shards / label
            staged = staging_root / label
            backup = backup_root / label
            had_live_directory = live.exists()
            if had_live_directory:
                live.replace(backup)
            try:
                staged.replace(live)
            except BaseException:
                if had_live_directory:
                    backup.replace(live)
                raise
            swapped.append((label, had_live_directory))
    except BaseException:
        _rollback_shard_directories(shards, staging_root, swapped)
        raise
    return swapped


def _copy_buffered(source: Path | str, destination: Path | str) -> str:
    with Path(source).open("rb") as reader, Path(destination).open("wb") as writer:
        shutil.copyfileobj(reader, writer, length=8 * 1024 * 1024)
        writer.flush()
        os.fsync(writer.fileno())
    return str(destination)


def _prepare_shard_set(
    output_root: Path,
    n_shards: int,
    manifest_name: str,
    decoy_seed: int | None,
) -> None:
    if n_shards < 1:
        raise ValueError(f"n_shards must be positive, got {n_shards}")
    ref = _reference_dir(output_root)
    shards = _shards_dir(output_root)
    shards.mkdir(parents=True, exist_ok=True)
    manifest_path = shards / manifest_name
    manifest_path.unlink(missing_ok=True)
    shard_specs = [
        (
            source,
            f"{source}_decoy" if decoy_seed is not None else source,
            n_shards if source == "microbial" else 1,
        )
        for source in TARGET_SOURCES
    ]

    staging_prefix = f".{shards.name}.{manifest_path.stem}.staging-"
    with TemporaryDirectory(prefix="metaproteomics-shards-") as staging_name:
        staging_root = Path(staging_name)
        manifest: dict[str, list[dict[str, int | str]]] = {}
        written_paths: list[Path] = []
        for source, label, shard_count in shard_specs:
            fasta = ref / f"{source}.faa"
            if not fasta.is_file():
                raise FileNotFoundError(f"missing partition {fasta}; run download first")
            records = _iter_fasta(fasta) if decoy_seed is None else _decoy_records(fasta, decoy_seed)
            staged_paths = _write_shards(records, staging_root / label, shard_count, label)
            written_paths.extend(staged_paths)
            manifest[label] = [
                {"shard_index": shard_index, "path": str(shards / label / path.name)}
                for shard_index, path in enumerate(staged_paths)
            ]
            logger.info(f"{label}: {shard_count} shard(s)")
        _verify_staged_shards(staging_root, shard_specs, written_paths)

        # Verified shard sets enter a private publication directory so directory
        # swaps and rollback remain atomic on the destination filesystem.
        with TemporaryDirectory(prefix=staging_prefix, dir=shards.parent) as publication_name:
            publication_root = Path(publication_name)
            labels = [label for _source, label, _count in shard_specs]
            for label in labels:
                shutil.copytree(staging_root / label, publication_root / label, copy_function=_copy_buffered)
            swapped = _swap_shard_directories(shards, publication_root, labels)
            try:
                _write_json_atomic(manifest_path, manifest)
            except BaseException:
                manifest_path.unlink(missing_ok=True)
                _rollback_shard_directories(shards, publication_root, swapped)
                raise
    logger.info(f"Wrote {manifest_path}")


@app.command("prepare-shards")
def prepare_shards(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    n_shards: int = 24,
) -> None:
    """Split each partition FASTA into a transactionally replaced shard set.

    The large microbial partition is sharded ``n_shards`` ways; the tiny human
    and contaminant partitions go to a single shard each. A ``shards.json``
    manifest maps every shard file to its (source, shard_index) and is published
    only after the complete directory replacement succeeds.
    """
    _prepare_shard_set(
        output_root=output_root,
        n_shards=n_shards,
        manifest_name="shards.json",
        decoy_seed=None,
    )


def _shuffled(seq: str, rng: random.Random) -> str:
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def _decoy_records(faa: Path, seed: int) -> Iterator[tuple[str, str]]:
    for prot_id, seq in _iter_fasta(faa):
        rng = random.Random(f"{seed}:{prot_id}")  # noqa: S311
        yield f"decoy_{prot_id}", _shuffled(seq, rng)


@app.command("make-decoy")
def make_decoy(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    n_shards: int = 24,
    seed: int = 42,
) -> None:
    """Write composition-preserving shuffled decoys for a descriptive control.

    Each target protein is shuffled with a per-protein seeded RNG (reproducible),
    preserving amino-acid composition and length. Decoy shards mirror the target
    sharding and become visible only as one complete manifest-backed set.
    """
    _prepare_shard_set(
        output_root=output_root,
        n_shards=n_shards,
        manifest_name="decoy_shards.json",
        decoy_seed=seed,
    )


def _count_resolved_positions(pattern: str) -> int:
    """Count uppercase residue letters outside ambiguity bags."""
    anchors = re.sub(BAG_BRACKET_PATTERN, "", pattern)
    return len(re.findall(RESIDUE_PATTERN, anchors))


def _analysis_eligible_predictions(path: Path, min_length: int, min_resolved: int) -> pd.DataFrame:
    """Apply sequence-length and resolved-position eligibility to saved rows."""
    available = set(pd.read_csv(path, nrows=0).columns)
    missing = sorted(PREDICTION_REQUIRED_COLUMNS - available)
    if missing:
        raise ValueError(f"{path}: missing analysis prediction columns: {missing}")
    columns = PREDICTION_REQUIRED_COLUMNS

    frame = pd.read_csv(path, usecols=sorted(columns))
    frame = frame.dropna(
        subset=[
            PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
            PREDICTION_COLUMN_SCORE,
            PREDICTION_COLUMN_BAGS,
        ]
    )
    normalized = frame[PREDICTION_PEPTIDE_COLUMN].astype(str).map(normalize_peptide_sequence)
    eligible = normalized.str.fullmatch(PEPTIDE_SEQUENCE_PATTERN, na=False)
    eligible &= normalized.str.len() >= min_length
    if min_resolved > 0:
        resolved = (
            frame[PREDICTION_BAG_COLUMN]
            .astype("string")
            .str.replace(BAG_BRACKET_PATTERN, "", regex=True)
            .str.count(RESIDUE_PATTERN)
        )
        eligible &= resolved >= min_resolved
    return frame.loc[eligible].reset_index(drop=True)


def _materialize_analysis_predictions(
    source: Path,
    destination: Path,
    min_length: int,
    min_resolved: int,
) -> Path:
    """Write rows that meet the experiment's eligibility criteria."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    frame = _analysis_eligible_predictions(source, min_length, min_resolved)
    frame.to_csv(destination, index=False)
    return destination


def load_predictions(
    predictions_dir: Path,
    min_score: float,
    min_length: int,
    min_resolved: int,
    temp_root: Path | None = None,
) -> pd.DataFrame:
    """Load eligible predictions with the FASTA-extension filter.

    Beam, length, and resolved-position eligibility is applied first.
    ``extend_fasta`` then handles score filtering, I/L normalization, anchor
    bags, and modified spellings.

    Parameters
    ----------
    predictions_dir : pathlib.Path
        Directory of ``*_predictions.csv`` files.
    min_score : float
        Minimum peptide confidence score to keep.
    min_length : int
        Minimum unmodified peptide length to keep.
    min_resolved : int
        Minimum number of residue letters outside anchor bags.
    temp_root : pathlib.Path, optional
        Temporary prediction-materialization directory. Defaults to ``TMPDIR``
        when set, otherwise the shared metaproteomics temporary workspace.

    Returns
    -------
    pandas.DataFrame
        Columns ``sample, peptide, pattern, norm, modified``. Peptide and norm
        both use the package's I/L-normalized spelling.
    """
    paths = sorted(predictions_dir.glob(f"*{PREDICTION_SUFFIX}"))
    if not paths:
        raise FileNotFoundError(f"no *{PREDICTION_SUFFIX} under {predictions_dir}")

    frames: list[pd.DataFrame] = []
    options = extend_fasta_cli.FilterOptions(
        score_min=min_score,
        use_anchor_bags=True,
        use_mass_equiv=True,
        mass_equiv_max_substitutions=1,
    )
    temporary_parent = temp_root if temp_root is not None else Path(gettempdir())
    temporary_parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="metaproteomics-predictions-", dir=temporary_parent) as temporary_dir:
        temporary_root = Path(temporary_dir)
        for source in paths:
            staged = _materialize_analysis_predictions(
                source,
                temporary_root / source.parent.name / source.name,
                min_length,
                min_resolved,
            )
            peptides, patterns, modified, _total, _passed_score, _kept = extend_fasta_cli._load_filtered_peptides(
                staged,
                options,
            )
            staged.unlink()
            modified = [pd.NA if value == "nan" else value for value in modified]
            assert len(peptides) == len(patterns)
            sample = source.name.removesuffix(PREDICTION_SUFFIX)
            frames.append(
                pd.DataFrame(
                    {
                        "sample": sample,
                        "peptide": peptides,
                        "pattern": patterns,
                        "norm": peptides,
                        "modified": modified,
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


def _rust_dir(output_root: Path) -> Path:
    return output_root / "matches" / "rust"


def _rust_manifest_path(output_root: Path) -> Path:
    return _rust_dir(output_root) / "MANIFEST.json"


def _exact_hit_identities(output_root: Path) -> dict[str, dict]:
    identities: dict[str, dict] = {}
    for source in TARGET_SOURCES:
        path = _rust_dir(output_root) / f"{source}_hits.tsv"
        identity = _file_identity(path)
        identity["row_count"] = len(pd.read_csv(path, sep="\t", usecols=["peptide"]))
        identities[source] = identity
    return identities


def _validate_rust_manifest(
    output_root: Path,
    predictions_dir: Path,
    min_score: float,
    min_length: int,
) -> dict:
    path = _rust_manifest_path(output_root)
    if not path.is_file():
        raise FileNotFoundError(f"missing exact-search provenance: {path}; rerun match-rust")
    manifest = json.loads(path.read_text())
    expected = {
        "schema": "metaproteomics_exact_search/v1",
        "producer_digest": _sha256(Path(__file__)),
        "filters": {"min_score": min_score, "min_length": min_length},
        "prediction_csvs": _prediction_identities(predictions_dir),
        "reference_manifest": _reference_manifest_identity(output_root),
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"{path}: stale or mixed exact-search {field}")
    for identity in manifest.get("reference_fastas", {}).values():
        _validate_file_identity(identity, "exact-search reference FASTA")
    if manifest.get("exact_hit_tables") != _exact_hit_identities(output_root):
        raise ValueError(f"{path}: stale or mixed exact hit tables")
    _validate_file_identity(manifest["fasta_extractor"], "fasta_extractor")
    return manifest


def _merge_manifest_path(output_root: Path) -> Path:
    return output_root / "matches" / "MERGE_MANIFEST.json"


def _match_table_path(output_root: Path) -> Path:
    return output_root / "matches" / "peptide_matches.parquet"


def _validate_merge_declarations(path: Path, manifest: dict) -> None:
    """Reject a merge manifest whose own declarations are unusable or incomplete."""
    if manifest.get("schema") != "metaproteomics_exact_merge/v1":
        raise ValueError(f"unsupported merge manifest schema in {path}")
    if manifest.get("producer_digest") != _sha256(Path(__file__)):
        raise ValueError(f"{path}: producer code changed")
    if not manifest.get("prediction_csvs"):
        raise ValueError(f"{path}: no prediction CSV identities")
    if set(manifest.get("exact_hit_tables", {})) != set(TARGET_SOURCES):
        raise ValueError(f"{path}: exact hit-table identities are incomplete")


def _validate_merge_inputs(manifest: dict) -> None:
    """Bind the merge to the prediction CSVs and upstream manifests it declares."""
    for identity in manifest["prediction_csvs"]:
        _validate_file_identity(identity, "prediction CSV")
    _validate_file_identity(manifest["reference_manifest"], "reference manifest")
    _validate_file_identity(manifest["exact_search_manifest"], "exact-search manifest")


def _validate_merge_hit_tables(path: Path, manifest: dict) -> None:
    """Bind every declared exact hit table to its current content and row count."""
    for identity in manifest["exact_hit_tables"].values():
        row_count = identity.get("row_count")
        file_identity = {key: value for key, value in identity.items() if key != "row_count"}
        _validate_file_identity(file_identity, "exact hit table")
        if row_count != len(pd.read_csv(identity["path"], sep="\t", usecols=["peptide"])):
            raise ValueError(f"{path}: exact hit-table row count changed")


def _validate_merge_snapshot(path: Path, manifest: dict) -> None:
    """Bind the preserved exact-layer parquet to the declared merge output."""
    _validate_file_identity(manifest["exact_snapshot"], "preserved exact merge parquet")
    if manifest["exact_snapshot"]["sha256"] != manifest["output"]["sha256"]:
        raise ValueError(f"{path}: preserved exact snapshot differs from declared merge output")
    snapshot_rows = len(pd.read_parquet(manifest["exact_snapshot"]["path"], columns=["sample"]))
    if snapshot_rows != manifest.get("row_counts", {}).get("output"):
        raise ValueError(f"{path}: preserved exact snapshot row count changed")


def _validate_merge_manifest(output_root: Path, *, validate_output: bool) -> dict:
    path = _merge_manifest_path(output_root)
    if not path.is_file():
        raise FileNotFoundError(f"missing exact-merge provenance: {path}; rerun merge")
    manifest = json.loads(path.read_text())
    _validate_merge_declarations(path, manifest)
    _validate_merge_inputs(manifest)
    _validate_merge_hit_tables(path, manifest)
    _validate_merge_snapshot(path, manifest)
    if validate_output:
        _validate_file_identity(manifest["output"], "exact merge parquet")
    return manifest


def _matched_norm_peptides(output_root: Path) -> dict[str, set[str]]:
    """Normalized peptides matched exactly by the Rust extractor, per source."""
    rust = _rust_dir(output_root)
    matched: dict[str, set[str]] = {}
    for source in TARGET_SOURCES:
        hits = rust / f"{source}_hits.tsv"
        if not hits.exists():
            raise FileNotFoundError(f"missing {hits}; run match-rust first")
        peps = pd.read_csv(hits, sep="\t", usecols=["peptide"])["peptide"]
        matched[source] = set(peps.map(normalize_peptide_sequence))
    return matched


@app.command("match-rust")
def match_rust(  # noqa: PLR0913
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = 0.9,
    min_length: int = 9,
    threads: int = 16,
    entrapment_n: int = 20000,
    fasta_extractor: Path = FASTA_EXTRACTOR_BIN,
) -> None:
    """Exact/I-L peptide->protein match via Peter's Rust fasta_extractor, per source.

    Runs the memory-mapped extractor once per partition. The microbial run also
    writes a sampled shuffled control in its own producer stats artifact. That control
    is eligible by score and peptide length only, not by the merge stage's resolved-position
    floor, and is descriptive rather than a formal FDR. The filtered final population never
    mixes this sampled control into its summary.
    """
    if not fasta_extractor.exists():
        raise FileNotFoundError(f"fasta_extractor not found: {fasta_extractor}")
    rust = _rust_dir(output_root)
    rust.mkdir(parents=True, exist_ok=True)
    for source in TARGET_SOURCES:
        db = _reference_dir(output_root) / f"{source}.faa"
        cmd = [
            str(fasta_extractor),
            "-p",
            str(predictions_dir),
            "-d",
            str(db),
            "-s",
            source,
            "--min-score",
            str(min_score),
            "--min-length",
            str(min_length),
            "--output",
            str(rust / f"{source}_proteins.faa"),
            "--output-hits",
            str(rust / f"{source}_hits.tsv"),
            "-t",
            str(threads),
        ]
        if source == "microbial":
            cmd += ["--entrapment-method", "shuffled", "--entrapment-n", str(entrapment_n)]
        logger.info("running: " + " ".join(cmd))
        subprocess.run(cmd, check=True)  # noqa: S603
    exact_tables = _exact_hit_identities(output_root)
    manifest = {
        "schema": "metaproteomics_exact_search/v1",
        "prediction_csvs": _prediction_identities(predictions_dir),
        "filters": {"min_score": min_score, "min_length": min_length},
        "reference_manifest": _reference_manifest_identity(output_root),
        "reference_fastas": {
            source: _file_identity(_reference_dir(output_root) / f"{source}.faa") for source in TARGET_SOURCES
        },
        "fasta_extractor": _file_identity(fasta_extractor),
        "sampled_control": {
            "source": "microbial",
            "method": "composition-preserving shuffled proteins",
            "entrapment_n": entrapment_n,
            "eligibility": {"min_score": min_score, "min_length": min_length},
            "interpretation": "producer-local descriptive diagnostic; not part of the filtered final population",
        },
        "exact_hit_tables": exact_tables,
        "row_counts": {source: identity["row_count"] for source, identity in exact_tables.items()},
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(_rust_manifest_path(output_root), manifest)
    logger.info(f"Rust hits written under {rust}")


def _mass_dir(output_root: Path) -> Path:
    return output_root / "matches" / "mass"


def _mass_sweep_dir(output_root: Path, source: str, arm: str) -> Path:
    return _mass_dir(output_root) / source / arm


def _mass_completion_path(output_root: Path, source: str, arm: str) -> Path:
    return _mass_sweep_dir(output_root, source, arm) / "COMPLETE.json"


def _mass_source_fastas(output_root: Path, source: str, arm: str) -> list[Path]:
    if source not in TARGET_SOURCES:
        raise typer.BadParameter(f"source must be one of {sorted(TARGET_SOURCES)}, got {source!r}")
    if arm not in ("target", "decoy"):
        raise typer.BadParameter(f"arm must be 'target' or 'decoy', got {arm!r}")
    if arm == "target":
        paths = [_reference_dir(output_root) / f"{source}.faa"]
    else:
        paths = sorted((_shards_dir(output_root) / f"{source}_decoy").glob("*.faa"))
    if not paths:
        raise FileNotFoundError(f"no {arm} FASTA files for {source}; run download and make-decoy first")
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"missing {source}/{arm} FASTA: {path}")
    return paths


def _mass_input_provenance(
    output_root: Path,
    predictions_dir: Path,
    source: str,
    arm: str,
    filters: dict[str, float | int],
) -> dict:
    return {
        "prediction_csvs": _prediction_identities(predictions_dir),
        "filters": filters,
        "reference_manifest": _reference_manifest_identity(output_root),
        "source_fastas": [_file_identity(path) for path in _mass_source_fastas(output_root, source, arm)],
        "producer_digest": _sha256(Path(__file__)),
    }


@app.command("mass-sweep")
def mass_sweep(  # noqa: PLR0913
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    source: str = typer.Option(..., help=f"One of {sorted(TARGET_SOURCES)}."),
    arm: str = typer.Option(..., help="'target' uses the real partition; 'decoy' uses its shuffled twin."),
    min_score: float = MIN_SCORE,
    min_length: int = MIN_LENGTH,
    min_resolved: int = MIN_RESOLVED,
    chunk_peptides: int = 200_000,
) -> None:
    """Sweep depth-one upstream mass equivalence, including directional deamidation and CAM variants."""
    if chunk_peptides < 1:
        raise typer.BadParameter("chunk_peptides must be a positive integer")
    filters: dict[str, float | int] = {
        "min_score": min_score,
        "min_length": min_length,
        "min_resolved": min_resolved,
    }
    _mass_source_fastas(output_root, source, arm)
    out_dir = _mass_sweep_dir(output_root, source, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    completion_path = _mass_completion_path(output_root, source, arm)
    completion_path.unlink(missing_ok=True)
    inputs = _mass_input_provenance(output_root, predictions_dir, source, arm, filters)
    frame = load_predictions(predictions_dir, min_score, min_length, min_resolved)
    peptides = sorted(set(frame["peptide"].astype(str)))
    modified = frame.dropna(subset=["modified"])
    peptide_to_modified = modified.groupby("peptide")["modified"].agg(set).to_dict()
    del frame

    fasta: dict[str, str] = {}
    source_fastas = _mass_source_fastas(output_root, source, arm)
    for path in source_fastas:
        fasta.update(fasta_mapping.parse_fasta(path))
    logger.info(f"{source}/{arm}: {len(fasta):,} proteins, {len(peptides):,} peptides")

    matched: set[str] = set()
    options = MassEquivalentSearchOptions(max_substitutions=1)
    for start in range(0, len(peptides), chunk_peptides):
        chunk = set(peptides[start : start + chunk_peptides])
        matched.update(find_mass_equivalent_matches(chunk, fasta, peptide_to_modified, options=options))
        logger.info(f"chunk {start // chunk_peptides + 1}: {len(matched):,} matched so far")

    if _mass_input_provenance(output_root, predictions_dir, source, arm, filters) != inputs:
        raise ValueError(f"{source}/{arm} mass-sweep inputs changed while the sweep was running")
    out = out_dir / "rescued_sample_0000.tsv"
    _write_csv_atomic(pd.DataFrame({"query_sequence": sorted(matched)}), out, sep="\t")
    completion = {
        "schema": "metaproteomics_mass_sweep_completion/v1",
        "source": source,
        "arm": arm,
        **inputs,
        "output": _file_identity(out),
        "output_digest": _sha256(out),
        "row_count": len(matched),
    }
    _write_json_atomic(completion_path, completion)
    logger.info(f"Wrote {out} and {completion_path} ({len(matched):,} mass-equivalent peptides)")


@app.command()
def merge(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = MIN_SCORE,
    min_length: int = MIN_LENGTH,
    min_resolved: int = MIN_RESOLVED,
) -> None:
    """Join Rust exact hits onto predictions and write the exact match layer."""
    exact_search = _validate_rust_manifest(output_root, predictions_dir, min_score, min_length)
    preds = load_predictions(predictions_dir, min_score, min_length, min_resolved)
    # One evaluation per unique pattern: the predicate parses the pattern, and the table
    # repeats each pattern across many rows. Eligibility rejects missing bag patterns.
    searchable_of = {pattern: is_searchable_pattern(pattern) for pattern in preds["pattern"].unique()}
    preds["searchable"] = preds["pattern"].map(searchable_of)

    exact = _matched_norm_peptides(output_root)
    for source in TARGET_SOURCES:
        preds[f"exact_{source}"] = preds["norm"].isin(exact[source])
        preds[f"rescue_{source}"] = False
        preds[source] = preds[f"exact_{source}"]

    preds["exact_any"] = preds[[f"exact_{s}" for s in TARGET_SOURCES]].any(axis=1)
    _refresh_mapping_flags(preds)
    preds["decoy_hit"] = False
    preds["matched_by"] = "none"
    preds.loc[preds["exact_any"], "matched_by"] = "exact"

    matches_dir = output_root / "matches"
    if _validate_rust_manifest(output_root, predictions_dir, min_score, min_length) != exact_search:
        raise ValueError("exact-search inputs changed while merge was running")
    matches_dir.mkdir(parents=True, exist_ok=True)
    output_path = matches_dir / "peptide_matches.parquet"
    exact_snapshot = matches_dir / "peptide_matches_exact.parquet"
    _write_parquet(preds, exact_snapshot)
    with TemporaryDirectory(prefix="metaproteomics-exact-snapshot-") as directory:
        temporary = Path(directory) / output_path.name
        with exact_snapshot.open("rb") as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
        file_relations._publish(temporary, output_path)
    exact_tables = _exact_hit_identities(output_root)
    prediction_csvs = _prediction_identities(predictions_dir)
    reference_manifest = _reference_manifest_identity(output_root)
    if prediction_csvs != exact_search["prediction_csvs"]:
        raise ValueError("prediction CSVs changed while merge was writing its output")
    if reference_manifest != exact_search["reference_manifest"] or exact_tables != exact_search["exact_hit_tables"]:
        raise ValueError("reference or exact hit tables changed while merge was writing its output")
    manifest = {
        "schema": "metaproteomics_exact_merge/v1",
        "prediction_csvs": prediction_csvs,
        "filters": {"min_score": min_score, "min_length": min_length, "min_resolved": min_resolved},
        "reference_manifest": reference_manifest,
        "exact_search_manifest": _file_identity(_rust_manifest_path(output_root)),
        "exact_hit_tables": exact_tables,
        "row_counts": {
            "filtered_predictions": len(preds),
            "output": len(preds),
            "exact_rows": int(preds["exact_any"].sum()),
            "exact_hit_tables": {source: value["row_count"] for source, value in exact_tables.items()},
        },
        "output": _file_identity(output_path),
        "exact_snapshot": _file_identity(exact_snapshot),
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(_merge_manifest_path(output_root), manifest)
    (_bag_dir(output_root) / "FOLD_MANIFEST.json").unlink(missing_ok=True)
    (_mass_dir(output_root) / "FOLD_MANIFEST.json").unlink(missing_ok=True)
    (output_root / "PROVENANCE.json").unlink(missing_ok=True)
    logger.info(f"Wrote {output_path}: {int(preds['exact_any'].sum()):,} exact")


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Stage a complete Parquet file privately before publication."""
    with TemporaryDirectory(prefix="metaproteomics-parquet-") as directory:
        temporary = Path(directory) / path.name
        frame.to_parquet(temporary)
        file_relations._publish(temporary, path)


def _write_csv_atomic(frame: pd.DataFrame, path: Path, *, sep: str = ",") -> None:
    with TemporaryDirectory(prefix="metaproteomics-csv-") as directory:
        temporary = Path(directory) / path.name
        frame.to_csv(temporary, sep=sep, index=False)
        file_relations._publish(temporary, path)


def _mass_fold_manifest_path(output_root: Path) -> Path:
    return _mass_dir(output_root) / "FOLD_MANIFEST.json"


def _mass_rescue_report_path(output_root: Path) -> Path:
    return _mass_dir(output_root) / "rescue_fdr.json"


def _validated_mass_arm(
    output_root: Path,
    source: str,
    arm: str,
    merge_manifest: dict,
) -> tuple[dict, set[str]]:
    path = _mass_completion_path(output_root, source, arm)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing mass sweep completion {path}; run both target and decoy arms. "
            "An absent sweep is not an empty one."
        )
    completion = json.loads(path.read_text())
    expected = {
        "schema": "metaproteomics_mass_sweep_completion/v1",
        "source": source,
        "arm": arm,
        "producer_digest": _sha256(Path(__file__)),
        "prediction_csvs": merge_manifest["prediction_csvs"],
        "filters": merge_manifest["filters"],
        "reference_manifest": merge_manifest["reference_manifest"],
    }
    for field, value in expected.items():
        if completion.get(field) != value:
            raise ValueError(f"{path}: stale or mixed mass sweep {field}")
    expected_fastas = [_file_identity(item) for item in _mass_source_fastas(output_root, source, arm)]
    if completion.get("source_fastas") != expected_fastas:
        raise ValueError(f"{path}: source FASTA identities changed")
    output = completion.get("output", {})
    _validate_file_identity(output, f"{source}/{arm} mass sweep output")
    if completion.get("output_digest") != output.get("sha256"):
        raise ValueError(f"{path}: mass sweep output digest disagrees with its identity")
    rows = pd.read_csv(output["path"], sep="\t", usecols=["query_sequence"])
    if completion.get("row_count") != len(rows):
        raise ValueError(f"{path}: mass sweep row count changed")
    if rows["query_sequence"].isna().any() or rows["query_sequence"].duplicated().any():
        raise ValueError(f"{path}: mass sweep output must contain unique, non-null query sequences")
    provenance = {"manifest": _file_identity(path), "completion": completion}
    return provenance, set(rows["query_sequence"].map(normalize_peptide_sequence))


def _mass_arms_provenance(
    output_root: Path,
    merge_manifest: dict,
) -> tuple[dict[str, dict[str, dict]], dict[str, dict[str, set[str]]]]:
    provenance: dict[str, dict[str, dict]] = {}
    peptides: dict[str, dict[str, set[str]]] = {}
    for source in TARGET_SOURCES:
        provenance[source] = {}
        peptides[source] = {}
        for arm in ("target", "decoy"):
            arm_provenance, arm_peptides = _validated_mass_arm(output_root, source, arm, merge_manifest)
            provenance[source][arm] = arm_provenance
            peptides[source][arm] = arm_peptides
    return provenance, peptides


def _validate_mass_fold_declarations(path: Path, manifest: dict) -> None:
    """Reject a mass-fold manifest written by a different schema or producer."""
    if manifest.get("schema") != "metaproteomics_mass_fold/v1":
        raise ValueError(f"unsupported mass-fold manifest schema in {path}")
    if manifest.get("producer_digest") != _sha256(Path(__file__)):
        raise ValueError(f"{path}: producer code changed")


def _mass_fold_input_digest(bag_manifest: dict | None, merge_manifest: dict) -> str:
    """Digest of the table the mass fold consumes: the bag output when bags folded, else exact."""
    if bag_manifest is None:
        return merge_manifest["output"]["sha256"]
    return bag_manifest["outputs"]["match_table"]["sha256"]


def _validate_mass_fold_inputs(output_root: Path, path: Path, manifest: dict) -> None:
    """Bind the fold to the exact merge, the bag layer it followed, and both sweep arms."""
    _validate_file_identity(manifest["merge_manifest_identity"], "merge manifest")
    merge_manifest = _validate_merge_manifest(output_root, validate_output=False)
    if manifest.get("merge_manifest_digest") != _json_digest(merge_manifest):
        raise ValueError(f"{path}: merge manifest changed after mass folding")
    bag_manifest = manifest.get("bag_fold_manifest")
    if bag_manifest is not None:
        _validate_file_identity(manifest["bag_fold_manifest_identity"], "bag-fold manifest")
        if bag_manifest != _validate_fold_manifest(output_root, validate_match_table=False):
            raise ValueError(f"{path}: embedded bag-fold manifest is stale or mixed")
    if manifest.get("input_match_digest") != _mass_fold_input_digest(bag_manifest, merge_manifest):
        raise ValueError(f"{path}: mass-fold input does not follow exact then bag processing order")
    current_arms, _peptides = _mass_arms_provenance(output_root, merge_manifest)
    if manifest.get("mass_arms") != current_arms:
        raise ValueError(f"{path}: stale or mixed mass sweep completions")


def _validate_mass_fold_outputs(path: Path, manifest: dict) -> None:
    """Bind the fold's published outputs to their current content and row count."""
    for label, identity in manifest.get("outputs", {}).items():
        _validate_file_identity(identity, f"mass-fold {label}")
    output_rows = len(pd.read_parquet(manifest["outputs"]["match_table"]["path"], columns=["sample"]))
    if output_rows != manifest.get("row_counts", {}).get("match_table"):
        raise ValueError(f"{path}: mass-fold match-table row count changed")


def _validate_mass_fold_manifest(output_root: Path) -> dict:
    path = _mass_fold_manifest_path(output_root)
    if not path.is_file():
        raise FileNotFoundError(f"missing mass-fold provenance: {path}")
    manifest = json.loads(path.read_text())
    _validate_mass_fold_declarations(path, manifest)
    _validate_mass_fold_inputs(output_root, path, manifest)
    _validate_mass_fold_outputs(path, manifest)
    return manifest


def _mass_fold_predecessor(output_root: Path) -> tuple[dict | None, dict]:
    """Validate the layer the mass fold follows: the bag fold when it ran, else the exact merge."""
    if _fold_manifest_path(output_root).is_file():
        return _validate_fold_manifest(output_root), _validate_merge_manifest(output_root, validate_output=False)
    return None, _validate_merge_manifest(output_root, validate_output=True)


def _revalidate_mass_fold_predecessor(output_root: Path, bag_manifest: dict | None, merge_manifest: dict) -> None:
    """Refuse to publish when the layer the fold consumed changed while it was running."""
    if bag_manifest is not None:
        if _validate_fold_manifest(output_root) != bag_manifest:
            raise ValueError("bag fold changed while mass folding was running")
    elif _validate_merge_manifest(output_root, validate_output=True) != merge_manifest:
        raise ValueError("exact merge changed while mass folding was running")


def _mass_fold_eligible_rows(output_root: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read the match table to fold and mark the rows no earlier layer claimed."""
    peptide = pd.read_parquet(_match_table_path(output_root))
    if bool((peptide["matched_by"] == "mass").any()):
        raise ValueError("match table contains mass rescues but FOLD_MANIFEST.json is missing")
    return peptide, ~peptide["exact_any"] & ~peptide["rescue_any"]


def _fold_mass_source(
    peptide: pd.DataFrame,
    eligible: pd.Series,
    source: str,
    arm_peptides: dict[str, set[str]],
) -> tuple[pd.Series, pd.Series, dict[str, int | float | None]]:
    """Fold one source's target and control arms into the eligible rows of ``peptide``."""
    mass_rescue = peptide["norm"].isin(arm_peptides["target"]) & eligible
    mass_decoy = peptide["norm"].isin(arm_peptides["decoy"]) & eligible
    peptide[f"rescue_{source}"] |= mass_rescue
    peptide[source] = peptide[f"exact_{source}"] | peptide[f"rescue_{source}"]
    rescued_rows = int(mass_rescue.sum())
    decoy_rows = int(mass_decoy.sum())
    source_statistics: dict[str, int | float | None] = {
        "rescued_rows": rescued_rows,
        "decoy_rows": decoy_rows,
        "descriptive_decoy_to_target_ratio": decoy_rows / rescued_rows if rescued_rows else None,
    }
    return mass_rescue, mass_decoy, source_statistics


def _apply_mass_fold_columns(
    peptide: pd.DataFrame,
    eligible: pd.Series,
    mass_rescue_any: pd.Series,
    mass_decoy_any: pd.Series,
) -> None:
    """Recompute the cross-source columns and refuse to relabel a row an earlier layer claimed."""
    peptide["decoy_hit"] |= mass_decoy_any
    _refresh_mapping_flags(peptide)
    peptide.loc[mass_rescue_any, "matched_by"] = "mass"
    if bool((mass_rescue_any & peptide["exact_any"]).any()):
        raise RuntimeError("mass folding attempted to relabel an exact match")
    if bool((mass_rescue_any & ~eligible).any()):
        raise RuntimeError("mass folding attempted to relabel an earlier rescue")


def _write_mass_rescue_report(
    output_root: Path,
    per_source: dict[str, dict[str, int | float | None]],
    n_rescue: int,
    n_decoy: int,
) -> None:
    """Write the descriptive target-to-control report for the folded mass layer."""
    report = {
        "interpretation": "descriptive same-population shuffled-catalogue control; not a formal FDR",
        "processing_order": ["exact", "bag", "mass"],
        "rescued_rows": n_rescue,
        "decoy_rescued_rows": n_decoy,
        "descriptive_decoy_to_target_ratio": n_decoy / n_rescue if n_rescue else None,
        "per_source": per_source,
    }
    _write_json_atomic(_mass_rescue_report_path(output_root), report)


def _publish_mass_fold_manifest(
    output_root: Path,
    bag_manifest: dict | None,
    merge_manifest: dict,
    mass_arms: dict[str, dict[str, dict]],
    row_counts: dict[str, int],
) -> None:
    """Record which layers the mass fold followed and which outputs it published."""
    manifest = {
        "schema": "metaproteomics_mass_fold/v1",
        "merge_manifest_identity": _file_identity(_merge_manifest_path(output_root)),
        "merge_manifest_digest": _json_digest(merge_manifest),
        "bag_fold_manifest_identity": (
            _file_identity(_fold_manifest_path(output_root)) if bag_manifest is not None else None
        ),
        "bag_fold_manifest": bag_manifest,
        "input_match_digest": _mass_fold_input_digest(bag_manifest, merge_manifest),
        "mass_arms": mass_arms,
        "selected_operating_point": {
            "layer": "both" if bag_manifest is not None else "mass",
            "processing_order": ["exact", "anchor_bag", "mass"],
            "min_anchor": bag_manifest["selected_operating_point"]["min_anchor"] if bag_manifest is not None else None,
        },
        "row_counts": row_counts,
        "outputs": {
            "match_table": _file_identity(_match_table_path(output_root)),
            "rescue_report": _file_identity(_mass_rescue_report_path(output_root)),
        },
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(_mass_fold_manifest_path(output_root), manifest)


@app.command("fold-mass")
def fold_mass(output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Fold target/control mass sweeps only into rows left after exact and anchor bags."""
    if _mass_fold_manifest_path(output_root).is_file():
        _validate_mass_fold_manifest(output_root)
        logger.info("Mass fold is already complete and current")
        return

    bag_manifest, merge_manifest = _mass_fold_predecessor(output_root)
    mass_arms, arm_peptides = _mass_arms_provenance(output_root, merge_manifest)
    peptide, eligible = _mass_fold_eligible_rows(output_root)
    mass_rescue_any = pd.Series(data=False, index=peptide.index, dtype=bool)
    mass_decoy_any = pd.Series(data=False, index=peptide.index, dtype=bool)
    per_source: dict[str, dict[str, int | float | None]] = {}

    for source in TARGET_SOURCES:
        mass_rescue, mass_decoy, source_statistics = _fold_mass_source(peptide, eligible, source, arm_peptides[source])
        per_source[source] = source_statistics
        mass_rescue_any |= mass_rescue
        mass_decoy_any |= mass_decoy
    _apply_mass_fold_columns(peptide, eligible, mass_rescue_any, mass_decoy_any)

    current_arms, _peptides = _mass_arms_provenance(output_root, merge_manifest)
    if current_arms != mass_arms:
        raise ValueError("mass sweep completions changed while folding was running")
    _revalidate_mass_fold_predecessor(output_root, bag_manifest, merge_manifest)

    n_rescue = int(mass_rescue_any.sum())
    n_decoy = int(mass_decoy_any.sum())
    _write_mass_rescue_report(output_root, per_source, n_rescue, n_decoy)
    _write_parquet(peptide, _match_table_path(output_root))
    _publish_mass_fold_manifest(
        output_root,
        bag_manifest,
        merge_manifest,
        mass_arms,
        {"match_table": len(peptide), "rescued_rows": n_rescue, "decoy_rows": n_decoy},
    )
    (output_root / "PROVENANCE.json").unlink(missing_ok=True)
    logger.info(f"Folded mass rescue: {n_rescue:,} rows, descriptive control {n_decoy:,}")


def _bag_dir(output_root: Path) -> Path:
    return output_root / "matches" / "anchor_bag"


def _bag_arm_manifest(output_root: Path, tag: str) -> tuple[str, str, list[dict]]:
    decoy = tag.endswith("decoy")
    manifest_name = "decoy_shards.json" if decoy else "shards.json"
    source = "microbial_decoy" if decoy else "microbial"
    manifest_path = _shards_dir(output_root) / manifest_name
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing anchor-bag catalogue manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    entries = sorted(manifest.get(source, []), key=lambda entry: entry["shard_index"])
    indices = [int(entry["shard_index"]) for entry in entries]
    if indices != list(range(len(entries))):
        raise ValueError(f"{manifest_path}: {source} shard indices must be contiguous from zero")
    if not entries:
        raise ValueError(f"{manifest_path}: no shards declared for {source}")
    return source, "decoy" if decoy else "target", entries


def _manifest_file(output_root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else _bag_dir(output_root) / path


def _validate_pattern_inputs(manifest_path: Path, manifest: dict) -> None:
    if manifest.get("producer_digest") != _sha256(Path(__file__).with_name("anchor_bag_map.py")):
        raise ValueError(f"{manifest_path}: producer code changed")
    prediction_csvs = manifest.get("prediction_csvs", [])
    if not prediction_csvs:
        raise ValueError(f"{manifest_path}: no prediction CSV identities")
    for identity in prediction_csvs:
        _validate_file_identity(identity, "pattern input prediction CSV")
    exact_tables = manifest.get("exact_source_tables", {})
    if set(exact_tables) != set(TARGET_SOURCES):
        raise ValueError(f"{manifest_path}: exact source identities are incomplete")
    for identity in exact_tables.values():
        _validate_file_identity(identity, "pattern input exact hit table")


def _validate_pattern_files(output_root: Path, manifest_path: Path, manifest: dict) -> str:
    patterns_path = _manifest_file(output_root, manifest["patterns_path"])
    table_path = _manifest_file(output_root, manifest["table_path"])
    pattern_digest = _sha256(patterns_path)
    if manifest["pattern_digest"] != pattern_digest:
        raise ValueError(f"stale pattern manifest: digest mismatch for {patterns_path}")
    if manifest["table_digest"] != _sha256(table_path):
        raise ValueError(f"stale pattern manifest: digest mismatch for {table_path}")
    patterns = [line for line in patterns_path.read_text().splitlines() if line]
    table_patterns = pd.read_csv(table_path, usecols=["pattern"])["pattern"].astype(str).tolist()
    if manifest.get("pattern_count") != len(patterns):
        raise ValueError(f"{manifest_path}: mismatched pattern_count")
    if table_patterns != patterns:
        raise ValueError(f"{manifest_path}: pattern table and patterns.txt differ")
    return pattern_digest


def _pattern_digest(output_root: Path) -> str:
    manifest_path = _bag_dir(output_root) / "pattern_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing no-floor pattern manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema") != "anchor_bag_pattern_manifest/v1":
        raise ValueError(f"unsupported pattern manifest schema in {manifest_path}")
    _validate_pattern_inputs(manifest_path, manifest)
    return _validate_pattern_files(output_root, manifest_path, manifest)


def _declared_shard_path(output_root: Path, source: str, entry: dict) -> Path:
    path = Path(entry["path"])
    if path.is_absolute():
        return path
    if path.parent == Path("."):
        return _shards_dir(output_root) / source / path
    return _shards_dir(output_root) / path


def _validate_bag_completion(
    identity: tuple[str, str, str],
    pattern_digest: str,
    shard_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    tag, source, arm = identity
    completion_path = output_path.with_suffix(output_path.suffix + ".complete.json")
    if not output_path.exists() or not completion_path.exists():
        raise FileNotFoundError(f"partial anchor-bag output: require {output_path.name} and {completion_path.name}")
    completion = json.loads(completion_path.read_text())
    expected_fields = {
        "schema": "anchor_bag_shard_completion/v1",
        "input_pattern_digest": pattern_digest,
        "source_label": source,
        "tag": tag,
        "arm": arm,
        "producer_digest": _sha256(Path(__file__).with_name("anchor_bag_map.py")),
        "output_digest": _sha256(output_path),
    }
    for field, expected in expected_fields.items():
        if completion.get(field) != expected:
            raise ValueError(f"{completion_path}: mismatched {field}")
    if not shard_path.exists():
        raise FileNotFoundError(f"manifest-declared FASTA shard is missing: {shard_path}")
    stat = shard_path.stat()
    expected_shard = {
        "path": str(shard_path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(shard_path),
    }
    if completion.get("fasta_shard") != expected_shard:
        raise ValueError(f"{completion_path}: stale or mismatched FASTA shard identity")
    rows = pd.read_csv(output_path, sep="\t")
    if completion.get("row_count") != len(rows):
        raise ValueError(f"{completion_path}: mismatched row_count")
    return rows[["pattern", "genome"]].drop_duplicates()


def _bag_pattern_genomes(output_root: Path, tag: str) -> pd.DataFrame:
    """Read only manifest-declared, atomically completed shard outputs for one arm."""
    source, arm, entries = _bag_arm_manifest(output_root, tag)
    pattern_digest = _pattern_digest(output_root)
    hits_dir = _bag_dir(output_root) / "hits"
    expected_outputs = {hits_dir / f"{tag}_shard_{int(entry['shard_index']):04d}.tsv" for entry in entries}
    actual_outputs = set(hits_dir.glob(f"{tag}_shard_*.tsv"))
    if actual_outputs != expected_outputs:
        missing = sorted(path.name for path in expected_outputs - actual_outputs)
        extra = sorted(path.name for path in actual_outputs - expected_outputs)
        raise FileNotFoundError(f"incomplete anchor-bag arm tag={tag}: missing={missing}, extra={extra}")
    expected_sidecars = {path.with_suffix(path.suffix + ".complete.json") for path in expected_outputs}
    actual_sidecars = set(hits_dir.glob(f"{tag}_shard_*.tsv.complete.json"))
    if actual_sidecars != expected_sidecars:
        missing = sorted(path.name for path in expected_sidecars - actual_sidecars)
        extra = sorted(path.name for path in actual_sidecars - expected_sidecars)
        raise FileNotFoundError(f"partial anchor-bag sidecars tag={tag}: missing={missing}, extra={extra}")

    frames = []
    for entry in entries:
        output_path = hits_dir / f"{tag}_shard_{int(entry['shard_index']):04d}.tsv"
        frames.append(
            _validate_bag_completion(
                (tag, source, arm),
                pattern_digest,
                _declared_shard_path(output_root, source, entry),
                output_path,
            )
        )
    pairs = pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)
    pattern_manifest = json.loads((_bag_dir(output_root) / "pattern_manifest.json").read_text())
    patterns_path = _manifest_file(output_root, pattern_manifest["patterns_path"])
    offered_patterns = {line for line in patterns_path.read_text().splitlines() if line}
    unexpected_patterns = set(pairs["pattern"]) - offered_patterns
    if unexpected_patterns:
        raise ValueError(f"{tag}: hit outputs contain patterns not offered by the manifest")
    pairs.attrs["input_pattern_digest"] = pattern_digest
    logger.info(
        f"{tag}: {len(frames)} complete shards, {pairs['pattern'].nunique():,} matched patterns, "
        f"{len(pairs):,} pattern-genome pairs"
    )
    return pairs


def _longest_anchor(pattern: str) -> int:
    """Length of the longest contiguous non-bag anchor run in a bag pattern."""
    runs = re.findall(r"[A-Z]+", re.sub(r"\[[^\]]*\]", "|", pattern))
    return max((len(r) for r in runs), default=0)


def _descriptive_anchor_curve(
    residual_rows: pd.Series,
    anchor_of: dict[str, int],
    target: set[str],
    decoy: set[str],
) -> list[dict[str, float | int | None]]:
    """Rescue yield and descriptive decoy-to-target ratio at each reported anchor cut.

    These are operating points from one sweep, not selected and independently validated
    thresholds. A rung whose decoy count reaches zero bounds the ratio rather than measuring
    it, so the counts remain beside the ratio.
    """
    curve: list[dict[str, float | int | None]] = []
    for threshold in ANCHOR_LADDER:
        kept_target = [p for p in target if anchor_of[p] >= threshold]
        kept_decoy = [p for p in decoy if anchor_of[p] >= threshold]
        rescued = int(residual_rows.reindex(kept_target).fillna(0).sum())
        decoyed = int(residual_rows.reindex(kept_decoy).fillna(0).sum())
        curve.append(
            {
                "min_anchor": threshold,
                "rescued_rows": rescued,
                "decoy_rows": decoyed,
                "descriptive_decoy_to_target_ratio": decoyed / rescued if rescued else None,
                "rescued_patterns": len(kept_target),
            }
        )
    return curve


def _fold_manifest_path(output_root: Path) -> Path:
    return _bag_dir(output_root) / "FOLD_MANIFEST.json"


def _pattern_provenance(output_root: Path) -> dict:
    manifest_path = _bag_dir(output_root) / "pattern_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    return {
        "manifest": _file_identity(manifest_path),
        "patterns": _file_identity(_manifest_file(output_root, manifest["patterns_path"])),
        "table": _file_identity(_manifest_file(output_root, manifest["table_path"])),
    }


def _bag_arm_provenance(output_root: Path, tag: str) -> dict:
    source, arm, entries = _bag_arm_manifest(output_root, tag)
    manifest_name = "decoy_shards.json" if arm == "decoy" else "shards.json"
    hits_dir = _bag_dir(output_root) / "hits"
    shards = []
    for entry in entries:
        result = hits_dir / f"{tag}_shard_{int(entry['shard_index']):04d}.tsv"
        shards.append(
            {
                "shard_index": int(entry["shard_index"]),
                "result": _file_identity(result),
                "completion": _file_identity(result.with_suffix(result.suffix + ".complete.json")),
            }
        )
    return {
        "tag": tag,
        "source": source,
        "arm": arm,
        "catalogue_manifest": _file_identity(_shards_dir(output_root) / manifest_name),
        "shards": shards,
    }


def _validate_fold_declarations(path: Path, manifest: dict) -> None:
    """Reject a bag-fold manifest written by a different schema or producer."""
    if manifest.get("schema") != "metaproteomics_bag_fold/v1":
        raise ValueError(f"unsupported bag-fold manifest schema in {path}")
    if manifest.get("producer_digest") != _sha256(Path(__file__)):
        raise ValueError(f"{path}: producer code changed")


def _validate_fold_exact_inputs(output_root: Path, path: Path, manifest: dict) -> None:
    """Bind the fold to the exact merge and the pattern set it consumed."""
    _validate_file_identity(manifest["merge_manifest_identity"], "merge manifest")
    merge_manifest = _validate_merge_manifest(output_root, validate_output=False)
    if manifest.get("merge_manifest_digest") != _json_digest(merge_manifest):
        raise ValueError(f"{path}: merge manifest changed after bag folding")
    if manifest.get("exact_input_digest") != merge_manifest["output"]["sha256"]:
        raise ValueError(f"{path}: exact input digest disagrees with merge manifest")
    if manifest.get("pattern_inputs") != _pattern_provenance(output_root):
        raise ValueError(f"{path}: stale bag pattern manifest or pattern table")


def _validate_fold_bag_arms(output_root: Path, path: Path, manifest: dict) -> None:
    """Bind both sweep arms to their current, atomically completed shard outputs."""
    tags = [manifest["bag_arms"]["target"]["tag"], manifest["bag_arms"]["decoy"]["tag"]]
    current_arms = {
        "target": _bag_arm_provenance(output_root, tags[0]),
        "decoy": _bag_arm_provenance(output_root, tags[1]),
    }
    if manifest["bag_arms"] != current_arms:
        raise ValueError(f"{path}: stale or mixed bag completion artifacts")
    for tag in tags:
        _bag_pattern_genomes(output_root, tag)


def _validate_fold_outputs(
    output_root: Path,
    path: Path,
    manifest: dict,
    *,
    validate_match_table: bool,
) -> None:
    """Bind the bag fold's stable outputs and, unless superseded by mass, its match table."""
    for label, identity in manifest.get("outputs", {}).items():
        if label != "match_table" or validate_match_table:
            _validate_file_identity(identity, f"bag-fold {label}")
    report = json.loads((_bag_dir(output_root) / "rescue_fdr.json").read_text())
    if report.get("min_anchor") != manifest.get("selected_operating_point", {}).get("min_anchor"):
        raise ValueError(f"{path}: selected bag operating point disagrees with rescue report")


def _validate_fold_manifest(output_root: Path, *, validate_match_table: bool = True) -> dict:
    path = _fold_manifest_path(output_root)
    if not path.is_file():
        raise FileNotFoundError(f"missing bag-fold provenance: {path}")
    manifest = json.loads(path.read_text())
    _validate_fold_declarations(path, manifest)
    _validate_fold_exact_inputs(output_root, path, manifest)
    _validate_fold_bag_arms(output_root, path, manifest)
    _validate_fold_outputs(output_root, path, manifest, validate_match_table=validate_match_table)
    return manifest


@app.command("fold-bags")
def fold_bags(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    min_anchor: int = 8,
    tag: str = "bag",
    decoy_tag: str = "bag_decoy",
) -> None:
    """Fold anchor-bag rescues into the exact match table and emit their genome hits.

    The bag search only runs against the microbial catalogue, so a bag rescue is
    microbial by construction and the human and contaminant rescue columns stay empty.
    A pattern states which stretches of a peptide the spectrum did not resolve, so a hit
    means the catalogue holds a sequence consistent with that evidence.

    ``min_anchor`` admits only patterns holding a contiguous anchor of at least that length.
    The reported cuts are descriptive operating points from the same sweep. The production
    default remains 8; this experiment neither selects nor independently validates it.

    The decoy arm sweeps the same patterns over the composition-preserving shuffled shards,
    which are size-matched to the target catalogue by construction, and bounds how often a
    pattern matches by coincidence.

    Writes ``matches/anchor_bag/microbial_bag_genome_hits.tsv`` (peptide -> genome, for the
    taxonomy LCA) and ``matches/anchor_bag/rescue_fdr.json``, and rewrites
    ``peptide_matches.parquet`` with the rescue columns populated.
    """
    if _mass_fold_manifest_path(output_root).is_file():
        _validate_mass_fold_manifest(output_root)
        raise ValueError("bag rescue must fold before mass rescue; rerun merge before fold-bags")
    merge_manifest = _validate_merge_manifest(output_root, validate_output=True)
    matches_dir = output_root / "matches"
    peptide = pd.read_parquet(matches_dir / "peptide_matches.parquet")
    target = _bag_pattern_genomes(output_root, tag)
    decoy = _bag_pattern_genomes(output_root, decoy_tag)
    pattern_inputs = _pattern_provenance(output_root)
    bag_arms = {
        "target": _bag_arm_provenance(output_root, tag),
        "decoy": _bag_arm_provenance(output_root, decoy_tag),
    }
    if target.attrs["input_pattern_digest"] != decoy.attrs["input_pattern_digest"]:
        raise ValueError("target and decoy bag arms consumed different pattern digests")

    target_patterns, decoy_patterns = set(target["pattern"]), set(decoy["pattern"])
    anchor_of = {p: _longest_anchor(p) for p in target_patterns | decoy_patterns}
    admitted = {p for p in target_patterns if anchor_of[p] >= min_anchor}
    curve = _descriptive_anchor_curve(
        peptide.loc[~peptide["exact_any"], "pattern"].value_counts(),
        anchor_of,
        target_patterns,
        decoy_patterns,
    )

    peptide["rescue_microbial"] = peptide["pattern"].isin(admitted) & ~peptide["exact_any"]
    peptide["microbial"] = peptide["exact_microbial"] | peptide["rescue_microbial"]
    peptide["decoy_hit"] = (
        peptide["pattern"].isin({p for p in decoy_patterns if anchor_of[p] >= min_anchor}) & ~peptide["exact_any"]
    )
    _refresh_mapping_flags(peptide)
    peptide["matched_by"] = "none"
    peptide.loc[peptide["rescue_any"], "matched_by"] = "bag"
    peptide.loc[peptide["exact_any"], "matched_by"] = "exact"
    assert not bool((peptide["exact_any"] & peptide["rescue_any"]).any())
    assert bool(peptide.loc[peptide["rescue_any"], "microbial"].all())

    pairs = (
        peptide.loc[peptide["rescue_microbial"], ["peptide", "pattern"]]
        .drop_duplicates()
        .merge(target[target["pattern"].isin(admitted)], on="pattern", how="inner")[["peptide", "genome"]]
        .drop_duplicates(ignore_index=True)
    )
    n_rescued_peptides = int(peptide.loc[peptide["rescue_microbial"], "peptide"].nunique())
    assert int(pairs["peptide"].nunique()) == n_rescued_peptides
    if _validate_merge_manifest(output_root, validate_output=True) != merge_manifest:
        raise ValueError("exact merge changed while bag folding was running")
    current_arms = {
        "target": _bag_arm_provenance(output_root, tag),
        "decoy": _bag_arm_provenance(output_root, decoy_tag),
    }
    if _pattern_provenance(output_root) != pattern_inputs or current_arms != bag_arms:
        raise ValueError("bag pattern or completion inputs changed while folding was running")
    hits_path = _bag_dir(output_root) / "microbial_bag_genome_hits.tsv"
    _write_csv_atomic(pairs, hits_path, sep="\t")
    match_path = matches_dir / "peptide_matches.parquet"
    _write_parquet(peptide, match_path)

    n_rescue = int(peptide["rescue_any"].sum())
    n_decoy = int(peptide["decoy_hit"].sum())
    report_path = _bag_dir(output_root) / "rescue_fdr.json"
    report = {
        "input_pattern_digest": target.attrs["input_pattern_digest"],
        "interpretation": "descriptive same-population shuffled-catalogue control; not a formal FDR",
        "min_anchor": min_anchor,
        "rescued_rows": n_rescue,
        "decoy_rescued_rows": n_decoy,
        "descriptive_decoy_to_target_ratio": n_decoy / n_rescue if n_rescue else None,
        "rescued_peptides": n_rescued_peptides,
        "rescued_patterns": len(admitted),
        "swept_target_patterns": len(target_patterns),
        "swept_decoy_patterns": len(decoy_patterns),
        "peptide_genome_pairs": len(pairs),
        "descriptive_by_min_anchor": curve,
    }
    _write_json_atomic(report_path, report)
    fold_manifest = {
        "schema": "metaproteomics_bag_fold/v1",
        "merge_manifest_identity": _file_identity(_merge_manifest_path(output_root)),
        "merge_manifest_digest": _json_digest(merge_manifest),
        "exact_input_digest": merge_manifest["output"]["sha256"],
        "pattern_inputs": pattern_inputs,
        "bag_arms": bag_arms,
        "selected_operating_point": {
            "layer": "anchor_bag",
            "min_anchor": min_anchor,
            "target_tag": tag,
            "decoy_tag": decoy_tag,
        },
        "row_counts": {
            "match_table": len(peptide),
            "rescued_rows": n_rescue,
            "decoy_rows": n_decoy,
            "peptide_genome_pairs": len(pairs),
        },
        "outputs": {
            "match_table": _file_identity(match_path),
            "peptide_genome_hits": _file_identity(hits_path),
            "rescue_report": _file_identity(report_path),
        },
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(_fold_manifest_path(output_root), fold_manifest)
    (output_root / "PROVENANCE.json").unlink(missing_ok=True)
    logger.info(
        f"Folded bag rescue at min_anchor={min_anchor}: {n_rescue:,} rows, {n_rescued_peptides:,} peptides, "
        f"{len(pairs):,} peptide-genome pairs; decoy {n_decoy:,} rows -> {hits_path}"
    )


def _validate_root_declarations(path: Path, provenance: dict) -> None:
    """Reject a root record written by a different schema or producer."""
    if provenance.get("schema") != "metaproteomics_root_provenance/v1":
        raise ValueError(f"unsupported root provenance schema in {path}")
    if provenance.get("producer_digest") != _sha256(Path(__file__)):
        raise ValueError(f"{path}: producer code changed")


def _validate_root_mass_layer(output_root: Path, path: Path, provenance: dict) -> None:
    """Bind the root record to the mass fold and to the layer order that fold declared."""
    _validate_file_identity(provenance["mass_fold_manifest_identity"], "mass-fold manifest")
    current_mass = _validate_mass_fold_manifest(output_root)
    if provenance.get("mass_fold_manifest") != current_mass:
        raise ValueError(f"{path}: embedded mass-fold manifest is stale or mixed")
    if provenance.get("bag_fold_manifest") != current_mass.get("bag_fold_manifest"):
        raise ValueError(f"{path}: root layer order disagrees with mass-fold provenance")


def _validate_root_layers(output_root: Path, path: Path, provenance: dict) -> None:
    """Bind the root record to every match layer it embeds, in pipeline order."""
    _validate_file_identity(provenance["merge_manifest_identity"], "merge manifest")
    bag_folded = provenance.get("bag_fold_manifest") is not None
    mass_folded = provenance.get("mass_fold_manifest") is not None
    merge_manifest = _validate_merge_manifest(output_root, validate_output=not (bag_folded or mass_folded))
    if provenance.get("validated_merge_manifest") != merge_manifest:
        raise ValueError(f"{path}: embedded merge manifest is stale or mixed")
    if bag_folded:
        _validate_file_identity(provenance["bag_fold_manifest_identity"], "bag-fold manifest")
        current_bag = _validate_fold_manifest(output_root, validate_match_table=not mass_folded)
        if provenance.get("bag_fold_manifest") != current_bag:
            raise ValueError(f"{path}: embedded bag-fold manifest is stale or mixed")
    if mass_folded:
        _validate_root_mass_layer(output_root, path, provenance)


def _validate_root_summary_outputs(path: Path, provenance: dict) -> None:
    """Bind the published summary outputs and the operating point they were written at."""
    for label, identity in provenance.get("summary_outputs", {}).items():
        _validate_file_identity(identity, f"summary output {label}")
    if provenance.get("selected_operating_point") != provenance.get("current_operating_point"):
        raise ValueError(f"{path}: selected and current operating points differ")


def validate_root_provenance(output_root: Path) -> dict:
    """Validate the root record and every current artifact identity it binds."""
    path = output_root / "PROVENANCE.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing root provenance: {path}; rerun summarize")
    provenance = json.loads(path.read_text())
    _validate_root_declarations(path, provenance)
    _validate_root_layers(output_root, path, provenance)
    _validate_root_summary_outputs(path, provenance)
    return provenance


def _frozen_file_identities(value: object) -> list[dict[str, str | int]]:
    """Collect unique file identities embedded anywhere in a frozen provenance record."""
    required = {"path", "size", "mtime_ns", "sha256"}
    pending = [value]
    identities: dict[tuple[str, str], dict[str, str | int]] = {}
    for _ in range(1_000_000):
        if not pending:
            break
        item = pending.pop()
        if isinstance(item, dict):
            if required.issubset(item):
                identity: dict[str, str | int] = {
                    "path": str(item["path"]),
                    "size": int(item["size"]),
                    "mtime_ns": int(item["mtime_ns"]),
                    "sha256": str(item["sha256"]),
                }
                identities[(str(identity["path"]), str(identity["sha256"]))] = identity
            else:
                pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    else:
        raise ValueError("root provenance exceeds the bounded identity traversal")
    return sorted(identities.values(), key=lambda identity: str(identity["path"]))


def _validate_frozen_embedded_identities(path: Path, provenance: dict) -> None:
    """Require each current file to match one recorded stage identity for its path."""
    grouped: dict[str, list[dict[str, str | int]]] = {}
    for identity in _frozen_file_identities(provenance):
        grouped.setdefault(str(identity["path"]), []).append(identity)
    for identity_path, candidates in grouped.items():
        current = _file_identity(Path(identity_path))
        if current not in candidates:
            raise ValueError(f"stale or mixed artifact in {path}: identity changed: {identity_path}")


def _validate_frozen_published_outputs(path: Path, provenance: dict) -> None:
    """Bind the materialized match table to the last recorded processing layer."""
    if provenance.get("mass_fold_manifest") is not None:
        outputs = provenance["mass_fold_manifest"].get("outputs", {})
    elif provenance.get("bag_fold_manifest") is not None:
        outputs = provenance["bag_fold_manifest"].get("outputs", {})
    else:
        outputs = provenance.get("validated_merge_manifest", {}).get("output", {})
        outputs = {"match_table": outputs} if outputs else {}
    for label, identity in outputs.items():
        _validate_file_identity(identity, f"published {label}")


def validate_frozen_root_provenance(output_root: Path) -> dict:
    """Validate immutable upstream artifacts without requiring their producer source checkout.

    A root record retains historical identities when each processing layer overwrites the
    match-table path. Each current file may therefore match any identity recorded for that path,
    while the final layer's published outputs must match exactly.
    """
    path = output_root / "PROVENANCE.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing root provenance: {path}; rerun summarize")
    provenance = json.loads(path.read_text())
    if provenance.get("schema") != "metaproteomics_root_provenance/v1":
        raise ValueError(f"unsupported root provenance schema in {path}")
    producer_digest = provenance.get("producer_digest")
    if not isinstance(producer_digest, str) or len(producer_digest) != 64:
        raise ValueError(f"{path}: missing recorded producer digest")
    _validate_root_summary_outputs(path, provenance)
    _validate_frozen_embedded_identities(path, provenance)
    _validate_frozen_published_outputs(path, provenance)
    return provenance


def _plot_summary(by_sample: pd.DataFrame, summary_dir: Path) -> Path:
    classes = [category for category in SOURCE_ATTRIBUTION_CATEGORIES if category in by_sample]
    fig, axm = create_figure(figsize=(16, 6))
    ax = axm.next()
    by_sample.set_index("sample")[classes].plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[SHARED_SOURCE_COLOR if column == "shared" else CLASS_COLORS[column] for column in classes],
    )
    ax.set_ylabel("kept de novo peptides")
    ax.set_title("Peptide source breakdown per sample (exact + descriptive rescue layers)")
    figure_path = summary_dir / "per_sample_breakdown.png"
    save_figure(fig, figure_path.name, summary_dir, dpi=120)
    plt.close(fig)
    return figure_path


def _summary_layers(output_root: Path) -> tuple[dict | None, dict | None, dict, dict]:
    """Validate the deepest match layer present and report the operating point it fixes."""
    if _mass_fold_manifest_path(output_root).is_file():
        mass_manifest = _validate_mass_fold_manifest(output_root)
        merge_manifest = _validate_merge_manifest(output_root, validate_output=False)
        bag_manifest = mass_manifest.get("bag_fold_manifest")
        return mass_manifest, bag_manifest, merge_manifest, mass_manifest["selected_operating_point"]
    if _fold_manifest_path(output_root).is_file():
        fold_manifest = _validate_fold_manifest(output_root)
        merge_manifest = _validate_merge_manifest(output_root, validate_output=False)
        return None, fold_manifest, merge_manifest, fold_manifest["selected_operating_point"]
    merge_manifest = _validate_merge_manifest(output_root, validate_output=True)
    return None, None, merge_manifest, {"layer": "exact", "min_anchor": None}


def _summary_match_table(output_root: Path, fold_manifest: dict | None, mass_manifest: dict | None) -> pd.DataFrame:
    """Read the filtered match table and refuse to summarize a cohort that cannot be published."""
    peptide = pd.read_parquet(_match_table_path(output_root))
    if peptide.empty:
        raise ValueError("filtered match table is empty; refusing to publish an empty cohort")
    if fold_manifest is None and mass_manifest is None and bool(peptide["rescue_any"].any()):
        raise ValueError("match table contains rescues but no fold provenance is present")
    if peptide["sample"].isna().any():
        raise ValueError("filtered match table contains rows without a sample")
    return peptide


def _per_sample_breakdown(peptide: pd.DataFrame) -> pd.DataFrame:
    """Count each sample's source classes alongside its rescued and total rows."""
    by_sample = (
        peptide.assign(n=1)
        .pivot_table(index="sample", columns="class", values="n", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    rescued = (
        peptide[peptide["matched_by"].isin(["bag", "mass"])].groupby("sample").size().rename("rescued").reset_index()
    )
    by_sample = by_sample.merge(rescued, on="sample", how="left")
    by_sample["rescued"] = by_sample["rescued"].fillna(0).astype(int)
    count_columns = [column for column in by_sample.columns if column not in {"sample", "rescued"}]
    by_sample["total"] = by_sample[count_columns].sum(axis=1)
    return by_sample


def _analysis_run_table(peptide: pd.DataFrame) -> pd.DataFrame:
    """One row per analysis run, covering the complete filtered match table."""
    analysis_runs = peptide.groupby("sample", sort=True).size().rename("total").reset_index()
    if int(analysis_runs["total"].sum()) != len(peptide):
        raise RuntimeError("analysis_runs.csv would not cover the complete filtered match table")
    return analysis_runs


def _revalidate_summary_layers(
    output_root: Path,
    mass_manifest: dict | None,
    fold_manifest: dict | None,
    merge_manifest: dict,
) -> None:
    """Refuse to publish a root record when a match layer changed while summaries were written."""
    if mass_manifest is not None:
        if _validate_mass_fold_manifest(output_root) != mass_manifest:
            raise ValueError("mass fold changed while summary outputs were being written")
    elif fold_manifest is not None:
        if _validate_fold_manifest(output_root) != fold_manifest:
            raise ValueError("bag fold changed while summary outputs were being written")
    elif _validate_merge_manifest(output_root, validate_output=True) != merge_manifest:
        raise ValueError("exact merge changed while summary outputs were being written")


def _root_layer_provenance(
    output_root: Path,
    merge_manifest: dict,
    fold_manifest: dict | None,
    mass_manifest: dict | None,
) -> dict:
    """The identities and embedded manifests of every layer the root record binds."""
    return {
        "merge_manifest_identity": _file_identity(_merge_manifest_path(output_root)),
        "validated_merge_manifest": merge_manifest,
        "bag_fold_manifest_identity": (
            _file_identity(_fold_manifest_path(output_root)) if fold_manifest is not None else None
        ),
        "bag_fold_manifest": fold_manifest,
        "mass_fold_manifest_identity": (
            _file_identity(_mass_fold_manifest_path(output_root)) if mass_manifest is not None else None
        ),
        "mass_fold_manifest": mass_manifest,
    }


@app.command()
def summarize(output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Write the complete filtered cohort, summaries, plots, and root provenance."""
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    mass_manifest, fold_manifest, merge_manifest, operating_point = _summary_layers(output_root)

    peptide = _summary_match_table(output_root, fold_manifest, mass_manifest)
    peptide["class"] = source_attribution(peptide)
    by_sample = _per_sample_breakdown(peptide)
    analysis_runs = _analysis_run_table(peptide)

    per_sample_path = summary_dir / "per_sample_summary.csv"
    analysis_runs_path = summary_dir / "analysis_runs.csv"
    _write_csv_atomic(by_sample, per_sample_path)
    _write_csv_atomic(analysis_runs, analysis_runs_path)
    figure_path = _plot_summary(by_sample, summary_dir)
    _revalidate_summary_layers(output_root, mass_manifest, fold_manifest, merge_manifest)

    provenance = {
        "schema": "metaproteomics_root_provenance/v1",
        **_root_layer_provenance(output_root, merge_manifest, fold_manifest, mass_manifest),
        "selected_operating_point": operating_point,
        "current_operating_point": operating_point,
        "cohort": {
            "run_count": len(analysis_runs),
            "filtered_prediction_rows": len(peptide),
            "samples": analysis_runs["sample"].astype(str).tolist(),
        },
        "summary_outputs": {
            "analysis_runs": _file_identity(analysis_runs_path),
            "per_sample_summary": _file_identity(per_sample_path),
            "per_sample_breakdown": _file_identity(figure_path),
        },
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(output_root / "PROVENANCE.json", provenance)
    logger.info(f"Wrote {analysis_runs_path}, {per_sample_path}, plot, and root provenance")


if __name__ == "__main__":
    app()
