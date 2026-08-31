"""Metaproteomics exploration pipeline.

Match high-confidence alphanovo de novo peptides from stool metaproteomics
samples against a broad gut protein reference (MGnify UHGP-90) plus human and
contaminant partitions. A fast Rust pass (Peter's fasta_extractor) does the exact
I/L peptide->protein matching; the streaming anchor-bag matcher then rescues only
the residual (peptides unexplained by exact match whose pattern carries a bag,
i.e. de novo mass ambiguity). Reports, per sample, how many confident peptides
each source explains, the rescue contribution, and an entrapment FDR.

All heavy artifacts (downloaded FASTAs, shards, match tables, plots) live under
``--output-root`` (default the shared pool location) and are never committed.

Subcommands form the pipeline, wired together by the SLURM scripts in ``slurm/``:

    download        fetch + extract UHGP-90, human, cRAP into ``reference/``
    prepare-shards  split each partition into record-aligned shards for the bag sweep
    make-decoy      shuffled shards, size-matched, for the rescue entrapment arm
    match-rust      exact/I-L peptide->protein via fasta_extractor, per source
    merge           join rust exact hits onto predictions (exact layer)
    fold-bags       fold the anchor-bag sweep in, above a minimum anchor length
    summarize       per-sample stats, source breakdown, rescue, FDR, plots

``mass-sweep`` and ``fold-mass`` drive the generalized mass-equivalence layer. It rescues on
mass equivalence alone, whether or not the model was uncertain, so its decoy arm prices the
expansion per source and ``fold-mass`` composes it on top of the bag layer.
"""

import gzip
import hashlib
import json
import random
import re
import shutil
import subprocess
import tarfile
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.extend_fasta import find_mass_equivalent_matches
from alphanovo.utils.anchor_bag_matcher import is_searchable_pattern
from alphanovo.utils.fasta_mapping import iter_fasta, parse_fasta
from alphanovo.utils.figures.figure import create_figure, save_figure
from alphanovo.utils.peptides import normalize_peptide_sequence
from alphanovo.utils.predictions import PredictionFilter, read_prediction_dir
from experiments.metaproteomics_explorations.manuscript import CLASS_COLORS, MIN_LENGTH, MIN_RESOLVED, MIN_SCORE

DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")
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
# ``matched_by`` names the layer that explained a row. The two rescue layers are kept apart
# because their validity differs by orders of magnitude on the microbial catalogue (each
# fold records its measured entrapment in its rescue_fdr.json); a single "rescue" label
# makes those indistinguishable after the fact.
RESCUE_LABELS = ("mass", "bag")
# Anchor thresholds the rescue fold reports yield and entrapment at. Spans the automaton's
# own floor through the length where the shuffled arm stops matching at all, so the chosen
# cut is always readable against the ones it was chosen over.
ANCHOR_LADDER = (0, 4, 6, 8, 10, 12)

app = typer.Typer(add_completion=False, help=__doc__)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
            # Extract to a sibling and rename only on success: a killed extraction must not
            # leave a truncated catalogue that every later run accepts as complete.
            tmp = microbial_faa.with_suffix(".faa.tmp")
            with src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 22)
            tmp.replace(microbial_faa)

    human_faa = ref / "human.faa"
    logger.info(f"Decompressing {human_gz} -> {human_faa}")
    tmp = human_faa.with_suffix(".faa.tmp")
    with gzip.open(human_gz, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    tmp.replace(human_faa)

    crap_faa = ref / "contaminant.faa"
    _curl(CRAP_URL, crap_faa)

    manifest = {
        "uhgp90": {"url": UHGP90_URL, "version": "v2.0.2", "sha256": _sha256(uhgp_tar)},
        "human": {"url": HUMAN_URL, "sha256": _sha256(human_gz)},
        "contaminant": {"url": CRAP_URL, "sha256": _sha256(crap_faa)},
        "partitions": {s: str(ref / f"{s}.faa") for s in TARGET_SOURCES},
    }
    (ref / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    logger.info(f"Wrote {ref / 'MANIFEST.json'}")
    for s in TARGET_SOURCES:
        logger.info(f"{s}: {ref / f'{s}.faa'} ({(ref / f'{s}.faa').stat().st_size / 1e9:.2f} GB)")


def _write_shards(records: Iterable[tuple[str, str]], out_dir: Path, n_shards: int, prefix: str) -> list[Path]:
    """Round-robin protein records into ``n_shards`` FASTA files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{prefix}_{i:04d}.faa" for i in range(n_shards)]
    handles = [open(p, "w") for p in paths]  # noqa: SIM115
    try:
        for idx, (prot_id, seq) in enumerate(records):
            h = handles[idx % n_shards]
            h.write(f">{prot_id}\n{seq}\n")
    finally:
        for h in handles:
            h.close()
    return paths


@app.command("prepare-shards")
def prepare_shards(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    n_shards: int = 24,
) -> None:
    """Split each partition FASTA into ``n_shards`` record-aligned shards.

    The large microbial partition is sharded ``n_shards`` ways; the tiny human
    and contaminant partitions go to a single shard each. A ``shards.json``
    manifest maps every shard file to its (source, shard_index) so array tasks
    know what to scan.
    """
    ref = _reference_dir(output_root)
    shards = _shards_dir(output_root)
    manifest: dict[str, list[dict]] = defaultdict(list)

    for source in TARGET_SOURCES:
        faa = ref / f"{source}.faa"
        if not faa.exists():
            raise FileNotFoundError(f"missing partition {faa}; run download first")
        k = n_shards if source == "microbial" else 1
        paths = _write_shards(iter_fasta(faa), shards / source, k, source)
        for i, p in enumerate(paths):
            manifest[source].append({"shard_index": i, "path": str(p)})
        logger.info(f"{source}: {k} shard(s)")

    (shards / "shards.json").write_text(json.dumps(dict(manifest), indent=2))
    logger.info(f"Wrote {shards / 'shards.json'}")


def _shuffled(seq: str, rng: random.Random) -> str:
    chars = list(seq)
    rng.shuffle(chars)
    return "".join(chars)


def _decoy_records(faa: Path, seed: int) -> Iterator[tuple[str, str]]:
    for prot_id, seq in iter_fasta(faa):
        rng = random.Random(f"{seed}:{prot_id}")  # noqa: S311
        yield f"decoy_{prot_id}", _shuffled(seq, rng)


@app.command("make-decoy")
def make_decoy(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    n_shards: int = 24,
    seed: int = 42,
) -> None:
    """Write composition-preserving shuffled decoys for entrapment FDR.

    Each target protein is shuffled with a per-protein seeded RNG (reproducible),
    preserving amino-acid composition and length. Decoy shards mirror the target
    sharding so the same array tasks scan them.
    """
    ref = _reference_dir(output_root)
    shards = _shards_dir(output_root)
    manifest: dict[str, list[dict]] = defaultdict(list)

    for source in TARGET_SOURCES:
        faa = ref / f"{source}.faa"
        k = n_shards if source == "microbial" else 1
        label = f"{source}_decoy"
        paths = _write_shards(_decoy_records(faa, seed), shards / label, k, label)
        for i, p in enumerate(paths):
            manifest[label].append({"shard_index": i, "path": str(p)})
        logger.info(f"{label}: {k} shard(s)")

    (shards / "decoy_shards.json").write_text(json.dumps(dict(manifest), indent=2))
    logger.info(f"Wrote {shards / 'decoy_shards.json'}")


def load_predictions(
    predictions_dir: Path,
    min_score: float,
    min_length: int,
    min_resolved: int,
) -> pd.DataFrame:
    """Load, filter, and concatenate alphanovo prediction CSVs.

    Thin wrapper over :func:`alphanovo.utils.predictions.read_prediction_dir`, which is the
    one place beam selection, the score cut and I/L normalization are decided. Anchor bags
    are required: this table feeds the bag rescue, so a prediction generation without them
    fails here by name rather than producing a table whose rescue silently finds nothing.

    Parameters
    ----------
    predictions_dir : pathlib.Path
        Directory of ``*_predictions.csv`` files.
    min_score : float
        Minimum peptide confidence score to keep.
    min_length : int
        Minimum unmodified peptide length to keep.
    min_resolved : int
        Minimum count of spectrum-resolved residue positions (pattern letters outside bag
        brackets). Predictions below it leave the analysis entirely: they are absent from
        the match table, so no exact hit, rescue, or funnel denominator ever sees them.

    Returns
    -------
    pandas.DataFrame
        Columns ``sample, spec_idx, score, peptide, pattern, norm``. ``norm`` is the
        I/L-collapsed peptide every downstream join keys on.
    """
    frame = read_prediction_dir(
        predictions_dir,
        PredictionFilter(min_score=min_score, min_length=min_length, min_resolved=min_resolved, require_bags=True),
        extra_columns=("spec_idx",),
    )
    frame = frame.rename(columns={"peptide_norm": "norm"}).dropna(subset=["pattern"])
    return frame[["sample", "spec_idx", "score", "peptide", "pattern", "norm"]]


def _rust_dir(output_root: Path) -> Path:
    return output_root / "matches" / "rust"


def _mass_dir(output_root: Path) -> Path:
    return output_root / "matches" / "mass"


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

    Fast bulk layer of the hybrid: runs the memory-mapped, Rayon-parallel Rust
    extractor once per partition, auto-detecting the AlphaNovo CSVs. The microbial
    run also spikes shuffled decoys for an entrapment FDR. Writes
    ``matches/rust/{source}_hits.tsv`` and ``{source}_proteins.stats.json``.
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
    logger.info(f"Rust hits written under {rust}")


@app.command("mass-sweep")
def mass_sweep(  # noqa: PLR0913
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    source: str = typer.Option(..., help=f"One of {sorted(TARGET_SOURCES)}."),
    arm: str = typer.Option(..., help="'target' sweeps the real partition, 'decoy' its shuffled twin."),
    min_score: float = MIN_SCORE,
    min_length: int = MIN_LENGTH,
    min_resolved: int = MIN_RESOLVED,
    chunk_peptides: int = 200_000,
) -> None:
    """Sweep mass-equivalent variants of every analysed peptide against one catalogue arm.

    Reuses the verification side's matcher, ``extend_fasta.find_mass_equivalent_matches``,
    so matching and novelty denial share one equivalence relation: the swap table at its
    mass tolerance (single<->di and di<->di pairs) plus carbamidomethyl variants when the
    predictions carry modified strings. Writes the table ``fold-mass`` reads, one arm per
    invocation, under ``matches/mass/<source>/<arm>/``.

    Chunked because one automaton over every variant of every peptide does not fit in
    memory; each chunk rescans the catalogue, which the C automaton makes the cheap side
    of that trade.
    """
    if arm not in ("target", "decoy"):
        raise typer.BadParameter(f"arm must be 'target' or 'decoy', got {arm!r}")
    if source not in TARGET_SOURCES:
        raise typer.BadParameter(f"source must be one of {sorted(TARGET_SOURCES)}, got {source!r}")

    frame = read_prediction_dir(
        predictions_dir,
        PredictionFilter(min_score=min_score, min_length=min_length, min_resolved=min_resolved, require_bags=True),
    )
    peptides = sorted(set(frame["peptide"].astype(str)))
    peptide_to_modified: dict[str, set[str]] = {}
    if "modified" in frame.columns:
        modified = frame.dropna(subset=["modified"])
        peptide_to_modified = modified.groupby("peptide")["modified"].agg(set).to_dict()
    del frame

    if arm == "target":
        fasta_files = [_reference_dir(output_root) / f"{source}.faa"]
    else:
        fasta_files = sorted((_shards_dir(output_root) / f"{source}_decoy").glob("*.faa"))
        assert fasta_files, f"no decoy shards for {source}; run make-decoy first"
    fasta: dict[str, str] = {}
    for path in fasta_files:
        fasta.update(parse_fasta(path))
    logger.info(f"{source}/{arm}: {len(fasta):,} proteins from {len(fasta_files)} file(s), {len(peptides):,} peptides")

    matched: set[str] = set()
    for start in range(0, len(peptides), chunk_peptides):
        chunk = set(peptides[start : start + chunk_peptides])
        mapping = {p: peptide_to_modified[p] for p in chunk if p in peptide_to_modified}
        matched |= find_mass_equivalent_matches(chunk, fasta, peptide_to_modified=mapping)
        logger.info(f"chunk {start // chunk_peptides + 1}: {len(matched):,} matched so far")

    out_dir = _mass_sweep_dir(output_root, source, arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "rescued_sample_0000.tsv"
    # Written to a sibling and renamed on success: fold-mass treats existence as completion,
    # so a killed sweep must leave no file rather than a truncated one.
    tmp = out.with_suffix(".tsv.tmp")
    pd.DataFrame({"query_sequence": sorted(matched)}).to_csv(tmp, sep="\t", index=False)
    tmp.replace(out)
    logger.info(f"Wrote {out} ({len(matched):,} mass-equivalent peptides)")


@app.command()
def merge(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = MIN_SCORE,
    min_length: int = MIN_LENGTH,
    min_resolved: int = MIN_RESOLVED,
) -> None:
    """Join Rust exact hits onto predictions -> peptide match table (exact layer).

    Mass-rescue is folded in afterwards by ``fold-mass``; run standalone this gives
    the exact-only result.
    """
    preds = load_predictions(predictions_dir, min_score, min_length, min_resolved)
    # One evaluation per unique pattern: the predicate parses the pattern, and the table
    # repeats each pattern across many rows. Patterns are never missing here, because
    # load_predictions drops rows without one.
    searchable_of = {pattern: is_searchable_pattern(pattern) for pattern in preds["pattern"].unique()}
    preds["searchable"] = preds["pattern"].map(searchable_of)

    exact = _matched_norm_peptides(output_root)
    for source in TARGET_SOURCES:
        preds[f"exact_{source}"] = preds["norm"].isin(exact[source])
        preds[f"rescue_{source}"] = False
        preds[source] = preds[f"exact_{source}"]

    preds["exact_any"] = preds[[f"exact_{s}" for s in TARGET_SOURCES]].any(axis=1)
    preds["rescue_any"] = False
    preds["matched_any"] = preds[list(TARGET_SOURCES)].any(axis=1)
    preds["decoy_hit"] = False
    preds["matched_by"] = "none"
    preds.loc[preds["exact_any"], "matched_by"] = "exact"

    matches_dir = output_root / "matches"
    matches_dir.mkdir(parents=True, exist_ok=True)
    _write_parquet(preds, matches_dir / "peptide_matches.parquet")
    logger.info(f"Wrote {matches_dir / 'peptide_matches.parquet'}: {int(preds['exact_any'].sum()):,} exact")


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a parquet to a sibling and rename on success.

    The folds read and rewrite the pipeline's one source-of-truth table in place; a direct
    write killed mid-stream corrupts the very file the fold consumed.
    """
    tmp = path.with_suffix(".parquet.tmp")
    frame.to_parquet(tmp)
    tmp.replace(path)


def _mass_sweep_dir(output_root: Path, source: str, arm: str) -> Path:
    """Directory holding one source's mass sweep. ``arm`` is ``target`` or ``decoy``."""
    return _mass_dir(output_root) / source / arm


def _rescued_norm_peptides(rescued_tsv: Path) -> set[str]:
    """Normalized peptides one ``mass-sweep`` arm matched at equal mass.

    Raises when the sweep output is absent. A missing file used to read as an empty rescue
    set, so a sweep that was prepared but never run reported ``rescued: 0`` and was written
    up as a measured null; only the absent ``rescued_sample_0000.tsv`` distinguished the two.
    """
    if not rescued_tsv.exists():
        raise FileNotFoundError(
            f"missing mass sweep output {rescued_tsv}; run `cli mass-sweep` "
            f"(slurm/04_mass.sbatch) before folding. An absent sweep is not an empty one."
        )
    q = pd.read_csv(rescued_tsv, sep="\t", usecols=["query_sequence"])["query_sequence"]
    return set(q.map(normalize_peptide_sequence))


@app.command("fold-mass")
def fold_mass(output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Fold mass-equivalent rescues into the match table, on top of whatever rescue is there.

    Each source gets its own target sweep against its own partition and a size-matched
    shuffled-decoy sweep, under ``matches/mass/<source>/{target,decoy}``. A peptide counts as
    mass-rescued only when NO exact layer explained it and no earlier rescue did -- the same
    eligibility the decoy arm is measured on, so each per-source entrapment divides decoys by
    rescues drawn from one population. The fold COMPOSES with an earlier bag fold rather than
    replacing it: an existing rescue keeps its label, ``matched_by`` ranks
    exact > bag > mass, and both the per-source and the pooled entrapment count only the
    decoys the mass layer itself admits. Rewrites ``peptide_matches.parquet`` and records the
    per-source rates.

    Mass equivalence is applied to every peptide, not only to those whose anchor-bag pattern
    carries a bag. The decoy sweep bounds how often that expansion matches by coincidence; it
    cannot say whether a rescue contradicts a spectrum the model resolved unambiguously, so
    read the rescued counts as an upper bound on what the reference can explain.
    """
    matches_dir = output_root / "matches"
    peptide = pd.read_parquet(matches_dir / "peptide_matches.parquet")
    prior_rescue = peptide["rescue_any"].copy()
    prior_by = peptide["matched_by"].copy()
    # One eligibility mask for rescues AND decoys: rows no exact layer explained and no
    # earlier fold rescued. Gating the rescue on ~exact_{source} instead would admit rows
    # the decoy arm's population excludes, and the reported ratio would compare mismatched
    # populations.
    eligible = ~peptide["exact_any"] & ~prior_rescue

    per_source: dict[str, dict[str, int | float]] = {}
    mass_decoy_any = pd.Series(data=False, index=peptide.index)
    for source in TARGET_SOURCES:
        target = _rescued_norm_peptides(_mass_sweep_dir(output_root, source, "target") / "rescued_sample_0000.tsv")
        decoy = _rescued_norm_peptides(_mass_sweep_dir(output_root, source, "decoy") / "rescued_sample_0000.tsv")

        mass_rescue = peptide["norm"].isin(target) & eligible
        peptide[f"rescue_{source}"] = peptide[f"rescue_{source}"] | mass_rescue
        peptide[source] = peptide[f"exact_{source}"] | peptide[f"rescue_{source}"]
        mass_decoy = peptide["norm"].isin(decoy) & eligible
        mass_decoy_any |= mass_decoy

        per_source[source] = {
            "rescued_rows": int(mass_rescue.sum()),
            "decoy_rows": int(mass_decoy.sum()),
            "entrapment": float(mass_decoy.sum() / mass_rescue.sum()) if mass_rescue.any() else float("nan"),
        }

    peptide["decoy_hit"] = peptide["decoy_hit"] | mass_decoy_any
    peptide["rescue_any"] = peptide[[f"rescue_{s}" for s in TARGET_SOURCES]].any(axis=1)
    peptide["matched_any"] = peptide[list(TARGET_SOURCES)].any(axis=1)
    peptide["matched_by"] = "none"
    peptide.loc[peptide["rescue_any"], "matched_by"] = "mass"
    peptide.loc[prior_by == "bag", "matched_by"] = "bag"
    peptide.loc[peptide["exact_any"], "matched_by"] = "exact"
    _write_parquet(peptide, matches_dir / "peptide_matches.parquet")

    n_rescue = int((peptide["matched_by"] == "mass").sum())
    # The mass layer's own decoys only: decoy_hit also carries an earlier bag fold's decoy
    # rows, and dividing those by mass-only rescues would overstate this layer's entrapment.
    n_decoy = int(mass_decoy_any.sum())
    (_mass_dir(output_root) / "rescue_fdr.json").write_text(
        json.dumps(
            {
                "rescued_rows": n_rescue,
                "decoy_rescued_rows": n_decoy,
                "rescue_entrapment": n_decoy / n_rescue if n_rescue else float("nan"),
                "per_source": per_source,
            },
            indent=2,
        )
    )
    for source, stats in per_source.items():
        logger.info(f"{source}: mass-rescued {stats['rescued_rows']:,} rows, decoy {stats['decoy_rows']:,}")
    logger.info(f"Folded mass rescue over {len(TARGET_SOURCES)} sources: {n_rescue:,} rows, decoy {n_decoy:,}")


def _bag_dir(output_root: Path) -> Path:
    return output_root / "matches" / "anchor_bag"


def expected_bag_shards(output_root: Path, tag: str) -> int:
    """Number of sweep shard files one anchor-bag arm must produce.

    Read from the shard manifests prepare-shards wrote, because the fanout runs one array
    task per catalogue shard: a sweep arm with fewer hit tables than catalogue shards is a
    partially failed array, and folding it silently undercounts every rescue.
    """
    manifest_name = "decoy_shards.json" if tag.endswith("decoy") else "shards.json"
    source = "microbial_decoy" if manifest_name == "decoy_shards.json" else "microbial"
    manifest = json.loads((_shards_dir(output_root) / manifest_name).read_text())
    return len(manifest[source])


def _bag_pattern_genomes(output_root: Path, tag: str) -> pd.DataFrame:
    """Pattern -> genome pairs from a completed anchor-bag sweep.

    Shard hit tables are de-duplicated as they are read: the shards partition the catalogue
    by protein record, so one genome's proteins are spread over several shards and the same
    (pattern, genome) pair recurs across files.

    Parameters
    ----------
    output_root : pathlib.Path
        Exploration root holding ``matches/anchor_bag/hits``.
    tag : str
        Filename tag of the sweep arm, as written by ``anchor_bag_map.py search``.

    Returns
    -------
    pandas.DataFrame
        Unique ``pattern``, ``genome`` pairs.
    """
    hits_dir = _bag_dir(output_root) / "hits"
    shard_files = sorted(hits_dir.glob(f"{tag}_shard_*.tsv"))
    if not shard_files:
        raise FileNotFoundError(
            f"no anchor-bag shard hits for tag={tag} under {hits_dir}; run "
            f"slurm/07_anchor_bag_fanout.sbatch first. An absent sweep is not an empty one."
        )
    expected = expected_bag_shards(output_root, tag)
    if len(shard_files) != expected:
        raise FileNotFoundError(
            f"anchor-bag sweep for tag={tag} holds {len(shard_files)} shard hit tables but the "
            f"catalogue has {expected} shards; a partial array is a silent undercount, rerun the fanout."
        )
    frames = [pd.read_csv(path, sep="\t", usecols=["pattern", "genome"]).drop_duplicates() for path in shard_files]
    pairs = pd.concat(frames, ignore_index=True).drop_duplicates(ignore_index=True)
    logger.info(
        f"{tag}: {len(shard_files)} shards, {pairs['pattern'].nunique():,} matched patterns, "
        f"{len(pairs):,} pattern-genome pairs"
    )
    return pairs


def _longest_anchor(pattern: str) -> int:
    """Length of the longest contiguous non-bag anchor run in a bag pattern."""
    runs = re.findall(r"[A-Z]+", re.sub(r"\[[^\]]*\]", "|", pattern))
    return max((len(r) for r in runs), default=0)


def _entrapment_curve(
    residual_rows: pd.Series,
    anchor_of: dict[str, int],
    target: set[str],
    decoy: set[str],
) -> list[dict[str, float | int]]:
    """Rescue yield and entrapment at each anchor threshold on the reporting ladder.

    The chosen threshold is only interpretable next to the ones not chosen: yield falls and
    entrapment falls together, so the curve is what shows whether a cut bought cleanliness or
    just discarded signal. A rung whose decoy count reaches zero bounds entrapment rather
    than measuring it, which is why the count is reported beside the ratio.
    """
    curve: list[dict[str, float | int]] = []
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
                "entrapment": decoyed / rescued if rescued else float("nan"),
                "rescued_patterns": len(kept_target),
            }
        )
    return curve


@app.command("fold-bags")
def fold_bags(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    min_anchor: int = 8,
    tag: str = "bag",
    decoy_tag: str = "bag_decoy",
) -> None:
    """Fold anchor-bag rescues into the exact match table and emit their genome hits.

    The bag search only ever ran against the microbial catalogue, so a bag rescue is
    microbial by construction and the human and contaminant rescue columns stay empty. A
    pattern states which stretches of a peptide the spectrum did not resolve, so a hit says
    the catalogue holds a sequence consistent with that evidence -- narrower than the mass
    sweep, which expands every peptide whether or not the model was uncertain.

    ``min_anchor`` admits only patterns holding a contiguous anchor of at least that length.
    Short anchors recur in a shuffled catalogue, so the threshold is what separates a rescue
    from a coincidence, and it is applied here rather than at sweep time so the whole curve
    is measured once. The default is the shortest anchor whose entrapment was measured near
    the exact layer's on this cohort rather than merely bounded by an empty decoy arm.

    The decoy arm sweeps the same patterns over the composition-preserving shuffled shards,
    which are size-matched to the target catalogue by construction, and bounds how often a
    pattern matches by coincidence.

    Writes ``matches/anchor_bag/microbial_bag_genome_hits.tsv`` (peptide -> genome, for the
    taxonomy LCA) and ``matches/anchor_bag/rescue_fdr.json``, and rewrites
    ``peptide_matches.parquet`` with the rescue columns populated.
    """
    matches_dir = output_root / "matches"
    peptide = pd.read_parquet(matches_dir / "peptide_matches.parquet")
    target = _bag_pattern_genomes(output_root, tag)
    decoy = _bag_pattern_genomes(output_root, decoy_tag)

    target_patterns, decoy_patterns = set(target["pattern"]), set(decoy["pattern"])
    anchor_of = {p: _longest_anchor(p) for p in target_patterns | decoy_patterns}
    admitted = {p for p in target_patterns if anchor_of[p] >= min_anchor}
    curve = _entrapment_curve(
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
    peptide["rescue_any"] = peptide[[f"rescue_{s}" for s in TARGET_SOURCES]].any(axis=1)
    peptide["matched_any"] = peptide[list(TARGET_SOURCES)].any(axis=1)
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
    hits_path = _bag_dir(output_root) / "microbial_bag_genome_hits.tsv"
    pairs.to_csv(hits_path, sep="\t", index=False)
    _write_parquet(peptide, matches_dir / "peptide_matches.parquet")

    n_rescue = int(peptide["rescue_any"].sum())
    n_decoy = int(peptide["decoy_hit"].sum())
    (_bag_dir(output_root) / "rescue_fdr.json").write_text(
        json.dumps(
            {
                "min_anchor": min_anchor,
                "rescued_rows": n_rescue,
                "decoy_rescued_rows": n_decoy,
                "rescue_entrapment": n_decoy / n_rescue if n_rescue else float("nan"),
                "rescued_peptides": n_rescued_peptides,
                "rescued_patterns": len(admitted),
                "swept_target_patterns": len(target_patterns),
                "swept_decoy_patterns": len(decoy_patterns),
                "peptide_genome_pairs": len(pairs),
                "entrapment_by_min_anchor": curve,
            },
            indent=2,
        )
    )
    logger.info(
        f"Folded bag rescue at min_anchor={min_anchor}: {n_rescue:,} rows, {n_rescued_peptides:,} peptides, "
        f"{len(pairs):,} peptide-genome pairs; decoy {n_decoy:,} rows -> {hits_path}"
    )


def _exact_entrapment_fdr(output_root: Path) -> float:
    """The exact layer's measured entrapment, from the Rust matcher's stats artifact.

    Fails loudly on a missing artifact or key: this number bounds the whole exact layer, and
    a silent null in summary/entrapment_fdr.json reads as "not applicable" rather than
    "match-rust never ran with entrapment enabled".
    """
    stats = _rust_dir(output_root) / "microbial_proteins.stats.json"
    if not stats.exists():
        raise FileNotFoundError(f"missing {stats}; run match-rust (which measures the exact entrapment) first")
    return float(json.loads(stats.read_text())["entrapment"]["entrapment_fdr"])


@app.command()
def summarize(output_root: Path = DEFAULT_OUTPUT_ROOT) -> None:
    """Per-sample source breakdown, rescue contribution, entrapment FDR, and plots."""
    matches_dir = output_root / "matches"
    summary_dir = output_root / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    peptide = pd.read_parquet(matches_dir / "peptide_matches.parquet")
    # First true condition wins, mirroring the source priority order; a row matching no
    # condition is a searchable peptide nothing explained.
    conditions = [peptide[source] for source in TARGET_SOURCES] + [~peptide["searchable"]]
    choices = [*TARGET_SOURCES, "unsearchable"]
    peptide["class"] = np.select(conditions, choices, default="unmatched")

    by_sample = (
        peptide.assign(n=1)
        .pivot_table(index="sample", columns="class", values="n", aggfunc="sum", fill_value=0)
        .reset_index()
    )
    rescued = (
        peptide[peptide["matched_by"].isin(RESCUE_LABELS)].groupby("sample").size().rename("rescued").reset_index()
    )
    by_sample = by_sample.merge(rescued, on="sample", how="left")
    by_sample["rescued"] = by_sample["rescued"].fillna(0).astype(int)
    by_sample["total"] = by_sample[[c for c in by_sample.columns if c not in {"sample", "rescued"}]].sum(axis=1)
    by_sample.to_csv(summary_dir / "per_sample_summary.csv", index=False)

    exact_fdr = _exact_entrapment_fdr(output_root)
    n_rescue_target = int(peptide["matched_by"].isin(RESCUE_LABELS).sum())
    n_rescue_decoy = int(peptide["decoy_hit"].sum())
    (summary_dir / "entrapment_fdr.json").write_text(
        json.dumps(
            {
                "exact_entrapment_fdr": exact_fdr,
                "rescue_peptides": n_rescue_target,
                "rescue_decoy_hits": n_rescue_decoy,
                "n_exact": int(peptide["exact_any"].sum()),
                "n_matched": int(peptide["matched_any"].sum()),
                "n_total": len(peptide),
            },
            indent=2,
        )
    )
    logger.info(f"exact entrapment FDR: {exact_fdr}; rescued peptides: {n_rescue_target:,}")

    classes = [c for c in ["microbial", "human", "contaminant", "unmatched", "unsearchable"] if c in by_sample]
    fig, axm = create_figure(figsize=(16, 6))
    ax = axm.next()
    by_sample.set_index("sample")[classes].plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=[CLASS_COLORS[column] for column in classes],
    )
    ax.set_ylabel("kept de novo peptides")
    ax.set_title("Peptide source breakdown per sample (exact + anchor-bag rescue)")
    save_figure(fig, "per_sample_breakdown.png", summary_dir, dpi=120)
    plt.close(fig)
    logger.info(f"Wrote {summary_dir / 'per_sample_summary.csv'} and plots")


if __name__ == "__main__":
    app()
