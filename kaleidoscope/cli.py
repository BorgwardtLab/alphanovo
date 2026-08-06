"""End-to-end per-sample proteogenomic mapping CLI."""

import hashlib
import json
import multiprocessing as mp
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from typing import BinaryIO

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.data import canonicalize_predictions
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import parse_modified_peptide
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.competition import (
    AIRR_NULL_REPLICATES,
    AIRR_NULL_SCORE_DTYPES,
    AIRR_NULL_SEED,
    airr_null_summary_metrics,
    build_competition_table,
    calibrate_competition_table,
    cast_psm_result_schema,
    compatible_realizations,
    statistical_control_contract,
)
from kaleidoscope.complexity import TOP_RESIDUE_FRACTION_MAX, is_low_complexity
from kaleidoscope.deliverables import (
    add_mapping_ids,
    annotate_psm_locations,
    build_psm_mapping_links,
    category_public_personal,
    category_summary,
    mapping_location_summary,
    mapping_summary,
    peptide_candidates,
)
from kaleidoscope.ig import (
    AirrRecord,
    airr_null_realizations,
    build_airr_null_plan,
    map_airr_records,
    read_airr_with_selection,
)
from kaleidoscope.parallel import (
    TARGET_UNIT_COST,
    VARIANT_ANCHORS_PER_UNIT,
    WINDOW_SIZE_DEFAULT,
    default_workers,
    map_peptides,
    search_implementation_identity,
)
from kaleidoscope.prediction_validation import certify_prediction_population
from kaleidoscope.result_io import (
    RUN_CONTRACT_KEY,
    RUN_CONTRACT_VERSION,
    contract_digest,
    prepare_output_directory,
    validate_output_path,
    write_parquet,
)
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import exons_from_index, validate_exons_against_reference
from kaleidoscope.variant_preparation import prepare_variants
from kaleidoscope.variants import SmallVariant, read_small_variants

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Kaleidoscope proteogenomic mapping pipeline."""


def file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return a stable local-file identity for a run input.

    Parameters
    ----------
    path : str or pathlib.Path or None
        Input file. ``None`` records that the optional track was not searched.

    Returns
    -------
    dict[str, object] or None
        Resolved path, byte length, and nanosecond modification time, or ``None``.
    """
    if path is None:
        return None
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def content_file_identity(path: str | Path | None) -> dict[str, object] | None:
    """Return resolved content identity for an optional file.

    Parameters
    ----------
    path : str, pathlib.Path, or None
        File to identify.

    Returns
    -------
    dict[str, object] or None
        Absolute path, size, nanosecond modification time, and SHA-256 digest.
    """
    identity = file_identity(path)
    if identity is None:
        return None
    identity["sha256"] = _sha256_file(Path(identity["path"]))
    return identity


@contextmanager
def _stage(name: str) -> Iterator[None]:
    """Log how long one pipeline stage took.

    The post-search stages are single-threaded and, on a real sample, cost several times
    the parallel search they follow. Without per-stage timing a slow run is indistinguishable
    from a stuck one, and there is no way to tell which stage regressed.

    Parameters
    ----------
    name : str
        Stage label written to the log.
    """
    assert name
    started = monotonic()
    yield
    logger.info("stage {} finished in {:.1f} s", name, monotonic() - started)


def _read_prediction_rows(source: str | BinaryIO) -> pd.DataFrame:
    columns = pd.read_csv(source, nrows=0).columns
    required = ("spec_idx", "peptide_prediction_detokenized_unmodified", "score")
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"predictions CSV is missing required columns: {sorted(missing)}")
    optional = (
        "beam_rank",
        "peptide_prediction_detokenized",
        "sequence_with_bags",
        "fragment_resolved_sequence",
        "score_population_complete",
    )
    usecols = [*required, *(column for column in optional if column in columns)]
    if not isinstance(source, str):
        source.seek(0)
    raw = pd.read_csv(source, usecols=usecols)
    raw["score"] = pd.to_numeric(raw["score"], errors="raise")
    scores = raw["score"].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        n_invalid = int((~np.isfinite(scores)).sum())
        raise ValueError(
            f"prediction score column contains {n_invalid} non-finite score value(s); scores must be finite"
        )
    spec_idx = pd.to_numeric(raw["spec_idx"], errors="raise")
    spec_values = spec_idx.to_numpy(dtype=float)
    int64 = np.iinfo(np.int64)
    if (
        not np.isfinite(spec_values).all()
        or not np.equal(spec_values, np.floor(spec_values)).all()
        or (spec_idx < int64.min).any()
        or (spec_idx > int64.max).any()
    ):
        raise ValueError("prediction spec_idx values must be finite integer-valued int64 identifiers")
    raw["spec_idx"] = spec_idx.astype("int64")
    return raw


def _prediction_snapshot(path: str | Path) -> tuple[pd.DataFrame, dict[str, object]]:
    resolved = Path(path).resolve(strict=True)
    with resolved.open("rb") as handle:
        before = os.fstat(handle.fileno())
        expected_digest = _sha256_handle(handle)
        raw = _read_prediction_rows(handle)
        after = os.fstat(handle.fileno())
        observed_digest = _sha256_handle(handle)
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns) or observed_digest != expected_digest:
        raise ValueError("prediction input changed while it was being read")
    return raw, {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }


def _sha256_handle(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    handle.seek(0)
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)
    return digest.hexdigest()


@contextmanager
def content_file_snapshot(
    path: str | Path | None,
) -> Iterator[tuple[str | None, dict[str, object] | None]]:
    """Bind a parser path and identity to one open, unchanged input inode.

    Parameters
    ----------
    path : str, pathlib.Path, or None
        Uncompressed input path, or ``None`` for an absent optional input.

    Yields
    ------
    tuple[str or None, dict[str, object] or None]
        File-descriptor path for parsing and its content identity.

    Raises
    ------
    ValueError
        If the open input changes before the context exits.
    """
    if path is None:
        yield None, None
        return
    resolved = Path(path).resolve(strict=True)
    if resolved.suffix.lower() == ".gz":
        raise ValueError("Kaleidoscope run inputs must be uncompressed for snapshot-bound parsing")
    handle = resolved.open("rb")
    before = os.fstat(handle.fileno())
    expected_digest = _sha256_handle(handle)
    identity: dict[str, object] = {
        "path": str(resolved),
        "size": before.st_size,
        "mtime_ns": before.st_mtime_ns,
        "sha256": expected_digest,
    }
    try:
        yield f"/proc/self/fd/{handle.fileno()}", identity
    finally:
        after = os.fstat(handle.fileno())
        observed_digest = _sha256_handle(handle)
        handle.close()
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_dev,
            before.st_ino,
            before.st_size,
            before.st_mtime_ns,
        ) or observed_digest != expected_digest:
            raise ValueError(f"run input changed while it was being processed: {resolved}")


def _validate_rank_zero_rows(raw: pd.DataFrame) -> None:
    if "beam_rank" in raw:
        raw["beam_rank"] = pd.to_numeric(raw["beam_rank"], errors="raise")
        rank_zero = raw.loc[raw["beam_rank"].eq(0)]
        if rank_zero["spec_idx"].duplicated().any():
            raise ValueError("predictions contain multiple beam_rank=0 rows for one spec_idx")
        missing_rank_zero = set(raw["spec_idx"]) - set(rank_zero["spec_idx"])
        if missing_rank_zero:
            raise ValueError(f"{len(missing_rank_zero)} spectrum/spectra have no beam_rank=0 prediction")
    elif raw["spec_idx"].duplicated().any():
        raise ValueError("predictions without beam_rank must contain exactly one row per spec_idx")
    else:
        logger.warning("prediction input has no beam_rank column; treating each unique spec_idx row as rank zero")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_identity(path: Path) -> dict[str, int | str]:
    return {"sha256": _sha256_file(path), "size": path.stat().st_size}


def _screen_sequences(rank_zero: pd.DataFrame, min_len: int, max_len: int) -> tuple[pd.DataFrame, int, int]:
    """Normalize peptide sequences and drop those the search cannot use.

    Three screens apply: the residue alphabet, the length bounds, and sequence complexity.
    Screened rows are excluded from search but remain in the completeness evidence, since
    certification has already run against the full population.

    Returns
    -------
    tuple[pandas.DataFrame, int, int]
        The searchable rows, the unsupported-residue count, and the low-complexity count.
    """
    rank_zero = rank_zero.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    if rank_zero["Sequence"].isna().any() or not rank_zero["Sequence"].map(lambda value: isinstance(value, str)).all():
        raise ValueError("rank-zero peptide sequences must be non-null strings")
    rank_zero["Sequence"] = rank_zero["Sequence"].map(normalize_il)
    invalid_sequences = ~rank_zero["Sequence"].str.fullmatch(r"[ACDEFGHIKMNPQRSTVWY]+")
    unsupported_n = int(invalid_sequences.sum())
    if unsupported_n:
        logger.warning("excluded {} rank-zero predictions with unsupported peptide residues", unsupported_n)
    eligible_lengths = rank_zero["Sequence"].str.len().between(min_len, max_len)
    rank_zero = rank_zero.loc[~invalid_sequences & eligible_lengths].copy()
    repetitive = is_low_complexity(rank_zero["Sequence"].to_numpy())
    low_complexity_n = int(repetitive.sum())
    if low_complexity_n:
        logger.warning(
            "excluded {} rank-zero predictions whose commonest residue covers at least {:.0%} of the peptide",
            low_complexity_n,
            TOP_RESIDUE_FRACTION_MAX,
        )
    assert low_complexity_n <= len(rank_zero), "the screen cannot exclude more rows than it saw"
    return rank_zero.loc[~repetitive].copy(), unsupported_n, low_complexity_n


def _format_psm_sequences(rank_zero: pd.DataFrame, min_len: int, max_len: int) -> pd.DataFrame:
    rank_zero, unsupported_n, low_complexity_n = _screen_sequences(rank_zero, min_len, max_len)
    if "peptide_prediction_detokenized" in rank_zero:
        modified = rank_zero["peptide_prediction_detokenized"]
        if modified.isna().any() or not modified.map(lambda value: isinstance(value, str)).all():
            raise ValueError("rank-zero modified peptide sequences must be non-null strings")
        protected_residues: list[tuple[str, ...]] = []
        for spec_idx, sequence, modified_sequence in zip(
            rank_zero["spec_idx"],
            rank_zero["Sequence"],
            modified,
            strict=True,
        ):
            reconstructed, modified_residues = parse_modified_peptide(modified_sequence)
            normalized_reconstructed = normalize_il(reconstructed)
            if normalized_reconstructed != sequence:
                raise ValueError(
                    "modified peptide reconstruction does not match unmodified prediction "
                    f"for spec_idx={spec_idx}: reconstructed={normalized_reconstructed!r}, "
                    f"unmodified={sequence!r}"
                )
            protected_residues.append(tuple(sorted(normalize_il(residue) for residue in modified_residues)))
        rank_zero["ProtectedResidues"] = protected_residues
    else:
        rank_zero["ProtectedResidues"] = [()] * len(rank_zero)

    if "sequence_with_bags" in rank_zero:
        bags = rank_zero["sequence_with_bags"].astype("string")
        rank_zero["Pattern"] = (
            bags.where(bags.notna() & bags.str.len().gt(0), rank_zero["Sequence"])
            .map(normalize_il, na_action="ignore")
            .astype(str)
        )
    else:
        rank_zero["Pattern"] = rank_zero["Sequence"]
    if "fragment_resolved_sequence" in rank_zero:
        fragments = rank_zero["fragment_resolved_sequence"].astype("string")
        rank_zero["FragmentSequence"] = fragments.where(
            fragments.notna() & fragments.str.len().gt(0),
            rank_zero["Sequence"],
        ).map(normalize_il)
    else:
        rank_zero["FragmentSequence"] = rank_zero["Sequence"]
    invalid_fragments = ~rank_zero["FragmentSequence"].str.fullmatch(r"[ACDEFGHIKMNPQRSTVWY]+")
    if invalid_fragments.any():
        invalid = sorted(rank_zero.loc[invalid_fragments, "FragmentSequence"].unique())
        raise ValueError(f"fragment-resolved sequences contain unsupported residues: {invalid}")
    rank_zero["Score"] = rank_zero["score"].astype(float)
    result = rank_zero[
        ["spec_idx", "Sequence", "FragmentSequence", "Pattern", "ProtectedResidues", "Score"]
    ].reset_index(drop=True)
    result.attrs["unsupported_sequence_psms"] = unsupported_n
    result.attrs["low_complexity_psms"] = low_complexity_n
    return result


def load_psms(
    path: str,
    min_len: int,
    max_len: int,
    spectrum_hdf: str,
) -> pd.DataFrame:
    """Load one certified rank-zero, length-eligible prediction per spectrum.

    Raw AlphaNovo scores are retained without clipping. The paired source
    spectrum HDF certifies the complete rank-zero population in memory.

    Parameters
    ----------
    path : str
        AlphaNovo prediction CSV.
    min_len, max_len : int
        Inclusive peptide length bounds.
    spectrum_hdf : str
        Paired source spectrum HDF.

    Returns
    -------
    pandas.DataFrame
        Canonical rank-zero PSM candidates with input identities in ``attrs``.
    """
    raw, prediction_snapshot = _prediction_snapshot(path)
    raw_n = len(raw)
    _validate_rank_zero_rows(raw)
    spectrum_hdf_identity, prediction_integrity = certify_prediction_population(
        raw,
        path,
        spectrum_hdf,
    )
    rank_zero = canonicalize_predictions(raw, beam_zero_only=True)
    rank0_n = len(rank_zero)
    result = _format_psm_sequences(rank_zero, min_len, max_len)
    result.attrs.update(
        {
            "raw_prediction_rows": raw_n,
            "rank0_psms": rank0_n,
            "score_population_complete": True,
            "prediction_integrity": prediction_integrity,
            "prediction_identity": prediction_snapshot,
            "spectrum_hdf_identity": spectrum_hdf_identity,
        }
    )
    return result


def search_inputs(
    psms: pd.DataFrame,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[str, ...]],
    dict[tuple[str, str], frozenset[str]],
]:
    """Build lossless source, score, fragment, and modification matcher inputs."""
    pair_scores = psms.groupby(["Pattern", "Sequence"], sort=True)["Score"].max()
    queries: dict[str, tuple[str, ...]] = {}
    for pattern, scores in pair_scores.groupby(level="Pattern", sort=True):
        queries[pattern] = tuple(scores.index.get_level_values("Sequence"))
    fragment_column = "FragmentSequence" if "FragmentSequence" in psms else "Sequence"
    fragment_sequences: dict[tuple[str, str], tuple[str, ...]] = (
        psms.groupby(["Pattern", "Sequence"], sort=True)[fragment_column]
        .agg(lambda values: tuple(sorted(set(values))))
        .to_dict()
    )
    protected_residues: dict[tuple[str, str], frozenset[str]]
    if "ProtectedResidues" in psms:
        protected_residues = {
            (str(pattern), str(sequence)): frozenset(residue for row_residues in values for residue in row_residues)
            for (pattern, sequence), values in psms.groupby(
                ["Pattern", "Sequence"],
                sort=True,
            )["ProtectedResidues"]
        }
    else:
        protected_residues = {pair: frozenset() for pair in pair_scores.index}
    query_scores: dict[tuple[str, str], float] = pair_scores.to_dict()
    return queries, query_scores, fragment_sequences, protected_residues


def _empty_airr_null_scores() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in AIRR_NULL_SCORE_DTYPES.items()})


# Read-only state shared with the AIRR null fork pool, set before the pool is created so
# children inherit the plan and the automaton by copy-on-write rather than through a pipe.
_AIRR_NULL_STATE: dict[str, object] = {}


def _airr_null_replicates(bounds: tuple[int, int]) -> tuple[list[tuple[int, object, object, float]], dict[int, int]]:
    """Search one contiguous block of null replicates.

    Every replicate is seeded from ``AIRR_NULL_SEED`` and its own index, so a replicate's
    result depends only on that index. Blocks are therefore independent and the parent can
    merge them in any order.

    Parameters
    ----------
    bounds : tuple[int, int]
        Half-open ``(start, stop)`` replicate range.

    Returns
    -------
    tuple[list[tuple[int, object, object, float]], dict[int, int]]
        Matched ``(replicate, spec_idx, sequence, score)`` rows and per-length match counts.
    """
    start, stop = bounds
    assert start <= stop
    plan = _AIRR_NULL_STATE["plan"]
    searcher = _AIRR_NULL_STATE["searcher"]
    eligible = _AIRR_NULL_STATE["eligible"]
    min_len = _AIRR_NULL_STATE["min_len"]
    rows: list[tuple[int, object, object, float]] = []
    counts: dict[int, int] = {}
    for replicate in range(start, stop):
        realizations = airr_null_realizations(plan, searcher, replicate=replicate, seed=AIRR_NULL_SEED, min_len=min_len)
        if realizations.empty:
            continue
        matched = compatible_realizations(eligible, realizations)[["spec_idx", "Sequence", "Score"]].drop_duplicates(
            "spec_idx"
        )
        if matched.empty:
            continue
        for spec_idx, sequence, score in matched.itertuples(index=False, name=None):
            rows.append((replicate, spec_idx, sequence, score))
            length = len(sequence)
            counts[length] = counts.get(length, 0) + 1
    return rows, counts


def _build_airr_null_scores(  # noqa: PLR0913
    records: list[AirrRecord],
    searcher: PeptideSearcher,
    psms: pd.DataFrame,
    competitions: pd.DataFrame,
    compatible: pd.DataFrame,
    sample: str,
    *,
    min_len: int,
    n_workers: int = 1,
) -> tuple[pd.DataFrame, dict[str, object]]:
    airr_targets = competitions.loc[
        competitions["competition_state"].eq("target") & competitions["calibration_pool"].eq("airr")
    ]
    target_counts = airr_targets["Sequence"].str.len().value_counts().sort_index()
    tested_lengths = sorted(int(length) for length in target_counts.index)
    source_sequences = tuple(sorted({normalize_il(record.sequence) for record in records}))
    permutable_source_sequences = sum(len(set(sequence)) >= 2 for sequence in source_sequences)
    # A spectrum belongs in the null-eligible population exactly when a null-repertoire match on
    # it would have produced an AIRR-pool target in a real run. `_competition_row` decides that
    # (competition.py): a spectrum with decoy evidence becomes `target_decoy_collision`, a no-call
    # in neither pool; a spectrum carrying a CDS target routes to the genomic pool because CDS
    # wins `pool = "genomic" if "CDS" in target_categories or not target_airr else "airr"`. Those
    # two are blocked. A spectrum whose only genomic target is non-CDS is NOT blocked, because
    # adding an AIRR target does route it to the airr pool. 657 of 20,670 published AIRR targets
    # are exactly that shape. Blocking them would deny the null a chance the real repertoire had
    # and make the FDR anti-conservative.
    blocked_spec_idx = set(
        compatible.loc[
            compatible["is_decoy"] | (~compatible["is_decoy"] & compatible["category"].eq("CDS")),
            "spec_idx",
        ]
    )
    # Paired check: the block rule is derived from `compatible`, the outcome it predicts is in
    # `competitions`. A blocked spectrum that is nonetheless a real AIRR target means the two have
    # drifted apart.
    assert blocked_spec_idx.isdisjoint(airr_targets["spec_idx"]), (
        "a spectrum that competes as an AIRR target cannot be blocked from the AIRR null"
    )
    eligible_psms = psms.loc[psms["Sequence"].str.len().ge(min_len) & ~psms["spec_idx"].isin(blocked_spec_idx)]
    summary: dict[str, object] = {
        "seed": AIRR_NULL_SEED,
        "replicates": AIRR_NULL_REPLICATES,
        "source_records": len(records),
        "distinct_source_sequences": len(source_sequences),
        "permutable_source_sequences": permutable_source_sequences,
        "eligible_spectra": len(eligible_psms),
        "replicates_searched": 0,
        "target_counts_by_length": {str(int(length)): int(count) for length, count in target_counts.items()},
        "tested_lengths": tested_lengths,
        "null_matches_by_length": {},
    }
    if not tested_lengths:
        return _empty_airr_null_scores(), summary
    null_plan = build_airr_null_plan(records)
    # One thousand independent replicate searches, ~1.1 s each, were the last serial stage in
    # the pipeline and dominated plasma wall time at 18.5 of 21.7 minutes per sample. Each
    # replicate is a pure function of its index, so blocks parallelize with identical output.
    workers = max(1, min(n_workers, AIRR_NULL_REPLICATES))
    span = -(-AIRR_NULL_REPLICATES // workers)
    bounds = [(start, min(start + span, AIRR_NULL_REPLICATES)) for start in range(0, AIRR_NULL_REPLICATES, span)]
    _AIRR_NULL_STATE.update(plan=null_plan, searcher=searcher, eligible=eligible_psms, min_len=min_len)
    try:
        if workers == 1:
            blocks = [_airr_null_replicates(pair) for pair in bounds]
        else:
            with mp.get_context("fork").Pool(workers) as pool:
                blocks = pool.map(_airr_null_replicates, bounds)
    finally:
        _AIRR_NULL_STATE.clear()
    matches_by_length: dict[int, int] = {}
    rows: list[tuple[int, object, object, float]] = []
    for block_rows, block_counts in blocks:
        rows.extend(block_rows)
        for length, count in block_counts.items():
            matches_by_length[length] = matches_by_length.get(length, 0) + count
    logger.info(
        "AIRR null: {} fixed replicates across {} workers; tested-length matches {}",
        AIRR_NULL_REPLICATES,
        workers,
        {length: matches_by_length.get(length, 0) for length in tested_lengths},
    )

    if rows:
        null_scores = pd.DataFrame(rows, columns=["null_replicate", "spec_idx", "Sequence", "Score"])
        null_scores.insert(0, "sample", sample)
    else:
        null_scores = _empty_airr_null_scores()
    null_scores = null_scores.astype(AIRR_NULL_SCORE_DTYPES)
    null_scores = null_scores.sort_values(
        ["null_replicate", "spec_idx"],
        kind="stable",
    ).reset_index(drop=True)
    if null_scores.duplicated(["null_replicate", "spec_idx"]).any():
        raise RuntimeError("AIRR null search emitted duplicate spectrum matches within a replicate")

    reported_lengths = sorted(set(tested_lengths) | set(matches_by_length))
    summary.update(
        {
            "replicates_searched": AIRR_NULL_REPLICATES,
            "null_matches_by_length": {str(length): matches_by_length.get(length, 0) for length in reported_lengths},
        }
    )
    return null_scores, summary


def _attach_variant_display_ids(
    provenance: pd.DataFrame,
    variants: dict[str, list[SmallVariant]],
) -> None:
    """Attach raw VCF display IDs without using them as event identity."""
    display_by_event = {
        variant.event_id: variant.display_id for chrom_variants in variants.values() for variant in chrom_variants
    }
    encoded = {
        event_ids: json.dumps(
            [display_by_event[event_id] for event_id in event_ids.split(";") if event_id],
            separators=(",", ":"),
        )
        for event_ids in provenance["variant_ids"].unique()
    }
    provenance["variant_display_ids"] = provenance["variant_ids"].map(encoded)


def _append_search_metrics(
    summary: pd.DataFrame,
    search_summary: dict[str, int],
    bag_min_seed: int,
) -> pd.DataFrame:
    """Append search diagnostics to the mapping summary."""
    settings = summary.loc[0, ["q_cutoff"]].to_dict()
    tuning_rows = [
        {"metric": "bag_min_seed", "count": bag_min_seed, **settings},
        *[{"metric": metric, "count": value, **settings} for metric, value in search_summary.items()],
    ]
    return pd.concat([summary, pd.DataFrame(tuning_rows)], ignore_index=True)


def _result_contract(  # noqa: PLR0913
    sample: str,
    inputs: dict[str, object],
    search: dict[str, str | int],
    search_summary: dict[str, object],
    q_cutoff: float,
    *,
    request_digest: str,
    search_implementation: dict[str, object],
    score_population_complete: bool,
    workers: int,
    window_size: int,
) -> dict[str, object]:
    """Build audit metadata embedded in every authoritative Parquet output."""
    return {
        "sample": sample,
        "request_digest": request_digest,
        "search_implementation": search_implementation,
        "inputs": inputs,
        "search": search,
        "search_summary": search_summary,
        "execution": {
            "workers": workers,
            "window_size": window_size,
        },
        "statistical_control": statistical_control_contract(
            q_cutoff,
            score_population_complete=score_population_complete,
        ),
        "artifacts": sorted(RUN_RESULT_FILES),
    }


RUN_PARQUET_FILES = (
    "psm_results.parquet",
    "psm_mappings.parquet",
    "provenance.parquet",
    "airr_null_scores.parquet",
)
RUN_CSV_FILES = (
    "peptide_candidates.csv",
    "mapping_summary.csv",
    "category_split.csv",
    "category_summary.csv",
)
RUN_RESULT_FILES = frozenset((*RUN_PARQUET_FILES, *RUN_CSV_FILES))


def _write_run_result(  # noqa: PLR0913
    out: Path,
    *,
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    airr_null_scores: pd.DataFrame,
    summary: pd.DataFrame,
    contract: dict[str, object],
) -> Path:
    """Write one complete per-sample result, replacing any previous one."""
    staged = prepare_output_directory(out)
    csv_outputs = {
        "peptide_candidates.csv": peptide_candidates(psm_results),
        "mapping_summary.csv": summary,
        "category_split.csv": category_public_personal(psm_results),
        "category_summary.csv": category_summary(psm_results, psm_mappings, provenance),
    }
    for filename, table in csv_outputs.items():
        table.to_csv(staged / filename, index=False)
    published_contract = {
        **contract,
        "csv_artifacts": {filename: _artifact_identity(staged / filename) for filename in RUN_CSV_FILES},
    }
    parquet_outputs: dict[str, pd.DataFrame] = {
        "psm_results.parquet": psm_results,
        "psm_mappings.parquet": psm_mappings,
        "provenance.parquet": provenance,
        "airr_null_scores.parquet": airr_null_scores,
    }
    for filename, payload in parquet_outputs.items():
        write_parquet(
            payload,
            staged / filename,
            metadata_key=RUN_CONTRACT_KEY,
            contract=published_contract,
        )
    return staged


def run_pipeline(  # noqa: C901, PLR0912, PLR0913, PLR0915
    predictions: str,
    ref_fasta: str,
    gtf: str,
    out_dir: str,
    *,
    sample: str,
    spectrum_hdf: str,
    somatic_vcf: str | None = None,
    germline_candidate_vcf: str | None = None,
    variant_sample: str | None = None,
    ig_airr: str | None = None,
    ig_min_len: int = 9,
    min_len: int = 8,
    max_len: int = 40,
    q_cutoff: float = 0.01,
    window_size: int = WINDOW_SIZE_DEFAULT,
    n_workers: int | None = None,
    bag_min_seed: int = 6,
) -> Path:
    """Run spectrum-level proteogenomic mapping and write auditable outputs.

    Genomic competitions use the CDS-anchored mixture null. AIRR targets use
    repeated composition-preserving repertoire nulls. Each ``spec_idx``
    contributes at most one row to one calibration pool; unresolved realization
    sets remain composite, and target/decoy collisions are rejected.

    Parameters
    ----------
    predictions : str
        AlphaNovo predictions CSV with stable spectrum identifiers.
    ref_fasta : str
        Reference genome FASTA.
    gtf : str
        Annotation GTF.
    out_dir : str
        Final immutable result directory.
    sample : str
        Stable mass-spectrometry sample label.
    spectrum_hdf : str
        Paired source spectrum HDF used to certify prediction completeness.
    somatic_vcf : str or None
        Optional curated somatic VCF prepared within this run.
    germline_candidate_vcf : str or None
        Optional tumor-only VCF used for conservative germline-candidate selection.
    variant_sample : str or None
        Variant-source sample identity encoded by the VCF filename and headers.
    ig_airr : str or None
        Optional productive IGH/IGK/IGL AIRR TSV.
    ig_min_len : int
        Minimum AIRR source peptide and realized target/null sequence length.
        Values below nine are rejected because shorter repertoire matches are
        composition-dominated under the validated cohort null.
    min_len, max_len : int
        Source peptide length bounds for genomic search.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    window_size : int
        Genomic bases per parallel work unit.
    n_workers : int | None
        Worker count; ``None`` uses the scheduler or local CPU count.
    bag_min_seed : int
        Minimum anchor for additional bag-order search.

    Returns
    -------
    pathlib.Path
        Published output directory.
    """
    assert isinstance(sample, str)
    assert sample
    if (
        not isinstance(min_len, int)
        or isinstance(min_len, bool)
        or not isinstance(max_len, int)
        or isinstance(max_len, bool)
        or min_len < 1
        or max_len < min_len
    ):
        raise ValueError("min_len and max_len must be integers satisfying 1 <= min_len <= max_len")
    if (
        not isinstance(ig_min_len, int)
        or isinstance(ig_min_len, bool)
        or ig_min_len < 9
        or (ig_airr is not None and ig_min_len > max_len)
    ):
        raise ValueError("ig_min_len must be at least 9 and no greater than max_len when AIRR is assayed")
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    validate_output_path(out)
    if somatic_vcf is None and (germline_candidate_vcf is not None or variant_sample is not None):
        raise ValueError("germline candidates and variant_sample require a somatic VCF")
    if somatic_vcf is not None and variant_sample is None:
        raise ValueError("somatic VCF input requires variant_sample")
    psms = load_psms(predictions, min_len, max_len, spectrum_hdf=spectrum_hdf)
    raw_n = int(psms.attrs["raw_prediction_rows"])
    rank0_n = int(psms.attrs["rank0_psms"])
    unsupported_n = int(psms.attrs["unsupported_sequence_psms"])
    low_complexity_n = int(psms.attrs["low_complexity_psms"])
    score_population_complete = bool(psms.attrs["score_population_complete"])
    prediction_identity = psms.attrs["prediction_identity"]
    prediction_identity["integrity"] = psms.attrs["prediction_integrity"]
    spectrum_hdf_identity = psms.attrs["spectrum_hdf_identity"]
    airr_search_summary: dict[str, int] | None = None
    airr_input_selection: dict[str, int] | None = None
    airr_records: list[AirrRecord] | None = None
    airr_searcher: PeptideSearcher | None = None
    airr_null_scores = _empty_airr_null_scores()
    airr_null_summary: dict[str, object] | None = None
    snapshots = ExitStack()
    scratch = ExitStack()
    try:
        ref_source, ref_identity = snapshots.enter_context(content_file_snapshot(ref_fasta))
        gtf_source, gtf_identity = snapshots.enter_context(content_file_snapshot(gtf))
        somatic_source, somatic_identity = snapshots.enter_context(content_file_snapshot(somatic_vcf))
        germline_source, germline_identity = snapshots.enter_context(content_file_snapshot(germline_candidate_vcf))
        airr_source, airr_identity = snapshots.enter_context(content_file_snapshot(ig_airr))
        assert ref_source is not None
        assert ref_identity is not None
        assert gtf_source is not None
        assert gtf_identity is not None
        request_inputs = {
            "predictions": prediction_identity,
            "spectrum_hdf": spectrum_hdf_identity,
            "ref_fasta": ref_identity,
            "gtf": gtf_identity,
            "somatic_vcf": somatic_identity,
            "germline_candidate_vcf": germline_identity,
            "ig_airr": airr_identity,
        }
        workers = n_workers or default_workers()
        implementation_identity = search_implementation_identity()
        search_request = {
            "version": RUN_CONTRACT_VERSION,
            "sample": sample,
            "inputs": request_inputs,
            "search_implementation": implementation_identity,
            "parameters": {
                "bag_min_seed": bag_min_seed,
                "ig_min_len": ig_min_len,
                "max_len": max_len,
                "min_len": min_len,
                "variant_sample": variant_sample,
                "q_cutoff": q_cutoff,
                "work_units": {
                    "reference_bases": window_size,
                    "transcript_target_cost": TARGET_UNIT_COST,
                    "variant_anchors": VARIANT_ANCHORS_PER_UNIT,
                    "same_position_variants_atomic": True,
                },
            },
        }
        request_digest = contract_digest(search_request)
        # The only intermediate a run needs on disk is the merged VCF; results go straight to `out`.
        prepared_input_root = Path(scratch.enter_context(TemporaryDirectory(prefix="kaleidoscope-inputs-")))
        with _stage("load-reference-fasta"):
            ref = {chrom: sequence.upper() for chrom, sequence in parse_fasta(ref_source).items()}
        preparation_summary: dict[str, object] | None = None
        if somatic_source is not None:
            assert somatic_identity is not None
            assert variant_sample is not None
            assert somatic_vcf is not None
            prepared_vcf = prepared_input_root / "variants.vcf"
            preparation_summary = prepare_variants(
                variant_sample,
                Path(somatic_source),
                Path(germline_source) if germline_source is not None else None,
                ref,
                prepared_vcf,
                somatic_name=Path(somatic_vcf).name,
                germline_candidate_name=(
                    Path(germline_candidate_vcf).name if germline_candidate_vcf is not None else None
                ),
                input_identities={
                    "somatic_vcf": somatic_identity,
                    "germline_candidate_vcf": germline_identity,
                    "reference_fasta": ref_identity,
                },
            )
            with _stage("prepare-and-read-variants"):
                small = read_small_variants(prepared_vcf)
        else:
            small = {}
        input_contract = {
            **request_inputs,
            "variant_preparation": preparation_summary,
        }
        with _stage("build-gtf-index"):
            gtf_idx = GtfIndex.from_file(gtf_source)
        with _stage("group-exons-by-transcript"):
            exons = exons_from_index(gtf_idx)
            validate_exons_against_reference(exons, ref)
        with _stage("build-searcher"):
            queries, query_scores, fragment_sequences, protected_residues = search_inputs(psms)
            searcher = PeptideSearcher(
                queries,
                fragment_sequences=fragment_sequences,
                protected_residues=protected_residues,
                bag_min_seed=bag_min_seed,
            )

        logger.info(
            "searching {} patterns across the genome with {} local workers",
            len(queries),
            workers,
        )
        with _stage("genomic-search"):
            provenance, realizations = map_peptides(
                ref,
                small,
                exons,
                gtf_idx,
                searcher,
                query_scores,
                sample=sample,
                window_size=window_size,
                n_workers=workers,
            )
        genomic_search_summary = asdict(searcher.summary)
        del exons, fragment_sequences, gtf_idx, protected_residues, queries, query_scores, ref, searcher
        if airr_source is not None:
            with _stage("airr-target-search"):
                logger.info("searching optional AIRR target track at source and realized length >= {}", ig_min_len)
                airr_psms = psms.loc[psms["Sequence"].str.len().ge(max(min_len, ig_min_len))]
                airr_queries, airr_scores, airr_fragments, airr_protected_residues = search_inputs(airr_psms)
                airr_searcher = PeptideSearcher(
                    airr_queries,
                    fragment_sequences=airr_fragments,
                    protected_residues=airr_protected_residues,
                    bag_min_seed=bag_min_seed,
                )
                airr_records, parsed_airr_identity, airr_input_selection = read_airr_with_selection(airr_source)
                if any(parsed_airr_identity[name] != airr_identity[name] for name in ("sha256", "size")):
                    raise RuntimeError("AIRR source changed between snapshot validation and parsing")
                airr_provenance, airr_realizations = map_airr_records(
                    airr_records,
                    airr_searcher,
                    airr_scores,
                    sample,
                    min_len=ig_min_len,
                )
                airr_search_summary = asdict(airr_searcher.summary)
                # No collapse here. Both operands arrive already collapsed, the genomic side by
                # the single parent `_RowAccumulator` in `parallel._merge` and the AIRR side by
                # `map_airr_records`, and they cannot collide because `locus_type` is part of the
                # identity and is "airr" on one side and "genome"/"transcript" on the other. On a
                # real 401,854-row provenance the call returned a frame equal to its input in
                # 8.2 s, 105x the concat it wrapped. `add_mapping_ids` still raises on a duplicate
                # identity, so the invariant stays enforced.
                provenance = pd.concat([provenance, airr_provenance], ignore_index=True)
                realizations = pd.concat([realizations, airr_realizations], ignore_index=True)

        with _stage("attach-variant-display-ids"):
            _attach_variant_display_ids(provenance, small)
        del small
        with _stage("add-mapping-ids"):
            provenance = add_mapping_ids(provenance)
        competition_psms = psms.drop(columns="ProtectedResidues")
        with _stage("build-competition-table"):
            competitions, compatible = build_competition_table(
                competition_psms,
                realizations,
            )
        del realizations
        if airr_records is not None and airr_searcher is not None:
            with _stage("airr-null-scores"):
                airr_null_scores, airr_null_summary = _build_airr_null_scores(
                    airr_records,
                    airr_searcher,
                    competition_psms,
                    competitions,
                    compatible,
                    sample,
                    min_len=ig_min_len,
                    n_workers=workers,
                )
        with _stage("calibrate-fdr"):
            psm_results = calibrate_competition_table(
                competitions,
                q_cutoff,
                score_population_complete=score_population_complete,
                airr_null_scores=airr_null_scores if airr_records is not None else None,
                airr_null_replicates=(
                    int(airr_null_summary["replicates_searched"]) if airr_null_summary is not None else 0
                ),
            )
        with _stage("build-psm-mapping-links"):
            psm_mappings = build_psm_mapping_links(compatible, provenance)
        del compatible
        with _stage("annotate-psm-locations"):
            psm_results = annotate_psm_locations(psm_results, psm_mappings, provenance)
        psm_results.insert(0, "sample", sample)
        psm_results = cast_psm_result_schema(psm_results)

        summary = mapping_summary(
            psm_results,
            raw_n=raw_n,
            rank0_n=rank0_n,
            q_cutoff=q_cutoff,
        )
        summary.loc[len(summary)] = ("unsupported_sequence_psms", unsupported_n, q_cutoff)
        summary.loc[len(summary)] = ("low_complexity_psms", low_complexity_n, q_cutoff)
        summary = pd.concat(
            [
                summary,
                mapping_location_summary(psm_results, psm_mappings, provenance, q_cutoff),
            ],
            ignore_index=True,
        )
        search_contract: dict[str, str | int] = {
            "source_sequence_search": "exact after I/L canonicalization",
            "fragment_sequence_search": "exact spectrum-selected realization before bag seed gating",
            "mass_equivalent_search": "at most one substitution across the full peptide",
            "mass_equivalent_substitution_budget": 1,
            "bag_order_search": "threshold controlled",
            "bag_min_seed": bag_min_seed,
            "min_len": min_len,
            "ig_min_len": ig_min_len,
            "max_len": max_len,
        }
        summary = _append_search_metrics(summary, genomic_search_summary, bag_min_seed)
        if airr_input_selection is not None and airr_search_summary is not None:
            settings = summary.loc[0, ["q_cutoff"]].to_dict()
            airr_metrics = {
                **{f"airr_input_{name}": value for name, value in airr_input_selection.items()},
                **{f"airr_search_{name}": value for name, value in airr_search_summary.items()},
            }
            if airr_null_summary is not None:
                airr_metrics.update(airr_null_summary_metrics(airr_null_summary))
            summary = pd.concat(
                [
                    summary,
                    pd.DataFrame(
                        [{"metric": metric, "count": value, **settings} for metric, value in airr_metrics.items()]
                    ),
                ],
                ignore_index=True,
            )
        search_summary: dict[str, object] = {
            "genomic": genomic_search_summary,
            "airr": airr_search_summary,
            "airr_input_selection": airr_input_selection,
            "airr_null": airr_null_summary,
        }
        contract = _result_contract(
            sample,
            input_contract,
            search_contract,
            search_summary,
            q_cutoff,
            request_digest=request_digest,
            search_implementation=implementation_identity,
            score_population_complete=score_population_complete,
            workers=workers,
            window_size=window_size,
        )
        with _stage("write-result"):
            snapshots.close()
            _write_run_result(
                out,
                psm_results=psm_results,
                psm_mappings=psm_mappings,
                provenance=provenance,
                airr_null_scores=airr_null_scores,
                summary=summary,
                contract=contract,
            )
        logger.info(
            "wrote {} spectrum competitions ({} accepted) and {} target mappings to {}",
            len(psm_results),
            int(psm_results["accepted"].sum()),
            len(provenance),
            out,
        )
        return out
    finally:
        try:
            snapshots.close()
        finally:
            scratch.close()


@app.command("run")
def run_cmd(  # noqa: PLR0913
    sample: str = typer.Option(..., help="stable sample label written to mapping outputs"),
    predictions: str = typer.Option(..., help="AlphaNovo prediction CSV"),
    spectrum_hdf: str = typer.Option(
        ...,
        help="source spectrum HDF for in-run prediction completeness certification",
    ),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    somatic_vcf: str | None = typer.Option(None, help="optional curated somatic VCF"),
    germline_candidate_vcf: str | None = typer.Option(
        None,
        help="optional tumor-only VCF for conservative germline-candidate selection",
    ),
    variant_sample: str | None = typer.Option(
        None,
        help="variant-source sample identity encoded by VCF names and headers",
    ),
    ig_airr: str | None = typer.Option(None, help="optional sample AIRR TSV for IG assignment"),
    ig_min_len: int = typer.Option(9, min=9, help="minimum AIRR source and realized target/null length"),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(
        WINDOW_SIZE_DEFAULT,
        min=1,
        help="genomic bases per canonical work unit",
    ),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
    bag_min_seed: int = typer.Option(
        6,
        min=3,
        help=(
            "minimum exact anchor for extra bag-order search; source and selected-fragment exact searches are retained"
        ),
    ),
) -> None:
    run_pipeline(
        predictions,
        ref_fasta,
        gtf,
        out_dir,
        sample=sample,
        spectrum_hdf=spectrum_hdf,
        somatic_vcf=somatic_vcf,
        germline_candidate_vcf=germline_candidate_vcf,
        variant_sample=variant_sample,
        ig_airr=ig_airr,
        ig_min_len=ig_min_len,
        min_len=min_len,
        max_len=max_len,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
        bag_min_seed=bag_min_seed,
    )


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
