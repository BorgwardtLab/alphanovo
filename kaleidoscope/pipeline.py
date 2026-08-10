"""The Kaleidoscope proteogenomic mapping pipeline for a single mass-spectrometry sample.

One run takes the de novo peptide predictions for a single sample and asks where in that sample's
genome each predicted peptide could have come from, then reports which of those answers survive
statistical control. Everything lands in one immutable output directory whose Parquet files embed
the identity of every input the run read, so a published result names the inputs and the code that
produced it.

``run_pipeline`` executes these stages in order:

1. Validate the arguments, then load one certified top-ranked prediction per spectrum
   (``load_psms``, :mod:`kaleidoscope.prediction_validation`).
2. Pin every input file to one open, unchanged inode and hash the resulting request into the
   digest published with the results (:mod:`kaleidoscope.run_contract`).
3. Read the reference genome, and merge any supplied VCFs into the per-sample variant set the
   search walks (:mod:`kaleidoscope.variant_preparation`, :mod:`kaleidoscope.variants`).
4. Search that genome: index the GTF (:mod:`kaleidoscope.annotate`), group its exons by
   transcript (:mod:`kaleidoscope.transcriptome`), build the peptide matcher
   (:mod:`kaleidoscope.search`) and run it over the genome, transcript and variant tracks in
   parallel (:mod:`kaleidoscope.parallel`).
5. Optionally search the sample's antibody repertoire as a second target track
   (:mod:`kaleidoscope.ig`).
6. Reduce the per-locus matches to one row per spectrum, where target and decoy explanations
   compete for that row (:mod:`kaleidoscope.competition`).
7. Estimate false-discovery rates, refusing to publish q-values the data cannot support
   (:mod:`kaleidoscope.fdr`).
8. Build the published tables and write them (:mod:`kaleidoscope.deliverables`,
   :mod:`kaleidoscope.reporting`, ``_write_run_result``).

``airr_null_scores.parquet`` is named for the null repertoire but holds none of its sequences. Each
row is one hit of one shuffled repertoire on one spectrum, and the pair ``(null_replicate,
spec_idx)`` is the whole observation; the row's ``Sequence`` and ``Score`` are copied from that
spectrum's own de novo prediction. Plotting ``Score`` from that file plots the target score
distribution.

Domain terms are defined by the module that owns them: spectrum, PSM, target and decoy in
:mod:`kaleidoscope.competition`; the genomic category vocabulary in
:mod:`kaleidoscope.annotate`; FDR, q-value and PEP in :mod:`kaleidoscope.fdr`; anchors and bags
in :mod:`kaleidoscope.search`; AIRR repertoires in :mod:`kaleidoscope.ig`.
"""

import json
import multiprocessing as mp
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import pandas as pd
from loguru import logger

from alphanovo.utils.data import canonicalize_predictions
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import parse_modified_peptide
from alphanovo.utils.prediction_provenance import canonical_json_digest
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
from kaleidoscope.complexity import COMPOSITION_ENTROPY_MIN, TOP_RESIDUE_FRACTION_MAX, is_low_complexity
from kaleidoscope.deliverables import add_mapping_ids, annotate_psm_locations, build_psm_mapping_links
from kaleidoscope.ig import (
    AirrRecord,
    airr_null_realizations,
    build_airr_null_plan,
    map_airr_records,
    read_airr_with_selection,
)
from kaleidoscope.parallel import default_workers, map_peptides, search_implementation_identity
from kaleidoscope.prediction_validation import certify_prediction_population, validate_prediction_provenance
from kaleidoscope.reporting import (
    category_public_personal,
    category_summary,
    mapping_location_summary,
    mapping_summary,
    peptide_candidates,
)
from kaleidoscope.result_io import RUN_CONTRACT_KEY, publish_output_directory, validate_output_path, write_parquet
from kaleidoscope.run_contract import (
    RUN_CSV_FILES,
    RUN_RESULT_FILES,
    artifact_identity,
    build_search_request,
    content_file_snapshot,
    is_safe_sample_id,
)
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import exons_from_index, validate_exons_against_reference
from kaleidoscope.variant_preparation import prepare_variants
from kaleidoscope.variants import SmallVariant, read_small_variants
from kaleidoscope.work_units import WINDOW_SIZE_DEFAULT


@contextmanager
def _stage(name: str) -> Iterator[None]:
    """Log how long one pipeline stage took.

    Post-search stages are single-threaded and cost several times the parallel search they
    follow. Without per-stage timing a slow run looks like a stuck one, and there is no way to
    tell which stage regressed.

    Parameters
    ----------
    name : str
        Stage label written to the log.
    """
    assert name
    started = monotonic()
    yield
    logger.info("stage {} finished in {:.1f} s", name, monotonic() - started)


def _read_prediction_rows(source: str) -> pd.DataFrame:
    columns = pd.read_csv(source, nrows=0).columns
    required = ("spec_idx", "peptide_prediction_detokenized_unmodified", "score")
    missing = set(required) - set(columns)
    if missing:
        raise ValueError(f"predictions CSV is missing required columns: {sorted(missing)}")
    optional = (
        "beam_rank",
        "source_beam_rank",
        "peptide_prediction_detokenized",
        "sequence_with_bags",
        "fragment_resolved_sequence",
        "score_population_complete",
    )
    usecols = [*required, *(column for column in optional if column in columns)]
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


def _source_beam_rank(raw: pd.DataFrame) -> int | None:
    """Return the one source rank carried by a split prediction artifact."""
    if "source_beam_rank" not in raw:
        return None
    numeric = pd.to_numeric(raw["source_beam_rank"], errors="raise")
    values = numeric.to_numpy(dtype=float)
    int64 = np.iinfo(np.int64)
    if (
        len(values) == 0
        or not np.isfinite(values).all()
        or not np.equal(values, np.floor(values)).all()
        or (numeric < 0).any()
        or (numeric > int64.max).any()
    ):
        raise ValueError("source_beam_rank must contain one non-negative int64 value")
    ranks = numeric.astype(np.int64).unique()
    if len(ranks) != 1:
        raise ValueError("a prediction artifact must carry exactly one source_beam_rank")
    raw["source_beam_rank"] = numeric.astype(np.int64)
    return int(ranks[0])


def _screen_sequences(rank_zero: pd.DataFrame, min_len: int, max_len: int) -> tuple[pd.DataFrame, int, int]:
    """Normalize peptide sequences and drop those the search cannot use.

    Screens on residue alphabet, length bounds, and complexity. Screened rows stay in the
    completeness evidence because certification already ran on the full population. The survivors
    are what :mod:`kaleidoscope.reporting` publishes as ``length_valid_psms``, a name that covers
    one of the three screens; the two rejected counts are published beside it so the arithmetic
    reconciles.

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
            "excluded {} rank-zero predictions that are a pure {:.0%} homopolymer or fall below "
            "{} bits of composition entropy",
            low_complexity_n,
            TOP_RESIDUE_FRACTION_MAX,
            COMPOSITION_ENTROPY_MIN,
        )
    assert low_complexity_n <= len(rank_zero), "the screen cannot exclude more rows than it saw"
    return rank_zero.loc[~repetitive].copy(), unsupported_n, low_complexity_n


def _format_psm_sequences(rank_zero: pd.DataFrame, min_len: int, max_len: int) -> tuple[pd.DataFrame, int, int]:
    """Return searchable PSM columns plus the two screen counts the summary publishes."""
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
    psms = rank_zero[["spec_idx", "Sequence", "FragmentSequence", "Pattern", "ProtectedResidues", "Score"]].reset_index(
        drop=True
    )
    return psms, unsupported_n, low_complexity_n


_POPULATION_COMPLETE_MARKERS = {"true": True, "1": True, "false": False, "0": False}


def _declared_score_population_complete(raw: pd.DataFrame) -> bool:
    """Read the inference job's own completeness declaration from the prediction CSV.

    A complete score population means the CSV holds a score for every spectrum that was measured.
    That is what lets the AIRR empirical null be read as a null rather than as a lower bound, so an
    incomplete population is refused rather than calibrated. Two independent pieces of evidence
    exist. :func:`certify_prediction_population` checks completeness directly, by requiring a
    rank-zero prediction for every ``spec_idx`` in the paired source spectrum HDF, and raises when
    that fails. The optional ``score_population_complete`` CSV column is the upstream inference
    job's separate claim about its own output, and it can only veto, never vouch: an absent column
    leaves the HDF certification as the sole evidence, while a ``false`` on any row makes
    :func:`kaleidoscope.competition.calibrate_competition_table` publish no Q-values at all.

    The three certified prediction CSVs under ``outputs/kaleidoscope_audit/`` carry this column as a
    boolean that is ``True`` on every one of their 172,527 rows, so reading it changes no published
    number for them.

    Parameters
    ----------
    raw : pandas.DataFrame
        Prediction rows as parsed from the CSV.

    Returns
    -------
    bool
        Whether the input is declared to hold the complete eligible score population.
    """
    if "score_population_complete" not in raw:
        return True
    markers = raw["score_population_complete"].astype(str).str.strip().str.lower()
    unrecognized = sorted(set(markers) - set(_POPULATION_COMPLETE_MARKERS))
    if unrecognized:
        raise ValueError(f"score_population_complete must be boolean; got {unrecognized}")
    return bool(markers.map(_POPULATION_COMPLETE_MARKERS).all())


@dataclass(frozen=True, slots=True)
class LoadedPsms:
    """One sample's searchable predictions and everything the run learned while loading them.

    Every later stage reads these fields by name. They are separate attributes rather than
    ``DataFrame.attrs`` entries because ``attrs`` survives no pandas operation reliably, so a
    reindex or a copy anywhere downstream would silently drop a published count.

    Attributes
    ----------
    psms : pandas.DataFrame
        Canonical rank-zero PSM candidates, one row per searchable spectrum.
    raw_prediction_rows : int
        Rows in the prediction CSV, before rank-zero selection.
    rank0_psms : int
        Rank-zero rows, before the sequence screens.
    unsupported_sequence_psms : int
        Rank-zero rows dropped for residues the search cannot represent.
    low_complexity_psms : int
        Rank-zero rows dropped by the composition screen.
    score_population_complete : bool
        Whether the CSV declares itself to hold the complete eligible score population.
    prediction_identity : dict[str, object]
        Content identity of the prediction CSV, including the ``generation`` provenance that binds
        it to the checkpoint and configuration that produced it.
    prediction_integrity : dict[str, object]
        Evidence from certifying the predictions against the source spectrum population.
    spectrum_hdf_identity : dict[str, object]
        Content identity of the paired source spectrum HDF.
    """

    psms: pd.DataFrame
    raw_prediction_rows: int
    rank0_psms: int
    unsupported_sequence_psms: int
    low_complexity_psms: int
    score_population_complete: bool
    prediction_identity: dict[str, object]
    prediction_integrity: dict[str, object]
    spectrum_hdf_identity: dict[str, object]


def load_psms(
    path: str,
    min_len: int,
    max_len: int,
    spectrum_hdf: str,
) -> LoadedPsms:
    """Load one certified rank-zero, length-eligible prediction per spectrum.

    Raw AlphaNovo scores are kept unclipped. The CSV is parsed through one snapshot-bound
    descriptor, so the digest published with the results is the digest of the bytes that were
    read. Completeness of the score population is certified against the paired spectrum HDF and
    vetoed by the CSV's own marker column; see :func:`_declared_score_population_complete`.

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
    LoadedPsms
        Searchable predictions, the counts the summary publishes, and the input identities.
    """
    with content_file_snapshot(path) as (source, prediction_identity):
        assert source is not None
        assert prediction_identity is not None
        raw = _read_prediction_rows(source)
    _validate_rank_zero_rows(raw)
    spectrum_hdf_identity, prediction_integrity = certify_prediction_population(raw, path, spectrum_hdf)
    generation = validate_prediction_provenance(
        Path(path),
        prediction_identity,
        spectrum_hdf_identity,
    )
    source_beam_rank = _source_beam_rank(raw)
    derivation = generation.get("derivation")
    if source_beam_rank is None:
        if derivation is not None:
            raise ValueError("split prediction provenance requires a source_beam_rank CSV column")
    elif not isinstance(derivation, Mapping) or derivation.get("source_beam_rank") != source_beam_rank:
        raise ValueError("prediction source_beam_rank does not match its split provenance")
    prediction_identity["generation"] = generation
    rank_zero = canonicalize_predictions(raw, beam_zero_only=True)
    psms, unsupported_n, low_complexity_n = _format_psm_sequences(rank_zero, min_len, max_len)
    return LoadedPsms(
        psms=psms,
        raw_prediction_rows=len(raw),
        rank0_psms=len(rank_zero),
        unsupported_sequence_psms=unsupported_n,
        low_complexity_psms=low_complexity_n,
        score_population_complete=_declared_score_population_complete(raw),
        prediction_identity=prediction_identity,
        prediction_integrity=prediction_integrity,
        spectrum_hdf_identity=spectrum_hdf_identity,
    )


def search_inputs(
    psms: pd.DataFrame,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[tuple[str, str], float],
    dict[tuple[str, str], tuple[str, ...]],
]:
    """Build lossless source, score, and fragment matcher inputs."""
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
    query_scores: dict[tuple[str, str], float] = pair_scores.to_dict()
    return queries, query_scores, fragment_sequences


def _empty_airr_null_scores() -> pd.DataFrame:
    return pd.DataFrame({column: pd.Series(dtype=dtype) for column, dtype in AIRR_NULL_SCORE_DTYPES.items()})


# Read-only state shared with the AIRR null fork pool. Set before the pool exists so children
# inherit the plan and the automaton by copy-on-write instead of through a pipe.
_AIRR_NULL_STATE: dict[str, object] = {}


def _airr_null_replicates(bounds: tuple[int, int]) -> tuple[list[tuple[int, object, object, float]], dict[int, int]]:
    """Search one contiguous block of null replicates.

    Each replicate is seeded from ``AIRR_NULL_SEED`` and its own index, so its result depends
    only on that index. Blocks are independent and the parent can merge them in any order.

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
        # A null candidate matches a spectrum by equalling its de novo call and inherits that
        # spectrum's score, so the matched row carries the prediction's sequence and score, never
        # the shuffled sequence's. The null evidence in a row is the hit itself.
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
    # A spectrum is null-eligible when a null-repertoire match on it would have produced an
    # AIRR-pool target in a real run. `_competition_row` (competition.py) blocks two shapes:
    # decoy evidence makes it a `target_decoy_collision`, a no-call in both pools, and a CDS
    # target routes it to the genomic pool because CDS wins over AIRR there. A spectrum whose
    # only genomic target is non-CDS is not blocked, since adding an AIRR target does route it
    # to the airr pool. 657 of 20,670 published AIRR targets have that shape, and blocking them
    # would deny the null a chance the real repertoire had and under-report FDR.
    blocked_spec_idx = set(
        compatible.loc[
            compatible["is_decoy"] | (~compatible["is_decoy"] & compatible["category"].eq("CDS")),
            "spec_idx",
        ]
    )
    # Paired check: the block rule comes from `compatible`, the outcome it predicts is in
    # `competitions`. A blocked spectrum that is a real AIRR target means the two have drifted.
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
    # One thousand independent replicate searches were the last serial stage and once dominated
    # plasma wall time. Each replicate is a pure function of its index, so blocks parallelize
    # with identical output: measured over 17 plasma samples on 28 workers, this stage runs in
    # 30-64 s of a 3.9 minute sample.
    workers = max(1, min(n_workers, AIRR_NULL_REPLICATES))
    span = -(-AIRR_NULL_REPLICATES // workers)
    bounds = [(start, min(start + span, AIRR_NULL_REPLICATES)) for start in range(0, AIRR_NULL_REPLICATES, span)]
    matches_by_length: dict[int, int] = {}
    rows: list[tuple[int, object, object, float]] = []

    def consume(block: tuple[list[tuple[int, object, object, float]], dict[int, int]]) -> None:
        """Fold one finished block into the totals so the block itself can be freed."""
        block_rows, block_counts = block
        rows.extend(block_rows)
        for length, count in block_counts.items():
            matches_by_length[length] = matches_by_length.get(length, 0) + count

    _AIRR_NULL_STATE.update(plan=null_plan, searcher=searcher, eligible=eligible_psms, min_len=min_len)
    try:
        if workers == 1:
            for pair in bounds:
                consume(_airr_null_replicates(pair))
        else:
            # Unordered: the merged rows are sorted below on (null_replicate, spec_idx), a pair
            # that is unique across blocks, so arrival order cannot reach the published table.
            with mp.get_context("fork").Pool(workers) as pool:
                for block in pool.imap_unordered(_airr_null_replicates, bounds):
                    consume(block)
    finally:
        _AIRR_NULL_STATE.clear()
    logger.info(
        "AIRR null: {} fixed replicates across {} workers; tested-length matches {}",
        AIRR_NULL_REPLICATES,
        workers,
        {length: matches_by_length.get(length, 0) for length in tested_lengths},
    )

    if rows:
        # `Sequence` and `Score` are the matched spectrum's own de novo prediction, not the null's;
        # see the note on AIRR_NULL_SCORE_DTYPES in competition.py.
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


def _append_metrics(summary: pd.DataFrame, metrics: Mapping[str, object]) -> pd.DataFrame:
    """Append one metric row per entry to the mapping summary.

    Parameters
    ----------
    summary : pandas.DataFrame
        Mapping summary. Its first row carries the run settings every metric row repeats.
    metrics : Mapping[str, object]
        Metric name to value, appended in iteration order.

    Returns
    -------
    pandas.DataFrame
        New summary with one appended row per metric.
    """
    settings = summary.loc[0, ["q_cutoff"]].to_dict()
    rows = [{"metric": metric, "count": value, **settings} for metric, value in metrics.items()]
    return pd.concat([summary, pd.DataFrame(rows)], ignore_index=True)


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
    """Publish one complete, immutable per-sample result."""
    with publish_output_directory(out) as staged:
        csv_outputs = {
            "peptide_candidates.csv": peptide_candidates(psm_results),
            "mapping_summary.csv": summary,
            "category_split.csv": category_public_personal(psm_results),
            "category_summary.csv": category_summary(psm_results, psm_mappings, provenance),
        }
        assert set(csv_outputs) == set(RUN_CSV_FILES), "every published CSV must be hashed"
        for filename, table in csv_outputs.items():
            table.to_csv(staged / filename, index=False)
        published_contract = {
            **contract,
            "csv_artifacts": {filename: artifact_identity(staged / filename) for filename in RUN_CSV_FILES},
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
    return out


def _validate_run_arguments(  # noqa: PLR0913
    sample: str,
    min_len: int,
    max_len: int,
    ig_min_len: int,
    ig_airr: str | None,
    out_dir: str,
    somatic_vcf: str | None,
    germline_candidate_vcf: str | None,
    variant_sample: str | None,
) -> Path:
    """Reject an unrunnable argument set and settle where the result will be written.

    A separate first step so that every rejection happens before the run opens an input
    snapshot, creates scratch space, or touches the previous result in ``out_dir``. Creating the
    parent of ``out_dir`` is the only side effect.

    Parameters
    ----------
    sample : str
        Stable mass-spectrometry sample label.
    min_len, max_len : int
        Inclusive source peptide length bounds for the genomic search.
    ig_min_len : int
        Minimum AIRR source and realized target/null sequence length.
    ig_airr : str or None
        Optional AIRR TSV. When it is given, ``ig_min_len`` must fit within ``max_len``.
    out_dir : str
        Final immutable result directory.
    somatic_vcf, germline_candidate_vcf, variant_sample : str or None
        Optional variant inputs and the variant-source sample identity.

    Returns
    -------
    pathlib.Path
        Validated output directory.

    Raises
    ------
    ValueError
        If a sample label, a length bound, the output path, or the variant argument set is
        unusable.
    """
    if not is_safe_sample_id(sample):
        raise ValueError(f"sample must carry no whitespace, path component or leading '=+-@': {sample!r}")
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
    if somatic_vcf is not None:
        if not isinstance(variant_sample, str) or not variant_sample.strip():
            raise ValueError("somatic VCF input requires a non-empty variant_sample")
        if not is_safe_sample_id(variant_sample):
            raise ValueError(
                f"variant_sample must carry no whitespace, path component or leading '=+-@': {variant_sample!r}"
            )
    return out


def _load_reference_and_variants(  # noqa: PLR0913
    ref_source: str,
    *,
    somatic_source: str | None,
    germline_source: str | None,
    somatic_vcf: str | None,
    germline_candidate_vcf: str | None,
    variant_sample: str | None,
    ref_identity: dict[str, object],
    somatic_identity: dict[str, object] | None,
    germline_identity: dict[str, object] | None,
    prepared_input_root: Path,
) -> tuple[dict[str, str], dict[str, list[SmallVariant]], dict[str, object] | None]:
    """Read the reference genome and the sample's small variants the search will walk.

    A separate step because it is where the run's two largest inputs are turned into the two
    in-memory structures every later stage reads, and because variant preparation is only
    meaningful once the reference it is normalized against exists.

    Parameters
    ----------
    ref_source : str
        Snapshot-bound reference FASTA path.
    somatic_source, germline_source : str or None
        Snapshot-bound VCF paths, or ``None`` when that VCF was not supplied.
    somatic_vcf, germline_candidate_vcf : str or None
        Original VCF paths; only their filenames are recorded in the preparation summary.
    variant_sample : str or None
        Variant-source sample identity the VCFs must carry.
    ref_identity : dict[str, object]
        Content identity of the reference FASTA.
    somatic_identity, germline_identity : dict[str, object] or None
        Content identity of each supplied VCF.
    prepared_input_root : Path
        Run scratch directory that receives the merged VCF.

    Returns
    -------
    tuple[dict[str, str], dict[str, list[SmallVariant]], dict[str, object] or None]
        Chromosome sequences, small variants keyed by chromosome, and the variant-preparation
        summary, which is ``None`` when no somatic VCF was supplied.
    """
    with _stage("load-reference-fasta"):
        # Ensembl FASTA is soft-masked (lowercase repeats) -> uppercase so repeats translate
        # normally. Uppercasing into a second dict holds both copies at once and doubles a
        # 3.1 GB genome; rebinding existing keys does not resize the dict.
        ref = parse_fasta(ref_source)
        for chrom in ref:
            ref[chrom] = ref[chrom].upper()
    if somatic_source is None:
        return ref, {}, None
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
        germline_candidate_name=(Path(germline_candidate_vcf).name if germline_candidate_vcf is not None else None),
        input_identities={
            "somatic_vcf": somatic_identity,
            "germline_candidate_vcf": germline_identity,
            "reference_fasta": ref_identity,
        },
    )
    with _stage("prepare-and-read-variants"):
        small = read_small_variants(prepared_vcf)
    return ref, small, preparation_summary


def _run_genomic_search(  # noqa: PLR0913
    psms: pd.DataFrame,
    ref: dict[str, str],
    small: dict[str, list[SmallVariant]],
    gtf_source: str,
    *,
    sample: str,
    bag_min_seed: int,
    window_size: int,
    workers: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Search the reference genome, its transcripts and its variant paths for every prediction.

    A separate step because it owns every large intermediate the search needs and nothing else
    does: the GTF index, the exon table, the matcher and its query tables. They die with this
    frame instead of surviving in the caller's, which is what keeps the parent process at the
    peak :mod:`kaleidoscope.parallel` sizes the search was budgeted against.

    Parameters
    ----------
    psms : pandas.DataFrame
        Searchable predictions, one row per spectrum.
    ref : dict[str, str]
        Uppercase chromosome sequences.
    small : dict[str, list[SmallVariant]]
        Small variants keyed by chromosome.
    gtf_source : str
        Snapshot-bound annotation GTF path.
    sample : str
        Stable mass-spectrometry sample label.
    bag_min_seed : int
        Minimum exact anchor for the extra bag-order search.
    window_size : int
        Genomic bases per parallel work unit.
    workers : int
        Worker process count.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame, dict[str, int]]
        Provenance rows, realization rows, and the matcher's pattern-classification counts.
    """
    with _stage("build-gtf-index"):
        gtf_idx = GtfIndex.from_file(gtf_source)
    with _stage("group-exons-by-transcript"):
        exons = exons_from_index(gtf_idx)
        validate_exons_against_reference(exons, ref)
    with _stage("build-searcher"):
        queries, query_scores, fragment_sequences = search_inputs(psms)
        searcher = PeptideSearcher(
            queries,
            fragment_sequences=fragment_sequences,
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
    return provenance, realizations, asdict(searcher.summary)


@dataclass(frozen=True)
class _AirrTrack:
    """What the optional AIRR target track contributes to the rest of the run.

    The four fields are produced together by one search and are read at four later points. They
    travel as one object so that "the AIRR track ran" is a single condition rather than four
    independent ``is not None`` tests that could disagree.

    Attributes
    ----------
    records : list[AirrRecord]
        Selected AIRR rows, reused to build the composition-preserving null.
    searcher : PeptideSearcher
        Matcher over the AIRR-eligible predictions, reused by the null search.
    input_selection : dict[str, int]
        Row counts describing which AIRR rows were selected; published as summary metrics.
    search_summary : dict[str, int]
        Pattern-classification counts from ``searcher``; published as summary metrics.
    """

    records: list[AirrRecord]
    searcher: PeptideSearcher
    input_selection: dict[str, int]
    search_summary: dict[str, int]


def _run_airr_search(  # noqa: PLR0913
    psms: pd.DataFrame,
    airr_source: str,
    airr_identity: dict[str, object],
    *,
    sample: str,
    min_len: int,
    ig_min_len: int,
    bag_min_seed: int,
) -> tuple[_AirrTrack, pd.DataFrame, pd.DataFrame]:
    """Search the sample's antibody repertoire as a second, optional target track.

    A separate step because the whole track is conditional on an AIRR file being supplied, and
    because it builds its own matcher over a longer-peptide subset of the predictions: the
    genomic matcher cannot be reused.

    Parameters
    ----------
    psms : pandas.DataFrame
        Searchable predictions, one row per spectrum.
    airr_source : str
        Snapshot-bound AIRR TSV path.
    airr_identity : dict[str, object]
        Content identity recorded when the AIRR snapshot was taken.
    sample : str
        Stable mass-spectrometry sample label.
    min_len, ig_min_len : int
        Genomic and AIRR minimum lengths; the longer of the two selects the predictions.
    bag_min_seed : int
        Minimum exact anchor for the extra bag-order search.

    Returns
    -------
    tuple[_AirrTrack, pandas.DataFrame, pandas.DataFrame]
        The track, plus its provenance and realization rows for the caller to merge.

    Raises
    ------
    RuntimeError
        If the AIRR file changed between snapshot validation and parsing.
    """
    with _stage("airr-target-search"):
        logger.info("searching optional AIRR target track at source and realized length >= {}", ig_min_len)
        airr_psms = psms.loc[psms["Sequence"].str.len().ge(max(min_len, ig_min_len))]
        airr_queries, airr_scores, airr_fragments = search_inputs(airr_psms)
        airr_searcher = PeptideSearcher(
            airr_queries,
            fragment_sequences=airr_fragments,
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
        track = _AirrTrack(
            records=airr_records,
            searcher=airr_searcher,
            input_selection=airr_input_selection,
            search_summary=asdict(airr_searcher.summary),
        )
    return track, airr_provenance, airr_realizations


def _append_airr_metrics(
    summary: pd.DataFrame,
    airr_track: _AirrTrack,
    airr_null_summary: dict[str, object] | None,
) -> pd.DataFrame:
    """Append the AIRR track's selection, search and null metrics to the mapping summary.

    A separate step because these rows exist only when the optional track ran, and because their
    names are prefixed so they cannot collide with the genomic metrics already in the summary.

    Parameters
    ----------
    summary : pandas.DataFrame
        Mapping summary to extend.
    airr_track : _AirrTrack
        The track that ran.
    airr_null_summary : dict[str, object] or None
        Null-search diagnostics, or ``None`` when no null was searched.

    Returns
    -------
    pandas.DataFrame
        New summary with the AIRR metric rows appended.
    """
    airr_metrics: dict[str, object] = {
        **{f"airr_input_{name}": value for name, value in airr_track.input_selection.items()},
        **{f"airr_search_{name}": value for name, value in airr_track.search_summary.items()},
    }
    if airr_null_summary is not None:
        airr_metrics.update(airr_null_summary_metrics(airr_null_summary))
    return _append_metrics(summary, airr_metrics)


def run_pipeline(  # noqa: PLR0913, PLR0915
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

    Genomic competitions use the CDS-anchored mixture null. AIRR targets use repeated
    composition-preserving repertoire nulls. Each ``spec_idx`` contributes at most one row to
    one calibration pool; unresolved realization sets stay composite and target/decoy
    collisions are rejected.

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
        Stable mass-spectrometry sample label. It names the result directory and is published
        into CSV cells, so whitespace, path components and a leading ``=``, ``+``, ``-`` or ``@``
        are rejected.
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
        Minimum AIRR source and realized target/null sequence length. Below nine is rejected
        because shorter repertoire matches are composition-dominated under the cohort null.
    min_len, max_len : int
        Source peptide length bounds for genomic search.
    q_cutoff : float
        Inclusive spectrum-level Q-value cutoff.
    window_size : int
        Genomic bases per parallel work unit.
    n_workers : int | None
        Worker count; ``None`` uses the scheduler or local CPU count.
    bag_min_seed : int
        Minimum exact anchor for the extra bag-order search. Defaults to 6, the production
        setting; 3 is the matcher's widest setting and buys bag coverage with search time.

    Returns
    -------
    pathlib.Path
        Published output directory.
    """
    out = _validate_run_arguments(
        sample,
        min_len,
        max_len,
        ig_min_len,
        ig_airr,
        out_dir,
        somatic_vcf,
        germline_candidate_vcf,
        variant_sample,
    )
    loaded = load_psms(predictions, min_len, max_len, spectrum_hdf=spectrum_hdf)
    psms = loaded.psms
    airr_track: _AirrTrack | None = None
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
            "predictions": {**loaded.prediction_identity, "integrity": loaded.prediction_integrity},
            "spectrum_hdf": loaded.spectrum_hdf_identity,
            "ref_fasta": ref_identity,
            "gtf": gtf_identity,
            "somatic_vcf": somatic_identity,
            "germline_candidate_vcf": germline_identity,
            "ig_airr": airr_identity,
        }
        workers = n_workers or default_workers()
        implementation_identity = search_implementation_identity()
        request_digest = canonical_json_digest(
            build_search_request(
                sample,
                request_inputs,
                implementation_identity,
                bag_min_seed,
                ig_min_len,
                min_len,
                max_len,
                variant_sample,
                q_cutoff,
                window_size,
            )
        )
        # The only intermediate a run needs on disk is the merged VCF; results go straight to `out`.
        prepared_input_root = Path(scratch.enter_context(TemporaryDirectory(prefix="kaleidoscope-inputs-")))
        ref, small, preparation_summary = _load_reference_and_variants(
            ref_source,
            somatic_source=somatic_source,
            germline_source=germline_source,
            somatic_vcf=somatic_vcf,
            germline_candidate_vcf=germline_candidate_vcf,
            variant_sample=variant_sample,
            ref_identity=ref_identity,
            somatic_identity=somatic_identity,
            germline_identity=germline_identity,
            prepared_input_root=prepared_input_root,
        )
        input_contract = {
            **request_inputs,
            "variant_preparation": preparation_summary,
        }
        provenance, realizations, genomic_search_summary = _run_genomic_search(
            psms,
            ref,
            small,
            gtf_source,
            sample=sample,
            bag_min_seed=bag_min_seed,
            window_size=window_size,
            workers=workers,
        )
        # `map_peptides` releases its own worker state before returning, so this frame is the
        # last holder of the reference genome.
        del ref
        if airr_source is not None:
            assert airr_identity is not None
            airr_track, airr_provenance, airr_realizations = _run_airr_search(
                psms,
                airr_source,
                airr_identity,
                sample=sample,
                min_len=min_len,
                ig_min_len=ig_min_len,
                bag_min_seed=bag_min_seed,
            )
            # No collapse here. Both sides arrive collapsed (genomic from the single parent
            # `_RowAccumulator` in `parallel._merge`, AIRR from `map_airr_records`) and cannot
            # collide, since `locus_type` is part of the identity: "airr" against
            # "genome"/"transcript". A collapse on a real 401,854-row provenance returned its
            # own input in 8.2 s, 105x the concat. `add_mapping_ids` still raises on duplicates.
            provenance = pd.concat([provenance, airr_provenance], ignore_index=True)
            realizations = pd.concat([realizations, airr_realizations], ignore_index=True)

        with _stage("attach-variant-display-ids"):
            _attach_variant_display_ids(provenance, small)
        del small
        with _stage("add-mapping-ids"):
            provenance = add_mapping_ids(provenance)
        with _stage("build-competition-table"):
            competitions, compatible = build_competition_table(
                psms,
                realizations,
            )
        del realizations
        if airr_track is not None:
            with _stage("airr-null-scores"):
                airr_null_scores, airr_null_summary = _build_airr_null_scores(
                    airr_track.records,
                    airr_track.searcher,
                    psms,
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
                score_population_complete=loaded.score_population_complete,
                airr_null_scores=airr_null_scores if airr_track is not None else None,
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
            raw_n=loaded.raw_prediction_rows,
            rank0_n=loaded.rank0_psms,
            q_cutoff=q_cutoff,
        )
        summary.loc[len(summary)] = ("unsupported_sequence_psms", loaded.unsupported_sequence_psms, q_cutoff)
        summary.loc[len(summary)] = ("low_complexity_psms", loaded.low_complexity_psms, q_cutoff)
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
        summary = _append_metrics(summary, {"bag_min_seed": bag_min_seed, **genomic_search_summary})
        if airr_track is not None:
            summary = _append_airr_metrics(summary, airr_track, airr_null_summary)
        search_summary: dict[str, object] = {
            "genomic": genomic_search_summary,
            "airr": airr_track.search_summary if airr_track is not None else None,
            "airr_input_selection": airr_track.input_selection if airr_track is not None else None,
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
            score_population_complete=loaded.score_population_complete,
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
