"""Query-residue randomization against fixed own-donor frameworks."""

import json
import pickle
import resource
import sys
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from itertools import chain, islice
from pathlib import Path
from time import monotonic
from typing import cast

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from experiments.plasma.provenance.analysis_population import accepted_occurrences
from experiments.plasma.provenance.framework_matching import (
    BagBoundaryIndex,
    OrderedBoundaryIndex,
    OrderedVariant,
    _allowed_prefix_cuts,
    _bag_boundaries,
    _boundary_support,
    _bridge_lengths,
    _build_query_indexes,
    _framework_boundary_signature,
    _framework_pair_signature,
    _ordered_boundaries,
    _OverlapConfig,
    _preparation_pool,
    _read_an_hits,
    _validate_config,
)
from experiments.plasma.provenance.framework_null_donors import (
    REGION_COLUMNS,
    count_populations,
    donor_library_sizes,
    full_pair_library,
    population_membership,
)
from experiments.plasma.provenance.framework_null_index import PairedSeedIndex, build_seed_index, seeded_candidates
from experiments.plasma.provenance.framework_null_queries import shuffle_query_indexes
from experiments.plasma.provenance.framework_support import framework_support
from experiments.plasma.provenance.provenance_common import load_config, read_mapping_evidence

app = typer.Typer(no_args_is_help=True)
CATEGORIES = ("overall", "bridge", "single_flank_only")
RANDOMIZATION = "query_residue_order"


def _overlap_config(settings: dict, workers: int) -> _OverlapConfig:
    output = Path(settings["output_dir"])
    config = _OverlapConfig(
        an_hits_path=Path(settings["peptides_path"]),
        mass_and_bag_evidence_path=Path(settings["evidence_path"]),
        airr_framework_pairs_path=Path(settings["airr_framework_pairs_path"]),
        output_dir=output,
        peptide_column="peptide",
        min_total_framework_overlap=settings["minimum_threshold"],
        min_overlap_per_bridge_side=settings["minimum_bridge_side"],
        workers=workers,
    )
    _validate_config(config)
    return config


def _variant_maxima(
    mask: int, length: int, left: Iterable[int], right: Iterable[int], minimum_side: int
) -> tuple[int, int]:
    left_support, right_support = _boundary_support(mask, length, left, right)
    bridge = max(
        (
            left_support[a] + right_support[b]
            for a, b in _bridge_lengths(left_support, right_support, length, minimum_side)
        ),
        default=0,
    )
    extension = max(
        (count for cut, count in chain(left_support.items(), right_support.items()) if cut < length), default=0
    )
    return bridge, extension


def _maximum_threshold(ordered: OrderedBoundaryIndex, bags: BagBoundaryIndex, minimum_side: int) -> int:
    """Maximize possible support subject to legal cuts and a nonempty extension."""
    maximum = 0
    # Ordered masks need only leave one residue out; bridges can leave an internal one.
    for variant in ordered.variants:
        mask, length = variant.non_bagged_mask, len(variant.sequence)
        count = mask.bit_count()
        if count <= maximum:
            continue
        left, right = range(1, length), range(1, length)
        maximum = max(maximum, *_variant_maxima(mask, length, left, right, minimum_side))
    for variant in bags.variants:
        maximum = max(
            maximum,
            *_variant_maxima(
                variant.non_bagged_mask,
                variant.length,
                _allowed_prefix_cuts(variant.elements),
                _allowed_prefix_cuts(variant.reversed_elements),
                minimum_side,
            ),
        )
    return maximum


def _signature_maxima(
    signatures: Iterable[tuple],
    config: _OverlapConfig,
    ordered: OrderedBoundaryIndex,
    bags: BagBoundaryIndex,
    seeds: PairedSeedIndex,
) -> dict[str, tuple[int, int]]:
    maxima = {}
    for ordered_left, ordered_right, bag_left, bag_right in signatures:
        for variant, left, right in chain(
            _ordered_boundaries(
                config,
                ordered,
                ordered_left,
                ordered_right,
                candidate_indexes=tuple(seeded_candidates(ordered_left, ordered_right, seeds)),
            ),
            _bag_boundaries(bags, bag_left, bag_right),
        ):
            length = len(variant.sequence) if isinstance(variant, OrderedVariant) else variant.length
            previous = maxima.get(variant.peptide, (0, 0))
            bridge, extension = _variant_maxima(
                variant.non_bagged_mask, length, left, right, config.min_overlap_per_bridge_side
            )
            if max(bridge, extension) >= config.min_total_framework_overlap:
                maxima[variant.peptide] = max(previous[0], bridge), max(previous[1], extension)
    return maxima


class _NullState:
    inputs: tuple[_OverlapConfig, OrderedBoundaryIndex, BagBoundaryIndex, PairedSeedIndex] | None = None
    directions: np.ndarray | None = None
    sequences: tuple[str, ...] = ()


def _sequence_signatures(bounds: tuple[int, int]) -> list[tuple]:
    assert _NullState.inputs is not None
    config, ordered, bags, _ = _NullState.inputs
    assert _NullState.directions is not None
    result = []
    for index in range(*bounds):
        sequence = _NullState.sequences[index]
        result.append(
            (
                _framework_boundary_signature(sequence, config, ordered, bags, reverse=False)
                if _NullState.directions[index, 0]
                else None,
                _framework_boundary_signature(sequence[::-1], config, ordered, bags, reverse=True)
                if _NullState.directions[index, 1]
                else None,
            )
        )
    return result


def _match_signatures(signatures: tuple) -> list:
    assert _NullState.inputs is not None
    return [(signature, _signature_maxima((signature,), *_NullState.inputs)) for signature in signatures]


def _bounded_map(pool: ProcessPoolExecutor | None, function: Callable, tasks: Iterator, workers: int) -> Iterator:
    while batch := tuple(islice(tasks, 2 * workers)):
        yield from map(function, batch) if pool is None else pool.map(function, batch)


def _evaluate(prepared: dict, config: _OverlapConfig) -> tuple[np.ndarray, dict]:
    """Rebuild query-dependent signatures of the fixed complete framework sequences."""
    started = monotonic()
    ordered, bags = prepared["indexes"]
    sequences, pairs = prepared["library"]
    _NullState.inputs = config, ordered, bags, prepared["seeds"]
    _NullState.directions = np.zeros((len(sequences), 2), dtype=bool)
    _NullState.directions[pairs[:, 0], 0] = True
    _NullState.directions[pairs[:, 1], 1] = True
    _NullState.sequences = sequences
    peptide_index = {peptide: i for i, peptide in enumerate(prepared["peptides"])}
    maxima = np.zeros((len(peptide_index), len(prepared["donors"]), 2), dtype=np.int32)
    try:
        with _preparation_pool(config.workers) as pool:
            bounds = iter((start, min(start + 256, len(sequences))) for start in range(0, len(sequences), 256))
            signatures = []
            for result in _bounded_map(pool, _sequence_signatures, bounds, config.workers):
                signatures.extend(result)
            signature_seconds = monotonic() - started
            logger.info("rebuilt {:,} complete-sequence signatures in {:.1f}s", len(signatures), signature_seconds)
            library = {}
            for pair_id, (left, right) in enumerate(pairs):
                signature = _framework_pair_signature(signatures[left][0], signatures[right][1], config)
                if signature is not None:
                    library.setdefault(signature, []).append(pair_id)
            del signatures
            logger.info("reducing {:,} distinct paired boundary signatures", len(library))
            iterator = iter(library)
            chunks = iter(lambda: tuple(islice(iterator, 128)), ())
            for result in _bounded_map(pool, _match_signatures, chunks, config.workers):
                for signature, matches in result:
                    pair_ids = library[signature]
                    donors = sorted({donor for pair_id in pair_ids for donor in prepared["pair_donors"][pair_id]})
                    for peptide, values in matches.items():
                        index = peptide_index[peptide]
                        maxima[index, donors] = np.maximum(maxima[index, donors], values)
    finally:
        _NullState.inputs = None
        _NullState.directions = None
        _NullState.sequences = ()
    metadata = {
        "elapsed_seconds": monotonic() - started,
        "signature_seconds": signature_seconds,
        "boundary_groups": len(library),
        "parent_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,
        "child_peak_rss_gib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2,
    }
    return maxima, metadata


def _evaluate_replicate(prepared: dict, config: _OverlapConfig, seed: int, replicate: int) -> tuple[np.ndarray, dict]:
    started = monotonic()
    indexes = shuffle_query_indexes(prepared["indexes"], seed, replicate)
    seeds = build_seed_index(indexes[0], config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    query_seconds = monotonic() - started
    maxima, metadata = _evaluate({**prepared, "indexes": indexes, "seeds": seeds}, config)
    metadata.update(query_shuffle_seconds=query_seconds, elapsed_seconds=monotonic() - started)
    return maxima, metadata


def _check_counts(frame: pd.DataFrame, population: int) -> None:
    if (frame[list(CATEGORIES)] < 0).any().any() or (frame[list(CATEGORIES)] > population).any().any():
        raise ValueError("Counts are outside the peptide population")
    if not (frame["bridge"] + frame["single_flank_only"]).equals(frame["overall"]):
        raise ValueError("Bridge and single-flank-only counts must partition overall matches")
    if (frame[["overall", "bridge"]].diff().iloc[1:] > 0).any().any():
        raise ValueError("Overall and bridge counts must not increase with threshold")


def _settings(config_path: Path, log_name: str) -> tuple[dict, Path]:
    settings = load_config(config_path, "framework_null")
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if settings["replicates"] < 2 or settings["seed"] < 0:
        raise ValueError("Use at least two replicates and a nonnegative seed")
    logger.remove()
    logger.add(sys.stdout)
    logger.add(output / f"{log_name}.log")
    return settings, output


@app.command()
def prepare(config_path: Path = Path("experiments/plasma/analysis.yaml"), workers: int = 1) -> None:
    """Prepare the fixed cohort, coherent masks and complete framework library once.

    Parameters
    ----------
    config_path : Path
        Analysis YAML with the framework_null section.
    workers : int
        Processes used to prepare query indexes.
    """
    settings, output = _settings(config_path, "prepare")
    if (output / "settings.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    config = _overlap_config(settings, workers)
    started = monotonic()
    _, peptides = _read_an_hits(config.an_hits_path, "peptide")
    evidence = read_mapping_evidence(config.mass_and_bag_evidence_path, peptides)
    support, support_metadata = framework_support(config.mass_and_bag_evidence_path, evidence, workers=workers)
    indexes = _build_query_indexes(config, evidence, peptides, support)
    maximum = max(settings["minimum_threshold"], _maximum_threshold(*indexes, config.min_overlap_per_bridge_side))
    del evidence, support
    _write_prepared(output / "indexes-queries.pkl", indexes)
    seeds = build_seed_index(indexes[0], config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    _write_prepared(output / "indexes-seeds.pkl", seeds)
    donors = settings["population"]["donors"]
    occurrences = accepted_occurrences(settings["population"])
    occurrences = occurrences[occurrences.peptide.isin(peptides)]
    membership = population_membership(peptides, occurrences, donors)
    write_tsv_atomic(occurrences, output / "accepted_occurrences.tsv")
    write_tsv_atomic(
        pd.DataFrame({"peptide": [p for i, p in enumerate(peptides) if not membership[i].any()]}),
        output / "unmapped_peptides.tsv",
    )
    write_tsv_atomic(occurrences[occurrences.sample_donor.eq("")], output / "unmapped_occurrences.tsv")
    sequences, pairs, pair_donors, annotations, library_metadata = full_pair_library(
        config.airr_framework_pairs_path, donors
    )
    write_tsv_atomic(annotations, output / "framework_annotations.tsv")
    write_tsv_atomic(
        pd.DataFrame({"sequence_id": range(len(sequences)), "normalized_sequence": sequences}),
        output / "framework_sequences.tsv",
    )
    pair_table = pd.DataFrame(
        {
            "pair_id": range(len(pairs)),
            "left_id": pairs[:, 0],
            "right_id": pairs[:, 1],
            "donors": [",".join(donors[i] for i in labels) for labels in pair_donors],
        }
    )
    write_tsv_atomic(pair_table, output / "framework_pairs.tsv")
    write_tsv_atomic(donor_library_sizes(annotations, pair_table, donors), output / "framework_library_by_donor.tsv")
    _write_prepared(output / "library-complete.pkl", (sequences, pairs))
    _write_prepared(
        output / "library-donors.pkl", {"donors": donors, "pair_donors": pair_donors, "membership": membership}
    )
    write_json_atomic(
        {
            "randomization": RANDOMIZATION,
            "peptides": peptides,
            "maximum_threshold": maximum,
            "support": support_metadata,
            "library_statistics": library_metadata,
            "elapsed_seconds": monotonic() - started,
        },
        output / "preparation.json",
    )
    write_json_atomic(settings, output / "settings.json")
    logger.success(
        "prepared {:,} peptides; thresholds {} through {}", len(peptides), settings["minimum_threshold"], maximum
    )


def _write_prepared(path: Path, data: object) -> None:
    with path.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _read_prepared(path: Path) -> object:
    with path.open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - the same run writes these shuffle inputs.


def _load_prepared(output: Path, settings: dict) -> dict:
    if json.loads((output / "settings.json").read_text()) != settings:
        raise ValueError("Settings changed; select a fresh output directory and prepare again")
    metadata = json.loads((output / "preparation.json").read_text())
    if metadata["randomization"] != RANDOMIZATION:
        raise ValueError("Prepared analysis uses a different randomization")
    indexes = _read_prepared(output / "indexes-queries.pkl")
    library = _read_prepared(output / "library-complete.pkl")
    seeds = _read_prepared(output / "indexes-seeds.pkl")
    donors = cast("dict", _read_prepared(output / "library-donors.pkl"))
    return {"indexes": indexes, "library": library, "seeds": seeds, **donors, **metadata}


@app.command()
def run(
    config_path: Path = Path("experiments/plasma/analysis.yaml"),
    start: int = 0,
    stop: int | None = None,
    workers: int = 1,
    *,
    observed: bool = False,
) -> None:
    """Evaluate a half-open range of replicate IDs, optionally computing observed support.

    Parameters
    ----------
    config_path : Path
        Analysis YAML used for preparation.
    start, stop : int
        Zero-based replicate range; omitted stop uses the configured total.
    workers : int
        Processes sharing the prepared indexes within this job.
    observed : bool
        Compute observed own-donor matches before randomization.
    """
    settings, output = _settings(config_path, f"run-{start:05d}")
    stop = settings["replicates"] if stop is None else stop
    if not 0 <= start <= stop <= settings["replicates"]:
        raise ValueError("Replicate range is outside the configured total")
    prepared = _load_prepared(output, settings)
    config = _overlap_config(settings, workers)
    thresholds = range(settings["minimum_threshold"], prepared["maximum_threshold"] + 1)
    if observed and not (output / "observed.json").exists():
        maxima, timing = _evaluate(prepared, config)
        write_tsv_atomic(
            count_populations(maxima, prepared["membership"], prepared["donors"], thresholds),
            output / "observed_counts.tsv",
        )
        rows = [
            (peptide, donor, *maxima[i, j])
            for i, peptide in enumerate(prepared["peptides"])
            for j, donor in enumerate(prepared["donors"])
            if prepared["membership"][i, j]
        ]
        write_tsv_atomic(
            pd.DataFrame(rows, columns=["peptide", "sample_donor", "B", "E"]), output / "observed_maxima.tsv"
        )
        write_json_atomic(
            {
                "complete": True,
                "randomization": RANDOMIZATION,
                "minimum_reported_support": config.min_total_framework_overlap,
                **timing,
            },
            output / "observed.json",
        )
    if not (output / "observed.json").exists():
        raise ValueError("Run --observed before randomization")
    destination = output / "replicates"
    destination.mkdir(exist_ok=True)
    for replicate in range(start, stop):
        path = destination / f"{replicate:05d}.tsv"
        if path.with_suffix(".json").exists():
            _read_replicate(
                path, replicate, settings, pd.read_csv(output / "observed_counts.tsv", sep="\t", keep_default_na=False)
            )
            logger.info("reusing complete replicate {}", replicate)
            continue
        maxima, timing = _evaluate_replicate(prepared, config, settings["seed"], replicate)
        counts = count_populations(maxima, prepared["membership"], prepared["donors"], thresholds)
        counts.insert(0, "replicate", replicate)
        write_tsv_atomic(counts, path)
        write_json_atomic(
            {
                "complete": True,
                "replicate": replicate,
                "seed": settings["seed"],
                "randomization": RANDOMIZATION,
                **timing,
            },
            path.with_suffix(".json"),
        )
        logger.success(
            "replicate {} complete in {:.1f}s: {}", replicate, timing["elapsed_seconds"], counts.iloc[0].to_dict()
        )


def _summarize_counts(
    observed: pd.DataFrame, replicates: pd.DataFrame, population: int, categories: tuple[str, ...] = CATEGORIES
) -> pd.DataFrame:
    rows = []
    for threshold, group in replicates.groupby("threshold", sort=True):
        for category in categories:
            counts = group[category].to_numpy()
            n = len(counts)
            actual = int(observed.loc[observed["threshold"] == threshold, category].item())
            mean = float(counts.mean())
            lower, upper = np.quantile(counts, [0.025, 0.975])
            mcse = float(counts.std(ddof=1) / np.sqrt(n))
            rows.append(
                {
                    "threshold": threshold,
                    "category": category,
                    "population": population,
                    "replicates": n,
                    "observed_count": actual,
                    "observed_rate": actual / population if population else np.nan,
                    "null_mean_count": mean,
                    "null_count_lower_95": lower,
                    "null_count_upper_95": upper,
                    "null_count_mcse": mcse,
                    "null_mean_rate": mean / population if population else np.nan,
                    "null_rate_lower_95": lower / population if population else np.nan,
                    "null_rate_upper_95": upper / population if population else np.nan,
                    "null_rate_mcse": mcse / population if population else np.nan,
                    "null_observed_ratio": mean / actual if actual else np.nan,
                    "null_observed_ratio_mcse": mcse / actual if actual else np.nan,
                    "null_total_matches": int(counts.sum()),
                    "replicates_with_matches": int(np.count_nonzero(counts)),
                    "mean_count_resolution": 1 / n,
                    "mean_rate_resolution": 1 / (n * population) if population else np.nan,
                    "replicate_event_resolution": 1 / n,
                }
            )
    return pd.DataFrame(rows)


def _read_replicate(path: Path, replicate: int, settings: dict, observed: pd.DataFrame) -> pd.DataFrame:
    metadata = json.loads(path.with_suffix(".json").read_text())
    if (
        not metadata["complete"]
        or metadata["replicate"] != replicate
        or metadata["seed"] != settings["seed"]
        or metadata["randomization"] != RANDOMIZATION
    ):
        raise ValueError(f"Incomplete or incorrect replicate {replicate}")
    frame = pd.read_csv(path, sep="\t", keep_default_na=False)
    keys = ["scope", "sample_donor", "threshold", "population"]
    if not frame[keys].equals(observed[keys]) or not frame.replicate.eq(replicate).all():
        raise ValueError(f"Incomplete or incorrect replicate {replicate}")
    for _, group in frame.groupby(["scope", "sample_donor"], sort=False):
        _check_counts(group, int(group.population.iloc[0]))
    return frame


@app.command()
def summarize(config_path: Path = Path("experiments/plasma/analysis.yaml")) -> None:
    """Reduce a complete replicate set with donor-specific denominators and MC errors.

    Parameters
    ----------
    config_path : Path
        Analysis YAML used for preparation and evaluation.
    """
    settings, output = _settings(config_path, "summary")
    if json.loads((output / "settings.json").read_text()) != settings:
        raise ValueError("Settings differ from the prepared analysis")
    observed_metadata = json.loads((output / "observed.json").read_text())
    if not observed_metadata["complete"] or observed_metadata["randomization"] != RANDOMIZATION:
        raise ValueError("Incomplete observed evaluation")
    observed = pd.read_csv(output / "observed_counts.tsv", sep="\t", keep_default_na=False)
    replicates = pd.concat(
        [
            _read_replicate(output / "replicates" / f"{replicate:05d}.tsv", replicate, settings, observed)
            for replicate in range(settings["replicates"])
        ],
        ignore_index=True,
    )
    summaries = []
    for (scope, donor), group in observed.groupby(["scope", "sample_donor"], sort=False):
        selected = replicates[replicates.scope.eq(scope) & replicates.sample_donor.eq(donor)]
        summary = _summarize_counts(group, selected, int(group.population.iloc[0]))
        summaries.append(summary.assign(scope=scope, sample_donor=donor))
    write_tsv_atomic(replicates, output / "replicate_counts.tsv")
    write_tsv_atomic(pd.concat(summaries, ignore_index=True), output / "threshold_summary.tsv")
    export_rates(output, output / "framework_match_rates.tsv")
    write_json_atomic(
        {
            "complete": True,
            "replicates": settings["replicates"],
            "incoming_unique_peptides": len(json.loads((output / "preparation.json").read_text())["peptides"]),
            "randomization": RANDOMIZATION,
            "null": "AIRR only, own donor. Shuffle query residues per normalized peptide, evidence length and replicate; keep frameworks, bag positions and coherent support masks fixed. Retain unchanged shuffles and accidental matches.",
            "classification": "Bridge if B >= t; otherwise single-flank-only if E >= t; otherwise unmatched.",
            "interval": "Pointwise empirical 2.5% and 97.5% quantiles of replicate counts, linear interpolation.",
            "mcse": "Replicate sample standard deviation divided by sqrt(replicates).",
            "denominators": "Unique peptides per donor; cohort peptide-donor occurrences and mapped unique peptides separately. Zero denominators have undefined rates.",
            "interpretation": "Query-order null conditional on cohort, evidence structure and library; null/observed is exploratory, not calibrated identification FDR.",
        },
        output / "summary.json",
    )
    logger.success("summarized {} donor-restricted replicates", settings["replicates"])


@app.command()
def export_rates(results_dir: Path, output_path: Path) -> None:
    """Export own-donor match percentages for maximum support bins and minimum thresholds.

    Parameters
    ----------
    results_dir : Path
        Completed framework-null directory with observed, replicate and threshold summary tables.
    output_path : Path
        Destination TSV. Support bounds are inclusive. A blank upper bound means at least the lower bound.
    """
    cohort = "scope == 'peptide_donor_occurrences'"
    observed = pd.read_csv(results_dir / "observed_counts.tsv", sep="\t").query(cohort)
    replicates = pd.read_csv(results_dir / "replicate_counts.tsv", sep="\t").query(cohort)
    minimum = pd.read_csv(results_dir / "threshold_summary.tsv", sep="\t").query(cohort)
    maximum = _summarize_counts(
        _maximum_support_bins(observed),
        _maximum_support_bins(replicates),
        int(observed.population.iloc[0]),
        ("overall",),
    )
    rows = pd.concat([maximum.assign(support_measure="maximum"), minimum.assign(support_measure="minimum")])
    exact = rows.support_measure.eq("maximum") & rows.threshold.lt(9)
    rates = pd.DataFrame(
        {
            "support_measure": rows.support_measure,
            "support_min": rows.threshold,
            "support_max": rows.threshold.where(exact).astype("Int64"),
            "match_type": rows.category,
            "peptide_donor_pairs": rows.population,
            "observed_pairs": rows.observed_count,
            "observed_percent": 100 * rows.observed_rate,
            "shuffled_mean_percent": 100 * rows.null_mean_rate,
            "shuffled_percentile_2_5": 100 * rows.null_rate_lower_95,
            "shuffled_percentile_97_5": 100 * rows.null_rate_upper_95,
            "shuffled_matches_total": rows.null_total_matches,
            "shuffles_with_matches": rows.replicates_with_matches,
            "shuffles": rows.replicates,
        }
    )
    write_tsv_atomic(rates, output_path)


def _maximum_support_bins(counts: pd.DataFrame) -> pd.DataFrame:
    """Difference adjacent cumulative counts within each shuffle, retaining the nine-or-more bin."""
    bins = counts.loc[counts.threshold.between(5, 9)].sort_values("threshold")
    overall = bins.groupby("replicate").overall if "replicate" in bins else bins.overall
    return bins.assign(overall=bins.overall - overall.shift(-1, fill_value=0))


@app.command()
def export_library(results_dir: Path, output_path: Path) -> None:
    """Export per-donor framework library sizes from a prepared run.

    Parameters
    ----------
    results_dir : Path
        Prepared framework-null directory with its settings, annotated framework pairs and normalized pair IDs.
    output_path : Path
        Destination TSV with one row per configured donor.
    """
    donors = json.loads((results_dir / "settings.json").read_text())["population"]["donors"]
    annotations = pd.read_csv(
        results_dir / "framework_annotations.tsv",
        sep="\t",
        usecols=REGION_COLUMNS,
        dtype=dict.fromkeys(REGION_COLUMNS[1:], "category"),
    )
    pairs = pd.read_csv(results_dir / "framework_pairs.tsv", sep="\t", dtype={"donors": "category"})
    write_tsv_atomic(donor_library_sizes(annotations, pairs, donors), output_path)


if __name__ == "__main__":
    app()
