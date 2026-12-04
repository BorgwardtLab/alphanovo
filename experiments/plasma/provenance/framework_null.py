"""Query-residue randomization against fixed own-donor and shared NCBI frameworks."""

import json
import pickle
from array import array
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, replace
from itertools import chain, islice, product
from pathlib import Path
from time import monotonic
from typing import Annotated, cast

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.anchor_bag_matcher import element_width, render_pattern
from alphanovo.utils.io import write_json_atomic, write_tsv_atomic
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.parallel import forked_map, shared_inputs
from experiments.plasma.provenance.airr_inputs import DONORS
from experiments.plasma.provenance.framework_matching import (
    BagBoundaryIndex,
    OrderedBoundaryIndex,
    OverlapConfig,
    allowed_prefix_cuts,
    bag_boundaries,
    bag_index_associations,
    boundary_support,
    bridge_lengths,
    build_bag_index,
    build_ordered_index,
    build_query_indexes,
    framework_library_signatures,
    ordered_boundaries,
    reverse_elements,
    validate_config,
)
from experiments.plasma.provenance.framework_null_donors import (
    count_populations,
    donor_library_sizes,
    full_pair_library,
    population_membership,
)
from experiments.plasma.provenance.framework_support import framework_support
from experiments.plasma.provenance.provenance_common import load_config, read_mapping_evidence, read_peptides


def _bag_reading(elements: tuple[str | Counter, ...], literal: str) -> str:
    """Spell a bag variant with the literal peptide's residues wherever its elements align with it.

    Elements align from either end of the literal. The element between the aligned ends, an anchor
    that the variant expands into a bag or a bag that it collapses into an anchor, keeps its own
    residues, with a bag in sorted order. A bag that describes the literal is spelled as the literal.
    """
    spelled = [element if isinstance(element, str) else "".join(sorted(element.elements())) for element in elements]

    def fits(element: str | Counter, segment: str) -> bool:
        return element == segment if isinstance(element, str) else element == Counter(segment)

    head, left = 0, 0
    while left < len(elements) and fits(elements[left], literal[head : head + element_width(elements[left])]):
        spelled[left] = literal[head : head + element_width(elements[left])]
        head += element_width(elements[left])
        left += 1
    tail, right = len(literal), len(elements)
    while right > left:
        width = element_width(elements[right - 1])
        if tail - width < head or not fits(elements[right - 1], literal[tail - width : tail]):
            break
        spelled[right - 1] = literal[tail - width : tail]
        tail -= width
        right -= 1
    return "".join(spelled)


def shuffle_query_indexes(
    indexes: tuple[OrderedBoundaryIndex, BagBoundaryIndex], seed: int, replicate: int
) -> tuple[OrderedBoundaryIndex, BagBoundaryIndex]:
    """Randomize query residues and rebuild their production matching indexes.

    Parameters
    ----------
    indexes : tuple of OrderedBoundaryIndex and BagBoundaryIndex
        Observed query variants with separate coherent support masks.
    seed, replicate : int
        Nonnegative seed and replicate ID.

    Returns
    -------
    tuple of OrderedBoundaryIndex and BagBoundaryIndex
        Randomized variants retaining original peptide identities, composition,
        lengths, bag positions and support masks. A position permutation is shared
        by all variants of the same normalized peptide and evidence length, and a bag
        variant is permuted in the order of the literal peptide (:func:`_bag_reading`),
        so its shuffled pattern describes the shuffle of the reading it stands for.
        Draws are independent of traversal order and retain identity permutations.
    """
    ordered, bags = indexes
    permutations = {}

    def shuffle(peptide: str, sequence: str) -> str:
        key = normalize_peptide_sequence(peptide), len(sequence)
        if key not in permutations:
            entropy = [seed, replicate, key[1], *map(ord, key[0])]
            permutations[key] = np.random.default_rng(np.random.SeedSequence(entropy)).permutation(key[1])
        return "".join(sequence[position] for position in permutations[key])

    randomized_ordered = build_ordered_index(
        (replace(variant, sequence=shuffle(variant.peptide, variant.sequence)) for variant in ordered.variants),
        ordered.seed_length,
    )
    randomized_bags = []
    for variant in bags.variants:
        reading = _bag_reading(variant.elements, normalize_peptide_sequence(variant.peptide))
        sequence = shuffle(variant.peptide, reading)
        elements, offset = [], 0
        for element in variant.elements:
            length = element_width(element)
            segment = sequence[offset : offset + length]
            elements.append(segment if isinstance(element, str) else Counter(segment))
            offset += length
        elements = tuple(elements)
        expansion = render_pattern(elements)
        randomized_bags.append(
            replace(
                variant,
                pattern=expansion,
                elements=elements,
                reversed_elements=reverse_elements(elements),
                expansion=expansion,
            )
        )
    variants = tuple(randomized_bags)
    randomized_bag_index = build_bag_index(
        variants, bags.seed_length, bag_index_associations(variants, bags.seed_length)
    )
    return randomized_ordered, randomized_bag_index


@dataclass(frozen=True)
class PairedSeedIndex:
    """Necessary bridge and extension seeds, retaining every coherent variant ID."""

    strong: int
    side: int
    total: int
    bridge_left: dict[str, array]
    bridge_right: dict[str, array]
    extension_left: dict[str, array]
    extension_right: dict[str, array]


def build_seed_index(ordered: OrderedBoundaryIndex, total: int, side: int) -> PairedSeedIndex:
    """Index necessary boundary seeds without selecting evidence winners.

    Parameters
    ----------
    ordered : OrderedBoundaryIndex
        Prepared production variants with distinct coherent support masks.
    total, side : int
        Lowest total support threshold and minimum supported residues per bridge side.

    Returns
    -------
    PairedSeedIndex
        Compact variant IDs keyed by paired bridge seeds or single extension seeds.
    """
    if len(ordered.variants) >= 2**32:
        raise ValueError("Variant IDs exceed the seed index's unsigned integer capacity")
    strong = ordered.seed_length
    mappings = [defaultdict(list) for _ in range(4)]
    for index, variant in enumerate(ordered.variants):
        left, right = variant.sequence, variant.reversed_sequence
        keys = (left[:strong] + right[:side], left[:side] + right[:strong], left[:total], right[:total])
        for mapping, key in zip(mappings, keys, strict=True):
            mapping[key].append(index)
    return PairedSeedIndex(
        strong, side, total, *({key: array("I", ids) for key, ids in mapping.items()} for mapping in mappings)
    )


def _seeds(fragment: str, length: int) -> set[str]:
    return {fragment[start : start + length] for start in range(len(fragment) - length + 1)}


def seeded_candidates(left: str, right_reversed: str, index: PairedSeedIndex) -> set[int]:
    """Collect candidates that could reach the lowest threshold on either route.

    Parameters
    ----------
    left, right_reversed : str
        Production boundary signatures, both oriented toward a suffix boundary.
    index : PairedSeedIndex
        Fixed evidence seeds prepared at the lowest requested threshold.

    Returns
    -------
    set of int
        Candidate variant IDs. Complete positional matches, coherent masks and
        nonempty unmatched sequence still require production boundary checks.
    """
    candidates = set()
    for left_length, right_length, mapping in (
        (index.strong, index.side, index.bridge_left),
        (index.side, index.strong, index.bridge_right),
    ):
        for a, b in product(_seeds(left, left_length), _seeds(right_reversed, right_length)):
            candidates.update(mapping.get(a + b, ()))
    for fragment, mapping in ((left, index.extension_left), (right_reversed, index.extension_right)):
        for seed in _seeds(fragment, index.total):
            candidates.update(mapping.get(seed, ()))
    return candidates


app = typer.Typer(no_args_is_help=True)
ConfigPath = Annotated[Path, typer.Option(exists=True, dir_okay=False)]
CATEGORIES = ("overall", "bridge", "single_flank_only")
RANDOMIZATION = "query_residue_order"


def _overlap_config(settings: dict, workers: int) -> OverlapConfig:
    output = Path(settings["output_dir"])
    config = OverlapConfig(
        an_hits_path=Path(settings["peptides_path"]),
        mass_and_bag_evidence_path=Path(settings["evidence_path"]),
        airr_framework_pairs_path=Path(settings["airr_framework_pairs_path"]),
        output_dir=output,
        min_total_framework_overlap=settings["minimum_threshold"],
        min_overlap_per_bridge_side=settings["minimum_bridge_side"],
        workers=workers,
    )
    validate_config(config)
    return config


def _variant_maxima(
    mask: int, length: int, left: Iterable[int], right: Iterable[int], minimum_side: int
) -> tuple[int, int]:
    left_support, right_support = boundary_support(mask, length, left, right)
    bridge = max(
        (
            left_support[a] + right_support[b]
            for a, b in bridge_lengths(left_support, right_support, length, minimum_side)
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
    for variant in chain(ordered.variants, bags.variants):
        # Support never exceeds the variant's supported residues, so such variants cannot raise the maximum.
        if variant.non_bagged_mask.bit_count() <= maximum:
            continue
        cuts = allowed_prefix_cuts(variant.elements), allowed_prefix_cuts(reverse_elements(variant.elements))
        maximum = max(maximum, *_variant_maxima(variant.non_bagged_mask, variant.length, *cuts, minimum_side))
    return maximum


def _signature_maxima(
    signatures: Iterable[tuple],
    config: OverlapConfig,
    ordered: OrderedBoundaryIndex,
    bags: BagBoundaryIndex,
    seeds: PairedSeedIndex,
) -> dict[str, tuple[int, int]]:
    maxima = {}
    for ordered_left, ordered_right, bag_left, bag_right in signatures:
        for variant, left, right in chain(
            ordered_boundaries(
                config,
                ordered,
                ordered_left,
                ordered_right,
                candidate_indexes=tuple(seeded_candidates(ordered_left, ordered_right, seeds)),
            ),
            bag_boundaries(bags, bag_left, bag_right),
        ):
            previous = maxima.get(variant.peptide, (0, 0))
            bridge, extension = _variant_maxima(
                variant.non_bagged_mask, variant.length, left, right, config.min_overlap_per_bridge_side
            )
            if max(bridge, extension) >= config.min_total_framework_overlap:
                maxima[variant.peptide] = max(previous[0], bridge), max(previous[1], extension)
    return maxima


def _match_signatures(signatures: tuple) -> list:
    shared = shared_inputs()
    indexes = shared["config"], shared["ordered"], shared["bags"], shared["seeds"]
    return [(signature, _signature_maxima((signature,), *indexes)) for signature in signatures]


def _evaluate(prepared: dict, config: OverlapConfig) -> tuple[np.ndarray, dict]:
    """Rebuild query-dependent signatures of the fixed complete framework sequences."""
    started = monotonic()
    ordered, bags = prepared["indexes"]
    sequences, pairs = prepared["library"]
    sources = ((index, sequences[left], sequences[right]) for index, (left, right) in enumerate(pairs))
    library = defaultdict(list)
    for pair_id, signature in framework_library_signatures(config, ordered, bags, sources):
        library[signature].append(pair_id)
    peptide_index = {peptide: i for i, peptide in enumerate(prepared["peptides"])}
    maxima = np.zeros((len(peptide_index), len(prepared["donors"]), 2), dtype=np.int32)
    shared = {"config": config, "ordered": ordered, "bags": bags, "seeds": prepared["seeds"]}
    with forked_map(shared, config.workers) as ordered_map:
        logger.info("reducing {:,} distinct paired boundary signatures", len(library))
        iterator = iter(library)
        chunks = iter(lambda: tuple(islice(iterator, 128)), ())
        for result in ordered_map(_match_signatures, chunks):
            for signature, matches in result:
                pair_ids = library[signature]
                donors = sorted({donor for pair_id in pair_ids for donor in prepared["pair_donors"][pair_id]})
                for peptide, values in matches.items():
                    index = peptide_index[peptide]
                    maxima[index, donors] = np.maximum(maxima[index, donors], values)
    metadata = {
        "elapsed_seconds": monotonic() - started,
        "boundary_groups": len(library),
    }
    return maxima, metadata


def _evaluate_replicate(prepared: dict, config: OverlapConfig, seed: int, replicate: int) -> tuple[np.ndarray, dict]:
    started = monotonic()
    indexes = shuffle_query_indexes(prepared["indexes"], seed, replicate)
    seeds = build_seed_index(indexes[0], config.min_total_framework_overlap, config.min_overlap_per_bridge_side)
    query_seconds = monotonic() - started
    maxima, metadata = _evaluate({**prepared, "indexes": indexes, "seeds": seeds}, config)
    metadata.update(query_shuffle_seconds=query_seconds, elapsed_seconds=monotonic() - started)
    return maxima, metadata


def _settings(config: dict, log_name: str) -> tuple[dict, Path]:
    settings = config["framework_null"]
    output = Path(settings["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    if settings["replicates"] < 2 or settings["seed"] < 0:
        raise ValueError("Use at least two replicates and a nonnegative seed")
    configure_logging(output / f"{log_name}.log")
    return settings, output


def prepare(config: dict) -> None:
    """Prepare the fixed cohort, coherent masks and complete framework library once.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration with the ``framework_null`` section and the
        ``null_prepare`` worker count.
    """
    workers = config["workflow"]["stages"]["null_prepare"]["cpus_per_task"]
    settings, output = _settings(config, "prepare")
    overlap = _overlap_config(settings, workers)
    started = monotonic()
    peptides = read_peptides(overlap.an_hits_path)
    evidence = read_mapping_evidence(overlap.mass_and_bag_evidence_path, peptides)
    support = framework_support(overlap.mass_and_bag_evidence_path, evidence, workers=workers)
    indexes = build_query_indexes(overlap, evidence, peptides, support)
    maximum = max(settings["minimum_threshold"], _maximum_threshold(*indexes, overlap.min_overlap_per_bridge_side))
    del evidence, support
    _write_prepared(output / "indexes-queries.pkl", indexes)
    seeds = build_seed_index(indexes[0], overlap.min_total_framework_overlap, overlap.min_overlap_per_bridge_side)
    _write_prepared(output / "indexes-seeds.pkl", seeds)
    donors = list(DONORS)
    occurrences = pd.read_csv(settings["observations_path"], sep="\t").rename(columns={"plasma_donor": "sample_donor"})
    membership = population_membership(peptides, occurrences, donors)
    sequences, pairs, pair_donors, annotations = full_pair_library(
        overlap.airr_framework_pairs_path, Path(settings["ncbi_framework_pairs_path"]), donors
    )
    pair_table = pd.DataFrame(
        {
            "pair_id": range(len(pairs)),
            "left_id": pairs[:, 0],
            "right_id": pairs[:, 1],
            "donors": [",".join(donors[i] for i in labels) for labels in pair_donors],
        }
    )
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
            "elapsed_seconds": monotonic() - started,
        },
        output / "preparation.json",
    )
    logger.success(
        "prepared {:,} peptides; thresholds {} through {}", len(peptides), settings["minimum_threshold"], maximum
    )


def _write_prepared(path: Path, data: object) -> None:
    with path.open("wb") as handle:
        pickle.dump(data, handle, protocol=pickle.HIGHEST_PROTOCOL)


def _read_prepared(path: Path) -> object:
    with path.open("rb") as handle:
        return pickle.load(handle)  # noqa: S301 - the same run writes these shuffle inputs.


def _load_prepared(output: Path) -> dict:
    metadata = json.loads((output / "preparation.json").read_text())
    indexes = _read_prepared(output / "indexes-queries.pkl")
    library = _read_prepared(output / "library-complete.pkl")
    seeds = _read_prepared(output / "indexes-seeds.pkl")
    donors = cast("dict", _read_prepared(output / "library-donors.pkl"))
    return {"indexes": indexes, "library": library, "seeds": seeds, **donors, **metadata}


def replicates(config: dict, replicate: int) -> None:
    """Evaluate one shuffled replicate; replicate zero also counts the observed matches.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration used for preparation, with the ``null_replicates`` worker count.
    replicate : int
        Zero-based replicate index.
    """
    workers = config["workflow"]["stages"]["null_replicates"]["cpus_per_task"]
    settings, output = _settings(config, f"replicate-{replicate:05d}")
    if not 0 <= replicate < settings["replicates"]:
        raise ValueError(f"Replicate {replicate} is outside the configured {settings['replicates']} replicates")
    prepared = _load_prepared(output)
    overlap = _overlap_config(settings, workers)
    thresholds = range(settings["minimum_threshold"], prepared["maximum_threshold"] + 1)
    if replicate == 0 and not (output / "observed_counts.tsv").exists():
        maxima, _ = _evaluate(prepared, overlap)
        write_tsv_atomic(
            count_populations(maxima, prepared["membership"], prepared["donors"], thresholds),
            output / "observed_counts.tsv",
        )
    destination = output / "replicates"
    destination.mkdir(exist_ok=True)
    path = destination / f"{replicate:05d}.tsv"
    if path.exists():
        return
    maxima, timing = _evaluate_replicate(prepared, overlap, settings["seed"], replicate)
    counts = count_populations(maxima, prepared["membership"], prepared["donors"], thresholds)
    counts.insert(0, "replicate", replicate)
    write_tsv_atomic(counts, path)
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
                    "mean_rate_resolution": 1 / (n * population) if population else np.nan,
                    "replicate_event_resolution": 1 / n,
                }
            )
    return pd.DataFrame(rows)


def summarize(config: dict) -> None:
    """Reduce a complete replicate set with donor-specific denominators and MC errors.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration used for preparation and evaluation.
    """
    settings, output = _settings(config, "summary")
    observed = pd.read_csv(output / "observed_counts.tsv", sep="\t", keep_default_na=False)
    replicates = pd.concat(
        [
            pd.read_csv(output / "replicates" / f"{replicate:05d}.tsv", sep="\t", keep_default_na=False)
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
    logger.success("summarized {} donor-restricted replicates", settings["replicates"])


def export_rates(results_dir: Path, output_path: Path) -> None:
    """Export match percentages against own-donor and NCBI frameworks for maximum support bins and minimum thresholds.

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


@app.command("prepare")
def prepare_command(config_path: ConfigPath) -> None:
    """Prepare the framework null from a plasma configuration file."""
    prepare(load_config(config_path))


@app.command("run")
def run_command(config_path: ConfigPath, replicate: int | None = None) -> None:
    """Evaluate one replicate, or every configured replicate in turn when none is given."""
    config = load_config(config_path)
    indices = range(config["framework_null"]["replicates"]) if replicate is None else [replicate]
    for index in indices:
        replicates(config, index)


@app.command("summarize")
def summarize_command(config_path: ConfigPath) -> None:
    """Summarize the framework null from a plasma configuration file."""
    summarize(load_config(config_path))


if __name__ == "__main__":
    app()
