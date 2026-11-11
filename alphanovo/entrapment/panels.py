"""Build contaminant-screened foreign and shuffled entrapment panels.

A panel pairs the novel predictions of a target sample with entrapment peptides that the
target cannot contain: novel predictions from another species (foreign) or residue shuffles
of the target predictions themselves (shuffled). Both sides pass the same reference screen
as a FASTA extension, and an entrapment peptide is rejected when the target predicted it,
exactly or through mass-equivalent substitutions. Each panel is written as an extended FASTA
with a record of its peptide sets.

Target predictions are those selected at the target's pseudo-FDR score cutoff, without
predictions that contradict the reference-search peptide of their spectrum. The selection is
written by ``experiments/entrapment/selection.py``. Foreign predictions are drawn from the
donor's predictions at or above the target's cutoff, matching the target's score histogram.
"""

import json
import random
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, FilterResult, _append_to_fasta, filter_novel_peptides
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence

SELECTION_DIRECTORY = "pseudo_fdr_selection"
MASS_EQUIV_MAX_SUBSTITUTIONS = 2
FOREIGN_SEED = 1234
SHUFFLED_SEED = 20260722
SCORE_BINS = 40
MAX_SHUFFLE_FILTER_ATTEMPTS = 20
UNIVERSE_MATCH_DIRECTION = "target_prediction_to_candidate"
SEARCHABLE_MAX_LENGTH = 30


def _proteome_path(species: str, proteome_dir: Path) -> Path:
    matches = sorted(proteome_dir.glob(f"{species}_*.fasta"))
    if len(matches) != 1:
        raise ValueError(f"Expected one proteome for {species}, found {len(matches)}")
    return matches[0]


def _prediction_path(species: str, prediction_root: Path) -> Path:
    matches = sorted((prediction_root / species / "tryptic" / "predictions").glob("*_predictions.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one prediction CSV for {species}, found {len(matches)}")
    return matches[0]


def read_selection(species: str, prediction_root: Path) -> tuple[Path, float]:
    """Return a species' selected predictions and the score cutoff that selected them.

    Parameters
    ----------
    species : str
        Species whose selection is read.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV and pseudo-FDR selection.

    Returns
    -------
    tuple[pathlib.Path, float]
        Selected prediction CSV and the pseudo-FDR score cutoff.
    """
    directory = prediction_root / species / SELECTION_DIRECTORY
    matches = sorted((directory / "predictions").glob("*_predictions.csv"))
    if len(matches) != 1:
        raise ValueError(f"Expected one selected prediction CSV for {species}, found {len(matches)}")
    thresholds = pd.read_csv(directory / "pseudo_fdr" / "thresholds.csv", index_col="group")
    return matches[0], float(thresholds.loc["pooled", "threshold"])


def validate_foreign_panel_inputs(
    target: str,
    entrap: str,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
) -> tuple[Path, Path, Path]:
    """Validate and resolve one foreign panel's source files.

    Parameters
    ----------
    target : str
        Species whose reference proteome and predictions form the target side.
    entrap : str
        Species supplying the entrapment predictions.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during filtering.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path, pathlib.Path]
        Target proteome, selected target predictions, and entrapment predictions.
    """
    load_contaminant_records(contaminant_fastas)
    return (
        _proteome_path(target, proteome_dir),
        read_selection(target, prediction_root)[0],
        _prediction_path(entrap, prediction_root),
    )


def _universe_paths(
    species: str, universe_root: Path | None, prediction_root: Path, universe_subdir: str
) -> list[Path]:
    """Prediction CSVs defining a species' whole prediction universe.

    An entrapment peptide must be absent from the target's predictions at *any* score and *any*
    beam: a sequence the target also proposed, however weakly, is plausibly real in the target
    and would be counted as a false discovery. When the admitted predictions are a narrowed
    selection of a wider candidate pool, that pool is the universe, so it is passed separately.
    """
    if universe_root is None:
        return [_prediction_path(species, prediction_root)]
    matches = sorted((universe_root / species / universe_subdir / "predictions").glob("*_predictions.csv"))
    if not matches:
        raise ValueError(f"No universe prediction CSV for {species} under {universe_root}")
    return matches


def prediction_frames(paths: list[Path], columns: list[str]) -> Iterator[pd.DataFrame]:
    """Read prediction chunks with normalized sequences and no score or beam selection."""
    for path in paths:
        for frame in pd.read_csv(path, usecols=columns, chunksize=100_000):
            frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED] = (
                frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
                .dropna()
                .astype(str)
                .str.strip()
                .str.upper()
                .map(normalize_peptide_sequence)
            )
            yield frame


def _peptide_universe(paths: list[Path]) -> set[str]:
    """I/L-normalized peptides appearing anywhere in the given prediction CSVs."""
    return {
        sequence
        for frame in prediction_frames(paths, [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED])
        for sequence in frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].dropna()
    }


def _invert_swap_table(swap_table: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    """Invert directed substitutions for candidate-to-source lookups."""
    inverted: dict[str, set[str]] = {}
    for source, replacements in swap_table.items():
        for replacement in replacements:
            inverted.setdefault(replacement, set()).add(source)
    return {fragment: tuple(sorted(replacements)) for fragment, replacements in inverted.items()}


def _candidate_is_explained_by_universe(
    candidate: str,
    universe: set[str],
    universe_lookup_table: dict[str, tuple[str, ...]],
) -> bool:
    """Whether a target prediction reaches a candidate within the configured depth."""
    return candidate in universe or bool(
        generate_variants(candidate, universe_lookup_table, MASS_EQUIV_MAX_SUBSTITUTIONS) & universe
    )


def _explained_by_universe(candidates: set[str], universe: set[str]) -> set[str]:
    """Candidates reached from target predictions by up to two equal-mass substitutions.

    A sequence the target's own decoding put forward cannot serve as entrapment: a discovery of
    it would be scored as false while the target's own evidence supports it. String identity is
    too weak a test, because the model resolves equal-mass fragments (N against GG, AD against
    EG) by prior rather than by evidence, so a candidate reached by one or two such substitutions
    from a target prediction carries the same mass hypothesis and is equally unusable. The swap
    table is inverted for lookup because its deamidation rules point from a prediction to the
    reference sequence, while candidates occupy the reference side of this comparison.
    """
    universe_lookup_table = _invert_swap_table(build_swap_table())
    return {
        candidate
        for candidate in candidates
        if _candidate_is_explained_by_universe(candidate, universe, universe_lookup_table)
    }


def load_contaminant_records(contaminant_fastas: Sequence[Path]) -> dict[str, str]:
    """Load every contaminant record, keyed by source file and original header.

    Parameters
    ----------
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTA files.

    Returns
    -------
    dict[str, str]
        FASTA records keyed as ``{file stem}::{header}``.
    """
    records: dict[str, str] = {}
    for fasta in contaminant_fastas:
        parsed = parse_fasta(fasta)
        if not parsed:
            raise ValueError(f"Empty contaminant FASTA: {fasta}")
        records.update({f"{fasta.stem}::{header}": sequence for header, sequence in parsed.items()})
    if not records:
        raise ValueError("No contaminant FASTAs given")
    return records


def build_filter_reference(target_records: dict[str, str], contaminant_records: dict[str, str]) -> dict[str, str]:
    """Combine target and contaminant proteins into a filter-only reference.

    Parameters
    ----------
    target_records : dict[str, str]
        Target-proteome FASTA records.
    contaminant_records : dict[str, str]
        Contaminant FASTA records from :func:`load_contaminant_records`.

    Returns
    -------
    dict[str, str]
        Namespaced records suitable for ``filter_novel_peptides``.
    """
    combined = {f"target::{header}": sequence for header, sequence in target_records.items()}
    combined.update({f"contaminant::{header}": sequence for header, sequence in contaminant_records.items()})
    return combined


def _filter_options() -> FilterOptions:
    """Reference screen for both sides of the panel; foreign predictions also need the target's cutoff.

    Two composed mass-equivalent substitutions are used rather than one: a prediction that
    reaches a reference peptide by two confusions is a peptidoform of that peptide and is not
    a novel sequence, so leaving it in the panel would credit the extension with a discovery
    the reference already explains. Doubly deamidated peptidoforms are the common case.
    """
    return FilterOptions(
        use_anchor_bags=True,
        use_mass_equiv=True,
        mass_equiv_max_substitutions=MASS_EQUIV_MAX_SUBSTITUTIONS,
        require_full_coverage=True,
    )


def _best_score_map(prediction_csv: Path) -> dict[str, float]:
    scores = {}
    for frame in prediction_frames([prediction_csv], [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_SCORE]):
        for peptide, score in (
            frame.dropna().groupby(PREDICTION_COLUMN_PEPTIDE_UNMODIFIED)[PREDICTION_COLUMN_SCORE].max().items()
        ):
            scores[peptide] = max(scores.get(peptide, float("-inf")), score)
    return scores


def _score_match(
    target_scores: dict[str, float],
    candidate_scores: dict[str, float],
    requested: int,
    score_min: float,
    seed: int = FOREIGN_SEED,
) -> list[str]:
    """Draw candidates reproducing the target side's score histogram between ``score_min`` and 1.

    Candidates are binned in sorted order, not in the order the caller's mapping happens to
    yield: that mapping is built from a set of sequences, whose iteration order changes with
    the interpreter's hash seed, and the seeded shuffle below would then permute a differently
    ordered list in every process and select a different entrapment side each build.
    """
    rng = random.Random(seed)  # noqa: S311 - deterministic experiment sampling
    width = (1.0 - score_min) / SCORE_BINS

    def bin_index(score: float) -> int:
        return min(SCORE_BINS - 1, max(0, int((score - score_min) / width)))

    target_bins = [0] * SCORE_BINS
    for score in target_scores.values():
        target_bins[bin_index(score)] += 1

    candidates_by_bin: list[list[str]] = [[] for _ in range(SCORE_BINS)]
    for peptide, score in sorted(candidate_scores.items()):
        candidates_by_bin[bin_index(score)].append(peptide)
    for bucket in candidates_by_bin:
        rng.shuffle(bucket)

    chosen: list[str] = []
    used: set[str] = set()
    for target_count, bucket in zip(target_bins, candidates_by_bin, strict=True):
        for peptide in bucket[: min(target_count, len(bucket))]:
            chosen.append(peptide)
            used.add(peptide)

    if len(chosen) < requested:
        leftovers = sorted(
            ((score, peptide) for peptide, score in candidate_scores.items() if peptide not in used),
            reverse=True,
        )
        chosen.extend(peptide for _, peptide in leftovers[: requested - len(chosen)])
    return chosen[:requested]


def result_receipt(result: FilterResult) -> dict[str, object]:
    """Summarise a reference screen for the build record.

    Parameters
    ----------
    result : FilterResult
        Outcome of the FASTA-extension reference filters.

    Returns
    -------
    dict
        Filter counts, the options used and the summary entries.
    """
    return {
        "stats": asdict(result.stats),
        "options": asdict(result.options),
        "summary_entries": result.summary_entries,
    }


def universe_screen_receipt() -> dict[str, object]:
    """Describe how shuffles are screened against the predictions.

    Returns
    -------
    dict
        Match direction and maximum number of mass-equivalent substitutions.
    """
    return {
        "direction": UNIVERSE_MATCH_DIRECTION,
        "max_substitutions": MASS_EQUIV_MAX_SUBSTITUTIONS,
    }


def _write_augmented_fastas(
    target_proteome: Path,
    out_dir: Path,
    target_peptides: list[str],
    entrapment_peptides: list[str],
    target_samples: dict[str, set[str]],
) -> None:
    target_extended = out_dir / "target_extended.fasta"
    _append_to_fasta(
        [target_proteome],
        target_extended,
        target_peptides,
        peptide_to_samples=target_samples,
        prefix="alphanovo",
    )
    extended = out_dir / "extended.fasta"
    _append_to_fasta(
        [target_extended],
        extended,
        entrapment_peptides,
        peptide_to_samples=None,
        prefix="entrap",
    )


def _base_context(
    target: str,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
) -> tuple[Path, Path, float, dict[str, str], FilterResult]:
    target_proteome = _proteome_path(target, proteome_dir)
    target_predictions, score_min = read_selection(target, prediction_root)
    target_records = parse_fasta(target_proteome)
    contaminant_records = load_contaminant_records(contaminant_fastas)
    filter_reference = build_filter_reference(target_records, contaminant_records)
    target_result = filter_novel_peptides([target_predictions], filter_reference, _filter_options())
    return target_proteome, target_predictions, score_min, filter_reference, target_result


def _receipt_inputs(
    target_proteome: Path,
    target_predictions: Path,
    contaminant_fastas: Sequence[Path],
) -> dict[str, object]:
    return {
        "target_proteome": str(target_proteome),
        "target_predictions": str(target_predictions),
        "contaminant_fastas": [str(path) for path in contaminant_fastas],
    }


def build_foreign_panel(  # noqa: PLR0913
    target: str,
    entrap: str,
    out_dir: Path,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
    universe_root: Path | None = None,
    universe_subdir: str = "raw_beam10",
) -> None:
    """Build one contaminant-screened foreign-entrapment panel.

    Parameters
    ----------
    target : str
        Species whose spectra and reference proteome are searched.
    entrap : str
        Species supplying the entrapment predictions.
    out_dir : pathlib.Path
        Fresh destination for the receipt and augmented FASTA files.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during filtering.
    universe_root : pathlib.Path | None
        Optional root containing a wider target-prediction universe.
    universe_subdir : str
        Prediction subdirectory below ``universe_root``.
    """
    target_proteome, target_predictions, score_min, filter_reference, target_result = _base_context(
        target,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    entrap_predictions = _prediction_path(entrap, prediction_root)
    entrap_result = filter_novel_peptides(
        [entrap_predictions],
        filter_reference,
        replace(_filter_options(), score_min=score_min),
    )

    target_peptides = sorted({normalize_peptide_sequence(peptide) for peptide in target_result.novel_peptides})
    target_scores_all = _best_score_map(target_predictions)
    entrap_scores_all = _best_score_map(entrap_predictions)
    universe_paths = _universe_paths(target, universe_root, prediction_root, universe_subdir)
    target_prediction_universe = _peptide_universe(universe_paths)
    all_entrapment_candidates = {normalize_peptide_sequence(peptide) for peptide in entrap_result.novel_peptides}
    target_predicted = _explained_by_universe(all_entrapment_candidates, target_prediction_universe)
    entrapment_candidates = all_entrapment_candidates - target_predicted
    target_scores = {peptide: target_scores_all[peptide] for peptide in target_peptides if peptide in target_scores_all}
    entrap_scores = {
        peptide: entrap_scores_all[peptide] for peptide in entrapment_candidates if peptide in entrap_scores_all
    }
    entrapment_peptides = _score_match(target_scores, entrap_scores, len(target_peptides), score_min)

    out_dir.mkdir(parents=True, exist_ok=False)
    _write_augmented_fastas(
        target_proteome,
        out_dir,
        target_peptides,
        entrapment_peptides,
        target_result.peptide_to_samples,
    )
    receipt = {
        "target": target,
        "entrap": entrap,
        "r": len(entrapment_peptides) / len(target_peptides),
        "score_min": score_min,
        "n_target": len(target_peptides),
        "n_entrap": len(entrapment_peptides),
        "T_A": target_peptides,
        "E_A": sorted(entrapment_peptides),
        "target_filter": result_receipt(target_result),
        "entrap_filter": result_receipt(entrap_result),
        "target_universe_screen": universe_screen_receipt(),
        "removed_target_predicted": len(target_predicted),
        "removed_target_predicted_exact": len(all_entrapment_candidates & target_prediction_universe),
        "score_match_seed": FOREIGN_SEED,
        "inputs": {
            **_receipt_inputs(target_proteome, target_predictions, contaminant_fastas),
            "entrap_predictions": str(entrap_predictions),
            "target_universe_predictions": [str(path) for path in universe_paths],
            "target_universe_peptides": len(target_prediction_universe),
        },
    }
    (out_dir / "entrapment_sets.json").write_text(json.dumps(receipt, indent=1))
    logger.info(
        "Built {} <- {}: T={} E={} r={:.4f}",
        target,
        entrap,
        len(target_peptides),
        len(entrapment_peptides),
        receipt["r"],
    )


def _shuffle(
    peptide: str,
    rng: random.Random,
    forbidden: set[str],
    universe_lookup_table: dict[str, tuple[str, ...]],
    max_tries: int = 100,
) -> str | None:
    """Draw a shuffle of one peptide that the target never proposed.

    The C-terminal residue stays put so the shuffle remains a tryptic peptide. A draw is rejected
    when the target predicted it, either exactly or up to an equal-mass substitution, for the same
    reason a foreign candidate is: the target's own evidence would support the "false" discovery.
    """
    if len(peptide) < 3:
        return None
    head = list(peptide[:-1])
    tail = peptide[-1]
    for _ in range(max_tries):
        rng.shuffle(head)
        candidate = "".join(head) + tail
        if candidate == peptide or candidate in forbidden:
            continue
        if _candidate_is_explained_by_universe(candidate, forbidden, universe_lookup_table):
            continue
        return candidate
    return None


def filter_candidates(
    peptides: Sequence[str],
    filter_reference: dict[str, str],
    prediction_path: Path,
    workers: int = 1,
) -> FilterResult:
    """Screen candidate sequences against the reference through the production novelty filter.

    The filter reads prediction CSVs, so sequences that did not come from a decoder are
    written in that form to be held to exactly the same reference screen as the de novo sides.
    They have no score of their own and pass no score cutoff.
    """
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": list(peptides),
            "peptide_prediction_detokenized": list(peptides),
            "sequence_with_bags": list(peptides),
            PREDICTION_COLUMN_SCORE: 1.0,
        }
    ).to_csv(prediction_path, index=False)
    return filter_novel_peptides(
        [prediction_path],
        filter_reference,
        _filter_options(),
        workers=workers,
    )


def _build_filtered_shuffles(
    target_peptides: list[str],
    all_target_predictions: set[str],
    filter_reference: dict[str, str],
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    with tempfile.TemporaryDirectory(prefix="entrapment-shuffle-filter-") as temp_dir:
        directory = Path(temp_dir)

        def screen(candidates: list[tuple[str, str]]) -> tuple[set[str], dict[str, object]]:
            result = filter_candidates(
                [sequence for _, sequence in candidates],
                filter_reference,
                directory / "shuffle_candidates.csv",
            )
            return set(result.novel_peptides), result_receipt(result)

        return build_shuffled_pairs(target_peptides, all_target_predictions, screen)


def build_shuffled_pairs(
    target_peptides: list[str],
    all_target_predictions: set[str],
    screen: Callable[[list[tuple[str, str]]], tuple[set[str], dict[str, object]]],
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    """Pair targets with screened, C-terminus-preserving shuffled controls.

    Every pass draws one shuffle for each target still without a control and
    screens the new draws. A target is dropped when no permitted shuffle can be
    drawn or after ``MAX_SHUFFLE_FILTER_ATTEMPTS`` screened shuffles are rejected.
    A drawn shuffle is never proposed again, and later draws may not be
    mass-equivalent to it.

    Parameters
    ----------
    target_peptides : list of str
        Distinct I/L-normalized candidates.
    all_target_predictions : set of str
        Predictions excluded exactly and by mass-equivalent alternatives.
    screen : callable
        Screen newly drawn (target, control) pairs and return the accepted
        control sequences and a screening record.

    Returns
    -------
    tuple
        Sorted pairs, one record per pass and the sorted dropped targets.
    """
    rng = random.Random(SHUFFLED_SEED)  # noqa: S311 - deterministic entrapment shuffling
    universe_lookup_table = _invert_swap_table(build_swap_table())
    forbidden = set(target_peptides) | all_target_predictions
    pairs: dict[str, str] = {}
    active_targets = set(target_peptides)
    rejection_counts: defaultdict[str, int] = defaultdict(int)
    dropped_targets: set[str] = set()
    iterations: list[dict[str, object]] = []
    for iteration in range(100):
        drawn = []
        for target in sorted(active_targets):
            if target in pairs:
                continue
            candidate = _shuffle(target, rng, forbidden, universe_lookup_table)
            if candidate is None:
                active_targets.remove(target)
                dropped_targets.add(target)
                continue
            drawn.append((target, candidate))
            forbidden.add(candidate)
        accepted, record = screen(drawn) if drawn else (set(), {})
        rejected_targets = {target for target, candidate in drawn if candidate not in accepted}
        pairs.update((target, candidate) for target, candidate in drawn if candidate in accepted)
        for target in rejected_targets:
            rejection_counts[target] += 1
        exhausted_targets = {
            target for target in rejected_targets if rejection_counts[target] >= MAX_SHUFFLE_FILTER_ATTEMPTS
        }
        iterations.append(
            {
                "iteration": iteration + 1,
                "candidate_count": len(pairs) + len(rejected_targets),
                "accepted_count": len(pairs),
                "rejected_count": len(rejected_targets),
                "rejected_targets": sorted(rejected_targets),
                "exhausted_targets": sorted(exhausted_targets),
                "filter": record,
            }
        )
        active_targets.difference_update(exhausted_targets)
        dropped_targets.update(exhausted_targets)
        if not (rejected_targets - exhausted_targets):
            return sorted(pairs.items()), iterations, sorted(dropped_targets)
    raise RuntimeError("Shuffled entrapment filtering did not converge after 100 iterations")


def build_shuffled_panel(  # noqa: PLR0913
    target: str,
    out_dir: Path,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
    universe_root: Path | None = None,
    universe_subdir: str = "raw_beam10",
) -> None:
    """Build one contaminant-screened shuffled-entrapment panel.

    Parameters
    ----------
    target : str
        Species whose spectra and reference proteome are searched.
    out_dir : pathlib.Path
        Fresh destination for the receipt and augmented FASTA files.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during filtering.
    universe_root : pathlib.Path | None
        Optional root containing a wider target-prediction universe.
    universe_subdir : str
        Prediction subdirectory below ``universe_root``.
    """
    target_proteome, target_predictions, score_min, filter_reference, target_result = _base_context(
        target,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    target_peptides = sorted({normalize_peptide_sequence(peptide) for peptide in target_result.novel_peptides})
    universe_paths = _universe_paths(target, universe_root, prediction_root, universe_subdir)
    target_prediction_universe = _peptide_universe(universe_paths)
    pairs, shuffle_iterations, dropped_targets = _build_filtered_shuffles(
        target_peptides,
        target_prediction_universe,
        filter_reference,
    )
    paired_targets = [target_peptide for target_peptide, _ in pairs]
    entrapment_peptides = [entrapment_peptide for _, entrapment_peptide in pairs]

    out_dir.mkdir(parents=True, exist_ok=False)
    _write_augmented_fastas(
        target_proteome,
        out_dir,
        paired_targets,
        entrapment_peptides,
        target_result.peptide_to_samples,
    )
    receipt = {
        "target": target,
        "entrap": "shuffled",
        "r": len(entrapment_peptides) / len(paired_targets),
        "score_min": score_min,
        "n_target": len(paired_targets),
        "n_entrap": len(entrapment_peptides),
        "T_A": paired_targets,
        "E_A": entrapment_peptides,
        "pairs": pairs,
        "dropped_unshufflable_targets": dropped_targets,
        "target_filter": result_receipt(target_result),
        "target_universe_screen": universe_screen_receipt(),
        "shuffle_filter_iterations": shuffle_iterations,
        "shuffle_seed": SHUFFLED_SEED,
        "inputs": {
            **_receipt_inputs(target_proteome, target_predictions, contaminant_fastas),
            "target_universe_predictions": [str(path) for path in universe_paths],
            "target_universe_peptides": len(target_prediction_universe),
        },
    }
    (out_dir / "entrapment_sets.json").write_text(json.dumps(receipt, indent=1))
    logger.info(
        "Built {} shuffled: T={} E={} r={:.4f}",
        target,
        len(paired_targets),
        len(entrapment_peptides),
        receipt["r"],
    )
