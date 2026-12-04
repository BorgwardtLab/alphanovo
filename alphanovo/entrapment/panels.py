"""Build contaminant-screened foreign and shuffled entrapment panels.

A panel pairs the novel predictions of a target sample with entrapment peptides that the
target cannot contain: novel predictions from another species (foreign) or residue shuffles
of the target predictions themselves (shuffled). Both sides pass the same reference screen
as a FASTA extension, and an entrapment peptide is rejected when the target predicted it,
exactly or through mass-equivalent substitutions. Each panel is written as an extended FASTA
with a record of its peptide sets.

Target predictions are those ``alphanovo.cli.candidate_selection`` accepts for the target at
its calibrated-score cutoff, read from ``<prediction root>/<species>/selection``. Foreign
predictions are the donor's top predictions at or above the target's cutoff, drawn to match the
target's calibrated-score histogram. Each panel also lists the reference forms of the target's
predictions, which the library adds to the reference proteins, and the shuffled panel pairs every
reference spelling with a shuffle in the same pass as its targets.
"""

import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.cli.candidate_selection import PREDICTION_COLUMNS
from alphanovo.cli.extend_fasta import (
    FilterOptions,
    FilterResult,
    _append_to_fasta,
    filter_novel_peptides,
    load_reference_fasta,
)
from alphanovo.utils.data import (
    PREDICTION_COLUMN_CALIBRATED_SCORE,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    canonicalize_predictions,
)
from alphanovo.utils.fasta_mapping import parse_fasta, peptide_search
from alphanovo.utils.mass_equivalent import (
    MassEquivalentSearchOptions,
    build_swap_table,
    find_mass_equivalent_matches,
    generate_variants,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

SELECTION_DIRECTORY = "selection"
ENTRAP_PREDICTIONS_NAME = "entrap_predictions.csv"
REFERENCE_FORMS_NAME = "extended.reference_forms.tsv"
# A shuffle keeps a leading Q or E so that an N-terminal pyro-Glu form can move with it.
PYRO_GLU_RESIDUES = frozenset("QE")
MASS_EQUIV_MAX_SUBSTITUTIONS = 2
FOREIGN_SEED = 1234
SHUFFLED_SEED = 20260722
SCORE_BINS = 40
SHUFFLE_ATTEMPTS = 100
MAX_SHUFFLE_FILTER_ATTEMPTS = 20
UNIVERSE_MATCH_DIRECTION = "target_prediction_to_candidate"
SEARCHABLE_MIN_LENGTH = 7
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
    """Return a species' accepted predictions and the calibrated-score cutoff that selected them.

    Parameters
    ----------
    species : str
        Species whose selection is read.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV and its ``candidate_selection`` output.

    Returns
    -------
    tuple[pathlib.Path, float]
        ``accepted_predictions.csv`` and the pooled cutoff of ``thresholds.csv``.
    """
    directory = prediction_root / species / SELECTION_DIRECTORY
    thresholds = pd.read_csv(directory / "thresholds.csv", index_col="group")
    return directory / "accepted_predictions.csv", float(thresholds.loc["pooled", "threshold"])


def select_donor_predictions(prediction_csv: Path, score_min: float, destination: Path) -> None:
    """Write a donor's top predictions at or above the target's calibrated-score cutoff.

    Parameters
    ----------
    prediction_csv : pathlib.Path
        Donor prediction CSV.
    score_min : float
        Calibrated-score cutoff of the target.
    destination : pathlib.Path
        New CSV with the selection's columns.
    """
    predictions = canonicalize_predictions(pd.read_csv(prediction_csv, usecols=PREDICTION_COLUMNS, engine="pyarrow"))
    predictions[predictions[PREDICTION_COLUMN_CALIBRATED_SCORE] >= score_min].to_csv(destination, index=False)


def validate_foreign_panel_inputs(
    target: str,
    entrap: str,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
) -> None:
    """Validate one foreign panel's source files.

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

    """
    load_reference_fasta(list(contaminant_fastas))
    _proteome_path(target, proteome_dir)
    read_selection(target, prediction_root)
    _prediction_path(entrap, prediction_root)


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


def build_filter_reference(target_records: dict[str, str], contaminant_records: dict[str, str]) -> dict[str, str]:
    """Combine target and contaminant proteins into a filter-only reference.

    Parameters
    ----------
    target_records : dict[str, str]
        Target-proteome FASTA records.
    contaminant_records : dict[str, str]
        Contaminant FASTA records from :func:`alphanovo.cli.extend_fasta.load_reference_fasta`.

    Returns
    -------
    dict[str, str]
        Namespaced records suitable for ``filter_novel_peptides``.
    """
    combined = {f"target::{header}": sequence for header, sequence in target_records.items()}
    combined.update({f"contaminant::{header}": sequence for header, sequence in contaminant_records.items()})
    return combined


def _filter_options() -> FilterOptions:
    """Reference screen for both sides of the panel, applied to selected predictions.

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
    for frame in prediction_frames(
        [prediction_csv], [PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_CALIBRATED_SCORE]
    ):
        for peptide, score in (
            frame.dropna()
            .groupby(PREDICTION_COLUMN_PEPTIDE_UNMODIFIED)[PREDICTION_COLUMN_CALIBRATED_SCORE]
            .max()
            .items()
        ):
            scores[peptide] = max(scores.get(peptide, float("-inf")), score)
    return scores


def _score_match(
    target_scores: dict[str, float],
    candidate_scores: dict[str, float],
    requested: int,
    score_min: float,
) -> list[str]:
    """Draw candidates reproducing the target side's calibrated-score histogram between ``score_min`` and 1.

    Candidates are binned in sorted order, not in the order the caller's mapping happens to
    yield: that mapping is built from a set of sequences, whose iteration order changes with
    the interpreter's hash seed, and the seeded shuffle below would then permute a differently
    ordered list in every process and select a different entrapment side each build.
    """
    rng = random.Random(FOREIGN_SEED)  # noqa: S311 - deterministic experiment sampling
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


def _universe_screen_receipt() -> dict[str, object]:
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
    _append_to_fasta(
        [target_extended],
        out_dir / "extended.fasta",
        entrapment_peptides,
        peptide_to_samples=None,
        prefix="entrap",
    )


def _write_panel(
    out_dir: Path,
    target_proteome: Path,
    entrapment_peptides: list[str],
    target_samples: dict[str, set[str]],
    receipt: dict,
) -> None:
    """Write the augmented FASTAs and the receipt; entrapment entries keep the order they were drawn in."""
    _write_augmented_fastas(target_proteome, out_dir, receipt["T_A"], entrapment_peptides, target_samples)
    (out_dir / "entrapment_sets.json").write_text(json.dumps(receipt, indent=1))
    logger.info(
        "Built {} <- {}: T={} E={} r={:.4f}",
        receipt["target"],
        receipt["entrap"],
        receipt["n_target"],
        receipt["n_entrap"],
        receipt["r"],
    )


def _base_context(
    target: str,
    out_dir: Path,
    prediction_root: Path,
    proteome_dir: Path,
    contaminant_fastas: Sequence[Path],
) -> tuple[Path, Path, float, dict[str, str], FilterResult]:
    """Screen the target's selection and write the reference forms its proteome holds."""
    target_proteome = _proteome_path(target, proteome_dir)
    target_predictions, score_min = read_selection(target, prediction_root)
    target_records = parse_fasta(target_proteome)
    contaminant_records = load_reference_fasta(list(contaminant_fastas))
    filter_reference = build_filter_reference(target_records, contaminant_records)
    target_result = filter_novel_peptides([target_predictions], filter_reference, _filter_options())
    out_dir.mkdir(parents=True, exist_ok=False)
    _write_reference_forms(target_result.reference_forms, target_records, out_dir / REFERENCE_FORMS_NAME)
    return target_proteome, target_predictions, score_min, filter_reference, target_result


def _write_reference_forms(forms: pd.DataFrame, target_records: dict[str, str], destination: Path) -> None:
    """Write the reference forms whose spelling the target proteome contains.

    The library places reference forms on the panel FASTA's proteins, which hold no contaminants,
    so a spelling found only in a contaminant database stays out.
    """
    not_found, _, _ = peptide_search(set(forms["sequence"]), target_records)
    kept = forms[~forms["sequence"].isin(not_found)]
    kept.to_csv(destination, sep="\t", index=False)
    logger.info(
        "Wrote {:,} reference forms to {}; {:,} contaminant-only spellings left out",
        len(kept),
        destination,
        len(not_found),
    )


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
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    donor_predictions = _prediction_path(entrap, prediction_root)
    entrap_predictions = out_dir / ENTRAP_PREDICTIONS_NAME
    select_donor_predictions(donor_predictions, score_min, entrap_predictions)
    entrap_result = filter_novel_peptides([entrap_predictions], filter_reference, _filter_options())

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
        "target_universe_screen": _universe_screen_receipt(),
        "removed_target_predicted": len(target_predicted),
        "removed_target_predicted_exact": len(all_entrapment_candidates & target_prediction_universe),
        "score_match_seed": FOREIGN_SEED,
        "inputs": {
            **_receipt_inputs(target_proteome, target_predictions, contaminant_fastas),
            "entrap_predictions": str(entrap_predictions),
            "donor_predictions": str(donor_predictions),
            "target_universe_predictions": [str(path) for path in universe_paths],
            "target_universe_peptides": len(target_prediction_universe),
        },
    }
    _write_panel(out_dir, target_proteome, entrapment_peptides, target_result.peptide_to_samples, receipt)


def _shuffle(
    peptide: str,
    rng: random.Random,
    rejected: Callable[[str], bool],
    *,
    fixed_n_terminus: bool = False,
) -> str | None:
    """Draw a shuffle of one peptide whose I/L-normalized spelling ``rejected`` does not reject.

    The C-terminal residue stays put so the shuffle remains a tryptic peptide. With
    ``fixed_n_terminus``, the N-terminal residue also stays put, so a modification that requires
    that residue at the N-terminus, such as pyro-Glu, can be carried over.
    """
    if len(peptide) < 3:
        return None
    prefix = peptide[:1] if fixed_n_terminus else ""
    middle = list(peptide[len(prefix) : -1])
    tail = peptide[-1]
    for _ in range(SHUFFLE_ATTEMPTS):
        rng.shuffle(middle)
        candidate = prefix + "".join(middle) + tail
        if not rejected(normalize_peptide_sequence(candidate)):
            return candidate
    return None


def unexplained_by_reference(
    sequences: set[str],
    reference: dict[str, str],
    workers: int = 1,
    *,
    mass_equiv_chunk_size: int | None = None,
    mass_equiv_batch_workers: int = 1,
) -> set[str]:
    """Keep the sequences the reference explains neither exactly nor by mass-equivalent substitutions.

    A shuffle has no anchor bag and no modification, so the reference screen of the predictions
    reduces to the exact search and the variant search up to ``MASS_EQUIV_MAX_SUBSTITUTIONS``.

    Parameters
    ----------
    sequences : set of str
        Candidate sequences in their original spelling.
    reference : dict of str to str
        Reference proteins by header.
    workers : int
        Processes scanning the reference.
    mass_equiv_chunk_size : int or None
        Candidates per reference search batch.
    mass_equiv_batch_workers : int
        Concurrent batches scanning the complete reference.

    Returns
    -------
    set of str
        The sequences no reference protein contains, exactly or as a variant.
    """
    options = MassEquivalentSearchOptions(
        max_substitutions=MASS_EQUIV_MAX_SUBSTITUTIONS,
        include_exact=True,
        chunk_size=mass_equiv_chunk_size,
        batch_workers=mass_equiv_batch_workers,
    )
    return sequences - find_mass_equivalent_matches(sequences, reference, options=options, workers=workers)


def build_shuffled_pairs(
    target_peptides: list[str],
    all_target_predictions: set[str],
    screen: Callable[[list[tuple[str, str]]], set[str]],
    *,
    exclude_previous_draw_variants: bool = True,
    fixed_n_terminal_targets: frozenset[str] = frozenset(),
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    """Pair targets with screened, C-terminus-preserving shuffled controls.

    Every pass draws one shuffle for each target still without a control and
    screens the new draws. A target is dropped when no permitted shuffle can be
    drawn or after ``MAX_SHUFFLE_FILTER_ATTEMPTS`` screened shuffles are rejected.
    A drawn shuffle is never proposed again.

    Parameters
    ----------
    target_peptides : list of str
        Literal candidates with distinct I/L-normalized identities.
    all_target_predictions : set of str
        Predictions excluded exactly and by mass-equivalent alternatives.
    screen : callable
        Screen newly drawn (target, control) pairs and return the accepted
        control sequences.
    exclude_previous_draw_variants : bool
        Exclude mass-equivalent variants of earlier draws as well as predictions.
        The plasma panel applies this exclusion to original predictions only.
    fixed_n_terminal_targets : frozenset of str
        Literal targets whose shuffles also keep the N-terminal residue in place.

    Returns
    -------
    tuple
        Sorted pairs, one record per pass and the sorted dropped targets.
    """
    normalized_targets = {normalize_peptide_sequence(peptide) for peptide in target_peptides}
    if len(normalized_targets) != len(target_peptides):
        raise ValueError("Shuffle targets must have unique I/L-normalized identities")
    rng = random.Random(SHUFFLED_SEED)  # noqa: S311 - deterministic entrapment shuffling
    universe_lookup_table = _invert_swap_table(build_swap_table())
    predicted = normalized_targets | {normalize_peptide_sequence(p) for p in all_target_predictions}
    forbidden = predicted.copy()
    mass_equiv_exclusions = forbidden if exclude_previous_draw_variants else predicted

    def rejected(normalized: str) -> bool:
        # A draw the target predicted, exactly or up to an equal-mass substitution, would let the
        # target's own evidence support the "false" discovery, as for a foreign candidate.
        return normalized in forbidden or _candidate_is_explained_by_universe(
            normalized, mass_equiv_exclusions, universe_lookup_table
        )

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
            candidate = _shuffle(target, rng, rejected, fixed_n_terminus=target in fixed_n_terminal_targets)
            if candidate is None:
                active_targets.remove(target)
                dropped_targets.add(target)
                continue
            drawn.append((target, candidate))
            forbidden.add(normalize_peptide_sequence(candidate))
        accepted = screen(drawn) if drawn else set()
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
                "screened_candidate_count": len(drawn),
                "accepted_count": len(pairs),
                "rejected_count": len(rejected_targets),
                "rejected_targets": sorted(rejected_targets),
                "exhausted_targets": sorted(exhausted_targets),
            }
        )
        active_targets.difference_update(exhausted_targets)
        dropped_targets.update(exhausted_targets)
        if not (rejected_targets - exhausted_targets):
            return sorted(pairs.items()), iterations, sorted(dropped_targets)
    raise RuntimeError("Shuffled entrapment filtering did not converge after 100 iterations")


def shuffled_panel_sets(
    target: str,
    pairs: list[tuple[str, str]],
    iterations: list[dict[str, object]],
    dropped: list[str],
) -> dict[str, object]:
    """Describe a shuffled panel with the receipt keys the FDP estimators read.

    Parameters
    ----------
    target : str
        Name of the target side.
    pairs : list of tuple
        Sorted (target, control) pairs from :func:`build_shuffled_pairs`.
    iterations : list of dict
        One record per screening pass from :func:`build_shuffled_pairs`.
    dropped : list of str
        Targets left without a control.

    Returns
    -------
    dict
        Panel sides, pairing, ratio, dropped targets, screen settings and shuffle seed.
    """
    targets = [peptide for peptide, _ in pairs]
    controls = [control for _, control in pairs]
    return {
        "target": target,
        "entrap": "shuffled",
        "r": len(controls) / len(targets),
        "n_target": len(targets),
        "n_entrap": len(controls),
        "T_A": targets,
        "E_A": controls,
        "pairs": pairs,
        "dropped_unshufflable_targets": dropped,
        "target_universe_screen": _universe_screen_receipt(),
        "shuffle_filter_iterations": iterations,
        "shuffle_seed": SHUFFLED_SEED,
    }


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
    target_proteome, target_predictions, _, filter_reference, target_result = _base_context(
        target,
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    target_peptides = sorted({normalize_peptide_sequence(peptide) for peptide in target_result.novel_peptides})
    reference_spellings = reference_form_spellings(out_dir / REFERENCE_FORMS_NAME)
    shared = sorted(reference_spellings.intersection(target_peptides))
    if shared:
        raise ValueError(f"{len(shared)} reference spellings are also targets, e.g. {shared[:5]}")
    sequences = sorted(reference_spellings.union(target_peptides))
    universe_paths = _universe_paths(target, universe_root, prediction_root, universe_subdir)
    target_prediction_universe = _peptide_universe(universe_paths)
    all_pairs, shuffle_iterations, all_dropped = build_shuffled_pairs(
        sequences,
        target_prediction_universe,
        lambda drawn: unexplained_by_reference({sequence for _, sequence in drawn}, filter_reference),
        fixed_n_terminal_targets=frozenset(sequence for sequence in sequences if sequence[0] in PYRO_GLU_RESIDUES),
    )
    pairs = [(parent, shuffle) for parent, shuffle in all_pairs if parent not in reference_spellings]
    reference_pairs = [(parent, shuffle) for parent, shuffle in all_pairs if parent in reference_spellings]
    receipt = {
        **shuffled_panel_sets(
            target,
            pairs,
            shuffle_iterations,
            [peptide for peptide in all_dropped if peptide not in reference_spellings],
        ),
        "reference_forms": {
            "path": str(out_dir / REFERENCE_FORMS_NAME),
            "length_bounds": [SEARCHABLE_MIN_LENGTH, SEARCHABLE_MAX_LENGTH],
            "n_target_requested": len(reference_spellings),
            "pairs": reference_pairs,
            "unpaired_targets": sorted(reference_spellings.intersection(all_dropped)),
        },
        "target_filter": result_receipt(target_result),
        "inputs": {
            **_receipt_inputs(target_proteome, target_predictions, contaminant_fastas),
            "target_universe_predictions": [str(path) for path in universe_paths],
            "target_universe_peptides": len(target_prediction_universe),
        },
    }
    _write_panel(out_dir, target_proteome, receipt["E_A"], target_result.peptide_to_samples, receipt)


def reference_form_spellings(path: Path) -> set[str]:
    """I/L-normalized reference spellings of a panel's reference forms within the library bounds.

    Parameters
    ----------
    path : pathlib.Path
        Reference forms written by the panel build.

    Returns
    -------
    set of str
        Spellings the shuffled panel pairs with controls.
    """
    sequences = pd.read_csv(path, sep="\t", usecols=["sequence"], dtype=str)["sequence"]
    in_range = sequences[sequences.str.len().between(SEARCHABLE_MIN_LENGTH, SEARCHABLE_MAX_LENGTH)]
    return set(in_range.map(normalize_peptide_sequence))
