"""Build contaminant-screened foreign and shuffled entrapment FASTAs."""

import hashlib
import json
import random
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, FilterResult, _append_to_fasta, filter_novel_peptides
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence

MIN_SCORE = 0.9
MASS_EQUIV_MAX_SUBSTITUTIONS = 2
FOREIGN_SEED = 1234
SHUFFLED_SEED = 20260722
SCORE_BINS = 40
MAX_SHUFFLE_FILTER_ATTEMPTS = 20
UNIVERSE_MATCH_DIRECTION = "target_prediction_to_candidate"
DEFAULT_PREDICTION_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/dark/JBMR")
DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR")
# The panels intact.py reruns with intact appended peptides, and the longest peptide their
# libraries and searches hold, so the longest counted panel member.
INTACT_PANEL_PREFIX = "intact_screened"
SEARCHABLE_MAX_LENGTH = 30
DEFAULT_PROTEOME_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/databases/proteomes/jbmr")
CONTAMINANT_DIR = Path(__file__).resolve().parent / "contaminants"
DEFAULT_CONTAMINANT_FASTAS = (CONTAMINANT_DIR / "crap_ccp.fasta", CONTAMINANT_DIR / "haogroup_universal.fasta")

app = typer.Typer(add_completion=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def validate_foreign_panel_inputs(
    target: str,
    entrap: str,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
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
        Target proteome, target predictions, and entrapment predictions.
    """
    load_contaminant_records(contaminant_fastas)
    return (
        _proteome_path(target, proteome_dir),
        _prediction_path(target, prediction_root),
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


def _peptide_universe(paths: list[Path]) -> set[str]:
    """I/L-normalized peptides appearing anywhere in the given prediction CSVs."""
    peptides: set[str] = set()
    for path in paths:
        frame = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified"]).dropna()
        peptides.update(
            frame["peptide_prediction_detokenized_unmodified"]
            .astype(str)
            .str.strip()
            .str.upper()
            .map(normalize_peptide_sequence)
        )
    return peptides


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
    """Filter settings for both sides of the panel.

    Two composed mass-equivalent substitutions are used rather than one: a prediction that
    reaches a reference peptide by two confusions is a peptidoform of that peptide and is not
    a novel sequence, so leaving it in the panel would credit the extension with a discovery
    the reference already explains. Doubly deamidated peptidoforms are the common case.
    """
    return FilterOptions(
        score_min=MIN_SCORE,
        use_anchor_bags=True,
        use_mass_equiv=True,
        mass_equiv_max_substitutions=MASS_EQUIV_MAX_SUBSTITUTIONS,
        require_full_coverage=True,
    )


def _best_score_map(prediction_csv: Path) -> dict[str, float]:
    frame = pd.read_csv(
        prediction_csv,
        usecols=["peptide_prediction_detokenized_unmodified", "score"],
    ).dropna()
    frame["peptide"] = (
        frame["peptide_prediction_detokenized_unmodified"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(normalize_peptide_sequence)
    )
    return frame.groupby("peptide")["score"].max().to_dict()


def _score_match(
    target_scores: dict[str, float],
    candidate_scores: dict[str, float],
    requested: int,
    seed: int = FOREIGN_SEED,
) -> list[str]:
    """Draw candidates reproducing the target side's score histogram.

    Candidates are binned in sorted order, not in the order the caller's mapping happens to
    yield: that mapping is built from a set of sequences, whose iteration order changes with
    the interpreter's hash seed, and the seeded shuffle below would then permute a differently
    ordered list in every process and select a different entrapment side each build.
    """
    rng = random.Random(seed)  # noqa: S311 - deterministic experiment sampling
    width = (1.0 - MIN_SCORE) / SCORE_BINS

    def bin_index(score: float) -> int:
        return min(SCORE_BINS - 1, max(0, int((score - MIN_SCORE) / width)))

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


def _result_receipt(result: FilterResult) -> dict[str, object]:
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
        target_proteome,
        target_extended,
        target_peptides,
        peptide_to_samples=target_samples,
        prefix="alphanovo",
    )
    extended = out_dir / "extended.fasta"
    _append_to_fasta(
        target_extended,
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
) -> tuple[Path, Path, dict[str, str], FilterResult]:
    target_proteome = _proteome_path(target, proteome_dir)
    target_predictions = _prediction_path(target, prediction_root)
    target_records = parse_fasta(target_proteome)
    contaminant_records = load_contaminant_records(contaminant_fastas)
    filter_reference = build_filter_reference(target_records, contaminant_records)
    target_result = filter_novel_peptides(
        [target_predictions],
        filter_reference,
        _filter_options(),
    )
    return target_proteome, target_predictions, filter_reference, target_result


def _receipt_inputs(
    target_proteome: Path,
    target_predictions: Path,
    contaminant_fastas: Sequence[Path],
) -> dict[str, object]:
    return {
        "target_proteome": str(target_proteome),
        "target_proteome_sha256": _sha256(target_proteome),
        "target_predictions": str(target_predictions),
        "target_predictions_sha256": _sha256(target_predictions),
        "contaminant_fastas": [str(path) for path in contaminant_fastas],
        "contaminant_fastas_sha256": [_sha256(path) for path in contaminant_fastas],
    }


def build_foreign_panel(  # noqa: PLR0913
    target: str,
    entrap: str,
    out_dir: Path,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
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
    target_proteome, target_predictions, filter_reference, target_result = _base_context(
        target,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    entrap_predictions = _prediction_path(entrap, prediction_root)
    entrap_result = filter_novel_peptides(
        [entrap_predictions],
        filter_reference,
        _filter_options(),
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
    entrapment_peptides = _score_match(target_scores, entrap_scores, len(target_peptides))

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
        "n_target": len(target_peptides),
        "n_entrap": len(entrapment_peptides),
        "T_A": target_peptides,
        "E_A": sorted(entrapment_peptides),
        "target_filter": _result_receipt(target_result),
        "entrap_filter": _result_receipt(entrap_result),
        "target_universe_screen": _universe_screen_receipt(),
        "removed_target_predicted": len(target_predicted),
        "removed_target_predicted_exact": len(all_entrapment_candidates & target_prediction_universe),
        "score_match_seed": FOREIGN_SEED,
        "inputs": {
            **_receipt_inputs(target_proteome, target_predictions, contaminant_fastas),
            "entrap_predictions": str(entrap_predictions),
            "entrap_predictions_sha256": _sha256(entrap_predictions),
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


@app.command()
def foreign(  # noqa: PLR0913
    target: str = typer.Option(...),
    entrap: str = typer.Option(...),
    out_dir: Path = typer.Option(...),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    universe_root: Path = typer.Option(
        None, help="Root holding the unselected predictions when admitted rows are a narrowed selection."
    ),
    universe_subdir: str = typer.Option("raw_beam10", help="Sub-directory of the unselected predictions."),
) -> None:
    """Build one contaminant-screened foreign-entrapment panel."""
    build_foreign_panel(
        target,
        entrap,
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
        universe_root,
        universe_subdir,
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


def _filter_candidates(
    peptides: Sequence[str],
    scores: Sequence[float],
    filter_reference: dict[str, str],
    prediction_path: Path,
) -> FilterResult:
    """Screen candidate sequences through the production novelty filter.

    The filter reads prediction CSVs, so sequences that did not come from a decoder are
    written in that form to be held to exactly the same screens as the de novo sides.
    """
    pd.DataFrame(
        {
            "peptide_prediction_detokenized_unmodified": list(peptides),
            "peptide_prediction_detokenized": list(peptides),
            "sequence_with_bags": list(peptides),
            "score": list(scores),
        }
    ).to_csv(prediction_path, index=False)
    return filter_novel_peptides(
        [prediction_path],
        filter_reference,
        _filter_options(),
    )


def _filter_shuffles(
    candidates: dict[str, str],
    target_scores: dict[str, float],
    filter_reference: dict[str, str],
    directory: Path,
) -> FilterResult:
    return _filter_candidates(
        list(candidates.values()),
        [target_scores[target] for target in candidates],
        filter_reference,
        directory / "shuffle_candidates.csv",
    )


def _build_filtered_shuffles(
    target_peptides: list[str],
    target_scores: dict[str, float],
    all_target_predictions: set[str],
    filter_reference: dict[str, str],
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    rng = random.Random(SHUFFLED_SEED)  # noqa: S311 - deterministic entrapment shuffling
    universe_lookup_table = _invert_swap_table(build_swap_table())
    forbidden = set(target_peptides) | all_target_predictions
    candidates: dict[str, str] = {}
    active_targets = set(target_peptides)
    rejection_counts: defaultdict[str, int] = defaultdict(int)
    dropped_targets: set[str] = set()
    audit: list[dict[str, object]] = []

    with tempfile.TemporaryDirectory(prefix="entrapment-shuffle-filter-") as temp_dir:
        directory = Path(temp_dir)
        for iteration in range(100):
            for target in sorted(active_targets):
                if target in candidates:
                    continue
                candidate = _shuffle(target, rng, forbidden, universe_lookup_table)
                if candidate is None:
                    active_targets.remove(target)
                    dropped_targets.add(target)
                    continue
                candidates[target] = candidate
                forbidden.add(candidate)

            result = _filter_shuffles(candidates, target_scores, filter_reference, directory)
            accepted = set(result.novel_peptides)
            rejected_targets = {target for target, candidate in candidates.items() if candidate not in accepted}
            for target in rejected_targets:
                rejection_counts[target] += 1
            exhausted_targets = {
                target for target in rejected_targets if rejection_counts[target] >= MAX_SHUFFLE_FILTER_ATTEMPTS
            }
            audit.append(
                {
                    "iteration": iteration + 1,
                    "candidate_count": len(candidates),
                    "accepted_count": len(accepted),
                    "rejected_count": len(rejected_targets),
                    "rejected_targets": sorted(rejected_targets),
                    "exhausted_targets": sorted(exhausted_targets),
                    "filter": _result_receipt(result),
                }
            )
            for target in rejected_targets:
                del candidates[target]
            active_targets.difference_update(exhausted_targets)
            dropped_targets.update(exhausted_targets)
            if not (rejected_targets - exhausted_targets):
                return sorted(candidates.items()), audit, sorted(dropped_targets)

    raise RuntimeError("Shuffled entrapment filtering did not converge after 100 iterations")


def build_shuffled_panel(  # noqa: PLR0913
    target: str,
    out_dir: Path,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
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
    target_proteome, target_predictions, filter_reference, target_result = _base_context(
        target,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
    )
    target_peptides = sorted({normalize_peptide_sequence(peptide) for peptide in target_result.novel_peptides})
    all_scores = _best_score_map(target_predictions)
    target_scores = {peptide: all_scores[peptide] for peptide in target_peptides}
    universe_paths = _universe_paths(target, universe_root, prediction_root, universe_subdir)
    target_prediction_universe = _peptide_universe(universe_paths)
    pairs, shuffle_audit, dropped_targets = _build_filtered_shuffles(
        target_peptides,
        target_scores,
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
        "n_target": len(paired_targets),
        "n_entrap": len(entrapment_peptides),
        "T_A": paired_targets,
        "E_A": entrapment_peptides,
        "pairs": pairs,
        "dropped_unshufflable_targets": dropped_targets,
        "target_filter": _result_receipt(target_result),
        "target_universe_screen": _universe_screen_receipt(),
        "shuffle_filter_iterations": shuffle_audit,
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


def build_panel(  # noqa: PLR0913
    target: str,
    entrap: str,
    out_dir: Path,
    prediction_root: Path = DEFAULT_PREDICTION_ROOT,
    proteome_dir: Path = DEFAULT_PROTEOME_DIR,
    contaminant_fastas: Sequence[Path] = DEFAULT_CONTAMINANT_FASTAS,
) -> None:
    """Build one panel of either arm.

    Lives here rather than beside the orchestration so that a process pool can
    pickle it by reference when the workflow module itself is ``__main__``.

    Parameters
    ----------
    target : str
        Species whose spectra and reference proteome are searched.
    entrap : str
        Donor species, or ``shuffled`` for the paired control.
    out_dir : pathlib.Path
        Fresh destination for the receipt and augmented FASTA files.
    prediction_root : pathlib.Path
        Root containing each species' prediction CSV.
    proteome_dir : pathlib.Path
        Directory containing the reference proteome FASTA files.
    contaminant_fastas : Sequence[pathlib.Path]
        Contaminant FASTAs screened against during filtering.
    """
    if entrap == "shuffled":
        build_shuffled_panel(target, out_dir, prediction_root, proteome_dir, contaminant_fastas)
    else:
        build_foreign_panel(target, entrap, out_dir, prediction_root, proteome_dir, contaminant_fastas)


@app.command()
def shuffled(  # noqa: PLR0913
    target: str = typer.Option(...),
    out_dir: Path = typer.Option(...),
    prediction_root: Path = typer.Option(DEFAULT_PREDICTION_ROOT),
    proteome_dir: Path = typer.Option(DEFAULT_PROTEOME_DIR),
    contaminant_fastas: list[Path] = typer.Option(list(DEFAULT_CONTAMINANT_FASTAS)),
    universe_root: Path = typer.Option(
        None, help="Root holding the unselected predictions when admitted rows are a narrowed selection."
    ),
    universe_subdir: str = typer.Option("raw_beam10", help="Sub-directory of the unselected predictions."),
) -> None:
    """Build one contaminant-screened shuffled-entrapment panel."""
    build_shuffled_panel(
        target,
        out_dir,
        prediction_root,
        proteome_dir,
        contaminant_fastas,
        universe_root,
        universe_subdir,
    )


if __name__ == "__main__":
    app()
