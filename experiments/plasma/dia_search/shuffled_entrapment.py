"""Add shuffled controls to the searched plasma FASTA and score their DIA-NN hits."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import typer
from Bio.SeqIO.FastaIO import SimpleFastaParser
from loguru import logger

from alphanovo.entrapment.controls import group_patterns, matching_patterns, prediction_universe
from alphanovo.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from alphanovo.entrapment.panels import SHUFFLED_SEED, build_shuffled_pairs, unexplained_by_reference
from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report, read_diann_report
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.logging import configure_logging
from experiments.entrapment.intact import (
    FORMS_NAME,
    form_rows,
    predicted_forms,
    requires_n_terminus,
    searchable_forms,
    transfer_forms,
)
from experiments.plasma.provenance.provenance_common import load_config

FASTA_NAME = "uniprot_contaminants_an_shuffled.fasta"
app = typer.Typer(add_completion=False)


@dataclass(frozen=True)
class ControlPreparationOptions:
    """Library length and resource settings for paired plasma controls.

    Parameters
    ----------
    min_length, max_length : int
        Library peptide-length bounds.
    mass_equiv_chunk_size : int or None
        Candidate batch size for reference mass-equivalence screening.
    mass_equiv_batch_workers : int
        Concurrent candidate batches, each expanding variants and scanning the
        full reference with one process.
    workers : int
        Processes scanning reference slices for exact and bag matching, also used
        by mass-equivalence matching when mass_equiv_batch_workers is one.
    """

    min_length: int
    max_length: int
    mass_equiv_chunk_size: int | None = None
    mass_equiv_batch_workers: int = 1
    workers: int = 1


def supported_target_forms(
    peptides: list[str], prediction_paths: list[Path]
) -> tuple[dict[str, set[tuple[tuple[int, str], ...]]], pd.DataFrame]:
    """Collect the predicted forms DIA-NN can search, retaining literal FASTA sequence identities.

    Parameters
    ----------
    peptides : list[str]
        Literal target peptides from the searched FASTA.
    prediction_paths : list[pathlib.Path]
        Plasma prediction tables supplying modification forms.

    Returns
    -------
    tuple[dict[str, set[tuple[tuple[int, str], ...]]], pandas.DataFrame]
        Searchable target modification sets and targets left without a searchable form.
    """
    predicted = predicted_forms(prediction_paths, set(peptides), min_score=None, use_exported_names=True)
    kept, unsearchable = searchable_forms(pd.DataFrame(form_rows(dict.fromkeys(peptides, "target"), predicted)))
    supported = defaultdict(set)
    for row in kept.itertuples(index=False):
        names = row.mods.split(";") if row.mods else []
        sites = [int(site) for site in row.mod_sites.split(";")] if row.mod_sites else []
        supported[row.sequence].add(tuple(zip(sites, names, strict=True)))
    return dict(supported), unsearchable


def n_terminal_residue_targets(forms: dict[str, set[tuple[tuple[int, str], ...]]]) -> frozenset[str]:
    """Return targets with a form whose modification AlphaBase defines only on the first residue.

    Example
    -------
    >>> from experiments.plasma.dia_search.shuffled_entrapment import n_terminal_residue_targets
    >>> sorted(n_terminal_residue_targets({
    ...     "QAMSK": {((1, "Gln->pyro-Glu@Q^Any_N-term"),)},
    ...     "MAQSK": {((1, "Oxidation@M"),), ((0, "Acetyl@Any_N-term"),)},
    ... }))
    ['QAMSK']
    """
    return frozenset(
        target
        for target, target_forms in forms.items()
        if any(requires_n_terminus(name) for form in target_forms for _, name in form)
    )


def _write_augmented_fasta(source_fasta: Path, destination: Path, excluded: set[str], controls: list[str]) -> None:
    with source_fasta.open() as source, destination.open("x") as output:
        for header, sequence in SimpleFastaParser(source):
            if header.split(maxsplit=1)[0] not in excluded:
                output.write(f">{header}\n{sequence}\n")
        for index, control in enumerate(controls, start=1):
            output.write(f">a|entrap_{index}|entrap_{index}\n{control}\n")


def _shuffled_controls(
    target_forms: dict[str, set[tuple[tuple[int, str], ...]]],
    universe: set[str],
    patterns: set[str],
    reference: dict[str, str],
    options: ControlPreparationOptions,
) -> tuple[list[tuple[str, str]], list[dict[str, object]], list[str]]:
    """Pair targets with shuffles, recording each pass's bag collisions in the plasma receipt.

    Shuffles are screened against every prediction's bag patterns, then against
    the reference. Only original predictions, not earlier draws, exclude
    mass-equivalent shuffles. Shuffles of targets with an N-terminal residue modification keep
    that residue, so the control carries the modification.
    """
    ambiguity = group_patterns(patterns)
    screens = []

    def screen(drawn: list[tuple[str, str]]) -> set[str]:
        sequences = {sequence for _, sequence in drawn}
        collisions = matching_patterns(sequences, ambiguity)
        screens.append(
            {
                "ambiguity_rejected": len(collisions),
                "prediction_bag_collisions": {
                    target: {"shuffle": sequence, "pattern": collisions[sequence]}
                    for target, sequence in drawn
                    if sequence in collisions
                },
            }
        )
        return unexplained_by_reference(
            sequences - collisions.keys(),
            reference,
            options.workers,
            mass_equiv_chunk_size=options.mass_equiv_chunk_size,
            mass_equiv_batch_workers=options.mass_equiv_batch_workers,
        )

    pairs, iterations, dropped = build_shuffled_pairs(
        sorted(target_forms),
        universe,
        screen,
        exclude_previous_draw_variants=False,
        fixed_n_terminal_targets=n_terminal_residue_targets(target_forms),
    )
    passes = iter(screens)
    for iteration in iterations:
        iteration["filter"] = next(passes) if iteration["screened_candidate_count"] else {}
    return pairs, iterations, dropped


def prepare_panel(
    source_fasta: Path,
    prediction_paths: list[Path],
    output_dir: Path,
    *,
    form_prediction_paths: list[Path],
    options: ControlPreparationOptions,
) -> dict:
    """Append controls for supported targets, preserving retained FASTA identifiers and sequence spelling.

    Parameters
    ----------
    source_fasta : pathlib.Path
        Existing UniProt, contaminants and AlphaNovo FASTA.
    prediction_paths : list[pathlib.Path]
        All plasma prediction CSVs, used without score filtering for collision checks.
    output_dir : pathlib.Path
        Fresh directory for the augmented FASTA, appended forms and pairing receipt.
    form_prediction_paths : list[pathlib.Path]
        Per-acquisition predictions retained by the selected score thresholds.
    options : ControlPreparationOptions
        Form selection, library length bounds and screening batch size.

    Returns
    -------
    dict
        Pairing receipt containing literal sequences and the shared filter audit.

    Raises
    ------
    ValueError
        If no usable pairs remain or required prediction evidence is missing.
    """
    records = parse_fasta(source_fasta)
    targets = {header: sequence for header, sequence in records.items() if header.startswith("a|alphanovo_")}
    reference = {header: sequence for header, sequence in records.items() if not header.startswith("a|")}
    if not targets or not reference or len(targets) + len(reference) != len(records):
        raise ValueError("Expected reference proteins and only AlphaNovo appended records in the source FASTA")
    if not prediction_paths:
        raise ValueError("No plasma prediction CSVs found")
    outside_length = {
        header: sequence
        for header, sequence in targets.items()
        if not options.min_length <= len(sequence) <= options.max_length
    }
    peptides = sorted({sequence for header, sequence in targets.items() if header not in outside_length})
    universe, prediction_bags = prediction_universe(prediction_paths, required_bag_lengths=set(map(len, peptides)))

    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "prepare.log")
    target_forms, unsearchable = supported_target_forms(peptides, form_prediction_paths)
    excluded = set(unsearchable["sequence"])
    excluded_records = {header: sequence for header, sequence in targets.items() if sequence in excluded}
    peptides = sorted(target_forms)
    unsearchable.to_csv(output_dir / "unsearchable_targets.tsv", sep="\t", index=False)
    if not peptides:
        raise ValueError("No targets have a searchable predicted form")
    fixed_n_terminal = n_terminal_residue_targets(target_forms)
    logger.info("Keeping the N-terminal residue in the shuffles of {} targets", len(fixed_n_terminal))
    logger.info(
        "Pairing {} targets against {} predictions and {} reference records",
        len(peptides),
        len(universe),
        len(reference),
    )
    pairs, audit, dropped = _shuffled_controls(target_forms, universe, prediction_bags, reference, options)
    dropped_set = set(dropped)
    unpaired_records = {header: sequence for header, sequence in targets.items() if sequence in dropped_set}
    pd.DataFrame(
        [
            {"record": header, "sequence": sequence, "reason": reason}
            for reason, removed in (
                ("outside_library_length", outside_length),
                ("no_searchable_form", excluded_records),
                ("no_accepted_shuffle", unpaired_records),
            )
            for header, sequence in removed.items()
        ],
        columns=["record", "sequence", "reason"],
    ).to_csv(output_dir / "excluded_targets.tsv", sep="\t", index=False)
    receipt = {
        "complete": False,
        "target": "plasma",
        "entrap": "shuffled",
        "shuffle_seed": SHUFFLED_SEED,
        "n_target_requested": len(peptides),
        "n_target": len(pairs),
        "n_entrap": len(pairs),
        "T_A": [target for target, _ in pairs],
        "E_A": [control for _, control in pairs],
        "pairs": pairs,
        "unpaired_targets": dropped,
        "unpaired_records": unpaired_records,
        "excluded_length_records": outside_length,
        "excluded_unsearchable_records": excluded_records,
        "fixed_n_terminal_targets": sorted(fixed_n_terminal),
        "library_length_bounds": {"min": options.min_length, "max": options.max_length},
        "shuffle_filter_iterations": audit,
        "inputs": {
            "source_fasta": str(source_fasta),
            "prediction_paths": [str(path) for path in prediction_paths],
            "prediction_universe_peptides": len(universe),
            "prediction_bag_patterns": len(prediction_bags),
            "reference_records": len(reference),
            "target_records": len(targets),
        },
        "prediction_bag_screen": "all rows; full sequence; symbolic unordered bags; I/L-normalized",
    }
    receipt_path = output_dir / "entrapment_sets.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if not pairs:
        raise ValueError(f"No usable target/control pairs remain; see {receipt_path}")

    controls = {control: transfer_forms(target, control, target_forms[target]) for target, control in pairs}
    forms = pd.DataFrame(
        form_rows({target: "target" for target, _ in pairs}, target_forms)
        + form_rows(dict.fromkeys(controls, "entrapment"), controls)
    )
    forms.to_csv(output_dir / FORMS_NAME, sep="\t", index=False)
    receipt["appended_forms"] = {
        "path": str(output_dir / FORMS_NAME),
        "prediction_paths": [str(path) for path in form_prediction_paths],
        "target_forms": int((forms["side"] == "target").sum()),
        "control_forms": int((forms["side"] == "entrapment").sum()),
    }
    _write_augmented_fasta(
        source_fasta,
        output_dir / FASTA_NAME,
        set(outside_length) | set(excluded_records) | set(unpaired_records),
        receipt["E_A"],
    )
    receipt["complete"] = True
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    logger.info("Excluded {} targets without an accepted shuffle", len(dropped))
    logger.info("Wrote {} complete target/control pairs to {}", len(pairs), output_dir)
    return receipt


def write_selected_predictions(source: Path, prediction_paths: list[Path], directory: Path) -> list[Path]:
    """Recover original prediction rows selected by acquisition, spectrum and beam.

    Parameters
    ----------
    source : pathlib.Path
        Pooled pseudo-FDR candidate CSV containing raw_name, spec_idx and beam_rank.
    prediction_paths : list[pathlib.Path]
        Original prediction tables, including the exported modified sequences.
    directory : pathlib.Path
        Fresh prediction directory used by forms and peptide projection.

    Returns
    -------
    list[pathlib.Path]
        Per-acquisition prediction tables.
    """
    frame = pd.read_csv(source, keep_default_na=False, na_values=[""])
    originals = {path.stem.removesuffix("_predictions"): path for path in prediction_paths}
    directory.mkdir(parents=True, exist_ok=False)
    paths = []
    keys = ["spec_idx", "beam_rank"]
    for raw_name, group in frame.groupby("raw_name", sort=False):
        original = pd.read_csv(originals[raw_name], keep_default_na=False, na_values=[""])
        selected = original.set_index(keys, drop=False, verify_integrity=True).loc[
            pd.MultiIndex.from_frame(group[keys])
        ]
        selected = selected.reset_index(drop=True).assign(raw_name=raw_name, group=group["group"].to_numpy())
        path = directory / f"{raw_name}_predictions.csv"
        selected.to_csv(path, index=False)
        paths.append(path)
    return paths


def summarize_report(frame: pd.DataFrame, receipt: dict, policy: DIAReportPolicy, max_length: int) -> pd.DataFrame:
    """Apply plasma acceptance and shared FDP estimators to pooled and per-run hits.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete DIA-NN report, including Run, Protein.Ids and Stripped.Sequence.
    receipt : dict
        Completed preparation receipt.
    policy : DIAReportPolicy
        Observation-level acceptance policy with a minimum peptide length.
    max_length : int
        Longest counted intact peptide.

    Returns
    -------
    pandas.DataFrame
        Counted database populations, distinct I/L-normalized discoveries and FDP
        percentages. Each peptide is ranked by its lowest accepted PEP.
    """
    if not receipt["complete"]:
        raise ValueError("Cannot analyze an incompletely paired panel")
    if policy.min_peptide_length is None:
        raise ValueError("A minimum peptide length is required")
    targets, controls = panel_sides(receipt, policy.min_peptide_length, max_length)
    pairs = panel_pairs(receipt, policy.min_peptide_length, max_length)
    if not targets or not controls:
        raise ValueError("No target/control pairs in the counted length range")
    accepted = filter_accepted_report(frame, policy)
    accepted = accepted.loc[accepted["Stripped.Sequence"].str.len() <= max_length]
    hits = flag_entrapment_hits(
        accepted, accepted["Protein.Ids"], accepted["Stripped.Sequence"], policy.min_peptide_length
    )
    subsets = [("pooled", "", hits)]
    subsets.extend(("run", run, hits.loc[hits["Run"] == run]) for run in sorted(frame["Run"].unique()))
    rows = []
    for scope, run, subset in subsets:
        rows.append(
            {
                "scope": scope,
                "Run": run,
                "counting_unit": "distinct I/L-normalized peptide",
                "database_targets": len(targets),
                "database_controls": len(controls),
                "min_length": policy.min_peptide_length,
                "max_length": max_length,
                "q_value_max": policy.q_value_max,
                "pep_value_max": policy.pep_value_max,
                **estimate_panel(subset, targets, controls, pairs, "PEP", higher_is_better=False),
            }
        )
    return pd.DataFrame(rows)


def prepare(config: dict) -> None:
    """Prepare one accepted control per retained plasma target and record all exclusions.

    Parameters
    ----------
    config : dict
        Resolved plasma configuration; the stage reads its ``shuffled_entrapment`` section.
    """
    settings = config["shuffled_entrapment"]
    prediction_paths = sorted(Path(settings["prediction_dir"]).glob(settings["prediction_pattern"]))
    form_paths = write_selected_predictions(
        Path(settings["selected_predictions_csv"]), prediction_paths, Path(settings["form_prediction_dir"])
    )
    prepare_panel(
        Path(settings["source_fasta"]),
        prediction_paths,
        Path(settings["target_dir"]),
        form_prediction_paths=form_paths,
        options=ControlPreparationOptions(
            min_length=settings["library_min_length"],
            max_length=settings["library_max_length"],
            mass_equiv_chunk_size=settings["mass_equiv_chunk_size"],
            mass_equiv_batch_workers=settings["mass_equiv_batch_workers"],
            workers=settings["workers"],
        ),
    )


def analyze(settings: dict) -> None:
    """Write pooled and per-run FDP percentages and their counted populations.

    Parameters
    ----------
    settings : dict
        Resolved plasma configuration with the ``shuffled_entrapment`` and ``acceptance_policy`` sections.
    """
    config = settings["shuffled_entrapment"]
    policy = DIAReportPolicy(**settings["acceptance_policy"])
    report_path = Path(config["report"])
    columns = ["Run", "Protein.Ids", "Stripped.Sequence", "PEP", "Decoy", *policy.enabled_thresholds]
    frame, _ = read_diann_report(report_path, columns)
    receipt = json.loads(Path(config["receipt"]).read_text())
    summary = summarize_report(frame, receipt, policy, config["library_max_length"])
    output_dir = Path(config["analysis_dir"])
    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "analysis.log")
    summary.to_csv(output_dir / "fdp.tsv", sep="\t", index=False)
    logger.info("Wrote FDP summaries to {}\n{}", output_dir, summary.to_string(index=False))


@app.command("prepare")
def prepare_command(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Prepare the shuffled controls from a plasma configuration file."""
    prepare(load_config(config_path))


@app.command("analyze")
def analyze_command(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Summarize the entrapment search from a plasma configuration file."""
    analyze(load_config(config_path))


if __name__ == "__main__":
    app()
