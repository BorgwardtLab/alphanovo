"""Add shuffled controls to the searched plasma FASTA and score their DIA-NN hits."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import typer
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.cli.pseudo_fdr import _encode_predictions
from alphanovo.entrapment.controls import shuffled_controls
from alphanovo.entrapment.estimators import estimate_panel, flag_entrapment_hits, panel_pairs, panel_sides
from alphanovo.entrapment.panels import SHUFFLED_SEED
from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report, read_diann_report
from alphanovo.utils.fasta_mapping import parse_fasta
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.intact import (
    ALPHABET,
    FORMS_NAME,
    _form_rows,
    prediction_form,
    searchable_forms,
    transfer_forms,
)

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
    """Collect supported predicted forms, retaining literal FASTA sequence identities.

    Parameters
    ----------
    peptides : list[str]
        Literal target peptides from the searched FASTA.
    prediction_paths : list[pathlib.Path]
        Plasma prediction tables supplying modification forms.

    Returns
    -------
    tuple[dict[str, set[tuple[tuple[int, str], ...]]], pandas.DataFrame]
        Supported target modification sets and targets left without a supported form.
    """
    targets = {normalize_peptide_sequence(peptide): peptide for peptide in peptides}
    predicted = defaultdict(set)
    columns = ["peptide_prediction_detokenized_unmodified", "peptide_prediction_detokenized"]
    for path in prediction_paths:
        rows = pd.read_csv(path, usecols=columns, keep_default_na=False, na_values=[""]).dropna()
        normalized = rows[columns[0]].map(normalize_peptide_sequence)
        selected = normalized.isin(targets)
        sequences = normalized.loc[selected]
        encoded = _encode_predictions(rows.loc[selected, columns[1]], ALPHABET)
        for sequence, tokens in zip(sequences, encoded, strict=True):
            parsed, modifications = prediction_form(tokens)
            if normalize_peptide_sequence(parsed) != sequence:
                raise ValueError(f"Prediction spells {parsed} but declares {sequence} in {path}")
            predicted[targets[sequence]].add(modifications)
    missing = set(peptides).difference(predicted)
    if missing:
        raise ValueError(f"Missing prediction forms for {len(missing)} targets, including {sorted(missing)[:3]}")
    kept, unsearchable = searchable_forms(pd.DataFrame(_form_rows(dict.fromkeys(peptides, "target"), predicted)))
    supported = defaultdict(set)
    for row in kept.itertuples(index=False):
        names = row.mods.split(";") if row.mods else []
        sites = [int(site) for site in row.mod_sites.split(";")] if row.mod_sites else []
        supported[row.sequence].add(tuple(zip(sites, names, strict=True)))
    return dict(supported), unsearchable


def _write_augmented_fasta(source_fasta: Path, destination: Path, excluded: set[str], controls: list[str]) -> None:
    with source_fasta.open("rb") as source, destination.open("xb") as output:
        keep = True
        last_byte = b"\n"
        for line in source:
            if line.startswith(b">"):
                keep = line[1:].split(maxsplit=1)[0].decode() not in excluded
            if keep:
                output.write(line)
                last_byte = line[-1:]
        if last_byte != b"\n":
            output.write(b"\n")
        for index, control in enumerate(controls, start=1):
            output.write(f">a|entrap_{index}|entrap_{index}\n{control}\n".encode())


def _prediction_screen(prediction_paths: list[Path], target_lengths: set[int]) -> tuple[set[str], set[str], dict]:
    universe: set[str] = set()
    bag_patterns: set[str] = set()
    missing_bags_outside_target_lengths = 0
    prediction_rows = 0
    for path in prediction_paths:
        frame = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "sequence_with_bags"])
        frame = frame.dropna(subset=["peptide_prediction_detokenized_unmodified"])
        patterns = frame["sequence_with_bags"].astype("string")
        missing = patterns.isna() | patterns.str.strip().eq("")
        if (missing & frame["peptide_prediction_detokenized_unmodified"].str.len().isin(target_lengths)).any():
            raise ValueError(f"Missing prediction bags in {path}; disjointness cannot be established")
        universe.update(frame["peptide_prediction_detokenized_unmodified"].map(normalize_peptide_sequence))
        bag_patterns.update(patterns.loc[~missing].map(normalize_peptide_sequence))
        missing_bags_outside_target_lengths += int(missing.sum())
        prediction_rows += len(frame)
    return (
        universe,
        bag_patterns,
        {
            "prediction_paths": [str(path) for path in prediction_paths],
            "prediction_universe_peptides": len(universe),
            "prediction_bag_patterns": len(bag_patterns),
            "prediction_rows": prediction_rows,
            "missing_bags_outside_target_lengths": missing_bags_outside_target_lengths,
        },
    )


def prepare_panel(
    source_fasta: Path,
    prediction_paths: list[Path],
    output_dir: Path,
    *,
    form_prediction_paths: list[Path],
    options: ControlPreparationOptions,
) -> dict:
    """Append controls for supported targets, preserving retained FASTA record bytes.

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
    universe, prediction_bags, prediction_metadata = _prediction_screen(prediction_paths, set(map(len, peptides)))

    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "prepare.log")
    target_forms, unsearchable = supported_target_forms(peptides, form_prediction_paths)
    excluded = set(unsearchable["sequence"])
    excluded_records = {header: sequence for header, sequence in targets.items() if sequence in excluded}
    peptides = sorted(target_forms)
    unsearchable.to_csv(output_dir / "unsearchable_targets.tsv", sep="\t", index=False)
    logger.info("Excluded {} targets without a supported predicted form", len(excluded))
    if not peptides:
        raise ValueError("No targets have a supported predicted form")
    logger.info(
        "Pairing {} targets against {} predictions and {} reference records",
        len(peptides),
        len(universe),
        len(reference),
    )
    pairs, audit, dropped = shuffled_controls(
        peptides,
        universe,
        prediction_bags,
        reference,
        workers=options.workers,
        mass_equiv_chunk_size=options.mass_equiv_chunk_size,
        mass_equiv_batch_workers=options.mass_equiv_batch_workers,
        exclude_previous_draw_variants=False,
    )
    dropped_set = set(dropped)
    unpaired_records = {header: sequence for header, sequence in targets.items() if sequence in dropped_set}
    pd.DataFrame(
        [
            {"record": header, "sequence": sequence, "reason": reason}
            for reason, removed in (
                ("outside_library_length", outside_length),
                ("no_supported_form", excluded_records),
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
        "excluded_unsearchable_records": excluded_records,
        "excluded_length_records": outside_length,
        "library_length_bounds": {"min": options.min_length, "max": options.max_length},
        "shuffle_filter_iterations": audit,
        "inputs": {
            "source_fasta": str(source_fasta),
            **prediction_metadata,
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
        _form_rows({target: "target" for target, _ in pairs}, target_forms)
        + _form_rows(dict.fromkeys(controls, "entrapment"), controls)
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


@app.command()
def prepare(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Prepare one accepted control per retained plasma target and record all exclusions."""
    config = OmegaConf.load(config_path).shuffled_entrapment
    prediction_paths = sorted(Path(config.prediction_dir).glob(config.prediction_pattern))
    form_paths = write_selected_predictions(
        Path(config.selected_predictions_csv), prediction_paths, Path(config.form_prediction_dir)
    )
    prepare_panel(
        Path(config.source_fasta),
        prediction_paths,
        Path(config.target_dir),
        form_prediction_paths=form_paths,
        options=ControlPreparationOptions(
            min_length=config.library_min_length,
            max_length=config.library_max_length,
            mass_equiv_chunk_size=config.mass_equiv_chunk_size,
            mass_equiv_batch_workers=config.mass_equiv_batch_workers,
            workers=config.workers,
        ),
    )


@app.command()
def analyze(config_path: Path = typer.Option(..., exists=True, dir_okay=False)) -> None:
    """Write pooled and per-run FDP percentages and their counted populations."""
    config = OmegaConf.load(config_path).shuffled_entrapment
    report_path = Path(config.report)
    columns = ["Run", "Protein.Ids", "Stripped.Sequence", "PEP"]
    if "Decoy" in pq.read_schema(report_path).names:
        columns.append("Decoy")
    frame, _ = read_diann_report(report_path, columns, fdr_columns=("Q.Value",))
    receipt = json.loads(Path(config.receipt).read_text())
    policy = DIAReportPolicy(
        q_value_max=config.q_value_max,
        global_q_value_max=None,
        pep_value_max=config.pep_value_max,
        min_peptide_length=config.min_peptide_length,
    )
    summary = summarize_report(frame, receipt, policy, config.max_peptide_length)
    output_dir = Path(config.analysis_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    configure_logging(output_dir / "analysis.log")
    summary.to_csv(output_dir / "fdp.tsv", sep="\t", index=False)
    (output_dir / "analysis.json").write_text(
        json.dumps(
            {
                "report": str(report_path),
                "receipt": str(config.receipt),
                "acceptance": policy.to_dict(),
                "max_peptide_length": config.max_peptide_length,
                "score": "lowest accepted PEP",
                "fdp_unit": "percent",
                "reference_shared_assignments": "excluded per observation",
            },
            indent=2,
        )
        + "\n"
    )
    logger.info("Wrote FDP summaries to {}\n{}", output_dir, summary.to_string(index=False))


if __name__ == "__main__":
    app()
