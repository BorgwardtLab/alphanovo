"""Prepare Figure 5 inputs from AlphaNovo predictions and measured spectra."""

import csv
import json
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli import candidate_selection, dda_search, extend_fasta
from alphanovo.constants.search import APPENDED_PREFIX, DECOY_PREFIX
from alphanovo.entrapment.controls import prediction_universe, shuffled_controls, write_interleaved_database
from alphanovo.entrapment.panels import shuffled_panel_sets
from alphanovo.utils.anchor_bag_matcher import parse_pattern
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_UNCALIBRATED_SCORE,
)
from alphanovo.utils.fragpipe import write_fragpipe_manifest
from alphanovo.utils.io import concatenate_files, json2dict, read_fasta_records
from alphanovo.utils.peptides import normalize_peptide_sequence

CANDIDATE_SCOPES = ("pooled", "A", "B", "C", "all12")
CONTROLLED_SCOPE = "pooled"
PREDICTION_COLUMNS = frozenset(
    {
        PREDICTION_COLUMN_BAGS,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_UNCALIBRATED_SCORE,
    }
)


def write_json(path: Path, value: dict) -> None:
    """Save the paths and settings for a completed step.

    Parameters
    ----------
    path : Path
        New JSON file; its parent directories are created and an existing file is not overwritten.
    value : dict
        Record to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


def read_cohort(path: Path) -> list[dict]:
    """Read acquisition paths and technical injection numbers.

    The CSV columns are ``sample,group,injection,prediction_csv,mzml``. Technical
    injection numbers identify the fixed folds; other groups leave injection blank.

    Parameters
    ----------
    path : Path
        Cohort CSV.

    Returns
    -------
    list of dict
        One record per acquisition, sorted by sample, with ``run`` set to the sample.
    """
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["run"] = row["sample"]
        if row["group"] == "Technical":
            row["injection"] = int(row["injection"])
    return sorted(rows, key=lambda row: row["sample"])


def cohort_folds(rows: list[dict], folds: dict[str, list[int]]) -> dict:
    """Return splits with eight discovery injections and four held-out injections.

    Parameters
    ----------
    rows : list of dict
        Acquisitions from :func:`read_cohort`.
    folds : dict of str to list of int
        Technical injection numbers held out in each fold.

    Returns
    -------
    dict
        For each fold, the ``discovery`` and ``heldout`` sample names.
    """
    technical = sorted((row for row in rows if row["group"] == "Technical"), key=lambda row: row["injection"])
    return {
        fold: {
            "discovery": [row["sample"] for row in technical if row["injection"] not in injections],
            "heldout": [row["sample"] for row in technical if row["injection"] in injections],
        }
        for fold, injections in folds.items()
    }


def search_populations(rows: list[dict], folds: dict[str, list[int]]) -> list[dict]:
    """List the eleven independent MSFragger searches and rescoring runs.

    Parameters
    ----------
    rows : list of dict
        Acquisitions from :func:`read_cohort`.
    folds : dict of str to list of int
        Technical injection numbers held out in each fold.

    Returns
    -------
    list of dict
        Search ``name``, searched ``run_stems``, the ``candidates`` set appended to
        the reference (None for a reference-only search), and the ``fold``,
        ``condition`` and ``search`` (``standard`` or ``augmented``) the reports
        are labelled with, in submission order.
    """
    all_runs = [row["sample"] for row in rows]
    folds = cohort_folds(rows, folds)
    searches = [
        {
            "name": f"pooled_{search}",
            "run_stems": all_runs,
            "candidates": None if search == "standard" else "pooled",
            "fold": "pooled",
            "condition": f"pooled_{search}",
            "search": search,
        }
        for search in ("standard", "augmented")
    ]
    searches.extend(
        {
            "name": f"crossfit_{fold}_{search}",
            "run_stems": split["heldout"],
            "candidates": None if search == "standard" else fold,
            "fold": fold,
            "condition": "baseline" if search == "standard" else "heldout_augmented",
            "search": search,
        }
        for fold, split in folds.items()
        for search in ("standard", "augmented")
    )
    searches.extend(
        {
            "name": f"all12_{fold}",
            "run_stems": split["heldout"],
            "candidates": "all12",
            "fold": fold,
            "condition": "all_injection_discovery",
            "search": "augmented",
        }
        for fold, split in folds.items()
    )
    return searches


def select_searches(populations: list[dict], *, expanded: bool) -> list[dict]:
    """Keep the searches of the expanded reference, or the reference-only ones.

    Parameters
    ----------
    populations : list of dict
        Searches from :func:`search_populations`.
    expanded : bool
        Whether to keep searches with appended candidates or those without.

    Returns
    -------
    list of dict
        The selected searches in their original order.
    """
    return [population for population in populations if (population["candidates"] is not None) == expanded]


def extract_observations(predictions: pd.DataFrame, selection: dict) -> pd.DataFrame:
    """Select accepted predictions long and resolved enough to become candidates.

    Repeated predictions are kept; I and L are treated as equivalent.

    Parameters
    ----------
    predictions : pandas.DataFrame
        Predictions of one acquisition that passed its calibrated score cutoff.
    selection : dict
        ``min_length`` and ``min_resolved`` thresholds.

    Returns
    -------
    pandas.DataFrame
        Eligible predictions with ``sequence`` and ``normalized_sequence``.
    """
    normalized = predictions[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str).map(normalize_peptide_sequence)
    resolved = predictions[PREDICTION_COLUMN_BAGS].map(
        lambda pattern: sum(len(element) for element in parse_pattern(pattern) if isinstance(element, str)),
        na_action="ignore",
    )
    eligible = predictions[[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_BAGS]].notna().all(axis=1)
    eligible &= normalized.str.fullmatch(r"[A-Z]+", na=False) & normalized.str.len().ge(selection["min_length"])
    eligible &= resolved.ge(selection["min_resolved"])

    frame = predictions.loc[eligible].copy()
    frame["sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    frame["normalized_sequence"] = normalized.loc[eligible]
    return frame


def prepare_inputs(config: dict) -> Path:
    """Filter predictions at the configured predicted error and save the eligible ones per acquisition.

    Each acquisition gets its own calibrated score cutoff from its own predictions, so every discovery
    set is the union of its acquisitions and a held-out acquisition never informs the cutoff of a
    discovery one.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration.

    Returns
    -------
    Path
        ``inputs/COMPLETE.json`` listing acquisitions, folds and searches.
    """
    root = Path(config["paths"]["output_dir"])
    destination = root / "inputs"
    rows = read_cohort(Path(config["cohort"]))

    destination.mkdir(parents=True, exist_ok=False)
    (destination / "observations").mkdir()
    for row in rows:
        row["prediction"] = row.pop("prediction_csv")

    filtered = destination / "candidate_selection"
    candidate_selection.run(
        {
            "paths": {"output_dir": str(filtered)},
            "acquisitions": {row["sample"]: row["prediction"] for row in rows},
            "groups": {row["sample"]: [row["sample"]] for row in rows},
            "filtering": "group",
            "predicted_error": config["selection"]["predicted_error"],
        }
    )
    accepted = pd.read_csv(filtered / "accepted_predictions.csv")

    for row in rows:
        frame = extract_observations(accepted[accepted["raw_name"] == row["sample"]], config["selection"])
        target = destination / "observations" / (row["sample"] + ".parquet")
        frame.to_parquet(target, index=False)
        row["observations"] = str(target)
        logger.info("Prepared {}: {} eligible predictions", row["sample"], len(frame))

    pd.DataFrame([{key: row[key] for key in ("sample", "group", "injection")} for row in rows]).to_csv(
        destination / "cohort.csv", index=False
    )

    value = {
        "runs": rows,
        "folds": cohort_folds(rows, config["folds"]),
        "searches": search_populations(rows, config["folds"]),
    }

    write_json(destination / "COMPLETE.json", value)
    return destination / "COMPLETE.json"


def _search_input(config: dict, name: str, suffix: str) -> Path:
    return Path(config["paths"]["output_dir"]) / "search_inputs" / f"{name}.{suffix}"


def _search_config(config: dict, database: Path, name: str, resources: dict) -> DictConfig:
    overrides = {
        "paths.target_decoy_fasta": str(database),
        "paths.fragpipe_workflow": str(_search_input(config, name, "workflow")),
        "paths.fragpipe_manifest": str(_search_input(config, name, "fp-manifest")),
        "paths.output_dir": str(Path(config["paths"]["output_dir"]) / "searches" / name),
        **{f"msfragger.{key}": value for key, value in config["msfragger"].items()},
        **{f"workflow.stages.search.{key}": resources[key] for key in ("cpus_per_task", "mem_gb")},
    }
    config_dir = here() / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        search_config = compose(
            config_name="dda_search", overrides=[f"{key}={json.dumps(value)}" for key, value in overrides.items()]
        )
    search_config.workflow.stages.search_slices = config["workflow"]["stages"]["search_slices"]
    return search_config


def _prepare_search(config: dict, population: dict, runs: list[dict], database: Path, resources: dict) -> dict:
    name = population["name"]
    mzml = {run["sample"]: run["mzml"] for run in runs}
    write_fragpipe_manifest(
        [Path(mzml[sample]) for sample in population["run_stems"]],
        config["msfragger"]["experiment"],
        _search_input(config, name, "fp-manifest"),
    )

    search_config = _search_config(config, database, name, resources)
    dda_search.prepare_fragpipe_workflow(search_config, database, _search_input(config, name, "workflow"))
    config_path = _search_input(config, name, "yaml")
    OmegaConf.save(search_config, config_path, resolve=True)
    return {
        **population,
        "config": str(config_path),
        "database": str(database),
        "inputs": {key: str(path) for key, path in dda_search.input_paths(search_config).items()},
    }


def prepare_reference_searches(config: dict) -> Path:
    """Build the reference target/decoy FASTA and configurations of the reference-only searches.

    These searches need no predictions or candidates, so they are prepared and run first. When
    ``reference_searches`` names the ``searches`` directory of an earlier run with the same
    references and acquisitions, its reference-only searches are linked under ``searches``
    instead of being searched again.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration.

    Returns
    -------
    Path
        ``REFERENCE.json`` listing the reference FASTAs and the prepared reference-only searches.
    """
    root = Path(config["paths"]["output_dir"])
    targets = _search_input(config, "reference_targets", "faa")
    targets.parent.mkdir(parents=True, exist_ok=False)
    rows = read_cohort(Path(config["cohort"]))

    concatenate_files([Path(config["references"][name]) for name in ("microbial", "human", "contaminant")], targets)
    with targets.open("rb") as handle:
        for line in handle:
            if line.startswith((f">{DECOY_PREFIX}".encode(), f">{APPENDED_PREFIX}".encode())):
                raise ValueError("Reference inputs must contain reference targets without AN entries or decoys")
    standard = _search_input(config, "standard", "faa")
    dda_search.prepare_target_decoys(targets, standard)

    record = {
        "common_reference": str(targets),
        "database": str(standard),
        "searches": [
            _prepare_search(config, population, rows, standard, config["workflow"]["stages"]["reference-search"])
            for population in select_searches(search_populations(rows, config["folds"]), expanded=False)
        ],
    }
    if config["reference_searches"] is not None:
        (root / "searches").mkdir()
        for search in record["searches"]:
            (root / "searches" / search["name"]).symlink_to(here() / config["reference_searches"] / search["name"])
    write_json(root / "REFERENCE.json", record)
    return root / "REFERENCE.json"


def prepare_pooled_controls(config: dict, inputs: dict, targets: Path, reference: Path) -> dict:
    """Pair the pooled candidates with screened shuffled controls.

    A control is a shuffle of its candidate that keeps the C-terminal residue. It must differ
    from every sequence and bag pattern AlphaNovo proposed for any spectrum, at any score and
    beam, and no reference protein may explain it exactly or by mass-equivalent substitutions.
    Candidates without such a shuffle stay in the search unpaired and outside the entrapment
    panel.

    Parameters
    ----------
    config, inputs : dict
        Resolved raw configuration and completed ``prepare_inputs`` record.
    targets : pathlib.Path
        Pooled candidate FASTA.
    reference : pathlib.Path
        Reference targets the controls are screened against.

    Returns
    -------
    dict
        Panel receipt with the pairs, the unpaired candidates and the screen sizes, also saved
        as ``search_inputs/pooled_controls.json``.
    """
    records = list(read_fasta_records(targets))
    candidates = {normalize_peptide_sequence(sequence) for _, sequence in records}
    if len(candidates) != len(records):
        raise ValueError(f"{targets} contains repeated I/L-equivalent candidates")
    workers = config["workflow"]["stages"]["prepare"]["cpus_per_task"]
    universe, patterns = prediction_universe([Path(run["prediction"]) for run in inputs["runs"]], workers)
    logger.info("Screening controls against {} proposed sequences and {} bag patterns", len(universe), len(patterns))
    pairs, iterations, unpaired = shuffled_controls(
        sorted(candidates), universe, patterns, extend_fasta.load_reference_fasta([reference]), workers=workers
    )
    receipt = {
        **shuffled_panel_sets(CONTROLLED_SCOPE, pairs, iterations, unpaired),
        "n_candidates": len(candidates),
        "prediction_universe_sequences": len(universe),
        "prediction_universe_bag_patterns": len(patterns),
    }
    write_json(_search_input(config, "pooled_controls", "json"), receipt)
    logger.info("Paired {} of {} pooled candidates with a control", len(pairs), len(candidates))
    return receipt


def prepare_searches(config: dict, inputs: dict, candidates: dict) -> None:
    """Build target/decoy FASTAs and configurations for the expanded MSFragger searches.

    The pooled candidates are searched beside their shuffled controls from
    :func:`prepare_pooled_controls`; the other candidate sets are searched alone.

    Parameters
    ----------
    config, inputs : dict
        Resolved raw configuration and completed ``prepare_inputs`` record.
    candidates : dict
        Separate pooled, A/B/C discovery and all12 populations, each containing
        ``targets`` and complete ``retention`` paths.
    """
    if set(candidates) != set(CANDIDATE_SCOPES):
        raise ValueError("Candidate construction must cover pooled, A, B, C and all12 independently")
    root = Path(config["paths"]["output_dir"])
    reference = json2dict(root / "REFERENCE.json")

    databases = {}
    for scope in CANDIDATE_SCOPES:
        targets = Path(candidates[scope]["targets"])
        databases[scope] = _search_input(config, scope, "faa")
        if scope == CONTROLLED_SCOPE:
            controls = prepare_pooled_controls(config, inputs, targets, Path(reference["common_reference"]))
            write_interleaved_database(targets, Path(reference["database"]), controls["pairs"], databases[scope])
            continue
        additions = _search_input(config, f"{scope}_additions", "faa")
        dda_search.prepare_target_decoys(targets, additions)
        concatenate_files([Path(reference["database"]), additions], databases[scope])
        additions.unlink()

    record = {
        "common_reference": reference["common_reference"],
        "controls": str(_search_input(config, "pooled_controls", "json")),
        "searches": [
            *reference["searches"],
            *(
                _prepare_search(
                    config,
                    population,
                    inputs["runs"],
                    databases[population["candidates"]],
                    config["workflow"]["stages"]["search"],
                )
                for population in select_searches(inputs["searches"], expanded=True)
            ),
        ],
        "candidate_populations": candidates,
        "selection": config["selection"],
    }

    write_json(root / "PREPARED.json", record)


def search_one(config: dict, name: str) -> None:
    """Run one MSFragger search with the configured digestion and modification settings.

    Parameters
    ----------
    config : dict
        Resolved Figure 5 configuration.
    name : str
        Search prepared under ``search_inputs``.
    """
    search_config = OmegaConf.load(_search_input(config, name, "yaml"))
    dda_search.run_dda_search(search_config, scratch_root=Path(config["scratch_root"]))
