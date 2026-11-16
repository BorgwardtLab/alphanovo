"""Prepare Figure 5 inputs from AlphaNovo predictions and measured spectra."""

import csv
import json
import shutil
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from pyprojroot import here

from alphanovo.cli import dda_search, pseudo_fdr
from alphanovo.utils.data import (
    PREDICTION_COLUMN_BAGS,
    PREDICTION_COLUMN_PEPTIDE_MODIFIED,
    PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
    PREDICTION_COLUMN_SCORE,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

CANDIDATE_SCOPES = ("pooled", "A", "B", "C", "all12")
PREDICTION_COLUMNS = frozenset(
    {
        PREDICTION_COLUMN_BAGS,
        PREDICTION_COLUMN_PEPTIDE_MODIFIED,
        PREDICTION_COLUMN_PEPTIDE_UNMODIFIED,
        PREDICTION_COLUMN_SCORE,
    }
)


def read_json(path: Path) -> dict:
    """Read a required JSON object.

    Parameters
    ----------
    path : Path
        JSON file holding one object.

    Returns
    -------
    dict
        The decoded object.
    """
    return json.loads(path.read_text())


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


def load_config(path: Path) -> dict:
    """Read a Figure 5 YAML file.

    Parameters
    ----------
    path : Path
        Configuration containing cohort, references, search, tools, resources and workflow stages.

    Returns
    -------
    dict
        Configuration with interpolations resolved and its own path under ``configuration``.
    """
    value = OmegaConf.to_container(OmegaConf.load(path), resolve=True, throw_on_missing=True)
    value["configuration"] = str(path.resolve())
    return value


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
        Search ``name``, searched ``run_stems`` and the ``candidates`` set appended to
        the reference (None for a reference-only search), in submission order.
    """
    all_runs = [row["sample"] for row in rows]
    folds = cohort_folds(rows, folds)
    searches = [
        {
            "name": f"pooled_{condition}",
            "run_stems": all_runs,
            "candidates": None if condition == "standard" else "pooled",
        }
        for condition in ("standard", "augmented")
    ]
    searches.extend(
        {
            "name": f"crossfit_{fold}_{condition}",
            "run_stems": split["heldout"],
            "candidates": None if condition == "standard" else fold,
        }
        for fold, split in folds.items()
        for condition in ("standard", "augmented")
    )
    searches.extend(
        {"name": f"all12_{fold}", "run_stems": split["heldout"], "candidates": "all12"} for fold, split in folds.items()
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
        Predictions of one acquisition that passed its pseudo-FDR score cutoff.
    selection : dict
        ``min_length`` and ``min_resolved`` thresholds.

    Returns
    -------
    pandas.DataFrame
        Eligible predictions with ``sequence``, ``normalized_sequence`` and ``candidate_id``.
    """
    normalized = predictions[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].astype(str).map(normalize_peptide_sequence)
    resolved = (
        predictions[PREDICTION_COLUMN_BAGS]
        .astype("string")
        .str.replace(r"\[[^\]]*\]", "", regex=True)
        .str.count(r"[A-Z]")
    )
    eligible = predictions[[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED, PREDICTION_COLUMN_BAGS]].notna().all(axis=1)
    eligible &= normalized.str.fullmatch(r"[A-Z]+", na=False) & normalized.str.len().ge(selection["min_length"])
    eligible &= resolved.ge(selection["min_resolved"])

    frame = predictions.loc[eligible].copy()
    frame["sequence"] = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    frame["normalized_sequence"] = normalized.loc[eligible]
    frame["candidate_id"] = frame["normalized_sequence"]
    return frame


def prepare_inputs(config: dict) -> Path:
    """Filter predictions at the configured pseudo-FDR and save the eligible ones per acquisition.

    Labels are the accepted matches of the pooled reference-only search. Each acquisition gets its
    own score cutoff from its own labelled spectra, so every discovery set is the union of its
    acquisitions and a held-out acquisition never informs the cutoff of a discovery one. A
    prediction agrees with its label under the reference matching rule of ``discovery``.

    Parameters
    ----------
    config : dict
        Resolved configuration from :func:`load_config`.

    Returns
    -------
    Path
        ``inputs/COMPLETE.json`` listing acquisitions, folds, settings and searches.
    """
    root = Path(config["paths"]["output_dir"])
    destination = root / "inputs"
    rows = read_cohort(Path(config["cohort"]))
    sources = {"cohort": config["cohort"], "configuration": config["configuration"]}
    for group in ("references", "taxonomy", "linkage"):
        sources.update({f"{group}.{name}": path for name, path in config[group].items()})
    sources["food_catalogue"] = config["food_catalogue"]
    sources.update({f"search.{name}": config["search"][name] for name in ("workflow",)})

    destination.mkdir(parents=True, exist_ok=False)
    (destination / "observations").mkdir()
    for row in rows:
        row["prediction"] = row.pop("prediction_csv")

    filtering = destination / "pseudo_fdr.yaml"
    filtered = destination / "pseudo_fdr"
    OmegaConf.save(
        OmegaConf.create(
            {
                "paths": {"output_dir": str(filtered)},
                "acquisitions": {row["sample"]: row["prediction"] for row in rows},
                "psm_reports": [
                    str(path) for path in dda_search.find_psm_reports(root / "searches" / "pooled_standard")
                ],
                "groups": {row["sample"]: [row["sample"]] for row in rows},
                "filtering": "group",
                "fdr": config["selection"]["fdr"],
                "mass_equiv_max_substitutions": config["discovery"]["mass_equiv_max_substitutions"],
            }
        ),
        filtering,
    )
    pseudo_fdr.main(filtering)
    accepted = pd.read_csv(filtered / "accepted_predictions.csv")

    for row in rows:
        frame = extract_observations(accepted[accepted["raw_name"] == row["sample"]], config["selection"])
        target = destination / "observations" / (row["sample"] + ".parquet")
        frame.to_parquet(target, index=False)
        row["observations"] = str(target)
        row["eligible_observations"] = len(frame)
        logger.info("Prepared {}: {} eligible predictions", row["sample"], len(frame))

    pd.DataFrame([{key: row[key] for key in ("sample", "group", "injection")} for row in rows]).to_csv(
        destination / "cohort.csv", index=False
    )

    value = {
        "sources": sources,
        "runs": rows,
        "folds": cohort_folds(rows, config["folds"]),
        "selection": config["selection"],
        "discovery": config["discovery"],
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
        **{f"tools.{key}": config["tools"][key] for key in ("fragpipe", "tools_folder", "java_home")},
        "msfragger.ram_gb": config["resources"]["ram_gb"],
        "msfragger.workflow_template": config["search"]["workflow"],
        "msfragger.database_slices": config["search"]["database_slices"],
        "msfragger.experiment": config["search"]["experiment"],
        **{f"workflow.stages.search.{key}": resources[key] for key in ("cpus_per_task", "mem_gb", "timeout_min")},
        "workflow.executor.slurm_max_num_timeout": 0,
        "workflow.executor.folder": str(Path(config["paths"]["output_dir"]) / "logs" / name / "%j"),
    }
    config_dir = here() / "config"
    with initialize_config_dir(version_base="1.3", config_dir=str(config_dir)):
        return compose(
            config_name="dda_search", overrides=[f"{key}={json.dumps(value)}" for key, value in overrides.items()]
        )


def _concatenate(paths: list[Path], destination: Path) -> None:
    with destination.open("xb") as output:
        for path in paths:
            with path.open("rb") as source:
                shutil.copyfileobj(source, output, 8 * 1024 * 1024)
            output.write(b"\n")


def _prepare_search(config: dict, population: dict, runs: list[dict], database: Path, resources: dict) -> dict:
    name = population["name"]
    mzml = {run["sample"]: run["mzml"] for run in runs}
    with _search_input(config, name, "fp-manifest").open("x") as handle:
        for sample in population["run_stems"]:
            handle.write(f"{mzml[sample]}\t{config['search']['experiment']}\t\tDDA\n")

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

    These searches need no candidates, and their accepted matches label the spectra on which the
    prediction score cutoffs are calibrated, so they are prepared and run first. When
    ``reference_searches`` names the ``searches`` directory of an earlier run with the same
    references and acquisitions, its reference-only searches are linked under ``searches``
    instead of being searched again.

    Parameters
    ----------
    config : dict
        Resolved configuration from :func:`load_config`.

    Returns
    -------
    Path
        ``REFERENCE.json`` listing the reference FASTAs and the prepared reference-only searches.
    """
    root = Path(config["paths"]["output_dir"])
    targets = _search_input(config, "reference_targets", "faa")
    targets.parent.mkdir(parents=True, exist_ok=False)
    rows = read_cohort(Path(config["cohort"]))

    _concatenate([Path(config["references"][name]) for name in ("microbial", "human", "contaminant")], targets)
    with targets.open("rb") as handle:
        for line in handle:
            if line.startswith((b">rev_", b">a|alphanovo")):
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
            (root / "searches" / search["name"]).symlink_to(Path(config["reference_searches"]) / search["name"])
    write_json(root / "REFERENCE.json", record)
    return root / "REFERENCE.json"


def prepare_searches(config: dict, inputs: dict, candidates: dict) -> Path:
    """Build target/decoy FASTAs and configurations for the expanded MSFragger searches.

    Parameters
    ----------
    config, inputs : dict
        Resolved raw configuration and completed ``prepare_inputs`` record.
    candidates : dict
        Separate pooled, A/B/C discovery and all12 populations, each containing
        ``targets`` and complete ``retention`` paths.

    Returns
    -------
    Path
        ``PREPARED.json`` listing FASTAs, settings and paths of all eleven searches.
    """
    if set(candidates) != set(CANDIDATE_SCOPES):
        raise ValueError("Candidate construction must cover pooled, A, B, C and all12 independently")
    root = Path(config["paths"]["output_dir"])
    reference = read_json(root / "REFERENCE.json")

    databases = {}
    for scope in CANDIDATE_SCOPES:
        additions = _search_input(config, f"{scope}_additions", "faa")
        dda_search.prepare_target_decoys(Path(candidates[scope]["targets"]), additions)
        databases[scope] = _search_input(config, scope, "faa")
        _concatenate([Path(reference["database"]), additions], databases[scope])
        additions.unlink()

    record = {
        "raw_inputs": str(root / "inputs" / "COMPLETE.json"),
        "common_reference": reference["common_reference"],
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
    return root / "PREPARED.json"


def search_one(config: dict, name: str) -> Path:
    """Run one MSFragger search with the configured digestion and modification settings.

    Parameters
    ----------
    config : dict
        Resolved configuration from :func:`load_config`.
    name : str
        Search prepared under ``search_inputs``.

    Returns
    -------
    Path
        The search's ``COMPLETE.json``.
    """
    root = Path(config["paths"]["output_dir"])
    search_config = OmegaConf.load(_search_input(config, name, "yaml"))
    dda_search.run_dda_search(search_config, scratch_root=Path(config["scratch_root"]))
    return root / "searches" / name / "COMPLETE.json"
