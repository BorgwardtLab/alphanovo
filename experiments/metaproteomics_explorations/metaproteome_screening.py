"""Select predicted peptides missing from the supplied protein references.

Prediction CSVs supply peptide sequences, modifications and ambiguity bags: an
unresolved interval with known residue counts but unknown order. The shared
``extend_fasta`` filters check exact I/L-equivalent sequences, bags and configured
mass-equivalent replacements. Predictions arrive already filtered at the pseudo-FDR
score cutoff of their acquisition. A match from any discovery prediction excludes the
peptide. Held-out predictions do not affect discovery selection.

Outputs are the retained peptide FASTAs, retention tables and filter counts."""

import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from loguru import logger

from alphanovo.cli import extend_fasta
from alphanovo.utils.io import json2dict
from experiments.metaproteomics_explorations.metaproteome_inputs import PREDICTION_COLUMNS, write_json


def population_candidates(  # noqa: PLR0913
    runs: list[dict],
    predictions: dict[str, Path],
    selected: set[str],
    fasta: dict[str, str],
    options: extend_fasta.FilterOptions,
    workers: int,
) -> tuple[pd.DataFrame, extend_fasta.FilterStats]:
    """Filter one discovery set and retain peptide spellings and prediction counts.

    Parameters
    ----------
    runs : list of dict
        Acquisition records pointing to prediction tables.
    predictions : dict of str to Path
        Prediction CSV for each acquisition, including every observed ambiguity bag.
    selected : set of str
        Acquisitions used to build this discovery set.
    fasta : dict of str to str
        Reference protein sequences indexed by accession.
    options : FilterOptions
        Exact, ambiguity-bag and mass-equivalent filtering settings.
    workers : int
        Processes scanning disjoint slices of the reference.

    Returns
    -------
    tuple of pandas.DataFrame and FilterStats
        One record per distinct I/L-normalized candidate peptide, its retention,
        observed spellings and prediction count, plus filter-stage counts."""
    discovery = [run for run in runs if run["run"] in selected]
    result = extend_fasta.filter_novel_peptides(
        [predictions[run["run"]] for run in discovery], fasta, options, workers=workers
    )
    columns = ["candidate_id", "normalized_sequence", "sequence"]
    frames = [pd.read_parquet(run["observations"], columns=columns) for run in discovery]
    if not frames:
        return pd.DataFrame(columns=[*columns, "literal_sequences", "retained", "observation_count"]), result.stats

    observations = pd.concat(frames, ignore_index=True)
    candidates = observations.groupby(["candidate_id", "normalized_sequence"], as_index=False).agg(
        literal_sequences=("sequence", lambda values: json.dumps(sorted(set(values)))),
        observation_count=("sequence", "size"),
    )
    candidates["sequence"] = candidates.normalized_sequence
    candidates["retained"] = candidates.normalized_sequence.isin(result.novel_peptides)
    logger.info(
        "Shared FASTA screening: {} candidates from {} discovery predictions; {} retained",
        len(candidates),
        len(observations),
        int(candidates.retained.sum()),
    )

    return candidates, result.stats


def discovery_scopes(inputs: dict) -> dict[str, set[str]]:
    """Name the acquisitions that build each discovery set.

    Parameters
    ----------
    inputs : dict
        Prediction table paths and discovery/held-out injection splits.

    Returns
    -------
    dict of str to set of str
        Acquisitions for the pooled cohort, all technical injections and each fold."""
    technical = {run["run"] for run in inputs["runs"] if run["group"] == "Technical"}
    return {
        "pooled": {run["run"] for run in inputs["runs"]},
        "all12": technical,
        **{fold: set(split["discovery"]) for fold, split in inputs["folds"].items()},
    }


def prepare_scope(config: dict, inputs: dict, scope: str) -> dict:
    """Write the candidate FASTA and retention table for one discovery set.

    Discovery sets are independent, so each can run in its own allocation.

    Parameters
    ----------
    config : dict
        Output paths, shared discovery filters and execution resources.
    inputs : dict
        Prediction table paths and discovery/held-out injection splits.
    scope : str
        Discovery set named by ``discovery_scopes``.

    Returns
    -------
    dict
        Target FASTA and retention-table paths for this discovery set."""
    selected = discovery_scopes(inputs)[scope]
    stage = Path(config["paths"]["output_dir"]) / "candidates" / scope
    stage.mkdir(parents=True, exist_ok=False)
    options = extend_fasta.FilterOptions(**config["discovery"])
    fasta = extend_fasta.load_reference_fasta(
        [Path(config["references"][name]) for name in ("microbial", "human", "contaminant")]
    )
    with TemporaryDirectory(prefix=f"discovery-{scope}-", dir=config["scratch_root"]) as temporary:
        predictions = {}
        for run in inputs["runs"]:
            if run["run"] in selected:
                path = Path(temporary) / f"{run['run']}.csv"
                pd.read_parquet(run["observations"], columns=sorted(PREDICTION_COLUMNS)).to_csv(path, index=False)
                predictions[run["run"]] = path
        retention, stats = population_candidates(
            inputs["runs"],
            predictions,
            selected,
            fasta,
            options,
            config["workflow"]["stages"]["candidates"]["cpus_per_task"],
        )
    del fasta

    retention["protein_id"] = retention["candidate_id"].map(lambda value: f"a|alphanovo_{scope}_{value}")
    retention.to_parquet(stage / "retention.parquet", index=False)
    with (stage / "targets.faa").open("x") as handle:
        for row in retention.loc[retention["retained"]].itertuples():
            handle.write(f">{row.protein_id}\n{row.sequence}\n")
    outputs = {"targets": str(stage / "targets.faa"), "retention": str(stage / "retention.parquet")}
    write_json(
        stage / "COMPLETE.json",
        {
            "status": "complete",
            "scope": scope,
            "runs": sorted(selected),
            "outputs": outputs,
            "discovery": asdict(options),
            "filter_counts": asdict(stats),
        },
    )
    return outputs


def combine_candidates(config: dict, inputs: dict) -> dict:
    """Record the completed candidate sets of every discovery set.

    Parameters
    ----------
    config : dict
        Output paths and shared discovery filters.
    inputs : dict
        Prediction table paths and discovery/held-out injection splits.

    Returns
    -------
    dict
        Target FASTA and retention-table paths for each discovery set."""
    root = Path(config["paths"]["output_dir"]) / "candidates"
    options = asdict(extend_fasta.FilterOptions(**config["discovery"]))
    populations = {scope: json2dict(root / scope / "COMPLETE.json")["outputs"] for scope in discovery_scopes(inputs)}
    write_json(root / "COMPLETE.json", {"populations": populations, "discovery": options})
    return populations
