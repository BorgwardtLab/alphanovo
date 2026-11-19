"""Write the panel g to j tables from the recorded DIA evidence and the Figure 6 population."""

import json
from pathlib import Path
from typing import cast

import pandas as pd
import typer
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf

from alphanovo.utils.logging import configure_logging
from experiments.trustability.mpnst_inputs import best_precursors, load_report
from experiments.trustability.panel_g_sequence_coverage import coverage_table
from experiments.trustability.panel_hj_rt_cv import cv_table, retention_time_table
from experiments.trustability.panel_i_fragment_agreement import fragment_agreement_table


def require_coverage(required: pd.DataFrame, available: pd.DataFrame, keys: list[str], output: Path) -> None:
    """Report missing evidence keys and stop before producing an incomplete summary.

    Parameters
    ----------
    required : pd.DataFrame
        Selected precursor or fragment identifiers.
    available : pd.DataFrame
        Recorded evidence identifiers.
    keys : list of str
        Columns identifying the evidence, including run and spelling when relevant.
    output : Path
        Coverage report written even when evidence is missing.
    """
    coverage = (
        required[keys].drop_duplicates().merge(available[keys].drop_duplicates(), on=keys, how="left", indicator=True)
    )
    missing = coverage.loc[coverage._merge.eq("left_only"), keys]
    missing.to_csv(output, index=False)
    if not missing.empty:
        raise ValueError(
            f"Missing evidence for {len(missing)} of {len(coverage)} selections; complete coverage report: {output}"
        )


def main(config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False)) -> None:
    """Write the tables from the evidence that ``prep``, ``slice`` and ``merge`` recorded in the work directory."""
    with initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = compose(config.stem)
    cfg = cast("dict", OmegaConf.to_container(figures.mpnst, resolve=True))
    inputs, settings = cfg["inputs"], cfg["settings"]
    work, output = Path(cfg["outputs"]["work"]), Path(cfg["outputs"]["tables"])
    output.mkdir(parents=True, exist_ok=True)
    configure_logging(output / "tables.log")
    report = load_report(Path(inputs["report"]), Path(inputs["detections"]), settings)
    best = best_precursors(report)
    recorded = pd.read_parquet(work / "accepted.parquet")
    require_coverage(best, recorded, ["Run", "sequence", "charge"], output / "missing_recorded_selections.csv")
    selected = best.rename(columns={"charge": "precursor_charge"})
    observed = pd.read_parquet(work / "observed_all.parquet").rename(columns={"run": "Run"})
    keys = ["Run", "sequence", "precursor_charge"]
    require_coverage(selected, observed, keys, output / "missing_measured_fragments.csv")
    observed = observed.merge(selected[keys], on=keys, how="inner", validate="many_to_one")
    predicted = pd.read_parquet(work / "predicted_grid.parquet")
    require_coverage(selected, predicted, ["sequence", "precursor_charge"], output / "missing_library_fragments.csv")
    rt = retention_time_table(report, Path(inputs["speclib"]))
    require_coverage(rt, rt.loc[rt.library_rt.notna()], ["sequence", "charge"], output / "missing_library_rt.csv")
    outputs = {
        "panel_g_sequence_coverage": coverage_table(best, observed),
        "panel_h_rt": rt,
        "panel_i_fragment_agreement": fragment_agreement_table(
            best, observed, predicted, settings["min_shared_fragments"]
        ),
        "panel_j_cv": cv_table(report, settings["min_replicates_for_cv"]),
    }
    for name, table in outputs.items():
        table.to_csv(output / f"{name}.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    summary = {name: table.groupby("side").size().to_dict() for name, table in outputs.items()}
    (output / "population_counts.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("Figure 3 counts: {}", summary)


if __name__ == "__main__":
    typer.run(main)
