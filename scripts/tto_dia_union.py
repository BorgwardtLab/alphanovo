"""Build and evaluate fair union libraries for batch TTO DIA confirmation."""

import json
from pathlib import Path
from typing import Annotated

import pandas as pd
import pyarrow.parquet as pq
import typer
import yaml

from alphanovo.tto.batch import BatchManifest, load_batch_manifest
from alphanovo.utils.anchor_bag_matcher import normalize_il

app = typer.Typer(add_completion=False, no_args_is_help=True)
CONFIG_NAMES = ("baseline", *(f"config_{index:02d}" for index in range(12)))
PRODUCTION_CONFIG_NAMES = ("baseline", "config_00", "config_02")


def _prediction_path(manifest: BatchManifest, injection_name: str, config_name: str) -> Path:
    if config_name == "baseline":
        injection = next(item for item in manifest.injections if item.name == injection_name)
        return injection.self_label_speclib.parent / "adapted_predictions.csv"
    return manifest.output_dir / f"held_out_{injection_name}" / config_name / "adapted_predictions.csv"


def build_union(
    manifest: BatchManifest,
    output_dir: Path,
    score_threshold: float = 0.9,
    *,
    production_root: Path | None = None,
) -> None:
    """Build one common FASTA, membership table, and per-condition DIA file lists."""
    output_dir.mkdir(parents=True, exist_ok=True)
    membership_frames: list[pd.DataFrame] = []
    config_names = CONFIG_NAMES if production_root is None else PRODUCTION_CONFIG_NAMES
    for injection in manifest.injections:
        for config_name in config_names:
            if production_root is None:
                path = _prediction_path(manifest, injection.name, config_name)
            elif config_name == "baseline":
                path = production_root / "baseline" / "injections" / injection.name / "predictions.csv"
            else:
                path = production_root / config_name / "injections" / injection.name / "adapted_predictions.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing completed TTO predictions: {path}")
            frame = pd.read_csv(path, usecols=["spec_idx", "sequence", "score"])
            frame["sequence"] = frame["sequence"].fillna("").astype(str).str.strip().str.upper()
            frame["sequence"] = frame["sequence"].map(normalize_il)
            frame["score"] = pd.to_numeric(frame["score"], errors="raise")
            frame = frame[(frame["score"] >= score_threshold) & frame["sequence"].str.fullmatch(r"[A-Z]+")]
            frame = frame[frame["sequence"].str.len().between(8, 14)]
            grouped = frame.groupby("sequence", as_index=False).agg(
                max_score=("score", "max"), spectra=("spec_idx", "nunique")
            )
            grouped.insert(0, "config", config_name)
            grouped.insert(0, "condition", injection.name)
            membership_frames.append(grouped)
    membership = pd.concat(membership_frames, ignore_index=True)
    membership.to_csv(output_dir / "membership.csv", index=False)

    union_sequences = sorted(membership["sequence"].unique())
    reference_text = manifest.fasta.read_text(encoding="utf-8")
    if not reference_text.endswith("\n"):
        reference_text += "\n"
    with (output_dir / "extended.fasta").open("w", encoding="utf-8") as handle:
        handle.write(reference_text)
        for index, sequence in enumerate(union_sequences, start=1):
            handle.write(f">a|alphanovo_union_{index}|alphanovo_union_{index}\n{sequence}\n")

    filelist_dir = output_dir / "filelists"
    filelist_dir.mkdir(exist_ok=True)
    for injection in manifest.injections:
        pd.DataFrame(
            {"project": [f"HumanP1_{injection.name}"] * len(injection.dia_raws), "file": injection.dia_raws}
        ).to_csv(filelist_dir / f"HumanP1_{injection.name}_DIA.csv", index=False)
    (output_dir / "union_stats.json").write_text(
        json.dumps(
            {
                "score_threshold": score_threshold,
                "conditions": len(manifest.injections),
                "configurations": len(config_names),
                "configuration_names": list(config_names),
                "membership_rows": len(membership),
                "union_sequences": len(union_sequences),
                "dia_raws": sum(len(injection.dia_raws) for injection in manifest.injections),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def build_full_finetune_production_union(  # noqa: PLR0913
    manifest: BatchManifest,
    output_dir: Path,
    vector_production_root: Path,
    full_production_root: Path,
    full_config_name: str,
    score_threshold: float = 0.9,
) -> None:
    """Build the promoted full-model, vector, and baseline production union.

    Parameters
    ----------
    manifest : BatchManifest
        Eight-condition production manifest.
    output_dir : pathlib.Path
        Destination for the common union artifacts.
    vector_production_root : pathlib.Path
        Existing production root containing baseline and vector ``config_02``.
    full_production_root : pathlib.Path
        Root containing the promoted full-model production outputs.
    full_config_name : str
        Promoted full-model configuration directory name.
    score_threshold : float
        Minimum prediction confidence included in the union.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    arm_names = ("baseline", "vector_config_02", f"full_{full_config_name}")
    membership_frames: list[pd.DataFrame] = []
    for injection in manifest.injections:
        paths = {
            "baseline": vector_production_root / "baseline" / "injections" / injection.name / "predictions.csv",
            "vector_config_02": (
                vector_production_root / "config_02" / "injections" / injection.name / "adapted_predictions.csv"
            ),
            f"full_{full_config_name}": (
                full_production_root / full_config_name / "injections" / injection.name / "adapted_predictions.csv"
            ),
        }
        for arm_name, prediction_path in paths.items():
            if not prediction_path.is_file():
                raise FileNotFoundError(f"Missing completed production predictions: {prediction_path}")
            frame = pd.read_csv(prediction_path, usecols=["spec_idx", "sequence", "score"])
            frame["sequence"] = frame["sequence"].fillna("").astype(str).str.strip().str.upper().map(normalize_il)
            frame["score"] = pd.to_numeric(frame["score"], errors="raise")
            frame = frame[(frame["score"] >= score_threshold) & frame["sequence"].str.fullmatch(r"[A-Z]+")]
            frame = frame[frame["sequence"].str.len().between(8, 14)]
            grouped = frame.groupby("sequence", as_index=False).agg(
                max_score=("score", "max"),
                spectra=("spec_idx", "nunique"),
            )
            grouped.insert(0, "config", arm_name)
            grouped.insert(0, "condition", injection.name)
            membership_frames.append(grouped)

    membership = pd.concat(membership_frames, ignore_index=True)
    membership.to_csv(output_dir / "membership.csv", index=False)
    union_sequences = sorted(membership["sequence"].unique())
    reference_text = manifest.fasta.read_text(encoding="utf-8")
    if not reference_text.endswith("\n"):
        reference_text += "\n"
    with (output_dir / "extended.fasta").open("w", encoding="utf-8") as handle:
        handle.write(reference_text)
        for index, sequence in enumerate(union_sequences, start=1):
            handle.write(f">a|alphanovo_union_{index}|alphanovo_union_{index}\n{sequence}\n")

    filelist_dir = output_dir / "filelists"
    filelist_dir.mkdir(exist_ok=True)
    for injection in manifest.injections:
        pd.DataFrame(
            {"project": [f"HumanP1_{injection.name}"] * len(injection.dia_raws), "file": injection.dia_raws}
        ).to_csv(filelist_dir / f"HumanP1_{injection.name}_DIA.csv", index=False)
    (output_dir / "union_stats.json").write_text(
        json.dumps(
            {
                "score_threshold": score_threshold,
                "conditions": len(manifest.injections),
                "configurations": len(arm_names),
                "configuration_names": list(arm_names),
                "full_config_name": full_config_name,
                "membership_rows": len(membership),
                "union_sequences": len(union_sequences),
                "dia_raws": sum(len(injection.dia_raws) for injection in manifest.injections),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def build_screen_union(  # noqa: C901, PLR0913
    manifest: BatchManifest,
    sweep_root: Path,
    grid: Path,
    conditions: tuple[str, ...],
    output_dir: Path,
    score_threshold: float = 0.9,
    *,
    control_grid: Path | None = None,
) -> None:
    """Build a common DIA search space for an arbitrary held-out screen."""
    output_dir.mkdir(parents=True, exist_ok=True)
    grid_rows = pd.read_csv(grid)
    control_rows = pd.read_csv(control_grid) if control_grid is not None else pd.DataFrame()
    if not control_rows.empty and not {"name", "prediction_path"}.issubset(control_rows.columns):
        raise ValueError("Screen control grid requires name and prediction_path columns.")
    sweep_names = grid_rows["name"].astype(str).tolist()
    control_paths = (
        dict(zip(control_rows["name"].astype(str), control_rows["prediction_path"].astype(str), strict=True))
        if not control_rows.empty
        else {}
    )
    config_names = ("baseline", *sweep_names, *control_paths)
    if len(config_names) != len(set(config_names)):
        raise ValueError("Screen configuration and control names must be unique.")
    injection_by_name = {injection.name: injection for injection in manifest.injections}
    unknown = set(conditions) - set(injection_by_name)
    if unknown:
        raise KeyError(f"Unknown screen conditions: {sorted(unknown)}")
    membership_frames: list[pd.DataFrame] = []
    for condition in conditions:
        injection = injection_by_name[condition]
        for config_name in config_names:
            if config_name == "baseline":
                path = injection.self_label_speclib.parent / "adapted_predictions.csv"
            elif config_name in control_paths:
                path = Path(control_paths[config_name].format(condition=condition))
            else:
                path = sweep_root / "folds" / f"held_out_{condition}" / config_name / "adapted_predictions.csv"
            if not path.is_file():
                raise FileNotFoundError(f"Missing completed screen predictions: {path}")
            frame = pd.read_csv(path, usecols=["spec_idx", "sequence", "score"])
            frame["sequence"] = frame["sequence"].fillna("").astype(str).str.strip().str.upper().map(normalize_il)
            frame["score"] = pd.to_numeric(frame["score"], errors="raise")
            frame = frame[(frame["score"] >= score_threshold) & frame["sequence"].str.fullmatch(r"[A-Z]+")]
            frame = frame[frame["sequence"].str.len().between(8, 14)]
            grouped = frame.groupby("sequence", as_index=False).agg(
                max_score=("score", "max"),
                spectra=("spec_idx", "nunique"),
            )
            grouped.insert(0, "config", config_name)
            grouped.insert(0, "condition", condition)
            membership_frames.append(grouped)
    membership = pd.concat(membership_frames, ignore_index=True)
    membership.to_csv(output_dir / "membership.csv", index=False)
    union_sequences = sorted(membership["sequence"].unique())
    reference_text = manifest.fasta.read_text(encoding="utf-8")
    if not reference_text.endswith("\n"):
        reference_text += "\n"
    with (output_dir / "extended.fasta").open("w", encoding="utf-8") as handle:
        handle.write(reference_text)
        for index, sequence in enumerate(union_sequences, start=1):
            handle.write(f">a|alphanovo_union_{index}|alphanovo_union_{index}\n{sequence}\n")
    filelist_dir = output_dir / "filelists"
    filelist_dir.mkdir(exist_ok=True)
    for condition in conditions:
        injection = injection_by_name[condition]
        pd.DataFrame(
            {"project": [f"HumanP1_{condition}"] * len(injection.dia_raws), "file": injection.dia_raws}
        ).to_csv(filelist_dir / f"HumanP1_{condition}_DIA.csv", index=False)
    (output_dir / "union_stats.json").write_text(
        json.dumps(
            {
                "score_threshold": score_threshold,
                "conditions": list(conditions),
                "configuration_names": list(config_names),
                "configurations": len(config_names),
                "controls": list(control_paths),
                "membership_rows": len(membership),
                "union_sequences": len(union_sequences),
                "dia_raws": sum(len(injection_by_name[name].dia_raws) for name in conditions),
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


def write_production_dia_configs(
    manifest: BatchManifest,
    output_dir: Path,
    template_dir: Path,
) -> None:
    """Write per-condition DIA search configs for a production union.

    Parameters
    ----------
    manifest : BatchManifest
        Batch conditions to configure.
    output_dir : pathlib.Path
        Production DIA union root.
    template_dir : pathlib.Path
        Directory containing the validated condition YAML templates.
    """
    config_dir = output_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    for injection in manifest.injections:
        template_path = template_dir / f"{injection.name}.yaml"
        raw = yaml.safe_load(template_path.read_text(encoding="utf-8"))
        raw["paths"]["reference_fasta"] = str(output_dir / "extended.fasta")
        raw["paths"]["output_dir"] = str(output_dir / "conditions" / injection.name)
        raw["paths"]["dia_files"] = str(output_dir / "filelists" / f"HumanP1_{injection.name}_DIA.csv")
        (config_dir / template_path.name).write_text(
            yaml.safe_dump(raw, sort_keys=False),
            encoding="utf-8",
        )


def rank_full_finetune_screen(  # noqa: PLR0913
    pooled_results: Path,
    grid: Path,
    output: Path,
    *,
    total_threshold: int = 18_736,
    replicate_threshold: int = 17_905,
    reference_config: str | None = None,
) -> dict:
    """Apply a promotion gate and rank passing full-finetune arms."""
    pooled = pd.read_csv(pooled_results)
    grid_rows = pd.read_csv(grid)
    if reference_config is not None:
        reference = pooled[pooled["config"] == reference_config]
        if len(reference) != 1:
            raise ValueError(
                f"Expected one pooled row for reference config {reference_config!r}, found {len(reference)}."
            )
        total_threshold = int(reference.iloc[0]["confirmed"])
        replicate_threshold = int(reference.iloc[0]["confirmed_2plus_replicates"])
    candidates = pooled.merge(grid_rows, left_on="config", right_on="name", how="inner")
    candidates["passes_total"] = candidates["confirmed"] > total_threshold
    candidates["passes_replicates"] = candidates["confirmed_2plus_replicates"] >= replicate_threshold
    candidates["passes"] = candidates["passes_total"] & candidates["passes_replicates"]
    candidates = candidates.sort_values(
        ["passes", "confirmed", "confirmed_2plus_replicates", "confirmation_rate"],
        ascending=[False, False, False, False],
        kind="stable",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    candidates.to_csv(output.with_name("promotion_ranking.csv"), index=False)
    passing = candidates[candidates["passes"]]
    selected = None if passing.empty else passing.iloc[0]["config"]
    result = {
        "total_threshold_exclusive": total_threshold,
        "replicate_threshold_inclusive": replicate_threshold,
        "reference_config": reference_config,
        "passing_arms": passing["config"].tolist(),
        "selected": selected,
        "promote": selected is not None,
    }
    output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def _condition_metrics(membership: pd.DataFrame, accepted: pd.DataFrame, run_column: str | None) -> pd.DataFrame:
    accepted_sequences = accepted["Stripped.Sequence"].astype(str).str.upper().map(normalize_il)
    confirmed = set(accepted_sequences)
    replicate_counts = (
        accepted.assign(sequence=accepted_sequences).groupby("sequence")[run_column].nunique()
        if run_column is not None
        else pd.Series(dtype=int)
    )
    predicted = {
        config: set(group["sequence"].astype(str).str.upper().map(normalize_il))
        for config, group in membership.groupby("config", sort=False)
    }
    baseline = predicted["baseline"]
    baseline_confirmed = baseline & confirmed
    rows = []
    config_names = ("baseline", *sorted(config for config in predicted if config != "baseline"))
    for config_name in config_names:
        sequences = predicted.get(config_name, set())
        config_confirmed = sequences & confirmed
        introduced = sequences - baseline
        rows.append(
            {
                "config": config_name,
                "predicted": len(sequences),
                "confirmed": len(config_confirmed),
                "confirmation_rate": len(config_confirmed) / len(sequences) if sequences else 0.0,
                "confirmed_2plus_replicates": sum(
                    replicate_counts.get(sequence, 0) >= 2 for sequence in config_confirmed
                ),
                "introduced": len(introduced),
                "introduced_confirmed": len(introduced & confirmed),
                "baseline_confirmed_lost": len(baseline_confirmed - sequences),
            }
        )
    return pd.DataFrame(rows)


@app.command("build")
def build_command(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Build the common prediction union after all TTO tasks complete."""
    build_union(load_batch_manifest(manifest), output_dir)


@app.command("build-production")
def build_production_command(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    production_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Build the common three-arm union after production inference completes."""
    build_union(load_batch_manifest(manifest), output_dir, production_root=production_root)


@app.command("build-full-finetune-production")
def build_full_finetune_production_command(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    vector_production_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    full_production_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    full_config_name: Annotated[str, typer.Option()],
    output_dir: Annotated[Path, typer.Option()],
) -> None:
    """Build the all-condition baseline/vector/full production union."""
    build_full_finetune_production_union(
        load_batch_manifest(manifest),
        output_dir,
        vector_production_root,
        full_production_root,
        full_config_name,
    )


@app.command("write-production-configs")
def write_production_configs_command(
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    template_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
) -> None:
    """Write DIA-NN configs for the production union conditions."""
    write_production_dia_configs(load_batch_manifest(manifest), output_dir, template_dir)


@app.command("build-screen")
def build_screen_command(  # noqa: PLR0913
    manifest: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    sweep_root: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    grid: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
    conditions: Annotated[list[str], typer.Option("--condition")],
    control_grid: Annotated[Path | None, typer.Option(exists=True, dir_okay=False)] = None,
) -> None:
    """Build one common union for selected held-out screen conditions."""
    build_screen_union(
        load_batch_manifest(manifest),
        sweep_root,
        grid,
        tuple(conditions),
        output_dir,
        control_grid=control_grid,
    )


@app.command("rank-full-finetune-screen")
def rank_full_finetune_screen_command(
    pooled_results: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    grid: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option(dir_okay=False)],
    reference_config: Annotated[str | None, typer.Option()] = None,
) -> None:
    """Apply fixed or same-union reference thresholds to the screen."""
    rank_full_finetune_screen(pooled_results, grid, output, reference_config=reference_config)


@app.command("analyze-condition")
def analyze_condition(
    membership: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    condition: Annotated[str, typer.Option()],
    report: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    output: Annotated[Path, typer.Option()],
) -> None:
    """Compare one condition's configuration memberships with its DIA-NN report."""
    members = pd.read_csv(membership)
    members = members[members["condition"] == condition]
    frame = pq.read_table(report).to_pandas()
    fdr_column = "Q.Value" if "Q.Value" in frame.columns else "Global.Q.Value"
    accepted = frame[frame[fdr_column] <= 0.01].copy()
    run_column = next((column for column in ("Run", "File.Name", "File.Name") if column in accepted), None)
    results = _condition_metrics(members, accepted, run_column)
    results.insert(0, "condition", condition)
    output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output, index=False)


@app.command()
def aggregate(
    input_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output: Annotated[Path, typer.Option()],
    expected_conditions: Annotated[int, typer.Option(min=1)] = 8,
) -> None:
    """Pool condition-level DIA confirmation counts by global configuration."""
    paths = sorted(input_dir.glob("*/condition_results.csv"))
    if len(paths) != expected_conditions:
        raise ValueError(f"Expected {expected_conditions} condition result files, found {len(paths)}.")
    combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    combined.to_csv(output.with_name("all_condition_results.csv"), index=False)
    count_columns = [
        "predicted",
        "confirmed",
        "confirmed_2plus_replicates",
        "introduced",
        "introduced_confirmed",
        "baseline_confirmed_lost",
    ]
    pooled = combined.groupby("config", as_index=False)[count_columns].sum()
    pooled["confirmation_rate"] = pooled["confirmed"] / pooled["predicted"]
    config_names = ("baseline", *sorted(config for config in pooled["config"] if config != "baseline"))
    pooled = pooled.set_index("config").reindex(config_names).reset_index()
    output.parent.mkdir(parents=True, exist_ok=True)
    pooled.to_csv(output, index=False)


if __name__ == "__main__":
    app()
