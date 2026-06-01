"""Run binder-recovery score curves across bench variants and external models.

Each model/dataset/subset cell is processed once on the selected prediction files:

1. Load each selected prediction with its native confidence score.
2. Clean peptide strings, normalize I/L, keep NetMHCpan-supported MHC-I lengths.
3. Collapse duplicate peptides by keeping each peptide's best confidence.
4. Run NetMHCpan once for the full supported peptide set.
5. Post-process cumulative binder ratios across confidence thresholds.

Use ``--sample-subset controls`` to restrict the benchmark to ``*_wt_*`` control files.
This separates expensive binding prediction from cheap threshold/plot analysis.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import submitit
import typer
from loguru import logger
from reference_binder_counts_data import DATA_DIR

from alphanovo.utils.figures.visual_config import EDGE_COLORS, PLOT_RCPARAMS, apply_style

app = typer.Typer()

SCRIPTS_DIR = Path(__file__).parent
BINDER_RECOVERY_DIR = DATA_DIR / "binder_recovery"
BENCH_ROOT = DATA_DIR / "bench"
PYTHON = sys.executable
ALLELES_STR = "HLA-A01:01,HLA-A02:01,HLA-B44:03,HLA-B57:01,HLA-C06:02,HLA-C16:02"
ALPHANOVO_PREDICTIONS = "/fs/pool/pool-mann-projects/Maria_Wahle/Projects/deNovo/DDA/alphanovo"
DATASETS = ("10ms", "3ms")
EXTERNAL_MODELS = ("AlphaNovo", "InstaNovo", "PiPrimeNovo")
PLOTTED_EXTERNAL_MODELS = ("InstaNovo", "PiPrimeNovo")
DEFAULT_ALPHANOVO_MODEL = "ms5_1029_e13"
PLOT_LABELS = {DEFAULT_ALPHANOVO_MODEL: "AlphaNovo"}
PLOT_COLORS = {
    DEFAULT_ALPHANOVO_MODEL: EDGE_COLORS["AlphaNovo"],
    "InstaNovo": EDGE_COLORS["InstaNovo"],
    "PiPrimeNovo": EDGE_COLORS["PiPrimeNovo"],
}
BINDER_PLOT_RCPARAMS = {
    **PLOT_RCPARAMS,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
}
NETMHCPAN_MIN_LENGTH = 8
NETMHCPAN_MAX_LENGTH = 14
FILTERED_PEPTIDES_NAME = "filtered_peptides.tsv"
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
SPECIAL_TOKEN_PATTERN = re.compile(r"<[^>]+>")
GENERIC_MOD_PATTERN = re.compile(r"\([^)]+\)|\[UNIMOD:\d+\]|\[\+[0-9.]+\]|\+[0-9.]+")
MOD_UNIMOD = re.compile(r"\[UNIMOD:\d+\]")
MOD_MASS = re.compile(r"\[\+[0-9.]+\]|\+[0-9.]+")
DEFAULT_CURVE_PERCENTILES = [float(p) for p in range(100)]
SAMPLE_SUBSET_MARKERS = {
    "all": (),
    "controls": ("_wt_",),
    "treated": ("_tyw2_",),
}
LOADER_PATTERNS = {
    "AlphaNovo": "*_predictions.csv",
    "InstaNovo": "*_instanovo.csv",
    "PiPrimeNovo": "*_piprimenovo.tsv",
}


@dataclass
class JobSpec:
    model: str
    dataset: str
    pred_dir: Path
    out_dir: Path
    loader: str
    curve_percentiles: list[float]
    sample_subset: str


def _run_step(script: str, args: list[str]) -> None:
    """Run one HLA helper script and fail with its stderr on error."""
    cmd = [PYTHON, str(SCRIPTS_DIR / script), *args]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)  # noqa: S603
    if result.returncode != 0:
        logger.error(f"{script} failed:\n{result.stderr}")
        raise SystemExit(result.returncode)


def normalize_sample_subset(sample_subset: str) -> str:
    """Validate and normalize a prediction-file subset name."""
    normalized = sample_subset.lower()
    if normalized not in SAMPLE_SUBSET_MARKERS:
        valid = ", ".join(sorted(SAMPLE_SUBSET_MARKERS))
        raise ValueError(f"Unknown sample subset {sample_subset!r}. Expected one of: {valid}")
    return normalized


def filter_prediction_paths(paths: list[Path], sample_subset: str) -> list[Path]:
    """Return prediction files matching a requested biological sample subset."""
    markers = SAMPLE_SUBSET_MARKERS[normalize_sample_subset(sample_subset)]
    if not markers:
        return paths
    return [path for path in paths if any(marker in path.name.lower() for marker in markers)]


def prediction_paths(pred_dir: Path, loader: str, sample_subset: str) -> list[Path]:
    """Return prediction files for a loader and sample subset, failing if none match."""
    paths = filter_prediction_paths(sorted(pred_dir.glob(LOADER_PATTERNS[loader])), sample_subset)
    if not paths:
        raise FileNotFoundError(f"No {sample_subset!r} {LOADER_PATTERNS[loader]} files found in {pred_dir}")
    return paths


def binder_recovery_root(sample_subset: str) -> Path:
    """Return the output root for a sample subset without overwriting all-sample results."""
    normalized = normalize_sample_subset(sample_subset)
    return BINDER_RECOVERY_DIR if normalized == "all" else BINDER_RECOVERY_DIR / normalized


def discover_bench_models(bench_root: Path) -> list[str]:
    """Return all staged bench-model names under ``bench_root``."""
    if not bench_root.is_dir():
        raise FileNotFoundError(f"{bench_root} not found. Run `stage_bench.py` first to create the symlink farm.")
    return sorted(path.name for path in bench_root.iterdir() if path.is_dir() and not path.name.startswith("_"))


def external_pred_dir(model: str, dataset: str) -> Path:
    """Return the prediction directory for an external model."""
    if model == "AlphaNovo":
        return Path(ALPHANOVO_PREDICTIONS) / dataset
    if model == "InstaNovo":
        return DATA_DIR / "instanovo" / dataset
    if model == "PiPrimeNovo":
        return DATA_DIR / "piprimenovo" / dataset
    raise ValueError(f"Unknown external model: {model}")


def _concat_csvs(paths: list[Path], **kwargs) -> pd.DataFrame:
    if not paths:
        raise FileNotFoundError("No prediction files matched the expected pattern")
    return pd.concat([pd.read_csv(path, **kwargs) for path in paths], ignore_index=True)


def load_scored_alphanovo(pred_dir: Path, sample_subset: str) -> pd.DataFrame:
    """Load AlphaNovo-format predictions with comparable confidence values."""
    csvs = prediction_paths(pred_dir, "AlphaNovo", sample_subset)
    df = _concat_csvs(csvs, usecols=["score", "peptide_prediction_detokenized_unmodified"])
    confidence = df["score"].copy()
    confidence.loc[confidence < 0] = confidence.loc[confidence < 0] + 1
    return pd.DataFrame(
        {
            "peptide": df["peptide_prediction_detokenized_unmodified"],
            "confidence": confidence,
        }
    )


def load_scored_instanovo(pred_dir: Path, sample_subset: str) -> pd.DataFrame:
    """Load InstaNovo predictions with per-token probability confidence."""
    csvs = prediction_paths(pred_dir, "InstaNovo", sample_subset)
    df = _concat_csvs(csvs, usecols=["predictions", "log_probs"])
    clean_seq = df["predictions"].fillna("").apply(lambda value: MOD_UNIMOD.sub("", value))
    seq_len = clean_seq.str.len().clip(lower=1)
    confidence = np.exp(df["log_probs"] / seq_len)
    return pd.DataFrame({"peptide": clean_seq, "confidence": confidence})


def load_scored_piprimenovo(pred_dir: Path, sample_subset: str) -> pd.DataFrame:
    """Load PiPrimeNovo predictions with their native score."""
    tsvs = prediction_paths(pred_dir, "PiPrimeNovo", sample_subset)
    df = pd.concat(
        [pd.read_csv(path, sep="\t", usecols=["score", "prediction"]) for path in tsvs],
        ignore_index=True,
    )
    clean_seq = df["prediction"].dropna().apply(lambda value: MOD_MASS.sub("", value))
    return pd.DataFrame({"peptide": clean_seq, "confidence": df.loc[clean_seq.index, "score"]})


SCORED_LOADERS = {
    "AlphaNovo": load_scored_alphanovo,
    "InstaNovo": load_scored_instanovo,
    "PiPrimeNovo": load_scored_piprimenovo,
}


def clean_peptide(value: object) -> str:
    """Strip annotations and normalize peptide text."""
    peptide = str(value).strip().upper()
    peptide = SPECIAL_TOKEN_PATTERN.sub("", peptide)
    return GENERIC_MOD_PATTERN.sub("", peptide)


def prepare_scored_peptides(scored: pd.DataFrame) -> pd.DataFrame:
    """Clean, length-filter, I/L-normalize, and deduplicate scored peptides."""
    df = scored.dropna(subset=["peptide", "confidence"]).copy()
    df["peptide"] = df["peptide"].map(clean_peptide)
    df = df[df["peptide"].str.len().between(NETMHCPAN_MIN_LENGTH, NETMHCPAN_MAX_LENGTH)]
    df = df[df["peptide"].map(lambda peptide: all(aa in VALID_AA for aa in peptide))]
    df["peptide"] = df["peptide"].str.replace("L", "I", regex=False)
    df = df.groupby("peptide", as_index=False)["confidence"].max()
    return df.sort_values("confidence", ascending=False).reset_index(drop=True)


def write_peptide_tsv(peptides: pd.Series, output_path: Path) -> None:
    """Write peptide-only TSV for NetMHCpan input."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"peptide": peptides}).to_csv(output_path, sep="\t", index=False)


def build_curve(
    scored_peptides: pd.DataFrame,
    binding_predictions: pd.DataFrame,
    curve_percentiles: list[float],
) -> pd.DataFrame:
    """Compute cumulative binder ratio across confidence percentile thresholds."""
    binders = set(binding_predictions["peptide"].unique()) if not binding_predictions.empty else set()
    scored = scored_peptides.copy()
    scored["is_binder"] = scored["peptide"].isin(binders)

    rows = []
    for percentile in sorted(set(curve_percentiles)):
        threshold = float(scored["confidence"].quantile(percentile / 100))
        selected = scored[scored["confidence"] >= threshold]
        n_peptides = int(selected["peptide"].nunique())
        n_binders = int(selected["is_binder"].sum())
        rows.append(
            {
                "percentile": percentile,
                "top_fraction": 1 - percentile / 100,
                "score_threshold": threshold,
                "n_peptides": n_peptides,
                "n_binders": n_binders,
                "binder_ratio": n_binders / n_peptides if n_peptides > 0 else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("percentile").reset_index(drop=True)


def _summarize_run(
    spec: JobSpec,
    scored: pd.DataFrame,
    supported: pd.DataFrame,
    binding_predictions: pd.DataFrame,
    curve_path: Path,
) -> dict[str, object]:
    curve = build_curve(supported, binding_predictions, spec.curve_percentiles)
    curve.to_csv(curve_path, sep="\t", index=False)

    all_row = curve[curve["percentile"] == min(spec.curve_percentiles)].iloc[0]
    top_10 = curve[curve["percentile"] == 90.0]
    top_5 = curve[curve["percentile"] == 95.0]
    return {
        "model": spec.model,
        "dataset": spec.dataset,
        "sample_subset": spec.sample_subset,
        "n_predictions": len(scored),
        "n_peptides": int(all_row["n_peptides"]),
        "n_binders": int(all_row["n_binders"]),
        "binder_ratio": float(all_row["binder_ratio"]),
        "top10_binder_ratio": float(top_10.iloc[0]["binder_ratio"]) if not top_10.empty else np.nan,
        "top5_binder_ratio": float(top_5.iloc[0]["binder_ratio"]) if not top_5.empty else np.nan,
        "curve_path": str(curve_path),
    }


def run_one(spec: JobSpec) -> dict[str, object]:
    """Run binding prediction and score-curve post-processing for one model/dataset/subset cell."""
    logger.info(f"--- {spec.model} / {spec.dataset} / {spec.sample_subset} ---")
    spec.out_dir.mkdir(parents=True, exist_ok=True)

    scored = SCORED_LOADERS[spec.loader](spec.pred_dir, spec.sample_subset)
    supported = prepare_scored_peptides(scored)
    logger.info(f"  {len(scored):,} scored predictions -> {len(supported):,} unique supported peptides")

    scored_path = spec.out_dir / "scored_peptides.tsv"
    filtered_path = spec.out_dir / FILTERED_PEPTIDES_NAME
    binding_path = spec.out_dir / "binding_predictions.tsv"
    curve_path = spec.out_dir / "binder_curve.tsv"

    supported.to_csv(scored_path, sep="\t", index=False)
    write_peptide_tsv(supported["peptide"], filtered_path)
    _run_step(
        "predict_binding.py", ["--input", str(filtered_path), "--output", str(binding_path), "--alleles", ALLELES_STR]
    )

    binding_predictions = pd.read_csv(binding_path, sep="\t")
    return _summarize_run(spec, scored, supported, binding_predictions, curve_path)


def run_one_from_existing_binding(spec: JobSpec, output_root: Path) -> dict[str, object]:
    """Build subset outputs by filtering existing all-sample binding predictions."""
    logger.info(f"--- {spec.model} / {spec.dataset} / {spec.sample_subset} from existing binding predictions ---")
    spec.out_dir.mkdir(parents=True, exist_ok=True)

    scored = SCORED_LOADERS[spec.loader](spec.pred_dir, spec.sample_subset)
    supported = prepare_scored_peptides(scored)
    logger.info(f"  {len(scored):,} scored predictions -> {len(supported):,} unique supported peptides")

    scored_path = spec.out_dir / "scored_peptides.tsv"
    filtered_path = spec.out_dir / FILTERED_PEPTIDES_NAME
    binding_path = spec.out_dir / "binding_predictions.tsv"
    curve_path = spec.out_dir / "binder_curve.tsv"

    supported.to_csv(scored_path, sep="\t", index=False)
    write_peptide_tsv(supported["peptide"], filtered_path)

    all_binding_path = BINDER_RECOVERY_DIR / spec.out_dir.relative_to(output_root) / "binding_predictions.tsv"
    if not all_binding_path.exists():
        raise FileNotFoundError(f"Missing all-sample binding predictions: {all_binding_path}")
    all_binding_predictions = pd.read_csv(all_binding_path, sep="\t")
    binding_predictions = all_binding_predictions[all_binding_predictions["peptide"].isin(set(supported["peptide"]))]
    binding_predictions.to_csv(binding_path, sep="\t", index=False)

    return _summarize_run(spec, scored, supported, binding_predictions, curve_path)


def build_specs(curve_percentiles: list[float], sample_subset: str) -> list[JobSpec]:
    """Build one job spec per model/dataset cell."""
    sample_subset = normalize_sample_subset(sample_subset)
    output_root = binder_recovery_root(sample_subset)
    bench_models = discover_bench_models(BENCH_ROOT)
    specs: list[JobSpec] = []
    for model in EXTERNAL_MODELS:
        for dataset in DATASETS:
            pred_dir = external_pred_dir(model, dataset)
            if not pred_dir.is_dir():
                logger.warning(f"  no pred dir for {model}/{dataset}: {pred_dir} - skipping")
                continue
            if not filter_prediction_paths(sorted(pred_dir.glob(LOADER_PATTERNS[model])), sample_subset):
                logger.warning(f"  no {sample_subset} predictions for {model}/{dataset}: {pred_dir} - skipping")
                continue
            out_dir = output_root / model.lower() / dataset
            specs.append(JobSpec(model, dataset, pred_dir, out_dir, model, curve_percentiles, sample_subset))
    for model in bench_models:
        for dataset in DATASETS:
            pred_dir = BENCH_ROOT / model / dataset
            if not filter_prediction_paths(sorted(pred_dir.glob(LOADER_PATTERNS["AlphaNovo"])), sample_subset):
                logger.warning(f"  no {sample_subset} predictions for {model}/{dataset}, skipping")
                continue
            out_dir = output_root / "bench" / model / dataset
            specs.append(JobSpec(model, dataset, pred_dir, out_dir, "AlphaNovo", curve_percentiles, sample_subset))
    return specs


def write_combined_outputs(rows: list[dict[str, object]], output_dir: Path, sample_subset: str) -> None:
    """Write combined summary, curve table, markdown report, and PDF plot."""
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(rows).sort_values(["dataset", "n_binders", "binder_ratio"], ascending=[True, False, False])
    summary_path = output_dir / "binder_summary.tsv"
    summary.to_csv(summary_path, sep="\t", index=False)

    curves = []
    for row in rows:
        curve = pd.read_csv(str(row["curve_path"]), sep="\t")
        curve.insert(0, "sample_subset", row["sample_subset"])
        curve.insert(0, "dataset", row["dataset"])
        curve.insert(0, "model", row["model"])
        curves.append(curve)
    curve_df = pd.concat(curves, ignore_index=True)
    curve_path = output_dir / "binder_curve.tsv"
    curve_df.to_csv(curve_path, sep="\t", index=False)

    plot_path = output_dir / "binder_curve.pdf"
    png_path = output_dir / "binder_curve.png"
    count_plot_path = output_dir / "binder_count_curve.pdf"
    count_png_path = output_dir / "binder_count_curve.png"
    plot_curve(curve_df, plot_path)
    plot_curve(curve_df, png_path)
    plot_binder_count_curve(curve_df, count_plot_path)
    plot_binder_count_curve(curve_df, count_png_path)

    markdown_path = output_dir / "binder_curve.md"
    timestamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    summary_table = _markdown_table(summary.drop(columns=["curve_path"]))
    lines = [
        "# Binder recovery score curves",
        "",
        f"_Generated {timestamp}._",
        "",
        f"Prediction-file subset: `{sample_subset}`.",
        "",
        "Each model/dataset cell was scored once on the selected unique supported peptides (8-14 aa).",
        "Binder ratios at confidence thresholds are computed by post-processing `scored_peptides.tsv` against `binding_predictions.tsv`.",
        "",
        "![Binder recovery curves](binder_curve.png)",
        "",
        "## Absolute binder counts",
        "",
        "![Absolute binder count curves](binder_count_curve.png)",
        "",
        "## Full-set summary",
        "",
        summary_table,
        "",
        f"Combined curve table: `{curve_path}`",
        "",
    ]
    markdown_path.write_text("\n".join(lines) + "\n")
    logger.info(
        f"Wrote {summary_path}, {curve_path}, {markdown_path}, {plot_path}, {png_path}, "
        f"{count_plot_path}, and {count_png_path}"
    )


def _markdown_table(df: pd.DataFrame) -> str:
    """Render a small markdown table without optional pandas dependencies."""
    formatted = df.copy()
    for column in formatted.select_dtypes(include=["float"]).columns:
        formatted[column] = formatted[column].map(lambda value: f"{value:.4f}")
    lines = [
        "| " + " | ".join(formatted.columns) + " |",
        "|" + "|".join("---" for _ in formatted.columns) + "|",
    ]
    for _, row in formatted.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in formatted.columns) + " |")
    return "\n".join(lines)


def _selected_plot_models(curve_df: pd.DataFrame) -> list[str]:
    """Return models shown in binder-curve plots."""
    available_models = set(curve_df["model"])
    selected = []
    if DEFAULT_ALPHANOVO_MODEL in available_models:
        selected.append(DEFAULT_ALPHANOVO_MODEL)
    selected.extend(model for model in PLOTTED_EXTERNAL_MODELS if model in available_models)
    return selected


def _plot_metric_curve(curve_df: pd.DataFrame, output_path: Path, metric: str, ylabel: str) -> None:
    """Plot a binder-curve metric for external models and the default AlphaNovo model."""
    datasets = sorted(curve_df["dataset"].unique())
    selected = _selected_plot_models(curve_df)

    apply_style()
    plt.rcParams.update(BINDER_PLOT_RCPARAMS)

    fig, axes = plt.subplots(1, len(datasets), figsize=(5.8 * len(datasets), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    legend_handles = {}
    for ax, dataset in zip(axes, datasets, strict=True):
        for model in selected:
            sub = curve_df[(curve_df["dataset"] == dataset) & (curve_df["model"] == model)].sort_values("percentile")
            if sub.empty:
                continue
            label = PLOT_LABELS.get(model, model)
            (line,) = ax.plot(sub["percentile"], sub[metric], label=label, color=PLOT_COLORS[model])
            legend_handles.setdefault(label, line)
        ax.invert_xaxis()
        ax.set_title(dataset)
        ax.set_xlabel("Confidence percentile cutoff")
        ax.grid(visible=True, alpha=0.3)
    axes[0].set_ylabel(ylabel)
    fig.legend(
        legend_handles.values(),
        legend_handles.keys(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.02),
        ncols=len(legend_handles),
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_curve(curve_df: pd.DataFrame, output_path: Path) -> None:
    """Plot binder-ratio curves for external models and the default AlphaNovo model."""
    _plot_metric_curve(curve_df, output_path, "binder_ratio", "Binder ratio (binders / peptides)")


def plot_binder_count_curve(curve_df: pd.DataFrame, output_path: Path) -> None:
    """Plot absolute binder-count curves for external models and the default AlphaNovo model."""
    _plot_metric_curve(curve_df, output_path, "n_binders", "Number of binders")


@app.command()
def main(  # noqa: PLR0913
    curve_percentile: list[float] | None = typer.Option(
        None,
        "--curve-percentile",
        help="Confidence percentile(s) for post-processing curve points. Defaults to 0..99.",
    ),
    sample_subset: str = typer.Option(
        "all",
        "--sample-subset",
        help="Prediction files to include: all, controls (_wt_), or treated (_TYW2_).",
    ),
    partition: str = typer.Option("p.hpcl94c", "--partition", help="SLURM partition"),
    cpus_per_task: int = typer.Option(8, "--cpus-per-task", help="CPUs per submitit job"),
    mem_gb: int = typer.Option(16, "--mem-gb", help="Memory per submitit job in GB"),
    timeout_min: int = typer.Option(120, "--timeout-min", help="Walltime per submitit job in minutes"),
    array_parallelism: int = typer.Option(70, "--array-parallelism", help="Max concurrent SLURM array tasks"),
    reuse_binding_predictions: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--reuse-binding-predictions",
        help="Filter existing all-sample binding predictions locally instead of submitting NetMHCpan jobs.",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print specs and exit without submitting"),  # noqa: FBT001,FBT003
) -> None:
    """Submit binder prediction jobs and build confidence-threshold curves."""
    sample_subset = normalize_sample_subset(sample_subset)
    percentiles = curve_percentile if curve_percentile else DEFAULT_CURVE_PERCENTILES
    specs = build_specs(percentiles, sample_subset)
    output_root = binder_recovery_root(sample_subset)
    action = "Reusing existing all-sample binding predictions for" if reuse_binding_predictions else "Submitting"
    logger.info(f"{action} {len(specs)} {sample_subset} model/dataset cells")
    for spec in specs[:5]:
        logger.info(f"  example spec: {spec.model}/{spec.dataset} -> {spec.out_dir}")
    if len(specs) > 5:
        logger.info(f"  ... and {len(specs) - 5} more")

    if dry_run:
        logger.info("Dry run: not submitting.")
        return

    if reuse_binding_predictions:
        rows = [run_one_from_existing_binding(spec, output_root) for spec in specs]
        write_combined_outputs(rows, output_root, sample_subset)
        return

    submitit_dir = output_root / "bench" / "_submitit_curve"
    submitit_dir.mkdir(parents=True, exist_ok=True)
    executor = submitit.AutoExecutor(folder=str(submitit_dir / "%j"))
    executor.update_parameters(
        slurm_partition=partition,
        cpus_per_task=cpus_per_task,
        mem_gb=mem_gb,
        timeout_min=timeout_min,
        slurm_job_name="binder_curve",
        slurm_array_parallelism=array_parallelism,
        slurm_setup=[f'export PYTHONPATH="{SCRIPTS_DIR}:${{PYTHONPATH:-}}"'],
    )

    jobs = executor.map_array(run_one, specs)
    logger.info(f"Submitted {len(jobs)} jobs. First job id: {jobs[0].job_id}")
    rows: list[dict[str, object]] = []
    failed: list[tuple[JobSpec, str]] = []
    for spec, job in zip(specs, jobs, strict=True):
        try:
            rows.append(job.result())
            logger.info(f"  done: {spec.model}/{spec.dataset} (job {job.job_id})")
        except Exception as exc:  # noqa: BLE001
            logger.error(f"  FAILED: {spec.model}/{spec.dataset} (job {job.job_id}): {exc}")
            failed.append((spec, str(exc)))

    if rows:
        write_combined_outputs(rows, output_root, sample_subset)

    if failed:
        logger.error(f"{len(failed)} jobs failed")
        for spec, err in failed:
            logger.error(f"  {spec.model}/{spec.dataset}: {err}")
        sys.exit(1)


if __name__ == "__main__":
    app()
