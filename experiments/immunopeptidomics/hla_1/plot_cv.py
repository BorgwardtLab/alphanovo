"""Precursor-level CV plot across IFN-gamma technical replicates (DIA-NN results).

For each cell line x condition that has 3 DIA-NN technical replicates, compute the per-precursor
coefficient of variation CV% = 100 * SD/mean of ``Precursor.Quantity`` across the 3 runs
(precursors detected in all 3 replicates; sample SD, ddof=1). Precursors are split into
AlphaNovo-only vs canonical-search peptides and drawn as split violins (one column per
cell line x condition). A companion TSV reports per-column Mann-Whitney U tests (Benjamini-Hochberg
FDR corrected) with effect sizes, to back the claim that the CV does not differ between the two
peptide classes.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import typer
from loguru import logger
from plot_reference_binder_counts import (
    IFNGAMMA_H5AD,
    IFNGAMMA_PEPTIDE_REPORT,
    IFNGAMMA_REPORT_PARQUET,
    is_alphanovo_identifier,
    parse_protein_list,
    replicate_from_report_run,
    well_from_report_run,
)
from reference_binder_counts_data import FIGURE_DATA_DIR
from scipy.stats import mannwhitneyu

from alphanovo.utils.figures.config import apply_style
from alphanovo.utils.figures.stats import significance_stars

app = typer.Typer()

CONDITION_LABEL = {"baseline": "untreated", "treated": "IFN-gamma"}
CONDITION_RANK = {"untreated": 0, "IFN-gamma": 1}
SOURCE_ORDER = ("Canonical", "AlphaNovo-only")
PALETTE = {"Canonical": "#b4bbbf", "AlphaNovo-only": "#67B7C0"}
FONT = 8  # uniform size for ticks, axis labels, titles, legend, and notes (matches the IFN-gamma grid)
MIN_N = 10  # minimum precursors per group to run a per-column significance test
NEGLIGIBLE_DELTA = 0.147  # |Cliff's delta| below this is a negligible effect
N_REPLICATES = 3


def classify_peptides(peptide_report: Path) -> dict[str, str]:
    """Map each peptide ``sequence`` to AlphaNovo-only / Canonical / Mixed by its proteins.

    AlphaNovo-only: every mapped protein contains ``alphanovo``. Canonical: none does. Mixed: some
    but not all (excluded from the comparison).
    """
    annotations = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    classes: dict[str, str] = {}
    for sequence, proteins_str in zip(annotations["sequence"], annotations["Proteins"], strict=False):
        proteins = parse_protein_list(proteins_str)
        if not proteins:
            continue
        flags = [is_alphanovo_identifier(protein) for protein in proteins]
        if all(flags):
            classes[str(sequence)] = "AlphaNovo-only"
        elif not any(flags):
            classes[str(sequence)] = "Canonical"
        else:
            classes[str(sequence)] = "Mixed"
    return classes


def bh_fdr(pvalues: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted p-values (q-values)."""
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def _inputs_signature(inputs: dict[str, Path]) -> dict[str, list[object]]:
    """Resolved path + nanosecond mtime per input file, used as the cache-invalidation key."""
    return {role: [str(path.resolve()), path.stat().st_mtime_ns] for role, path in inputs.items()}


def _cache_is_valid(meta_path: Path, cache_paths: list[Path], signature: dict[str, list[object]]) -> bool:
    """Return whether every cache file exists and the stored input signature matches ``signature``."""
    if not meta_path.exists() or not all(path.exists() for path in cache_paths):
        return False
    try:
        stored = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return stored == signature


def compute_cv(report_parquet: Path, peptide_report: Path, h5ad: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-precursor CV table, per-class 3/3-detection table) for 3-replicate columns."""
    import scanpy as sc  # noqa: PLC0415

    obs = sc.read_h5ad(h5ad, backed="r").obs
    # obs cell_line/condition are pandas Categorical; cast to str so downstream concat/groupby work
    meta = obs[["cell_line", "condition"]].astype(str)
    meta.index = meta.index.astype(str)

    report = pd.read_parquet(
        report_parquet,
        columns=["Run", "Precursor.Id", "Stripped.Sequence", "Decoy", "Precursor.Quantity"],
    )
    report["well"] = report["Run"].map(well_from_report_run)
    report["replicate"] = report["Run"].map(replicate_from_report_run)
    report = report[(report["Decoy"] == 0) & (report["Precursor.Quantity"] > 0)]
    report = report.dropna(subset=["well", "replicate", "Stripped.Sequence"])
    report = report.join(meta, on="well", how="inner")

    rep_counts = report.groupby(["cell_line", "condition"])["replicate"].transform("nunique")
    report = report[rep_counts == N_REPLICATES]
    # keep only cell lines with both conditions at 3 replicates (drops SW403, which has no baseline)
    n_conditions = report.groupby("cell_line")["condition"].transform("nunique")
    report = report[n_conditions == 2]

    classes = classify_peptides(peptide_report)
    report["source"] = report["Stripped.Sequence"].map(classes)
    n_kept = int(report["source"].isin(SOURCE_ORDER).sum())
    logger.info(f"Source classification: kept {n_kept}/{len(report)} precursor rows (dropped unmapped/mixed peptides)")
    report = report[report["source"].isin(SOURCE_ORDER)]

    per_replicate = report.groupby(["cell_line", "condition", "source", "Precursor.Id", "replicate"], as_index=False)[
        "Precursor.Quantity"
    ].sum()
    agg = (
        per_replicate.groupby(["cell_line", "condition", "source", "Precursor.Id"])["Precursor.Quantity"]
        .agg(n="count", mean="mean", sd=lambda values: values.std(ddof=1))
        .reset_index()
    )
    # 3/3 detection rate per class: fraction of detected precursors (>=1 replicate) seen in all 3.
    detection = (
        agg.assign(full=agg["n"] == N_REPLICATES)
        .groupby(["cell_line", "condition", "source"], as_index=False)
        .agg(n_detected=("full", "size"), n_full=("full", "sum"))
    )
    detection["detection_rate"] = detection["n_full"] / detection["n_detected"]
    detection["condition_label"] = detection["condition"].map(CONDITION_LABEL)

    cv = agg[agg["n"] == N_REPLICATES].copy()
    cv["cv_pct"] = 100.0 * cv["sd"] / cv["mean"]
    cv["condition_label"] = cv["condition"].map(CONDITION_LABEL)
    if cv["condition_label"].isna().any():
        unmapped = sorted(cv.loc[cv["condition_label"].isna(), "condition"].unique())
        raise ValueError(f"Unmapped condition value(s) {unmapped}; update CONDITION_LABEL.")
    return cv, detection


def significance_table(cv: pd.DataFrame, detection: pd.DataFrame) -> pd.DataFrame:
    """Per-column Mann-Whitney U (AlphaNovo-only vs Canonical) with BH-FDR, Cliff's delta, detection rate."""
    rows: list[dict[str, object]] = []
    for (cell_line, condition_label), sub in cv.groupby(["cell_line", "condition_label"]):
        alphanovo = sub.loc[sub["source"] == "AlphaNovo-only", "cv_pct"].to_numpy()
        canonical = sub.loc[sub["source"] == "Canonical", "cv_pct"].to_numpy()
        row: dict[str, object] = {
            "cell_line": cell_line,
            "condition": condition_label,
            "n_alphanovo": int(alphanovo.size),
            "n_canonical": int(canonical.size),
            "median_cv_alphanovo": float(np.median(alphanovo)) if alphanovo.size else np.nan,
            "median_cv_canonical": float(np.median(canonical)) if canonical.size else np.nan,
        }
        row["median_diff"] = row["median_cv_alphanovo"] - row["median_cv_canonical"]
        if alphanovo.size >= MIN_N and canonical.size >= MIN_N:
            u_statistic, p_value = mannwhitneyu(alphanovo, canonical, alternative="two-sided")
            row["mwu_u"] = float(u_statistic)
            row["p_value"] = float(p_value)
            row["cliffs_delta"] = 2.0 * u_statistic / (alphanovo.size * canonical.size) - 1.0
        else:
            row["mwu_u"] = np.nan
            row["p_value"] = np.nan
            row["cliffs_delta"] = np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    rate = detection.pivot_table(
        index=["cell_line", "condition_label"], columns="source", values="detection_rate", aggfunc="first"
    )
    n_det = detection.pivot_table(
        index=["cell_line", "condition_label"], columns="source", values="n_detected", aggfunc="first"
    )
    extra = (
        pd.DataFrame(
            {
                "detection_rate_alphanovo": rate["AlphaNovo-only"],
                "detection_rate_canonical": rate["Canonical"],
                "n_detected_alphanovo": n_det["AlphaNovo-only"],
                "n_detected_canonical": n_det["Canonical"],
            }
        )
        .reset_index()
        .rename(columns={"condition_label": "condition"})
    )
    table = table.merge(extra, on=["cell_line", "condition"], how="left")
    tested = table["p_value"].notna()
    table["q_bh"] = np.nan
    table.loc[tested, "q_bh"] = bh_fdr(table.loc[tested, "p_value"].to_numpy())
    return table


def _summary_note(table: pd.DataFrame) -> str:
    tested = table["p_value"].notna()
    n_tested = int(tested.sum())
    significant = (table["q_bh"] < 0.05) & (table["cliffs_delta"].abs() > NEGLIGIBLE_DELTA)
    n_sig = int(significant.sum())
    median_abs_diff = float(table["median_diff"].abs().median())
    return (
        f"Mann-Whitney U per column (AlphaNovo-only vs Canonical), Benjamini-Hochberg FDR: "
        f"{n_sig}/{n_tested} columns with q<0.05 and |Cliff's delta|>{NEGLIGIBLE_DELTA};\n "
        f"median absolute median-CV difference = {median_abs_diff:.1f} pp"
    )


@app.command()
def main(  # noqa: PLR0913, PLR0915
    output_dir: Path = typer.Option(
        FIGURE_DATA_DIR / "figures" / "panels", "--output-dir", help="Output directory (figures/panels)."
    ),
    data_output: Path = typer.Option(
        FIGURE_DATA_DIR / "data" / "cv_alphanovo_vs_canonical_significance.tsv",
        "--data-output",
        help="Companion TSV with the per-column significance test.",
    ),
    report_parquet: Path = typer.Option(IFNGAMMA_REPORT_PARQUET, "--report", help="DIA-NN report.parquet."),
    peptide_report: Path = typer.Option(IFNGAMMA_PEPTIDE_REPORT, "--peptide-report", help="DIA-NN pr_matrix TSV."),
    h5ad: Path = typer.Option(IFNGAMMA_H5AD, "--h5ad", help="IFN-gamma AnnData for cell-line/condition metadata."),
    formats: str = typer.Option("pdf,png", "--formats", help="Comma-separated output formats."),
    rebuild: bool = typer.Option(  # noqa: FBT001
        False,  # noqa: FBT003
        "--rebuild",
        help="Recompute the CV table from report.parquet instead of using the cached table.",
    ),
) -> None:
    """Render the per-precursor CV split-violin plot and write the significance supplement."""
    apply_style()
    plt.rcParams.update(
        {"axes.labelsize": FONT, "axes.titlesize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT}
    )

    data_output.parent.mkdir(parents=True, exist_ok=True)
    cache_cv = data_output.parent / "cv_precursors_long.tsv"
    cache_detection = data_output.parent / "cv_detection.tsv"
    cache_meta = data_output.parent / "cv_cache_meta.json"
    signature = _inputs_signature({"report": report_parquet, "peptide_report": peptide_report, "h5ad": h5ad})
    if not rebuild and _cache_is_valid(cache_meta, [cache_cv, cache_detection], signature):
        cv = pd.read_csv(cache_cv, sep="\t")
        detection = pd.read_csv(cache_detection, sep="\t")
        logger.info(f"Loaded cached CV table ({len(cv)} precursors) from {cache_cv}")
    else:
        cv, detection = compute_cv(report_parquet, peptide_report, h5ad)
        cv.to_csv(cache_cv, sep="\t", index=False)
        detection.to_csv(cache_detection, sep="\t", index=False)
        cache_meta.write_text(json.dumps(signature))
        logger.info(f"Computed and cached CV table to {cache_cv} (cache key: input file mtimes)")
    table = significance_table(cv, detection)
    table.to_csv(data_output, sep="\t", index=False)
    logger.info(f"Saved {data_output}")

    cell_lines = sorted(cv["cell_line"].unique())
    conditions = sorted(cv["condition_label"].unique(), key=lambda label: CONDITION_RANK[label])
    y_top = float(cv["cv_pct"].max()) * 1.02
    column_median = cv.groupby(["cell_line", "condition_label"])["cv_pct"].median()
    column_q = table.set_index(["cell_line", "condition"])["q_bh"]

    fig, axes = plt.subplots(
        len(conditions),
        1,
        figsize=(max(8.0, 0.5 * len(cell_lines)), 3.0 * len(conditions)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for ax, condition in zip(axes[:, 0], conditions, strict=True):
        sns.violinplot(
            data=cv[cv["condition_label"] == condition],
            x="cell_line",
            y="cv_pct",
            hue="source",
            order=cell_lines,
            hue_order=list(SOURCE_ORDER),
            split=True,
            inner="box",
            cut=0,
            linewidth=0.4,
            density_norm="width",
            palette=PALETTE,
            ax=ax,
        )
        # acceptability references: 20% = common "acceptable" bar, 10% = "good" target (MS-proteomics convention)
        for level, color, dash in ((10.0, "#888888", ":"), (20.0, "#444444", "--")):
            ax.axhline(level, color=color, linestyle=dash, linewidth=0.8, zorder=5)
            ax.text(
                1.0,
                level,
                f" {level:.0f}% CV",
                transform=ax.get_yaxis_transform(),
                va="center",
                ha="left",
                fontsize=FONT - 1,
                color=color,
            )
        ax.set_ylim(0.0, y_top)
        ax.set_ylabel("Precursors (CV%)")
        ax.set_xlabel("")
        ax.set_title(condition, loc="left", fontsize=FONT, fontweight="bold")
        if ax.get_legend() is not None:
            ax.get_legend().remove()
        # per-column annotations: AN-vs-canonical significance (top) and a red marker if median CV > 20%
        blended = ax.get_xaxis_transform()
        for i, cell_line in enumerate(cell_lines):
            key = (cell_line, condition)
            if key not in column_median.index:
                continue
            q_value = column_q.get(key)
            stars = significance_stars(float(q_value)) if pd.notna(q_value) else ""
            ax.text(i, 0.99, stars, transform=blended, ha="center", va="top", fontsize=FONT - 3, color="#444444")
            if float(column_median[key]) > 20.0:
                ax.plot([i], [0.90], marker="v", color="#cc3333", markersize=3, transform=blended, clip_on=False)
    plt.setp(axes[-1, 0].get_xticklabels(), rotation=90, ha="center")
    axes[0, 0].legend(title="", loc="upper right", fontsize=FONT, frameon=False)

    median_det_an = 100.0 * detection.loc[detection["source"] == "AlphaNovo-only", "detection_rate"].median()
    median_det_std = 100.0 * detection.loc[detection["source"] == "Canonical", "detection_rate"].median()
    median_cv_an = float(cv.loc[cv["source"] == "AlphaNovo-only", "cv_pct"].median())
    median_cv_canon = float(cv.loc[cv["source"] == "Canonical", "cv_pct"].median())
    col_medians = pd.concat([table["median_cv_alphanovo"], table["median_cv_canonical"]]).dropna()
    range_lo, range_hi = float(col_medians.min()), float(col_medians.max())
    logger.info(
        f"Median precursor CV: {median_cv_an:.1f}% (AlphaNovo-only), {median_cv_canon:.1f}% (Canonical); "
        f"per-column medians {range_lo:.1f}-{range_hi:.1f}%"
    )
    fig.suptitle(
        f"Median precursor CV {median_cv_an:.1f}% (AlphaNovo-only) vs {median_cv_canon:.1f}% (Canonical); "
        f"per-column medians {range_lo:.0f}-{range_hi:.0f}%. " + _summary_note(table),
        fontsize=FONT,
        y=-0.01,
    )
    fig.text(
        0.5,
        0.005,
        f"CV requires 3/3 detection; median 3/3 rate {median_det_an:.0f}% (AlphaNovo-only) vs "
        f"{median_det_std:.0f}% (Canonical) — per-column rates in the supplement. "
        "Per column: AlphaNovo-vs-canonical Mann-Whitney significance (BH-corrected; n.s./*/**); "
        "red marker = median CV > 20%",
        ha="center",
        fontsize=FONT,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))

    output_dir.mkdir(parents=True, exist_ok=True)
    for fmt in (f.strip().lstrip(".") for f in formats.split(",") if f.strip()):
        out_path = output_dir / f"cv_precursors.{fmt}"
        fig.savefig(out_path, dpi=400, bbox_inches="tight", pad_inches=0.02)
        logger.info(f"Saved {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    app()
