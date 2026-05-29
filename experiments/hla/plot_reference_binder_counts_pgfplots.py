"""Create a LaTeX/PGFPlots HLA motif-count figure from CSV inputs.

This script converts DTU reference ``.mat`` files and binder-count tables into
small CSV files, then writes a standalone A4 LaTeX document that loads those CSVs
with PGFPlots/pgfplotstable. The sequence-logo letters are placed by PGFPlots
from table coordinates; no pre-rendered logo images are embedded.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from _motif_utils import AMINO_ACIDS
from plot_reference_binder_counts import (
    A375_ALLELES,
    BINDER_RECOVERY_DIR,
    DEFAULT_DATASETS,
    DEFAULT_MODELS,
    FIGURE_DATA_DIR,
    MODEL_DIRS,
    PAPER_BOTTOM_MARGIN_PT,
    PAPER_HEIGHT_PT,
    PAPER_LEFT_MARGIN_PT,
    PAPER_RIGHT_MARGIN_PT,
    PAPER_TEXTHEIGHT_PT,
    PAPER_TEXTWIDTH_PT,
    PAPER_TOP_MARGIN_PT,
    PAPER_WIDTH_PT,
    REFERENCE_DIR,
    display_allele,
    load_binder_counts,
    reference_information_matrix,
)
from scipy.stats import mannwhitneyu, wilcoxon

from alphanovo.utils.figures.visual_config import EDGE_COLORS

app = typer.Typer()

AA_COLORS = {
    "A": "555555",
    "C": "B8860B",
    "D": "D62728",
    "E": "D62728",
    "F": "555555",
    "G": "FF7F0E",
    "H": "1F77B4",
    "I": "555555",
    "K": "1F77B4",
    "L": "555555",
    "M": "555555",
    "N": "2CA02C",
    "P": "8C564B",
    "Q": "2CA02C",
    "R": "1F77B4",
    "S": "2CA02C",
    "T": "2CA02C",
    "V": "555555",
    "W": "555555",
    "Y": "555555",
}

Y_MAX_BITS = 4.4
AXIS_WIDTH_CM = 3.14
TABLE_WIDTH_CM = 3.30
AXIS_HEIGHT_CM = 1.10
CELL_WIDTH_CM = 4.05
ALLELE_COLUMN_GAP_CM = 0.25
ALLELE_ROW_GAP_EM = 0.70
LOGO_XMIN = 0.5
LOGO_XMAX = 9.5
LOGO_LETTER_WIDTH_FRACTION = 0.86
LETTER_WIDTH_CM = AXIS_WIDTH_CM / (LOGO_XMAX - LOGO_XMIN) * LOGO_LETTER_WIDTH_FRACTION
MIN_LETTER_HEIGHT_BITS = 0.04
CURVE_AXIS_WIDTH_CM = AXIS_WIDTH_CM
CURVE_AXIS_HEIGHT_CM = 1.70
ALPHANOVO_CURVE_SOURCE_MODELS = {
    "10ms": "ms5_2207_e13",
    "3ms": MODEL_DIRS["AlphaNovo"].removeprefix("bench/"),
}
JACCARD_AXIS_WIDTH_CM = CURVE_AXIS_WIDTH_CM
JACCARD_AXIS_HEIGHT_CM = CURVE_AXIS_HEIGHT_CM
IFNGAMMA_POINT_COLOR = "67B7C0"
IFNGAMMA_POINT_EDGE_COLOR = "3E8F97"
IFNGAMMA_FIT_COLOR = "555555"
IFNGAMMA_ROW_OFFSET_CM = 0.0
IFNGAMMA_PLATE1_DIR = Path("/fs/pool/pool-mann-projects/Maria_Wahle/Projects/DARK/elledge/Plate1")
IFNGAMMA_H5AD = IFNGAMMA_PLATE1_DIR / "immunopeptidome_paired.h5ad"
IFNGAMMA_REPORT_DIR = IFNGAMMA_PLATE1_DIR / "pan_ext_all_plate1"
IFNGAMMA_PEPTIDE_REPORT = IFNGAMMA_REPORT_DIR / "infered_report.pr_matrix.tsv"
IFNGAMMA_REPORT_PARQUET = IFNGAMMA_REPORT_DIR / "report.parquet"
IFNGAMMA_SCORE_COLUMN = "Quantity.Quality"
IFNGAMMA_SCORE_THRESHOLD = None
IFNGAMMA_PEPTIDE_SUBSET = "alphanovo_only"


@dataclass(frozen=True)
class JaccardPlotData:
    """CSV paths and rendering metadata for one Jaccard comparison plot."""

    within_points: Path
    across_points: Path
    means: Path
    title: str
    xticklabels: tuple[str, str]
    ymin: float
    ymax: float
    yticks: tuple[float, ...]
    yticklabels: tuple[str, ...]
    draw_y_break: bool = False
    within_opacity: float = 0.85
    across_opacity: float = 0.85
    p_value_label: str | None = None


def safe_allele_name(allele: str) -> str:
    """Return a file-safe allele name."""
    return allele.replace("*", "").replace(":", "_")


def safe_plot_name(value: str) -> str:
    """Return a file-safe plot data name."""
    return "".join(char if char.isalnum() else "_" for char in value)


def latex_path(path: Path, base_dir: Path) -> str:
    """Return a POSIX relative path for LaTeX."""
    return path.relative_to(base_dir).as_posix()


def write_logo_csvs(reference_dir: Path, data_dir: Path) -> dict[str, Path]:
    """Write one stacked-letter coordinate CSV per allele."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    bit_to_cm = AXIS_HEIGHT_CM / Y_MAX_BITS
    for allele in A375_ALLELES:
        info = reference_information_matrix(allele, reference_dir)
        rows = []
        for position in range(len(info)):
            cumulative = 0.0
            for aa_idx, amino_acid in enumerate(AMINO_ACIDS):
                height_bits = float(info.iloc[position][amino_acid])
                if height_bits < MIN_LETTER_HEIGHT_BITS:
                    continue
                rows.append(
                    {
                        "position": position + 1,
                        "aa_idx": aa_idx,
                        "aa": amino_acid,
                        "y_start": cumulative,
                        "height_bits": height_bits,
                        "height_cm": height_bits * bit_to_cm,
                    }
                )
                cumulative += height_bits
        path = data_dir / f"{safe_allele_name(allele)}_logo.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        paths[allele] = path
    return paths


def write_count_csvs(counts: pd.DataFrame, models: list[str], data_dir: Path) -> dict[str, Path]:
    """Write one binder-count CSV per allele."""
    paths = {}
    for allele in A375_ALLELES:
        ordered = counts[counts["allele"] == allele].set_index("model").loc[models].reset_index()
        table = pd.DataFrame(
            {
                "Model": ordered["model"],
                "Binders": [str(int(value)) for value in ordered["n_binders"]],
                "Ratio": [f"{value:.1%}" for value in ordered["binder_ratio"]],
            }
        )
        path = data_dir / f"{safe_allele_name(allele)}_counts.csv"
        table.to_csv(path, index=False)
        paths[allele] = path
    return paths


def latex_color_defs(models: list[str]) -> str:
    """Build LaTeX color definitions."""
    model_lines = [f"\\definecolor{{{model}Color}}{{HTML}}{{{EDGE_COLORS[model].lstrip('#')}}}" for model in models]
    amino_acid_lines = [
        f"\\definecolor{{aa{amino_acid}}}{{HTML}}{{{color}}}" for amino_acid, color in AA_COLORS.items()
    ]
    return "\n".join([*model_lines, *amino_acid_lines])


def aa_plot_commands() -> str:
    r"""Return PGFPlots commands that draw all amino-acid letters from \logotable."""
    lines = []
    for aa_idx, amino_acid in enumerate(AMINO_ACIDS):
        lines.extend(
            [
                r"\addplot+[only marks,mark=none,forget plot,unbounded coords=discard,",
                rf"restrict expr to domain={{\thisrow{{aa_idx}}}}{{{aa_idx}:{aa_idx}}},",
                r"visualization depends on={\thisrow{height_cm} \as \heightcm},",
                rf"nodes near coords={{\resizebox{{{LETTER_WIDTH_CM:.3f}cm}}{{\heightcm cm}}{{\bfseries {amino_acid}}}}},",
                rf"every node near coord/.append style={{anchor=south,inner sep=0pt,text=aa{amino_acid}}}]",
                r"table[x=position,y=y_start,col sep=comma] {\logotable};",
            ]
        )
    return "\n".join(lines)


def latex_pgfplots_logo(logo_csv: Path, output_dir: Path, show_ylabel: bool) -> str:  # noqa: FBT001
    """Return one PGFPlots sequence logo that loads a CSV file."""
    rel_path = latex_path(logo_csv, output_dir)
    y_label_options = (
        r"yticklabels={\textsf{0},\textsf{2},\textsf{4}},"
        r"ylabel={bits},ylabel style={font=\scriptsize\sffamily,at={(axis description cs:-0.10,0.5)},anchor=south},"
        if show_ylabel
        else r"yticklabels=\empty,"
    )
    return "\n".join(
        [
            rf"\pgfplotstableread[col sep=comma]{{{rel_path}}}\logotable",
            r"\begin{tikzpicture}[trim axis left,trim axis right]",
            rf"\begin{{axis}}[width={AXIS_WIDTH_CM:.2f}cm,height={AXIS_HEIGHT_CM:.2f}cm,scale only axis,",
            rf"xmin={LOGO_XMIN:.2f},xmax={LOGO_XMAX:.2f},ymin=0,ymax={Y_MAX_BITS:.1f},"
            r"axis lines=left,",
            r"x axis line style={black!55,line width=0.25pt,-},"
            r"y axis line style={black!55,line width=0.25pt,-},"
            r"tick style={black!55,line width=0.25pt},",
            r"xtick={1,2,3,4,5,6,7,8,9},ytick={0,2,4},",
            r"xticklabels={\textsf{1},\textsf{2},\textsf{3},\textsf{4},\textsf{5},\textsf{6},\textsf{7},\textsf{8},\textsf{9}},",
            y_label_options,
            r"tick label style={font=\scriptsize},"
            r"clip=true]",
            aa_plot_commands(),
            r"\end{axis}",
            r"\end{tikzpicture}",
        ]
    )


def latex_counts_table(counts_csv: Path, output_dir: Path) -> str:
    """Return a compact table with the top two values highlighted per metric column."""
    table = pd.read_csv(counts_csv)
    binder_counts = table["Binders"].astype(int)
    binder_ratios = table["Ratio"].str.rstrip("%").astype(float)
    best_count_index = binder_counts.idxmax()
    runner_up_count_index = binder_counts.drop(best_count_index).idxmax()
    best_ratio_index = binder_ratios.idxmax()
    runner_up_ratio_index = binder_ratios.drop(best_ratio_index).idxmax()
    rows = []
    for row_index, row in table.iterrows():
        count_style = None
        ratio_style = None
        if row_index == best_count_index:
            count_style = "textbf"
        elif row_index == runner_up_count_index:
            count_style = "underline"
        if row_index == best_ratio_index:
            ratio_style = "textbf"
        elif row_index == runner_up_ratio_index:
            ratio_style = "underline"

        model = row["Model"]
        model_text = model
        binders_text = str(row["Binders"])
        ratio_text = str(row["Ratio"]).replace("%", r"\%")
        if count_style is not None:
            binders_text = rf"\{count_style}{{{binders_text}}}"
        if ratio_style is not None:
            ratio_text = rf"\{ratio_style}{{{ratio_text}}}"
        model_text = rf"\textcolor{{{model}Color}}{{{model_text}}}"
        rows.append(rf"{model_text} & {binders_text} & {ratio_text} \\")

    return "\n".join(
        [
            rf"\resizebox{{{TABLE_WIDTH_CM:.2f}cm}}{{!}}{{%",
            r"\begingroup",
            r"\setlength{\tabcolsep}{2.2pt}",
            r"\renewcommand{\arraystretch}{0.82}",
            r"\begin{tabular}{@{}lrr@{}}",
            r"\toprule",
            r"Model & Binders & Ratio \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\endgroup",
            r"}",
        ]
    )


def curve_source_model(model: str, dataset: str) -> str:
    """Return the source model name used in the combined binder-curve TSV."""
    return ALPHANOVO_CURVE_SOURCE_MODELS[dataset] if model == "AlphaNovo" else model


def write_curve_csvs(
    curve_input: Path,
    models: list[str],
    datasets: list[str],
    data_dir: Path,
) -> dict[tuple[str, str], Path]:
    """Write filtered binder-curve CSV files for PGFPlots."""
    curve_df = pd.read_csv(curve_input, sep="\t")
    paths = {}
    for dataset in datasets:
        for model in models:
            source_model = curve_source_model(model, dataset)
            sub = curve_df[(curve_df["dataset"] == dataset) & (curve_df["model"] == source_model)].sort_values(
                "percentile"
            )
            if sub.empty:
                raise ValueError(f"No binder-curve rows for {source_model}/{dataset} in {curve_input}")
            out = data_dir / f"curve_{safe_plot_name(model)}_{safe_plot_name(dataset)}.csv"
            sub[["percentile", "n_binders", "binder_ratio"]].to_csv(out, index=False)
            paths[(model, dataset)] = out
    return paths


def latex_curve_axis(  # noqa: PLR0913
    curve_paths: dict[tuple[str, str], Path],
    output_dir: Path,
    models: list[str],
    dataset: str,
    metric: str,
    ylabel: str,
    show_ylabel: bool,  # noqa: FBT001
    show_xlabel: bool,  # noqa: FBT001
) -> str:
    """Return one PGFPlots binder-curve axis."""
    if metric == "n_binders":
        y_options = (
            r"ymin=0,ymax=65000,ytick={0,20000,40000,60000},"
            r"yticklabels={\textsf{0},\textsf{2},\textsf{4},\textsf{6}},"
            r"scaled y ticks=false,"
        )
        ylabel = r"Number of binders (10\textsuperscript{4})"
    else:
        y_options = (
            r"ymin=0,ymax=0.9,ytick={0,0.3,0.6,0.9},"
            r"yticklabels={\textsf{0},\textsf{0.3},\textsf{0.6},\textsf{0.9}},"
        )
    ylabel_options = rf"ylabel={{{ylabel}}}," if show_ylabel else "yticklabels=\\empty,"
    xlabel_options = r"xlabel={Confidence percentile cutoff}," if show_xlabel else r"xlabel={},"
    plots = []
    for model in models:
        rel_path = latex_path(curve_paths[(model, dataset)], output_dir)
        plots.append(
            rf"\addplot+[no marks,line width=0.55pt,color={model}Color] "
            rf"table[x=percentile,y={metric},col sep=comma] {{{rel_path}}};"
        )
    return "\n".join(
        [
            r"\begin{tikzpicture}[trim axis left,trim axis right]",
            rf"\begin{{axis}}[width={CURVE_AXIS_WIDTH_CM:.2f}cm,height={CURVE_AXIS_HEIGHT_CM:.2f}cm,scale only axis,"
            r"xmin=0,xmax=100,x dir=reverse,xtick={100,80,60,40,20,0},",
            r"xticklabels={\textsf{100},\textsf{80},\textsf{60},\textsf{40},\textsf{20},\textsf{0}},",
            y_options,
            rf"title={{{dataset}}},title style={{font=\scriptsize\bfseries\sffamily,yshift=-0.6ex}},",
            ylabel_options,
            xlabel_options,
            r"label style={font=\scriptsize\sffamily},tick label style={font=\scriptsize\sffamily},",
            r"ylabel style={font=\scriptsize\sffamily,at={(axis description cs:-0.12,0.5)},anchor=south},"
            r"axis line style={black!60,line width=0.25pt},tick style={black!60,line width=0.25pt},"
            r"grid=major,major grid style={black!15,line width=0.2pt},",
            r"clip=true]",
            *plots,
            r"\end{axis}",
            r"\end{tikzpicture}",
        ]
    )


def latex_curve_cell(
    axis: str,
) -> str:
    """Return one binder-curve grid cell."""
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            axis,
            r"\end{minipage}",
        ]
    )


def latex_model_legend(models: list[str]) -> str:
    """Return a centered model-color legend."""
    legend = r"\quad".join(rf"\textcolor{{{model}Color}}{{\rule{{0.55cm}}{{0.7pt}}}}\,{model}" for model in models)
    return rf"{{\tiny\sffamily {legend}}}"


def latex_empty_cell() -> str:
    """Return an empty grid cell."""
    return rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}\vspace{{0pt}}\end{{minipage}}"


def latex_ifngamma_hydrophobic_cell(ifngamma_fragment: Path, output_dir: Path) -> str:
    """Return the IFN-gamma hydrophobic-shift plots as a two-column cell."""
    rel_path = latex_path(ifngamma_fragment, output_dir)
    width_cm = 2 * CELL_WIDTH_CM + ALLELE_COLUMN_GAP_CM
    return "\n".join(
        [
            rf"\multicolumn{{2}}{{@{{}}c@{{\hspace{{{ALLELE_COLUMN_GAP_CM:.2f}cm}}}}}}{{",
            rf"\begin{{minipage}}[t]{{{width_cm:.2f}cm}}",
            r"\vspace{0pt}",
            rf"\makebox[{width_cm:.2f}cm][l]{{\hspace*{{{IFNGAMMA_ROW_OFFSET_CM:.2f}cm}}\input{{{rel_path}}}}}",
            r"\end{minipage}",
            r"}",
        ]
    )


def deterministic_jitter(count: int, width: float, seed: int) -> list[float]:
    """Return deterministic jitter offsets centered around zero."""
    if count <= 1:
        return [0.0] * count
    offsets = [((index / (count - 1)) * 2.0 - 1.0) * width for index in range(count)]
    return [offsets[(index * 37 + seed) % count] for index in range(count)]


def write_jaccard_scatter_csvs(  # noqa: PLR0913
    pairwise: pd.DataFrame,
    summary: pd.DataFrame,
    data_dir: Path,
    prefix: str,
    jitter_widths: dict[str, float],
    comparison_positions: tuple[tuple[str, float], tuple[str, float]] = (("within", 0.0), ("across", 1.0)),
) -> tuple[Path, Path, Path]:
    """Write jittered Jaccard scatter and mean-line CSVs for PGFPlots."""
    data_dir.mkdir(parents=True, exist_ok=True)
    scatter_paths = {}
    for seed, (comparison, x_position) in enumerate(comparison_positions):
        subset = pairwise[pairwise["comparison"] == comparison].copy().reset_index(drop=True)
        subset["x"] = [
            x_position + offset for offset in deterministic_jitter(len(subset), jitter_widths[comparison], seed)
        ]
        out = data_dir / f"jaccard_{prefix}_{comparison}_points.csv"
        subset[["x", "jaccard"]].to_csv(out, index=False)
        scatter_paths[comparison] = out

    x_positions = dict(comparison_positions)
    mean_rows = []
    for row in summary.itertuples(index=False):
        x_center = x_positions[row.comparison]
        mean_rows.append({"x_start": x_center - 0.17, "x_end": x_center + 0.17, "y": row.mean_jaccard})
    mean_path = data_dir / f"jaccard_{prefix}_means.csv"
    pd.DataFrame(mean_rows).to_csv(mean_path, index=False)
    return scatter_paths[comparison_positions[0][0]], scatter_paths[comparison_positions[1][0]], mean_path


def summarize_pairwise_jaccards(pairwise: pd.DataFrame) -> pd.DataFrame:
    """Summarize pairwise Jaccard values by comparison group."""
    return (
        pairwise.groupby("comparison", as_index=False)
        .agg(
            n_pairs=("jaccard", "size"),
            mean_intersection=("intersection", "mean"),
            median_intersection=("intersection", "median"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            mean_overlap_coefficient=("overlap_coefficient", "mean"),
            median_overlap_coefficient=("overlap_coefficient", "median"),
        )
        .sort_values("comparison")
    )


def write_tyw2_jaccard_csvs(input_dir: Path, data_dir: Path) -> JaccardPlotData:
    """Write 10ms Pool B within/across Jaccard data for PGFPlots."""
    pairwise_path = input_dir / "pool_b_within_vs_across_pairwise.tsv"
    summary_path = input_dir / "pool_b_within_vs_across_summary.tsv"
    pairwise = pd.read_csv(pairwise_path, sep="\t")
    summary = pd.read_csv(summary_path, sep="\t")
    within_path, across_path, mean_path = write_jaccard_scatter_csvs(
        pairwise,
        summary,
        data_dir,
        "10ms",
        {"within": 0.070, "across": 0.090},
    )
    return JaccardPlotData(
        within_points=within_path,
        across_points=across_path,
        means=mean_path,
        title="10ms Pool B sharing",
        xticklabels=("Within", "Across"),
        ymin=0.315,
        ymax=0.435,
        yticks=(0.315, 0.36, 0.38, 0.40, 0.42),
        yticklabels=("0", "0.36", "0.38", "0.40", "0.42"),
        draw_y_break=True,
    )


def well_from_report_run(run_name: str) -> str | None:
    """Extract the plate well ID from a DIA-NN run name."""
    match = re.search(r"HumanP1_\d+_([A-H][0-9]{1,2})(?:_|\.|$)", str(run_name))
    return match.group(1) if match else None


def replicate_from_report_run(run_name: str) -> int | None:
    """Extract the technical replicate index from a DIA-NN run name."""
    match = re.search(r"HumanP1_(\d+)_([A-H][0-9]{1,2})(?:_|\.|$)", str(run_name))
    return int(match.group(1)) if match else None


def load_score_filtered_sequences(
    score_report: Path,
    score_column: str,
    score_threshold: float | None,
    wells: set[str],
    allowed_peptides: set[str] | None,
) -> tuple[dict[str, set[str]], dict[tuple[str, str], float]]:
    """Return per-well peptide sets from DIA-NN, optionally filtered by score."""
    report = pd.read_parquet(
        score_report,
        columns=["Run", "Stripped.Sequence", "Decoy", "Precursor.Quantity", score_column],
    )
    report["well"] = report["Run"].map(well_from_report_run)
    mask = (
        report["well"].isin(wells)
        & (report["Decoy"] == 0)
        & (report["Precursor.Quantity"].fillna(0) > 0)
        & report["Stripped.Sequence"].notna()
    )
    if score_threshold is not None:
        mask &= report[score_column] > score_threshold
    report = report[mask]
    if allowed_peptides is not None:
        report = report[report["Stripped.Sequence"].astype(str).isin(allowed_peptides)]
    per_well_peptide = (
        report.groupby(["well", "Stripped.Sequence"], as_index=False)[score_column]
        .max()
        .rename(columns={"Stripped.Sequence": "peptide", score_column: "score"})
    )
    detected_sequences = {
        well: set(group["peptide"].astype(str)) for well, group in per_well_peptide.groupby("well", sort=False)
    }
    for well in wells:
        detected_sequences.setdefault(well, set())
    scores = {(str(row.well), str(row.peptide)): float(row.score) for row in per_well_peptide.itertuples(index=False)}
    return detected_sequences, scores


def load_run_filtered_sequences(
    score_report: Path,
    score_column: str,
    score_threshold: float | None,
    wells: set[str],
    allowed_peptides: set[str] | None,
) -> tuple[pd.DataFrame, dict[str, set[str]], dict[tuple[str, str], float]]:
    """Return per-DIA-run peptide sets, optionally filtered by score."""
    report = pd.read_parquet(
        score_report,
        columns=["Run", "Stripped.Sequence", "Decoy", "Precursor.Quantity", score_column],
    )
    report["well"] = report["Run"].map(well_from_report_run)
    report["technical_replicate"] = report["Run"].map(replicate_from_report_run)
    run_metadata = report[["Run", "well", "technical_replicate"]].drop_duplicates()
    run_metadata = run_metadata[run_metadata["well"].isin(wells) & run_metadata["technical_replicate"].notna()].copy()
    run_metadata["technical_replicate"] = run_metadata["technical_replicate"].astype(int)
    mask = (
        report["well"].isin(wells)
        & (report["Decoy"] == 0)
        & (report["Precursor.Quantity"].fillna(0) > 0)
        & report["Stripped.Sequence"].notna()
    )
    if score_threshold is not None:
        mask &= report[score_column] > score_threshold
    report = report[mask]
    if allowed_peptides is not None:
        report = report[report["Stripped.Sequence"].astype(str).isin(allowed_peptides)]
    per_run_peptide = (
        report.groupby(["Run", "well", "technical_replicate", "Stripped.Sequence"], as_index=False)[score_column]
        .max()
        .rename(columns={"Stripped.Sequence": "peptide", score_column: "score"})
    )
    detected_sequences = {
        str(run): set(group["peptide"].astype(str)) for run, group in per_run_peptide.groupby("Run", sort=False)
    }
    for run in run_metadata["Run"]:
        detected_sequences.setdefault(str(run), set())
    scores = {(str(row.Run), str(row.peptide)): float(row.score) for row in per_run_peptide.itertuples(index=False)}
    return run_metadata, detected_sequences, scores


def parse_protein_list(value: object) -> list[str]:
    """Parse protein annotations stored as Python-list strings."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if pd.isna(value):
        return []
    text = str(value)
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return [text]
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return [str(parsed)]


def is_alphanovo_identifier(protein_id: str) -> bool:
    """Return whether a protein identifier belongs to the AlphaNovo-only FASTA entries."""
    return "alphanovo" in protein_id.lower()


def load_ifngamma_allowed_peptides(peptide_report: Path, peptide_subset: str) -> set[str] | None:
    """Return the IFN-gamma peptide subset requested for Jaccard analysis."""
    if peptide_subset == "all":
        return None
    peptide_annotations = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    protein_lists = peptide_annotations["Proteins"].map(parse_protein_list)
    if peptide_subset in {"alphanovo", "alphanovo_any"}:
        mask = protein_lists.map(lambda proteins: any(is_alphanovo_identifier(protein) for protein in proteins))
        return set(peptide_annotations.loc[mask, "sequence"].astype(str))
    if peptide_subset in {"alphanovo_only", "an_only"}:
        mask = protein_lists.map(
            lambda proteins: bool(proteins) and all(is_alphanovo_identifier(protein) for protein in proteins)
        )
        return set(peptide_annotations.loc[mask, "sequence"].astype(str))
    raise ValueError(f"Unknown IFN-gamma peptide subset: {peptide_subset}")


def score_filter_label(score_threshold: float | None) -> str:
    """Return a file-safe label for the DIA-NN score filter."""
    if score_threshold is None:
        return "all_diann"
    threshold_label = f"{score_threshold:g}".replace(".", "_")
    return f"score_gt_{threshold_label}"


def jaccard_title(peptide_subset: str, score_column: str, score_threshold: float | None) -> str:
    """Return the panel title for an IFN-gamma Jaccard comparison."""
    subset_titles = {
        "all": "IFN-gamma DIA-NN",
        "alphanovo": "AN-containing DIA-NN",
        "alphanovo_any": "AN-containing DIA-NN",
        "alphanovo_only": "AN-only DIA-NN",
        "an_only": "AN-only DIA-NN",
    }
    title = subset_titles[peptide_subset]
    if score_threshold is None:
        return f"{title} sharing"
    score_label = "Q" if score_column == "Quantity.Quality" else score_column
    return f"{title} {score_label}>{score_threshold:g}"


def latex_p_value(p_value: float) -> str:
    """Return a compact p-value label."""
    if p_value >= 0.001:
        return f"p={p_value:.3f}"
    return f"p={p_value:.1e}".replace("e-0", "e-").replace("e+0", "e+")


def paired_sign_flip_permutation_test(
    deltas: pd.Series,
    n_permutations: int = 1_000_000,
    seed: int = 0,
) -> tuple[float, float, str]:
    """Test whether paired deltas are greater than zero by sign-flip permutation."""
    values = deltas.dropna().astype(float)
    observed = float(values.mean())
    if (values > 0).all():
        return observed, 1.0 / (2 ** len(values)), "exact_sign_flip_all_positive"

    rng = np.random.default_rng(seed)
    delta_values = values.to_numpy()
    extreme_count = 0
    batch_size = 100_000
    for batch_start in range(0, n_permutations, batch_size):
        batch_count = min(batch_size, n_permutations - batch_start)
        signs = rng.choice((-1.0, 1.0), size=(batch_count, len(delta_values)))
        permutation_statistics = (signs * delta_values).mean(axis=1)
        extreme_count += int(np.count_nonzero(permutation_statistics >= observed))
    p_value = (extreme_count + 1) / (n_permutations + 1)
    return observed, p_value, f"monte_carlo_sign_flip_{n_permutations}_seed_{seed}"


def pairwise_jaccard_row(
    run_a: pd.Series,
    run_b: pd.Series,
    sequences_a: set[str],
    sequences_b: set[str],
    comparison: str,
) -> dict[str, object]:
    """Return one pairwise Jaccard row for two DIA technical runs."""
    shared = sequences_a & sequences_b
    union = sequences_a | sequences_b
    min_size = min(len(sequences_a), len(sequences_b))
    return {
        "run_a": run_a.Run,
        "run_b": run_b.Run,
        "well_a": run_a.well,
        "well_b": run_b.well,
        "technical_replicate_a": int(run_a.technical_replicate),
        "technical_replicate_b": int(run_b.technical_replicate),
        "sample_a": run_a.sample_id,
        "sample_b": run_b.sample_id,
        "condition_a": run_a.condition,
        "condition_b": run_b.condition,
        "pair_a": int(run_a.pair_id),
        "pair_b": int(run_b.pair_id),
        "cell_line_a": run_a.cell_line,
        "cell_line_b": run_b.cell_line,
        "comparison": comparison,
        "intersection": len(shared),
        "union": len(union),
        "jaccard": len(shared) / len(union) if union else 0.0,
        "overlap_coefficient": len(shared) / min_size if min_size else 0.0,
    }


def write_ifngamma_jaccard_csvs(  # noqa: C901, PLR0913, PLR0915
    h5ad_path: Path,
    score_report: Path,
    peptide_report: Path,
    peptide_subset: str,
    score_column: str,
    score_threshold: float | None,
    data_dir: Path,
) -> JaccardPlotData:
    """Write IFN-gamma technical-replicate vs case-control Jaccard data."""
    import scanpy as sc

    adata = sc.read_h5ad(h5ad_path, backed="r")
    obs = adata.obs.reset_index(names="sample_id")
    baseline = obs[obs["condition"] == "baseline"].copy()
    treated = obs[obs["condition"] == "treated"].copy()
    paired_ids = sorted(set(baseline["pair_id"]) & set(treated["pair_id"]))
    baseline = baseline[baseline["pair_id"].isin(paired_ids)]
    treated = treated[treated["pair_id"].isin(paired_ids)]
    paired_samples = pd.concat([baseline, treated], ignore_index=True)
    allowed_peptides = load_ifngamma_allowed_peptides(peptide_report, peptide_subset)
    run_metadata, detected_sequences, scores = load_run_filtered_sequences(
        score_report,
        score_column,
        score_threshold,
        set(paired_samples["well"]),
        allowed_peptides,
    )
    run_metadata = run_metadata.merge(
        paired_samples[["well", "sample_id", "condition", "pair_id", "cell_line"]],
        on="well",
        how="inner",
    ).sort_values(["pair_id", "condition", "well", "technical_replicate"])

    pool_a_peptides = set()
    for _, well_runs in run_metadata.groupby("well", sort=False):
        runs = list(well_runs["Run"].astype(str))
        for run_index, run_a in enumerate(runs):
            for run_b in runs[run_index + 1 :]:
                pool_a_peptides.update(detected_sequences[run_a] & detected_sequences[run_b])

    subset_label = safe_plot_name(peptide_subset)
    filter_label = score_filter_label(score_threshold)
    output_prefix = f"ifngamma_{subset_label}_{filter_label}_technical_vs_case_control_pool_b"
    pool_a_path = data_dir / f"ifngamma_{subset_label}_{filter_label}_pool_a_technical_shared_peptides.tsv"
    pd.DataFrame({"peptide": sorted(pool_a_peptides)}).to_csv(pool_a_path, sep="\t", index=False)

    pooled_sequences = {run: peptides & pool_a_peptides for run, peptides in detected_sequences.items()}
    occurrence_rows = []
    for run_row in run_metadata.itertuples(index=False):
        occurrence_rows.extend(
            {
                "peptide": peptide,
                "run": run_row.Run,
                "well": run_row.well,
                "technical_replicate": int(run_row.technical_replicate),
                "sample": run_row.sample_id,
                "condition": run_row.condition,
                "pair_id": int(run_row.pair_id),
                "cell_line": run_row.cell_line,
                "score": scores[(str(run_row.Run), peptide)],
            }
            for peptide in sorted(pooled_sequences[str(run_row.Run)])
        )
    occurrences_path = data_dir / f"{output_prefix}_occurrences.tsv"
    pd.DataFrame(occurrence_rows).to_csv(occurrences_path, sep="\t", index=False)

    pairwise_rows = []
    shared_rows = []

    def add_comparison(run_a: pd.Series, run_b: pd.Series, comparison: str) -> None:
        sequences_a = pooled_sequences[str(run_a.Run)]
        sequences_b = pooled_sequences[str(run_b.Run)]
        pairwise_row = pairwise_jaccard_row(run_a, run_b, sequences_a, sequences_b, comparison)
        pairwise_rows.append(pairwise_row)
        shared_rows.extend(
            {
                "peptide": peptide,
                "comparison": comparison,
                "run_a": run_a.Run,
                "run_b": run_b.Run,
                "well_a": run_a.well,
                "well_b": run_b.well,
                "technical_replicate_a": int(run_a.technical_replicate),
                "technical_replicate_b": int(run_b.technical_replicate),
                "sample_a": run_a.sample_id,
                "sample_b": run_b.sample_id,
                "condition_a": run_a.condition,
                "condition_b": run_b.condition,
                "pair_a": int(run_a.pair_id),
                "pair_b": int(run_b.pair_id),
                "cell_line_a": run_a.cell_line,
                "cell_line_b": run_b.cell_line,
            }
            for peptide in sorted(sequences_a & sequences_b)
        )

    for _, well_runs in run_metadata.groupby("well", sort=False):
        rows = [pd.Series(row._asdict()) for row in well_runs.itertuples(index=False)]
        for run_index, run_a in enumerate(rows):
            for run_b in rows[run_index + 1 :]:
                add_comparison(run_a, run_b, "technical")

    for pair_id in paired_ids:
        pair_runs = run_metadata[run_metadata["pair_id"] == pair_id]
        baseline_runs = [
            pd.Series(row._asdict()) for row in pair_runs[pair_runs["condition"] == "baseline"].itertuples(index=False)
        ]
        treated_runs = [
            pd.Series(row._asdict()) for row in pair_runs[pair_runs["condition"] == "treated"].itertuples(index=False)
        ]
        for run_a in baseline_runs:
            for run_b in treated_runs:
                add_comparison(run_a, run_b, "case_control")

    pairwise = pd.DataFrame(pairwise_rows)
    summary = summarize_pairwise_jaccards(pairwise)
    pairwise_path = data_dir / f"{output_prefix}_pairwise.tsv"
    summary_path = data_dir / f"{output_prefix}_summary.tsv"
    shared_path = data_dir / f"{output_prefix}_shared_peptides.tsv"
    pairwise.to_csv(pairwise_path, sep="\t", index=False)
    summary.to_csv(summary_path, sep="\t", index=False)
    shared = pd.DataFrame(shared_rows)
    shared.to_csv(shared_path, sep="\t", index=False)

    paired_summary = (
        pairwise.groupby(["pair_a", "cell_line_a", "comparison"], as_index=False)
        .agg(
            n_comparisons=("jaccard", "size"),
            mean_intersection=("intersection", "mean"),
            mean_jaccard=("jaccard", "mean"),
            median_jaccard=("jaccard", "median"),
            mean_overlap_coefficient=("overlap_coefficient", "mean"),
        )
        .rename(columns={"pair_a": "pair_id", "cell_line_a": "cell_line"})
    )
    paired_wide = paired_summary.pivot_table(
        index=["pair_id", "cell_line"], columns="comparison", values="mean_jaccard"
    )
    paired_wide = paired_wide.reset_index().rename(
        columns={"technical": "technical_mean_jaccard", "case_control": "case_control_mean_jaccard"}
    )
    paired_wide["delta_technical_minus_case_control"] = (
        paired_wide["technical_mean_jaccard"] - paired_wide["case_control_mean_jaccard"]
    )
    paired_wide.to_csv(data_dir / f"{output_prefix}_paired_summary.tsv", sep="\t", index=False)

    technical = pairwise[pairwise["comparison"] == "technical"]["jaccard"]
    case_control = pairwise[pairwise["comparison"] == "case_control"]["jaccard"]
    mann_whitney = mannwhitneyu(technical, case_control, alternative="two-sided")
    wilcoxon_result = wilcoxon(
        paired_wide["technical_mean_jaccard"],
        paired_wide["case_control_mean_jaccard"],
        alternative="greater",
    )
    permutation_statistic, permutation_p_value, permutation_method = paired_sign_flip_permutation_test(
        paired_wide["delta_technical_minus_case_control"]
    )
    pd.DataFrame(
        [
            {
                "test": "mann_whitney_u_raw_pairwise_jaccard",
                "alternative": "two-sided",
                "statistic": float(mann_whitney.statistic),
                "p_value": float(mann_whitney.pvalue),
                "n_technical": len(technical),
                "n_case_control": len(case_control),
            },
            {
                "test": "wilcoxon_paired_pair_mean_jaccard",
                "alternative": "technical > case_control",
                "statistic": float(wilcoxon_result.statistic),
                "p_value": float(wilcoxon_result.pvalue),
                "n_pairs": len(paired_wide),
            },
            {
                "test": "paired_sign_flip_permutation_mean_jaccard_delta",
                "alternative": "technical > case_control",
                "statistic": permutation_statistic,
                "p_value": permutation_p_value,
                "n_pairs": len(paired_wide),
                "method": permutation_method,
            },
        ]
    ).to_csv(data_dir / f"{output_prefix}_tests.tsv", sep="\t", index=False)

    shared_summary = shared.pivot_table(
        index="peptide",
        columns="comparison",
        values="run_a",
        aggfunc="count",
        fill_value=0,
    ).reset_index()
    if "technical" not in shared_summary:
        shared_summary["technical"] = 0
    if "case_control" not in shared_summary:
        shared_summary["case_control"] = 0
    shared_summary = shared_summary.rename(
        columns={"technical": "technical_pair_count", "case_control": "case_control_pair_count"}
    )
    shared_summary["category"] = "technical_and_case_control"
    shared_summary.loc[shared_summary["case_control_pair_count"] == 0, "category"] = "technical_only"
    shared_summary.sort_values(
        ["technical_pair_count", "case_control_pair_count", "peptide"], ascending=[False, False, True]
    ).to_csv(
        data_dir / f"{output_prefix}_shared_peptide_summary.tsv",
        sep="\t",
        index=False,
    )

    within_path, across_path, mean_path = write_jaccard_scatter_csvs(
        pairwise,
        summary,
        data_dir,
        output_prefix,
        {"technical": 0.075, "case_control": 0.110},
        (("technical", 0.0), ("case_control", 1.0)),
    )
    return JaccardPlotData(
        within_points=within_path,
        across_points=across_path,
        means=mean_path,
        title=jaccard_title(peptide_subset, score_column, score_threshold),
        xticklabels=("Technical", "Case-ctrl"),
        ymin=0.15,
        ymax=0.70,
        yticks=(0.15, 0.3, 0.4, 0.5, 0.6, 0.7),
        yticklabels=("0", "0.3", "0.4", "0.5", "0.6", "0.7"),
        draw_y_break=True,
        within_opacity=0.85,
        across_opacity=0.45,
        p_value_label=latex_p_value(permutation_p_value),
    )


def latex_pairwise_jaccard_plot(jaccard_data: JaccardPlotData, output_dir: Path) -> str:
    """Return a compact pairwise Jaccard scatter plot."""
    within_path = latex_path(jaccard_data.within_points, output_dir)
    across_path = latex_path(jaccard_data.across_points, output_dir)
    means = pd.read_csv(jaccard_data.means)
    mean_lines = [
        rf"\draw[line width=0.55pt,black] (axis cs:{row.x_start:.3f},{row.y:.6f}) -- (axis cs:{row.x_end:.3f},{row.y:.6f});"
        for row in means.itertuples(index=False)
    ]
    y_break_lines = []
    if jaccard_data.draw_y_break:
        y_range = jaccard_data.ymax - jaccard_data.ymin
        first_break_start = jaccard_data.ymin + 0.060 * y_range
        first_break_end = jaccard_data.ymin + 0.100 * y_range
        second_break_start = jaccard_data.ymin + 0.085 * y_range
        second_break_end = jaccard_data.ymin + 0.125 * y_range
        y_break_lines = [
            rf"\draw[white,line width=1.4pt] (axis cs:-0.305,{first_break_start:.6f}) -- (axis cs:-0.255,{first_break_end:.6f});",
            rf"\draw[black!65,line width=0.45pt] (axis cs:-0.305,{first_break_start:.6f}) -- (axis cs:-0.255,{first_break_end:.6f});",
            rf"\draw[white,line width=1.4pt] (axis cs:-0.305,{second_break_start:.6f}) -- (axis cs:-0.255,{second_break_end:.6f});",
            rf"\draw[black!65,line width=0.45pt] (axis cs:-0.305,{second_break_start:.6f}) -- (axis cs:-0.255,{second_break_end:.6f});",
        ]
    p_value_lines = []
    if jaccard_data.p_value_label is not None:
        y_range = jaccard_data.ymax - jaccard_data.ymin
        bracket_y = jaccard_data.ymax - 0.105 * y_range
        bracket_tip_y = jaccard_data.ymax - 0.060 * y_range
        label_y = jaccard_data.ymax - 0.045 * y_range
        p_value_lines = [
            rf"\draw[black!65,line width=0.35pt] (axis cs:0,{bracket_y:.6f}) -- (axis cs:0,{bracket_tip_y:.6f}) -- (axis cs:1,{bracket_tip_y:.6f}) -- (axis cs:1,{bracket_y:.6f});",
            rf"\node[font=\scriptsize\sffamily,anchor=south,text=black!70] at (axis cs:0.5,{label_y:.6f}) {{{jaccard_data.p_value_label}}};",
        ]
    yticks = ",".join(f"{tick:g}" for tick in jaccard_data.yticks)
    yticklabels = ",".join(rf"\textsf{{{label}}}" for label in jaccard_data.yticklabels)
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            rf"{{\scriptsize\bfseries {jaccard_data.title}}}\\[0.25em]",
            r"\begin{tikzpicture}[trim axis left,trim axis right]",
            rf"\begin{{axis}}[width={JACCARD_AXIS_WIDTH_CM:.2f}cm,height={JACCARD_AXIS_HEIGHT_CM:.2f}cm,scale only axis,",
            rf"xmin=-0.28,xmax=1.28,ymin={jaccard_data.ymin:.3f},ymax={jaccard_data.ymax:.3f},",
            rf"xtick={{0,1}},xticklabels={{\textsf{{{jaccard_data.xticklabels[0]}}},\textsf{{{jaccard_data.xticklabels[1]}}}}},",
            rf"ytick={{{yticks}}},",
            rf"yticklabels={{{yticklabels}}},",
            r"ylabel={Pairwise Jaccard index},",
            r"label style={font=\scriptsize\sffamily},tick label style={font=\scriptsize\sffamily},",
            r"ylabel style={font=\scriptsize\sffamily,at={(axis description cs:-0.15,0.5)},anchor=south},",
            r"axis line style={black!60,line width=0.25pt},tick style={black!60,line width=0.25pt},",
            r"clip=false]",
            rf"\addplot+[only marks,mark=*,mark size=1.35pt,draw=teal!70!black,fill=teal!70!black,opacity={jaccard_data.within_opacity:.2f}] table[x=x,y=jaccard,col sep=comma] {{{within_path}}};",
            rf"\addplot+[only marks,mark=*,mark size=1.35pt,draw=black!55,fill=black!45,opacity={jaccard_data.across_opacity:.2f}] table[x=x,y=jaccard,col sep=comma] {{{across_path}}};",
            *mean_lines,
            *p_value_lines,
            *y_break_lines,
            r"\end{axis}",
            r"\end{tikzpicture}",
            r"\end{minipage}",
        ]
    )


def latex_cell(
    allele: str,
    logo_paths: dict[str, Path],
    count_paths: dict[str, Path],
    output_dir: Path,
    show_ylabel: bool,  # noqa: FBT001
) -> str:
    """Return one allele logo/table cell."""
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            rf"{{\scriptsize\bfseries {display_allele(allele)}}}\\[0.00em]",
            latex_pgfplots_logo(logo_paths[allele], output_dir, show_ylabel),
            r"\\[-0.18em]",
            latex_counts_table(count_paths[allele], output_dir),
            r"\end{minipage}",
        ]
    )


def write_latex(  # noqa: PLR0913
    output_path: Path,
    models: list[str],
    datasets: list[str],
    logo_paths: dict[str, Path],
    count_paths: dict[str, Path],
    curve_paths: dict[tuple[str, str], Path],
    jaccard_data: JaccardPlotData,
    ifngamma_fragment: Path,
) -> None:
    """Write the direct PGFPlots LaTeX document."""
    output_dir = output_path.parent
    cells = [
        latex_cell(allele, logo_paths, count_paths, output_dir, show_ylabel=allele_index % 3 == 0)
        for allele_index, allele in enumerate(A375_ALLELES)
    ]
    rows = [
        f"{cells[i]} & {cells[i + 1]} & {cells[i + 2]} \\\\[{ALLELE_ROW_GAP_EM:.2f}em]" for i in range(0, len(cells), 3)
    ]
    curve_count_cells = [
        latex_curve_cell(
            latex_curve_axis(
                curve_paths,
                output_dir,
                models,
                dataset,
                "n_binders",
                "Number of binders",
                show_ylabel=dataset_index == 0,
                show_xlabel=False,
            )
        )
        for dataset_index, dataset in enumerate(datasets)
    ]
    curve_ratio_cells = [
        latex_curve_cell(
            latex_curve_axis(
                curve_paths,
                output_dir,
                models,
                dataset,
                "binder_ratio",
                "Binder ratio",
                show_ylabel=dataset_index == 0,
                show_xlabel=True,
            )
        )
        for dataset_index, dataset in enumerate(datasets)
    ]
    rows.extend(
        [
            f"{curve_count_cells[0]} & {curve_count_cells[1]} & {latex_empty_cell()} \\\\[{ALLELE_ROW_GAP_EM:.2f}em]",
            f"{curve_ratio_cells[0]} & {curve_ratio_cells[1]} & {latex_empty_cell()} \\\\[0.20em]",
            rf"\multicolumn{{2}}{{@{{}}c@{{\hspace{{{ALLELE_COLUMN_GAP_CM:.2f}cm}}}}}}{{{latex_model_legend(models)}}} & {latex_empty_cell()} \\[0.30em]",
            f"{latex_ifngamma_hydrophobic_cell(ifngamma_fragment, output_dir)} & {latex_pairwise_jaccard_plot(jaccard_data, output_dir)} \\\\[0.00em]",
        ]
    )
    tex = "\n".join(
        [
            r"\documentclass{article}",
            rf"\usepackage[paperwidth={PAPER_WIDTH_PT:.5f}pt,paperheight={PAPER_HEIGHT_PT:.5f}pt,"
            rf"left={PAPER_LEFT_MARGIN_PT:.5f}pt,right={PAPER_RIGHT_MARGIN_PT:.5f}pt,"
            rf"top={PAPER_TOP_MARGIN_PT:.5f}pt,bottom={PAPER_BOTTOM_MARGIN_PT:.5f}pt]{{geometry}}",
            r"\usepackage{graphicx}",
            r"\usepackage{booktabs}",
            r"\usepackage{xcolor}",
            r"\usepackage{pgfplots}",
            r"\usepgfplotslibrary{groupplots}",
            r"\usepackage{pgfplotstable}",
            r"\pgfplotsset{compat=1.18}",
            r"\usepackage[T1]{fontenc}",
            rf"\newlength{{\PaperTextWidth}}\setlength{{\PaperTextWidth}}{{{PAPER_TEXTWIDTH_PT:.5f}pt}}",
            rf"\newlength{{\PaperTextHeight}}\setlength{{\PaperTextHeight}}{{{PAPER_TEXTHEIGHT_PT:.5f}pt}}",
            rf"\newlength{{\PaperLeftMargin}}\setlength{{\PaperLeftMargin}}{{{PAPER_LEFT_MARGIN_PT:.5f}pt}}",
            rf"\newlength{{\PaperRightMargin}}\setlength{{\PaperRightMargin}}{{{PAPER_RIGHT_MARGIN_PT:.5f}pt}}",
            rf"\newlength{{\PaperTopMargin}}\setlength{{\PaperTopMargin}}{{{PAPER_TOP_MARGIN_PT:.5f}pt}}",
            rf"\newlength{{\PaperBottomMargin}}\setlength{{\PaperBottomMargin}}{{{PAPER_BOTTOM_MARGIN_PT:.5f}pt}}",
            r"\pagestyle{empty}",
            r"\setlength{\parindent}{0pt}",
            latex_color_defs(models),
            rf"\definecolor{{pointfill}}{{HTML}}{{{IFNGAMMA_POINT_COLOR}}}",
            rf"\definecolor{{pointedge}}{{HTML}}{{{IFNGAMMA_POINT_EDGE_COLOR}}}",
            rf"\definecolor{{fitline}}{{HTML}}{{{IFNGAMMA_FIT_COLOR}}}",
            r"\begin{document}",
            r"\enlargethispage{2cm}",
            r"\sffamily\scriptsize",
            r"\vspace*{0.20cm}",
            rf"\noindent\begin{{tabular}}{{@{{}}c@{{\hspace{{{ALLELE_COLUMN_GAP_CM:.2f}cm}}}}c@{{\hspace{{{ALLELE_COLUMN_GAP_CM:.2f}cm}}}}c@{{}}}}",
            *rows,
            r"\end{tabular}",
            r"\end{document}",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tex)


@app.command()
def main(  # noqa: PLR0913
    latex_output: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.tex",
        "--latex-output",
        help="Output LaTeX path.",
    ),
    counts_output: Path | None = typer.Option(None, "--counts-output", help="Optional combined counts TSV path."),
    data_dir: Path | None = typer.Option(None, "--data-dir", help="Directory for CSV files loaded by LaTeX."),
    root: Path = typer.Option(BINDER_RECOVERY_DIR, "--root", help="Root directory with per-model binder outputs."),
    curve_input: Path | None = typer.Option(None, "--curve-input", help="Optional combined binder-curve TSV path."),
    jaccard_input_dir: Path | None = typer.Option(
        None,
        "--jaccard-input-dir",
        help="Optional directory with 10ms Pool B within/across Jaccard TSV files. If omitted, use IFN-gamma data.",
    ),
    jaccard_h5ad: Path = typer.Option(
        IFNGAMMA_H5AD,
        "--jaccard-h5ad",
        help="IFN-gamma AnnData input for sample metadata in the default matched/unmatched Jaccard plot.",
    ),
    jaccard_score_report: Path = typer.Option(
        IFNGAMMA_REPORT_PARQUET,
        "--jaccard-score-report",
        help="DIA-NN report.parquet with per-run peptide scores for IFN-gamma Jaccard filtering.",
    ),
    jaccard_peptide_report: Path = typer.Option(
        IFNGAMMA_PEPTIDE_REPORT,
        "--jaccard-peptide-report",
        help="IFN-gamma peptide annotation table used for AlphaNovo-only filtering.",
    ),
    jaccard_peptide_subset: str = typer.Option(
        IFNGAMMA_PEPTIDE_SUBSET,
        "--jaccard-peptide-subset",
        help="IFN-gamma peptide subset for Jaccard analysis: all, alphanovo, or alphanovo_only.",
    ),
    jaccard_score_column: str = typer.Option(
        IFNGAMMA_SCORE_COLUMN,
        "--jaccard-score-column",
        help="DIA-NN report column used as the IFN-gamma peptide score.",
    ),
    jaccard_score_threshold: float | None = typer.Option(
        IFNGAMMA_SCORE_THRESHOLD,
        "--jaccard-score-threshold",
        help="Optional minimum IFN-gamma peptide score for inclusion in the Jaccard pool.",
    ),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    dataset: list[str] | None = typer.Option(None, "--dataset", help="Dataset(s) to include."),
    model: list[str] | None = typer.Option(None, "--model", help="Model(s) to include."),
    ifngamma_fragment: Path = typer.Option(
        FIGURE_DATA_DIR / "ifngamma_hydrophobic_fragment.tex",
        "--ifngamma-fragment",
        help="IFN-gamma hydrophobic-shift PGFPlots fragment to include in the bottom grid row.",
    ),
    compile_tex: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Compile with pdflatex.",
    ),
) -> None:
    """Write CSV data and a PGFPlots LaTeX figure that loads it."""
    datasets = dataset or list(DEFAULT_DATASETS)
    models = model or list(DEFAULT_MODELS)
    latex_output.parent.mkdir(parents=True, exist_ok=True)
    csv_dir = data_dir or latex_output.parent / "data"
    counts = load_binder_counts(root, models, datasets, A375_ALLELES, None)
    counts_path = counts_output or latex_output.with_suffix(".tsv")
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, sep="\t", index=False)
    logo_paths = write_logo_csvs(reference_dir, csv_dir)
    count_paths = write_count_csvs(counts, models, csv_dir)
    curve_paths = write_curve_csvs(curve_input or root / "binder_curve.tsv", models, datasets, csv_dir)
    if jaccard_input_dir is None:
        jaccard_data = write_ifngamma_jaccard_csvs(
            jaccard_h5ad,
            jaccard_score_report,
            jaccard_peptide_report,
            jaccard_peptide_subset,
            jaccard_score_column,
            jaccard_score_threshold,
            csv_dir,
        )
    else:
        jaccard_data = write_tyw2_jaccard_csvs(jaccard_input_dir, csv_dir)
    ifngamma_script = Path(__file__).with_name("plot_ifngamma_hydrophobic_pgfplots.py")
    if not ifngamma_fragment.exists() or ifngamma_fragment.stat().st_mtime < ifngamma_script.stat().st_mtime:
        subprocess.run(  # noqa: S603
            [
                sys.executable,
                str(ifngamma_script),
                "--latex-output",
                str(ifngamma_fragment.with_name("ifngamma_hydrophobic.tex")),
                "--fragment-output",
                str(ifngamma_fragment),
                "--no-compile",
            ],
            check=True,
        )
    write_latex(latex_output, models, datasets, logo_paths, count_paths, curve_paths, jaccard_data, ifngamma_fragment)
    if compile_tex:
        for _ in range(2):
            subprocess.run(  # noqa: S603
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", latex_output.name],  # noqa: S607
                cwd=latex_output.parent,
                check=True,
            )
        for suffix in (".aux", ".log"):
            aux = latex_output.with_suffix(suffix)
            if aux.exists():
                aux.unlink()


if __name__ == "__main__":
    app()
