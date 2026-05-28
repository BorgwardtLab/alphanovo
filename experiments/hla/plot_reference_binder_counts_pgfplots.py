"""Create a LaTeX/PGFPlots HLA motif-count figure from CSV inputs.

This script converts DTU reference ``.mat`` files and binder-count tables into
small CSV files, then writes a standalone A4 LaTeX document that loads those CSVs
with PGFPlots/pgfplotstable. The sequence-logo letters are placed by PGFPlots
from table coordinates; no pre-rendered logo images are embedded.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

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
ALLELE_ROW_GAP_EM = 1.00
LETTER_WIDTH_CM = TABLE_WIDTH_CM / 7.8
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


def latex_pgfplots_logo(logo_csv: Path, output_dir: Path) -> str:
    """Return one PGFPlots sequence logo that loads a CSV file."""
    rel_path = latex_path(logo_csv, output_dir)
    return "\n".join(
        [
            rf"\pgfplotstableread[col sep=comma]{{{rel_path}}}\logotable",
            r"\begin{tikzpicture}[trim axis left,trim axis right]",
            rf"\begin{{axis}}[width={AXIS_WIDTH_CM:.2f}cm,height={AXIS_HEIGHT_CM:.2f}cm,scale only axis,",
            r"xmin=0.45,xmax=9.55,ymin=0,ymax=4.4,"
            r"axis lines=left,",
            r"x axis line style={black!55,line width=0.25pt,-},"
            r"y axis line style={black!55,line width=0.25pt,-},"
            r"tick style={black!55,line width=0.25pt},",
            r"xtick={1,2,3,4,5,6,7,8,9},ytick={0,2,4},",
            r"xticklabels={\textsf{1},\textsf{2},\textsf{3},\textsf{4},\textsf{5},\textsf{6},\textsf{7},\textsf{8},\textsf{9}},",
            r"yticklabels={\textsf{0},\textsf{2},\textsf{4}},",
            r"tick label style={font=\scriptsize},"
            r"ylabel={bits},ylabel style={font=\scriptsize\sffamily,at={(axis description cs:-0.10,0.5)},anchor=south},"
            r"clip=true]",
            aa_plot_commands(),
            r"\end{axis}",
            r"\end{tikzpicture}",
        ]
    )


def latex_counts_table(counts_csv: Path, output_dir: Path) -> str:
    """Return a compact table with the top two binder counts highlighted."""
    table = pd.read_csv(counts_csv)
    binder_counts = table["Binders"].astype(int)
    best_index = binder_counts.idxmax()
    runner_up_index = binder_counts.drop(best_index).idxmax()
    rows = []
    for row_index, row in table.iterrows():
        style = None
        if row_index == best_index:
            style = "textbf"
        elif row_index == runner_up_index:
            style = "underline"

        model = row["Model"]
        model_text = model
        binders_text = str(row["Binders"])
        ratio_text = str(row["Ratio"]).replace("%", r"\%")
        if style is not None:
            binders_text = rf"\{style}{{{binders_text}}}"
            ratio_text = rf"\{style}{{{ratio_text}}}"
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


def latex_ifngamma_hydrophobic_row(ifngamma_fragment: Path, output_dir: Path) -> str:
    """Return a full-width row with the inline IFN-gamma hydrophobic-shift plots."""
    rel_path = latex_path(ifngamma_fragment, output_dir)
    return "\n".join(
        [
            r"\multicolumn{3}{@{}l@{}}{",
            r"\begin{minipage}[t]{\PaperTextWidth}",
            r"\vspace{0pt}",
            rf"\makebox[\PaperTextWidth][l]{{\hspace*{{{IFNGAMMA_ROW_OFFSET_CM:.2f}cm}}\input{{{rel_path}}}}}",
            r"\end{minipage}",
            r"}",
        ]
    )


def write_jaccard_csvs(input_dir: Path, data_dir: Path) -> dict[str, Path]:
    """Write 10ms Pool B within/across Jaccard data for PGFPlots."""
    pairwise_path = input_dir / "pool_b_within_vs_across_pairwise.tsv"
    summary_path = input_dir / "pool_b_within_vs_across_summary.tsv"
    pairwise = pd.read_csv(pairwise_path, sep="\t")
    summary = pd.read_csv(summary_path, sep="\t")

    jitter_offsets = {
        "within": [-0.070, -0.042, -0.014, 0.014, 0.042, 0.070],
        "across": [-0.090, -0.067, -0.045, -0.022, 0.0, 0.022, 0.045, 0.067, 0.090],
    }
    scatter_paths = {}
    for comparison, x_position in (("within", 0.0), ("across", 1.0)):
        subset = pairwise[pairwise["comparison"] == comparison].copy().reset_index(drop=True)
        subset["x"] = [x_position + offset for offset in jitter_offsets[comparison][: len(subset)]]
        out = data_dir / f"jaccard_10ms_{comparison}_points.csv"
        subset[["x", "jaccard"]].to_csv(out, index=False)
        scatter_paths[comparison] = out

    mean_rows = []
    for row in summary.itertuples(index=False):
        x_center = 0.0 if row.comparison == "within" else 1.0
        mean_rows.append({"x_start": x_center - 0.17, "x_end": x_center + 0.17, "y": row.mean_jaccard})
    mean_path = data_dir / "jaccard_10ms_means.csv"
    pd.DataFrame(mean_rows).to_csv(mean_path, index=False)

    return {
        "within_points": scatter_paths["within"],
        "across_points": scatter_paths["across"],
        "means": mean_path,
    }


def latex_pairwise_jaccard_plot(jaccard_paths: dict[str, Path], output_dir: Path) -> str:
    """Return a compact 10ms Pool B within/across Jaccard scatter plot."""
    within_path = latex_path(jaccard_paths["within_points"], output_dir)
    across_path = latex_path(jaccard_paths["across_points"], output_dir)
    means = pd.read_csv(jaccard_paths["means"])
    mean_lines = [
        rf"\draw[line width=0.55pt,black] (axis cs:{row.x_start:.3f},{row.y:.6f}) -- (axis cs:{row.x_end:.3f},{row.y:.6f});"
        for row in means.itertuples(index=False)
    ]
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            r"{\scriptsize\bfseries 10ms Pool B sharing}\\[0.25em]",
            r"\begin{tikzpicture}[trim axis left,trim axis right]",
            rf"\begin{{axis}}[width={JACCARD_AXIS_WIDTH_CM:.2f}cm,height={JACCARD_AXIS_HEIGHT_CM:.2f}cm,scale only axis,",
            r"xmin=-0.28,xmax=1.28,ymin=0.315,ymax=0.435,",
            r"xtick={0,1},xticklabels={\textsf{Within},\textsf{Across}},",
            r"ytick={0.315,0.36,0.38,0.40,0.42},",
            r"yticklabels={\textsf{0},\textsf{0.36},\textsf{0.38},\textsf{0.40},\textsf{0.42}},",
            r"ylabel={Pairwise Jaccard index},",
            r"label style={font=\scriptsize\sffamily},tick label style={font=\scriptsize\sffamily},",
            r"ylabel style={font=\scriptsize\sffamily,at={(axis description cs:-0.15,0.5)},anchor=south},",
            r"axis line style={black!60,line width=0.25pt},tick style={black!60,line width=0.25pt},",
            r"clip=false]",
            rf"\addplot+[only marks,mark=*,mark size=1.35pt,draw=teal!70!black,fill=teal!70!black] table[x=x,y=jaccard,col sep=comma] {{{within_path}}};",
            rf"\addplot+[only marks,mark=*,mark size=1.35pt,draw=black!55,fill=black!45] table[x=x,y=jaccard,col sep=comma] {{{across_path}}};",
            *mean_lines,
            r"\draw[white,line width=1.4pt] (axis cs:-0.305,0.331) -- (axis cs:-0.255,0.340);",
            r"\draw[black!65,line width=0.45pt] (axis cs:-0.305,0.331) -- (axis cs:-0.255,0.340);",
            r"\draw[white,line width=1.4pt] (axis cs:-0.305,0.336) -- (axis cs:-0.255,0.345);",
            r"\draw[black!65,line width=0.45pt] (axis cs:-0.305,0.336) -- (axis cs:-0.255,0.345);",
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
) -> str:
    """Return one allele logo/table cell."""
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            rf"{{\scriptsize\bfseries {display_allele(allele)}}}\\[0.10em]",
            latex_pgfplots_logo(logo_paths[allele], output_dir),
            r"\\[-0.05em]",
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
    jaccard_paths: dict[str, Path],
    ifngamma_fragment: Path,
) -> None:
    """Write the direct PGFPlots LaTeX document."""
    output_dir = output_path.parent
    cells = [latex_cell(allele, logo_paths, count_paths, output_dir) for allele in A375_ALLELES]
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
            f"{curve_count_cells[0]} & {curve_count_cells[1]} & {latex_pairwise_jaccard_plot(jaccard_paths, output_dir)} \\\\[{ALLELE_ROW_GAP_EM:.2f}em]",
            f"{curve_ratio_cells[0]} & {curve_ratio_cells[1]} & {latex_empty_cell()} \\\\[0.20em]",
            rf"\multicolumn{{2}}{{@{{}}c@{{\hspace{{{ALLELE_COLUMN_GAP_CM:.2f}cm}}}}}}{{{latex_model_legend(models)}}} & {latex_empty_cell()} \\\\[0.30em]",
            rf"{latex_ifngamma_hydrophobic_row(ifngamma_fragment, output_dir)} \\\\[0.00em]",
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
            r"\begin{tikzpicture}[remember picture,overlay]",
            r"\fill[red!8] (current page.north west) rectangle ([yshift=-\PaperTopMargin]current page.north east);",
            r"\fill[red!8] (current page.south west) rectangle ([yshift=\PaperBottomMargin]current page.south east);",
            r"\fill[red!8] ([yshift=-\PaperTopMargin]current page.north west) rectangle ([xshift=\PaperLeftMargin,yshift=\PaperBottomMargin]current page.south west);",
            r"\fill[red!8] ([xshift=-\PaperRightMargin,yshift=-\PaperTopMargin]current page.north east) rectangle ([yshift=\PaperBottomMargin]current page.south east);",
            r"\draw[red!85,dashed,line width=0.8pt] ([xshift=\PaperLeftMargin,yshift=-\PaperTopMargin]current page.north west) rectangle ([xshift=-\PaperRightMargin,yshift=\PaperBottomMargin]current page.south east);",
            r"\node[red!85,font=\scriptsize,anchor=south west,inner sep=1pt] at ([xshift=\PaperLeftMargin,yshift=-\PaperTopMargin]current page.north west) {paper text block};",
            r"\end{tikzpicture}",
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
        help="Directory with 10ms Pool B within/across Jaccard TSV files.",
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
    jaccard_paths = write_jaccard_csvs(jaccard_input_dir or root.parent / "bench" / "ms5_2207_e13" / "10ms", csv_dir)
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
    write_latex(latex_output, models, datasets, logo_paths, count_paths, curve_paths, jaccard_paths, ifngamma_fragment)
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
