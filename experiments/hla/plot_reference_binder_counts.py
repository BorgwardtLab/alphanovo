"""Plot DTU reference logos with per-model binder counts by allele."""

from __future__ import annotations

import re
import subprocess
from collections import defaultdict
from pathlib import Path

import logomaker
import matplotlib.pyplot as plt
import pandas as pd
import typer
from _motif_utils import AMINO_ACIDS, find_reference_mat, load_reference_pssm
from loguru import logger
from matplotlib import font_manager
from matplotlib.gridspec import GridSpecFromSubplotSpec

from alphanovo.utils.figures.visual_config import EDGE_COLORS, PLOT_RCPARAMS, apply_style

app = typer.Typer()

SCRIPTS_DIR = Path(__file__).parent
DATA_DIR = SCRIPTS_DIR / "data"
REFERENCE_DIR = DATA_DIR / "reference"
BINDER_RECOVERY_DIR = DATA_DIR / "binder_recovery"
FIGURE_DATA_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
PAPER_WIDTH_PT = 597.50787
PAPER_HEIGHT_PT = 845.04684
PAPER_TEXTWIDTH_PT = 372.0
PAPER_TEXTHEIGHT_PT = 552.69478
PAPER_LEFT_MARGIN_PT = 100.44613
PAPER_RIGHT_MARGIN_PT = 125.06174
PAPER_TOP_MARGIN_PT = 73.97717
PAPER_BOTTOM_MARGIN_PT = 218.37489
LOGO_Y_MAX_BITS = 4.4

A375_ALLELES = (
    "HLA-A01:01",
    "HLA-A02:01",
    "HLA-B44:03",
    "HLA-B57:01",
    "HLA-C06:02",
    "HLA-C16:02",
)
DEFAULT_MODELS = ("AlphaNovo", "InstaNovo", "PiPrimeNovo")
DEFAULT_DATASETS = ("10ms", "3ms")
MODEL_DIRS = {
    "AlphaNovo": "bench/ms5_1029_e13",
    "InstaNovo": "instanovo",
    "PiPrimeNovo": "piprimenovo",
}
MODEL_COLORS = {
    "AlphaNovo": EDGE_COLORS["AlphaNovo"],
    "InstaNovo": EDGE_COLORS["InstaNovo"],
    "PiPrimeNovo": EDGE_COLORS["PiPrimeNovo"],
}
FIGURE_RCPARAMS = {
    **PLOT_RCPARAMS,
    "axes.labelsize": 9,
    "axes.titlesize": 11,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 9,
}


def display_allele(allele: str) -> str:
    """Format an HLA allele with the conventional star notation."""
    return re.sub(r"HLA-([A-Z])(\d{2}:\d{2})", r"HLA-\1*\2", allele)


def latex_escape(value: str) -> str:
    """Escape text for LaTeX tables."""
    return value.replace("_", r"\_").replace("%", r"\%")


def output_cell_dir(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the output directory for a model/dataset/percentile cell."""
    model_dir = MODEL_DIRS.get(model, model)
    base = root / model_dir / dataset
    if percentile_dir is not None:
        base = base / percentile_dir
    return base


def binding_predictions_path(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the binding-prediction path for a model/dataset/percentile cell."""
    return output_cell_dir(root, model, dataset, percentile_dir) / "binding_predictions.tsv"


def filtered_peptides_path(root: Path, model: str, dataset: str, percentile_dir: str | None) -> Path:
    """Return the filtered-peptides path for a model/dataset/percentile cell."""
    return output_cell_dir(root, model, dataset, percentile_dir) / "filtered_peptides.tsv"


def load_binder_counts(
    root: Path,
    models: list[str],
    datasets: list[str],
    alleles: tuple[str, ...],
    percentile_dir: str | None,
) -> pd.DataFrame:
    """Load unique binder counts per model and allele across selected datasets."""
    peptides_by_model_allele: dict[tuple[str, str], set[str]] = defaultdict(set)
    peptides_by_model: dict[str, set[str]] = defaultdict(set)

    for model in models:
        for dataset in datasets:
            filtered_path = filtered_peptides_path(root, model, dataset, percentile_dir)
            if not filtered_path.exists():
                raise FileNotFoundError(f"Missing filtered peptides: {filtered_path}")

            filtered_df = pd.read_csv(filtered_path, sep="\t")
            if "peptide" not in filtered_df.columns:
                raise ValueError(f"{filtered_path} must contain a peptide column")
            peptides_by_model[model].update(filtered_df["peptide"].dropna().astype(str))

            binding_path = binding_predictions_path(root, model, dataset, percentile_dir)
            if not binding_path.exists():
                raise FileNotFoundError(f"Missing binding predictions: {binding_path}")

            df = pd.read_csv(binding_path, sep="\t")
            allele_col = "allele" if "allele" in df.columns else "best_allele"
            if allele_col not in df.columns or "peptide" not in df.columns:
                raise ValueError(f"{binding_path} must contain peptide and allele/best_allele columns")

            for allele, group in df.groupby(allele_col):
                peptides_by_model_allele[(model, str(allele))].update(group["peptide"].dropna().astype(str))

    rows = [
        {
            "allele": allele,
            "model": model,
            "n_peptides": len(peptides_by_model[model]),
            "n_binders": len(peptides_by_model_allele[(model, allele)]),
            "binder_ratio": len(peptides_by_model_allele[(model, allele)]) / len(peptides_by_model[model]),
        }
        for allele in alleles
        for model in models
    ]
    return pd.DataFrame(rows)


def reference_information_matrix(allele: str, reference_dir: Path) -> pd.DataFrame:
    """Load one DTU reference PSSM and convert it to information content."""
    mat_path = find_reference_mat(allele, reference_dir)
    if mat_path is None:
        raise FileNotFoundError(f"No DTU reference .mat found for {allele} in {reference_dir}")
    prob = load_reference_pssm(mat_path)
    prob_df = pd.DataFrame(prob, columns=list(AMINO_ACIDS))
    return logomaker.transform_matrix(prob_df, from_type="probability", to_type="information")


def plot_reference_logo(ax: plt.Axes, allele: str, reference_dir: Path, *, title: bool = True) -> None:
    """Plot a single reference logo onto an axes."""
    info_df = reference_information_matrix(allele, reference_dir)
    logomaker.Logo(
        info_df,
        ax=ax,
        color_scheme="chemistry",
        stack_order="big_on_top",
        show_spines=False,
        vsep=0.005,
    )
    if title:
        ax.set_title(display_allele(allele), pad=2)
    ax.set_ylabel("bits")
    ax.set_xlabel("")
    ax.set_xticks(range(len(info_df)))
    ax.set_xticklabels(range(1, len(info_df) + 1))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def plot_counts_table(ax: plt.Axes, counts: pd.DataFrame, models: list[str]) -> None:
    """Plot per-model binder counts and ratios for one allele as a table."""
    ordered = counts.set_index("model").loc[models].reset_index()
    count_values = sorted(set(ordered["n_binders"]), reverse=True)
    ratio_values = sorted(set(ordered["binder_ratio"]), reverse=True)
    best_count = count_values[0]
    best_ratio = ratio_values[0]
    runner_up_count = count_values[1] if len(count_values) > 1 else None
    runner_up_ratio = ratio_values[1] if len(ratio_values) > 1 else None
    table_rows = [
        [row.model, f"{int(row.n_binders):,}", f"{row.binder_ratio:.1%}"] for row in ordered.itertuples(index=False)
    ]
    ax.axis("off")
    table = ax.table(
        cellText=table_rows,
        colLabels=["Model", "Binders", "Ratio"],
        colLoc="center",
        cellLoc="center",
        bbox=(0.0, 0.0, 1.0, 0.95),
    )
    table.auto_set_font_size(False)  # noqa: FBT003
    table.set_fontsize(8)
    table.scale(1.0, 1.2)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f2f2f2")
            continue
        if column == 0:
            model = table_rows[row - 1][0]
            cell.set_text_props(color=MODEL_COLORS.get(model, "#333333"))
        elif (column == 1 and ordered.iloc[row - 1]["n_binders"] == best_count) or (
            column == 2 and ordered.iloc[row - 1]["binder_ratio"] == best_ratio
        ):
            cell.set_text_props(weight="bold")
        elif (column == 1 and ordered.iloc[row - 1]["n_binders"] == runner_up_count) or (
            column == 2 and ordered.iloc[row - 1]["binder_ratio"] == runner_up_ratio
        ):
            cell.set_text_props(style="italic")


def plot_figure(  # noqa: PLR0913
    counts: pd.DataFrame,
    output_path: Path,
    models: list[str],
    alleles: tuple[str, ...],
    reference_dir: Path,
    title: str,
) -> None:
    """Create the 2-column by 3-row reference-logo and binder-count figure."""
    apply_style()
    plt.rcParams.update(FIGURE_RCPARAMS)
    if "Roboto" not in {font.name for font in font_manager.fontManager.ttflist}:
        plt.rcParams["font.family"] = "DejaVu Sans"

    fig = plt.figure(figsize=(11, 10))
    outer = fig.add_gridspec(3, 2, hspace=0.38, wspace=0.24)

    for index, allele in enumerate(alleles):
        inner = GridSpecFromSubplotSpec(
            2,
            1,
            subplot_spec=outer[index // 2, index % 2],
            height_ratios=(3.0, 1.05),
            hspace=0.12,
        )
        logo_ax = fig.add_subplot(inner[0])
        counts_ax = fig.add_subplot(inner[1])

        plot_reference_logo(logo_ax, allele, reference_dir)
        allele_counts = counts[counts["allele"] == allele]
        plot_counts_table(counts_ax, allele_counts, models)

    fig.suptitle(title, y=0.975, fontsize=14)
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.07, right=0.98)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved {output_path}")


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


def latex_color_defs(models: list[str]) -> str:
    """Build LaTeX color definitions for model names and amino acids."""
    lines = []
    for model in models:
        color = MODEL_COLORS.get(model, "#333333").lstrip("#")
        lines.append(f"\\definecolor{{{model}Color}}{{HTML}}{{{color}}}")
    for amino_acid, color in AA_COLORS.items():
        lines.append(f"\\definecolor{{aa{amino_acid}}}{{HTML}}{{{color}}}")
    return "\n".join(lines)


def logo_layout(cell_width_cm: float) -> tuple[float, float, float]:
    """Return y-axis gutter, plot gap, and sequence-logo plotting width."""
    axis_width_cm = 0.82
    plot_gap_cm = 0.42
    return axis_width_cm, plot_gap_cm, cell_width_cm - axis_width_cm - plot_gap_cm


def latex_reference_logo(  # noqa: PLR0913
    allele: str,
    reference_dir: Path,
    logo_width_cm: float = 3.95,
    bit_height_cm: float = 0.15,
    y_max_bits: float = LOGO_Y_MAX_BITS,
    min_letter_height_bits: float = 0.04,
) -> str:
    """Build a compact TikZ sequence logo directly from a DTU reference motif."""
    info = reference_information_matrix(allele, reference_dir)
    positions = len(info)
    axis_width_cm, plot_gap_cm, plot_width_cm = logo_layout(logo_width_cm)
    axis_x_cm = axis_width_cm
    plot_left_cm = axis_x_cm + plot_gap_cm
    plot_right_cm = plot_left_cm + plot_width_cm
    position_step_cm = plot_width_cm / positions
    letter_width_cm = position_step_cm * 0.78
    logo_height = y_max_bits * bit_height_cm
    lines = [
        r"\begin{tikzpicture}[x=1cm,y=1cm]",
        rf"\path[use as bounding box] (0,-0.16) rectangle ({logo_width_cm:.3f},{logo_height + 0.03:.3f});",
        rf"\draw[black!45,line width=0.25pt] ({axis_x_cm:.3f},0) -- ({axis_x_cm:.3f},{logo_height:.3f});",
        rf"\draw[black!35,line width=0.25pt] ({axis_x_cm:.3f},0) -- ({plot_right_cm:.3f},0);",
        rf"\node[rotate=90,font=\tiny,inner sep=0pt] at (0.080,{logo_height / 2:.3f}) {{bits}};",
    ]
    for tick in (0, 2, 4):
        y = tick * bit_height_cm
        lines.extend(
            [
                rf"\draw[black!45,line width=0.25pt] ({axis_x_cm - 0.04:.3f},{y:.3f}) -- ({axis_x_cm:.3f},{y:.3f});",
                rf"\node[font=\tiny,anchor=east,inner sep=0.5pt] at ({axis_x_cm - 0.055:.3f},{y:.3f}) {{{tick}}};",
            ]
        )
    for position in range(positions):
        label_x = plot_left_cm + position * position_step_cm + position_step_cm / 2
        lines.append(rf"\node[font=\tiny,inner sep=0pt] at ({label_x:.3f},-0.095) {{{position + 1}}};")
    lines.append(r"\begin{scope}")
    lines.append(rf"\clip ({plot_left_cm:.3f},0) rectangle ({plot_right_cm:.3f},{logo_height + 0.03:.3f});")
    for position in range(positions):
        x = plot_left_cm + position * position_step_cm + (position_step_cm - letter_width_cm) / 2
        cumulative = 0.0
        row = info.iloc[position].sort_values()
        for amino_acid, raw_height_bits in row.items():
            height_bits = float(raw_height_bits)
            if height_bits < min_letter_height_bits:
                continue
            height_cm = height_bits * bit_height_cm
            y = cumulative * bit_height_cm
            lines.append(
                rf"\node[inner sep=0pt,anchor=south west,text=aa{amino_acid}] at ({x:.3f},{y:.3f}) "
                rf"{{\resizebox{{{letter_width_cm:.3f}cm}}{{{height_cm:.3f}cm}}{{\bfseries {amino_acid}}}}};"
            )
            cumulative += height_bits
    lines.append(r"\end{scope}")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def latex_table(counts: pd.DataFrame, models: list[str]) -> str:
    """Build a compact LaTeX tabular with best and runner-up values marked."""
    ordered = counts.set_index("model").loc[models].reset_index()
    count_values = sorted(set(ordered["n_binders"]), reverse=True)
    ratio_values = sorted(set(ordered["binder_ratio"]), reverse=True)
    best_count = count_values[0]
    best_ratio = ratio_values[0]
    runner_up_count = count_values[1] if len(count_values) > 1 else None
    runner_up_ratio = ratio_values[1] if len(ratio_values) > 1 else None
    rows = []
    for row in ordered.itertuples(index=False):
        model = latex_escape(row.model)
        count = f"{int(row.n_binders):,}"
        ratio = latex_escape(f"{row.binder_ratio:.1%}")
        if row.n_binders == best_count:
            count = f"\\textbf{{{count}}}"
        elif row.n_binders == runner_up_count:
            count = f"\\underline{{{count}}}"
        if row.binder_ratio == best_ratio:
            ratio = f"\\textbf{{{ratio}}}"
        elif row.binder_ratio == runner_up_ratio:
            ratio = f"\\underline{{{ratio}}}"
        rows.append(f"\\textcolor{{{row.model}Color}}{{{model}}} & {count} & {ratio} \\\\")
    return "\n".join(
        [
            r"\begingroup",
            r"\setlength{\tabcolsep}{1.4pt}",
            r"\renewcommand{\arraystretch}{0.78}",
            r"\begin{tabular}{@{}lrr@{}}",
            r"\toprule",
            r"\textbf{Model} & \textbf{Binders} & \textbf{Ratio} \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\endgroup",
        ]
    )


def write_standalone_latex(  # noqa: PLR0913
    counts: pd.DataFrame,
    output_path: Path,
    models: list[str],
    alleles: tuple[str, ...],
    reference_dir: Path,
    title: str,
    paper_width_pt: float = PAPER_WIDTH_PT,
    paper_height_pt: float = PAPER_HEIGHT_PT,
    text_width_pt: float = PAPER_TEXTWIDTH_PT,
    text_height_pt: float = PAPER_TEXTHEIGHT_PT,
) -> Path:
    """Write a standalone LaTeX document that fits the paper text block.

    Parameters
    ----------
    counts : pandas.DataFrame
        Binder counts by allele and model.
    output_path : pathlib.Path
        Path for the standalone ``.tex`` file.
    models : list[str]
        Model order for the tables.
    alleles : tuple[str, ...]
        Alleles to render in row-major order.
    reference_dir : pathlib.Path
        Directory with DTU reference motif matrices.
    title : str
        Optional title. Pass an empty string to omit it.
    paper_width_pt : float, optional
        Target page width in TeX points. Defaults to the measured A4 width used
        by ``alphanovo_paper``.
    paper_height_pt : float, optional
        Target page height in TeX points. Defaults to the measured A4 height
        used by ``alphanovo_paper``.
    text_width_pt : float, optional
        Target text-block width in TeX points.
    text_height_pt : float, optional
        Target text-block height in TeX points.

    Returns
    -------
    pathlib.Path
        Written LaTeX path.
    """
    cell_width_cm = 4.40
    axis_width_cm, plot_gap_cm, plot_width_cm = logo_layout(cell_width_cm)
    cells = []
    for allele in alleles:
        allele_counts = counts[counts["allele"] == allele]
        cell = "\n".join(
            [
                rf"\begin{{minipage}}[t]{{{cell_width_cm:.2f}cm}}",
                r"\centering",
                rf"{{\scriptsize\bfseries {display_allele(allele)}}}\\[0.20em]",
                latex_reference_logo(allele, reference_dir, logo_width_cm=cell_width_cm),
                r"\\[0.05em]",
                rf"\hspace*{{{axis_width_cm + plot_gap_cm:.2f}cm}}\resizebox{{{plot_width_cm:.2f}cm}}{{!}}{{%",
                latex_table(allele_counts, models),
                r"}",
                r"\end{minipage}",
            ]
        )
        cells.append(cell)

    row_sep = r"\\[0.35em]"
    rows = [f"{cells[i]} & {cells[i + 1]} {row_sep}" for i in range(0, len(cells), 2)]
    title_block = []
    if title:
        title_block = [
            r"\begin{minipage}{\PaperTextWidth}",
            r"\centering\small\bfseries",
            latex_escape(title) + r"\\[0.35em]",
            r"\end{minipage}\par",
        ]
    body = "\n".join(rows)
    tex = "\n".join(
        [
            r"\documentclass{article}",
            rf"\usepackage[paperwidth={paper_width_pt:.5f}pt,paperheight={paper_height_pt:.5f}pt,"
            rf"left={PAPER_LEFT_MARGIN_PT:.5f}pt,right={PAPER_RIGHT_MARGIN_PT:.5f}pt,"
            rf"top={PAPER_TOP_MARGIN_PT:.5f}pt,bottom={PAPER_BOTTOM_MARGIN_PT:.5f}pt]{{geometry}}",
            r"\usepackage{graphicx}",
            r"\usepackage{booktabs}",
            r"\usepackage{xcolor}",
            r"\usepackage{array}",
            r"\usepackage{tikz}",
            r"\usepackage[T1]{fontenc}",
            r"\newlength{\PaperTextWidth}",
            r"\newlength{\PaperTextHeight}",
            r"\newlength{\PaperLeftMargin}",
            r"\newlength{\PaperRightMargin}",
            r"\newlength{\PaperTopMargin}",
            r"\newlength{\PaperBottomMargin}",
            rf"\setlength{{\PaperTextWidth}}{{{text_width_pt:.5f}pt}}",
            rf"\setlength{{\PaperTextHeight}}{{{text_height_pt:.5f}pt}}",
            rf"\setlength{{\PaperLeftMargin}}{{{PAPER_LEFT_MARGIN_PT:.5f}pt}}",
            rf"\setlength{{\PaperRightMargin}}{{{PAPER_RIGHT_MARGIN_PT:.5f}pt}}",
            rf"\setlength{{\PaperTopMargin}}{{{PAPER_TOP_MARGIN_PT:.5f}pt}}",
            rf"\setlength{{\PaperBottomMargin}}{{{PAPER_BOTTOM_MARGIN_PT:.5f}pt}}",
            r"\pagestyle{empty}",
            r"\setlength{\parindent}{0pt}",
            latex_color_defs(models),
            r"\begin{document}",
            r"\begin{tikzpicture}[remember picture,overlay]",
            r"\fill[red!8] (current page.north west) rectangle ([yshift=-\PaperTopMargin]current page.north east);",
            r"\fill[red!8] (current page.south west) rectangle ([yshift=\PaperBottomMargin]current page.south east);",
            r"\fill[red!8] ([yshift=-\PaperTopMargin]current page.north west) rectangle ([xshift=\PaperLeftMargin,yshift=\PaperBottomMargin]current page.south west);",
            r"\fill[red!8] ([xshift=-\PaperRightMargin,yshift=-\PaperTopMargin]current page.north east) rectangle ([yshift=\PaperBottomMargin]current page.south east);",
            r"\draw[red!85,dashed,line width=0.8pt] ([xshift=\PaperLeftMargin,yshift=-\PaperTopMargin]current page.north west) rectangle ([xshift=-\PaperRightMargin,yshift=\PaperBottomMargin]current page.south east);",
            r"\node[red!85,font=\scriptsize,anchor=south west,inner sep=1pt] at ([xshift=\PaperLeftMargin,yshift=-\PaperTopMargin]current page.north west) {paper text block};",
            r"\end{tikzpicture}",
            r"\sffamily\scriptsize",
            *title_block,
            r"\vspace*{0.45cm}",
            r"\noindent\begin{tabular}{@{}c@{\hspace{0.12cm}}c@{}}",
            body,
            r"\end{tabular}",
            r"\end{document}",
            "",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(tex)
    logger.info(f"Saved {output_path}")
    return output_path


def compile_latex(tex_path: Path) -> Path:
    """Compile a standalone LaTeX document with pdflatex."""
    result = None
    for _ in range(2):
        result = subprocess.run(  # noqa: S603
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex_path.name],  # noqa: S607
            cwd=tex_path.parent,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            logger.error(result.stdout)
            logger.error(result.stderr)
            raise RuntimeError(f"pdflatex failed for {tex_path}")
    for suffix in (".aux", ".log"):
        aux_path = tex_path.with_suffix(suffix)
        if aux_path.exists():
            aux_path.unlink()
    pdf_path = tex_path.with_suffix(".pdf")
    logger.info(f"Saved {pdf_path}")
    return pdf_path


def default_title(datasets: list[str], percentile_dir: str | None) -> str:
    """Build a concise title describing the selected binder-count inputs."""
    dataset_label = " + ".join(datasets)
    if percentile_dir is None:
        threshold_label = "all scored peptides"
    else:
        threshold_label = f"{percentile_dir.upper()} confidence subset"
    return f"DTU reference motifs with unique binder counts and ratios ({dataset_label}, {threshold_label})"


@app.command()
def main(  # noqa: PLR0913
    output: Path = typer.Option(
        FIGURE_DATA_DIR / "reference_binder_counts_unfiltered.pdf",
        "--output",
        "-o",
        help="Output figure path.",
    ),
    counts_output: Path | None = typer.Option(
        None,
        "--counts-output",
        help="Optional TSV path for the counts table. Defaults to the figure path with .tsv suffix.",
    ),
    root: Path = typer.Option(BINDER_RECOVERY_DIR, "--root", help="Root directory with per-model binder outputs."),
    reference_dir: Path = typer.Option(
        REFERENCE_DIR, "--reference-dir", help="Directory with DTU reference .mat files."
    ),
    dataset: list[str] | None = typer.Option(
        None,
        "--dataset",
        help="Dataset(s) to include. Defaults to 10ms and 3ms; repeated values are allowed.",
    ),
    model: list[str] | None = typer.Option(
        None,
        "--model",
        help="Model(s) to include. Defaults to AlphaNovo, InstaNovo, and PiPrimeNovo; repeated values are allowed.",
    ),
    percentile_dir: str | None = typer.Option(
        "",
        "--percentile-dir",
        help="Subdirectory under each dataset to read, e.g. p95 or p90. Use an empty string for full-set files.",
    ),
    title: str | None = typer.Option(None, "--title", help="Optional figure title."),
    latex_output: Path | None = typer.Option(None, "--latex-output", help="Optional standalone LaTeX path."),
    paper_width_pt: float = typer.Option(
        PAPER_WIDTH_PT,
        "--paper-width-pt",
        help="Target page width for the LaTeX document, in TeX points.",
    ),
    paper_height_pt: float = typer.Option(
        PAPER_HEIGHT_PT,
        "--paper-height-pt",
        help="Target page height for the LaTeX document, in TeX points.",
    ),
    compile_tex: bool = typer.Option(  # noqa: FBT001
        True,  # noqa: FBT003
        "--compile/--no-compile",
        help="Compile --latex-output with pdflatex.",
    ),
) -> None:
    """Make a 2 x 3 grid of reference logos with per-model binder counts."""
    datasets = dataset or list(DEFAULT_DATASETS)
    models = model or list(DEFAULT_MODELS)
    percentile = percentile_dir or None

    figure_title = default_title(datasets, percentile) if title is None else title
    counts = load_binder_counts(root, models, datasets, A375_ALLELES, percentile)
    counts_path = counts_output or output.with_suffix(".tsv")
    counts_path.parent.mkdir(parents=True, exist_ok=True)
    counts.to_csv(counts_path, sep="\t", index=False)
    logger.info(f"Saved {counts_path}")

    plot_figure(
        counts=counts,
        output_path=output,
        models=models,
        alleles=A375_ALLELES,
        reference_dir=reference_dir,
        title=figure_title,
    )

    if latex_output is not None:
        tex_path = write_standalone_latex(
            counts=counts,
            output_path=latex_output,
            models=models,
            alleles=A375_ALLELES,
            reference_dir=reference_dir,
            title=figure_title,
            paper_width_pt=paper_width_pt,
            paper_height_pt=paper_height_pt,
        )
        if compile_tex:
            compile_latex(tex_path)


if __name__ == "__main__":
    app()
