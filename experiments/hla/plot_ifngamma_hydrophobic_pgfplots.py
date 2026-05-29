"""Create PGFPlots IFN-gamma hydrophobic amino-acid shift panels.

The data loading mirrors ``IFNgamma_alphanovo.ipynb``: peptide annotations are
read from Maria Wahle's Plate1 FragPipe output, and peptide/sample intensities
are read from ``immunopeptidome_paired.h5ad``. The script writes panel CSVs plus
a LaTeX fragment and standalone document so the plots can be included in the
larger HLA figure.
"""

from __future__ import annotations

import subprocess
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import typer

from alphanovo.utils.immunopeptidomics.motifs import AMINO_ACIDS

app = typer.Typer()

POOL_MANN_PROJECTS = Path("/fs/pool/pool-mann-projects")
FIGURE_DATA_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla")
PLATE1_DIR = POOL_MANN_PROJECTS / "Maria_Wahle" / "Projects" / "DARK" / "elledge" / "Plate1"
PEPTIDE_REPORT = PLATE1_DIR / "pan_ext_all_plate1" / "infered_report.pr_matrix.tsv"
IMMUNOPEPTIDOME_H5AD = PLATE1_DIR / "immunopeptidome_paired.h5ad"
PROTEOME_DIR = PLATE1_DIR / "Cell_lines_proteome"
PROTEOME_REPORT = PROTEOME_DIR / "report.pg_matrix.tsv"
PROTEOME_METADATA = PROTEOME_DIR / "proteome_metadata_long.csv"

HYDROPHOBIC_AAS = tuple("LFYWMIVA")
HLA_CLASS_I_GENES = ("HLA-A", "HLA-B", "HLA-C")
ROW_LABELS = {
    "all": "All peptides",
    "no_alphanovo": "Reference peptides",
    "alphanovo": "AlphaNovo peptides",
}
ROW_ORDER = ("no_alphanovo", "alphanovo")
POINT_COLOR = "67B7C0"
POINT_EDGE_COLOR = "3E8F97"
FIT_COLOR = "555555"
AXIS_WIDTH_CM = 3.14
AXIS_HEIGHT_CM = 1.70
CELL_WIDTH_CM = 4.05
COLUMN_GAP_CM = 0.25
GROUP_VERTICAL_SEP_CM = 0.05

XSource = Literal["proteome_hla_class_i", "norm_factor"]
RowName = Literal["all", "no_alphanovo", "alphanovo"]
FitTerminus = Literal["C", "N", "both", "none"]


def latex_path(path: Path, base_dir: Path) -> str:
    """Return a POSIX relative path for LaTeX."""
    return path.relative_to(base_dir).as_posix()


def sample_vector(values: object) -> np.ndarray:
    """Return a dense 1D sample vector from an AnnData matrix slice."""
    if hasattr(values, "toarray"):
        values = values.toarray()
    return np.asarray(values).ravel()


def load_immunopeptidome(h5ad_path: Path, peptide_report: Path) -> ad.AnnData:
    """Load the immunopeptidome AnnData and annotate AlphaNovo peptides."""
    adata = sc.read_h5ad(h5ad_path)
    peptide_annotations = pd.read_csv(peptide_report, sep="\t", usecols=["sequence", "Proteins"])
    adata.var["protein"] = adata.var.index.map(
        dict(zip(peptide_annotations["sequence"], peptide_annotations["Proteins"], strict=False))
    )
    return adata


def subset_adata(adata: ad.AnnData, row_name: RowName) -> ad.AnnData:
    """Return the peptide subset for one plot row."""
    alphanovo_mask = adata.var["protein"].str.contains("alphanovo", case=False, na=False)
    if row_name == "all":
        return adata
    if row_name == "no_alphanovo":
        return adata[:, ~alphanovo_mask]
    return adata[:, alphanovo_mask]


def terminal_hydrophobic_shift(adata: ad.AnnData, terminus: Literal["N", "C"]) -> pd.Series:
    """Compute treated-minus-baseline hydrophobic terminal frequency shifts."""
    sequences = adata.var["sequence"].to_numpy()
    rows = []
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        pair_row = {"pair_id": pair_id}
        for condition in ("baseline", "treated"):
            mask = (adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == condition)
            if not mask.any():
                continue
            sample_id = adata.obs.index[mask][0]
            intensities = sample_vector(adata[sample_id, :].X)
            detected_sequences = sequences[intensities > 0]
            if terminus == "C":
                terminal_aas = [sequence[-1] for sequence in detected_sequences if sequence]
            else:
                terminal_aas = [sequence[0] for sequence in detected_sequences if sequence]
            counts = Counter(terminal_aas)
            total = sum(counts.values())
            for amino_acid in AMINO_ACIDS:
                pair_row[f"{condition}_{amino_acid}"] = counts[amino_acid] / total * 100 if total else 0.0
        rows.append(pair_row)

    frequencies = pd.DataFrame(rows).set_index("pair_id")
    shifts = {}
    for pair_id in frequencies.index:
        shifts[pair_id] = sum(
            frequencies.loc[pair_id, f"treated_{amino_acid}"] - frequencies.loc[pair_id, f"baseline_{amino_acid}"]
            for amino_acid in HYDROPHOBIC_AAS
        )
    return pd.Series(shifts, name="aa_class_shift")


def norm_factor_upregulation(adata: ad.AnnData) -> pd.Series:
    """Return treated-minus-baseline AnnData norm-factor shifts per pair."""
    values = {}
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        baseline = adata.obs[(adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == "baseline")]
        treated = adata.obs[(adata.obs["pair_id"] == pair_id) & (adata.obs["condition"] == "treated")]
        if baseline.empty or treated.empty:
            continue
        values[pair_id] = float(treated["norm_factor"].iloc[0] - baseline["norm_factor"].iloc[0])
    return pd.Series(values, name="hla_upregulation")


def proteome_hla_class_i_upregulation(adata: ad.AnnData, proteome_report: Path, proteome_metadata: Path) -> pd.Series:
    """Return proteome HLA-A/B/C log2 fold-change per immunopeptidome pair."""
    proteome = pd.read_csv(proteome_report, sep="\t")
    metadata = pd.read_csv(proteome_metadata)
    sample_columns = [column for column in proteome.columns if column.endswith(".raw")]
    column_by_raw_name = {column.split("\\")[-1].removesuffix(".raw"): column for column in sample_columns}
    metadata["column"] = metadata["raw_name"].map(column_by_raw_name)
    metadata = metadata.dropna(subset=["column"])

    hla_proteins = proteome[proteome["Genes"].isin(HLA_CLASS_I_GENES)]
    hla_signal = hla_proteins[sample_columns].sum(axis=0, min_count=1).replace(0, np.nan)
    metadata["hla_signal"] = metadata["column"].map(hla_signal)

    fold_changes = {}
    for cell_line in metadata["cell_line"].dropna().unique():
        baseline = metadata[(metadata["cell_line"] == cell_line) & (metadata["treatment"] == "Untreated")]
        treated = metadata[(metadata["cell_line"] == cell_line) & (metadata["treatment"] == "IFNgamma")]
        baseline_signal = baseline["hla_signal"].dropna()
        treated_signal = treated["hla_signal"].dropna()
        if baseline_signal.empty or treated_signal.empty:
            continue
        fold_changes[cell_line] = float(np.log2(treated_signal.mean() / baseline_signal.mean()))

    values = {}
    for pair_id in sorted(adata.obs["pair_id"].dropna().unique()):
        if pair_id == 10:
            continue
        pair_obs = adata.obs[adata.obs["pair_id"] == pair_id]
        cell_line = pair_obs["cell_line"].iloc[0]
        if cell_line in fold_changes:
            values[pair_id] = fold_changes[cell_line]
    return pd.Series(values, name="hla_upregulation")


def upregulation_values(
    adata: ad.AnnData, x_source: XSource, proteome_report: Path, proteome_metadata: Path
) -> pd.Series:
    """Return the requested HLA upregulation signal."""
    if x_source == "norm_factor":
        return norm_factor_upregulation(adata)
    return proteome_hla_class_i_upregulation(adata, proteome_report, proteome_metadata)


def build_plot_data(
    adata: ad.AnnData,
    rows: tuple[RowName, ...],
    x_source: XSource,
    proteome_report: Path,
    proteome_metadata: Path,
) -> pd.DataFrame:
    """Build long-form panel data for all requested rows and termini."""
    x_values = upregulation_values(adata, x_source, proteome_report, proteome_metadata)
    pair_metadata = adata.obs.drop_duplicates("pair_id").set_index("pair_id")[["cell_line"]]
    records = []
    for row_index, row_name in enumerate(rows):
        subset = subset_adata(adata, row_name)
        for terminus_index, terminus in enumerate(("N", "C")):
            y_values = terminal_hydrophobic_shift(subset, terminus)
            panel = pd.concat([x_values, y_values, pair_metadata], axis=1, join="inner").dropna()
            for pair_id, values in panel.iterrows():
                records.append(
                    {
                        "row": row_name,
                        "row_label": ROW_LABELS[row_name],
                        "row_index": row_index,
                        "terminus": terminus,
                        "terminus_index": terminus_index,
                        "pair_id": int(pair_id),
                        "cell_line": values["cell_line"],
                        "hla_upregulation": float(values["hla_upregulation"]),
                        "aa_class_shift": float(values["aa_class_shift"]),
                    }
                )
    return pd.DataFrame(records)


def safe_panel_name(row_name: str, terminus: str) -> str:
    """Return a file-safe panel name."""
    return f"{row_name}_{terminus.lower()}_terminus"


def write_panel_csvs(data: pd.DataFrame, data_dir: Path) -> dict[tuple[str, str], Path]:
    """Write one CSV per plot panel."""
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for (row_name, terminus), panel in data.groupby(["row", "terminus"], sort=False):
        path = data_dir / f"ifngamma_hydrophobic_{safe_panel_name(row_name, terminus)}.csv"
        panel.sort_values("pair_id").to_csv(path, index=False)
        paths[(row_name, terminus)] = path
    return paths


def fit_line(panel: pd.DataFrame) -> tuple[float, float, float, float]:
    """Return slope, intercept, minimum x, and maximum x for one panel."""
    slope, intercept = np.polyfit(panel["hla_upregulation"], panel["aa_class_shift"], deg=1)
    return (
        float(slope),
        float(intercept),
        float(panel["hla_upregulation"].min()),
        float(panel["hla_upregulation"].max()),
    )


def should_draw_fit(terminus: str, fit_terminus: FitTerminus) -> bool:
    """Return whether a regression line should be drawn for a terminus."""
    return fit_terminus in ("both", terminus)


def axis_options(  # noqa: PLR0913
    terminus: str,
    row_label: str,
    show_xlabel: bool,  # noqa: FBT001
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> str:
    """Return PGFPlots axis options for one panel."""
    options = [
        rf"title={{{terminus}-terminus, Hydrophobic}},",
        rf"xmin={x_min:.3f}, xmax={x_max:.3f}, ymin={y_min:.3f}, ymax={y_max:.3f},",
    ]
    if show_xlabel:
        options.insert(1, r"xlabel={HLA upregulation (log2 FC)},")
    else:
        options.insert(1, r"xticklabels={\empty},")
    if terminus == "N":
        options.insert(
            2,
            rf"extra description/.code={{\node[anchor=south,rotate=90,font=\scriptsize\sffamily] at (axis description cs:-0.20,0.5) {{{row_label}}};}},",
        )
    else:
        options.insert(2, r"yticklabels={\empty},")
    return "\n".join(options)


def pearson_correlation(x: pd.Series, y: pd.Series) -> float:
    """Return the Pearson correlation coefficient for two numeric series."""
    x_values = x.to_numpy(dtype=float)
    y_values = y.to_numpy(dtype=float)
    if len(x_values) < 2:
        raise ValueError("At least two points are required for a Pearson correlation")
    if np.all(x_values == x_values[0]) or np.all(y_values == y_values[0]):
        raise ValueError("Pearson correlation is undefined for constant inputs")
    return float(np.corrcoef(x_values, y_values)[0, 1])


def correlation_label(panel: pd.DataFrame) -> str:
    """Return a sans-serif correlation label."""
    correlation = pearson_correlation(panel["hla_upregulation"], panel["aa_class_shift"])
    return rf"\textsf{{r = {correlation:.2f}}}"


def panel_latex(  # noqa: PLR0913
    panel_csv: Path,
    output_dir: Path,
    panel: pd.DataFrame,
    terminus: str,
    row_label: str,
    show_xlabel: bool,  # noqa: FBT001
    fit_terminus: FitTerminus,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> str:
    """Return LaTeX for one IFN-gamma panel."""
    rel_path = latex_path(panel_csv, output_dir)
    axis_config = "\n".join(
        [
            rf"width={AXIS_WIDTH_CM:.2f}cm,height={AXIS_HEIGHT_CM:.2f}cm,scale only axis,",
            r"axis lines=left,",
            r"axis line style={black!60,line width=0.25pt},",
            r"tick style={black!60,line width=0.25pt},",
            r"tick label style={font=\scriptsize\sffamily},",
            r"label style={font=\scriptsize\sffamily},",
            r"title style={font=\scriptsize\sffamily\bfseries,yshift=-0.6ex},",
            r"xtick={-0.5,0,0.5,1.0,1.5,2.0,2.5},",
            r"xticklabels={\textsf{-0.5},\textsf{0},\textsf{0.5},\textsf{1},\textsf{1.5},\textsf{2},\textsf{2.5}},",
            r"ytick={-10,-5,0,5,10,15,20},",
            r"yticklabels={\textsf{-10},\textsf{-5},\textsf{0},\textsf{5},\textsf{10},\textsf{15},\textsf{20}},",
            r"clip=false,",
            axis_options(terminus, row_label, show_xlabel, x_min, x_max, y_min, y_max),
        ]
    )
    lines = [
        r"\begin{tikzpicture}[trim axis left,trim axis right]",
        rf"\begin{{axis}}[{axis_config}]",
        rf"\addplot+[only marks,mark=*,mark size=1.35pt,draw=pointedge,fill=pointfill,opacity=0.85] table[x=hla_upregulation,y=aa_class_shift,col sep=comma] {{{rel_path}}};",
        rf"\addplot[black!25,line width=0.25pt,forget plot,mark=none] coordinates {{({x_min:.3f},0) ({x_max:.3f},0)}};",
    ]
    if should_draw_fit(terminus, fit_terminus):
        slope, intercept, domain_min, domain_max = fit_line(panel)
        lines.append(
            rf"\addplot[draw=fitline,dashed,line width=0.45pt,domain={domain_min:.3f}:{domain_max:.3f},samples=2,mark=none] {{{slope:.8f} * x + {intercept:.8f}}};"
        )
    lines.extend(
        [
            rf"\node[anchor=north west,font=\scriptsize\sffamily,fill=white,fill opacity=0.78,text opacity=1,inner sep=1.2pt] at (axis description cs:0.04,0.96) {{{correlation_label(panel)}}};",
            r"\end{axis}",
            r"\end{tikzpicture}",
        ]
    )
    return "\n".join(lines)


def latex_panel_cell(panel: str) -> str:
    """Return one IFN-gamma grid cell."""
    return "\n".join(
        [
            rf"\begin{{minipage}}[t]{{{CELL_WIDTH_CM:.2f}cm}}",
            r"\vspace{0pt}",
            r"\centering",
            panel,
            r"\end{minipage}",
        ]
    )


def write_latex(  # noqa: PLR0913
    fragment_output: Path,
    standalone_output: Path,
    data: pd.DataFrame,
    panel_paths: dict[tuple[str, str], Path],
    rows: tuple[RowName, ...],
    fit_terminus: FitTerminus,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> None:
    """Write a PGFPlots fragment and a standalone LaTeX wrapper."""
    fragment_output.parent.mkdir(parents=True, exist_ok=True)
    panel_blocks = {}
    last_row = rows[-1]
    for row_name in rows:
        for terminus in ("N", "C"):
            panel = data[(data["row"] == row_name) & (data["terminus"] == terminus)]
            panel_blocks[(row_name, terminus)] = panel_latex(
                panel_paths[(row_name, terminus)],
                fragment_output.parent,
                panel,
                terminus,
                ROW_LABELS[row_name],
                row_name == last_row,
                fit_terminus,
                x_min,
                x_max,
                y_min,
                y_max,
            )

    row_blocks = [
        "\n&\n".join([latex_panel_cell(panel_blocks[(row_name, "N")]), latex_panel_cell(panel_blocks[(row_name, "C")])])
        for row_name in rows
    ]

    fragment = "\n".join(
        [
            rf"\begin{{tabular}}{{@{{}}c@{{\hspace{{{COLUMN_GAP_CM:.2f}cm}}}}c@{{}}}}",
            f" \\\\[{GROUP_VERTICAL_SEP_CM:.2f}cm]\n".join(row_blocks),
            r"\end{tabular}",
            "",
        ]
    )
    fragment_output.write_text(fragment)

    standalone = "\n".join(
        [
            r"\documentclass[tikz,border=2pt]{standalone}",
            r"\usepackage[T1]{fontenc}",
            r"\usepackage{pgfplots}",
            r"\usepgfplotslibrary{groupplots}",
            r"\pgfplotsset{compat=1.18}",
            rf"\definecolor{{pointfill}}{{HTML}}{{{POINT_COLOR}}}",
            rf"\definecolor{{pointedge}}{{HTML}}{{{POINT_EDGE_COLOR}}}",
            rf"\definecolor{{fitline}}{{HTML}}{{{FIT_COLOR}}}",
            r"\begin{document}",
            r"\sffamily",
            rf"\input{{{latex_path(fragment_output, standalone_output.parent)}}}",
            r"\end{document}",
            "",
        ]
    )
    standalone_output.write_text(standalone)


@app.command()
def main(  # noqa: PLR0913
    latex_output: Annotated[
        Path,
        typer.Option("--latex-output", help="Standalone LaTeX output path."),
    ] = FIGURE_DATA_DIR / "ifngamma_hydrophobic.tex",
    fragment_output: Annotated[
        Path | None,
        typer.Option("--fragment-output", help="LaTeX fragment path for inclusion in another figure."),
    ] = None,
    data_output: Annotated[
        Path | None,
        typer.Option("--data-output", help="Combined long-form TSV output path."),
    ] = None,
    data_dir: Annotated[
        Path | None,
        typer.Option("--data-dir", help="Directory for PGFPlots panel CSVs."),
    ] = None,
    h5ad_path: Annotated[
        Path, typer.Option("--h5ad-path", help="Immunopeptidome paired h5ad input.")
    ] = IMMUNOPEPTIDOME_H5AD,
    peptide_report: Annotated[
        Path, typer.Option("--peptide-report", help="Peptide report with sequence/Proteins columns.")
    ] = PEPTIDE_REPORT,
    proteome_report: Annotated[
        Path, typer.Option("--proteome-report", help="Proteome protein-group matrix.")
    ] = PROTEOME_REPORT,
    proteome_metadata: Annotated[
        Path, typer.Option("--proteome-metadata", help="Proteome sample metadata.")
    ] = PROTEOME_METADATA,
    row: Annotated[
        list[str] | None,
        typer.Option("--row", help="Rows to plot: all, no_alphanovo, alphanovo."),
    ] = None,
    x_source: Annotated[
        XSource,
        typer.Option("--x-source", help="HLA upregulation source."),
    ] = "proteome_hla_class_i",
    fit_terminus: Annotated[
        FitTerminus,
        typer.Option("--fit-terminus", help="Terminus panels that get dashed linear fits."),
    ] = "C",
    x_min: Annotated[float, typer.Option("--x-min", help="X-axis minimum.")] = -0.15,
    x_max: Annotated[float, typer.Option("--x-max", help="X-axis maximum.")] = 2.50,
    y_min: Annotated[float, typer.Option("--y-min", help="Y-axis minimum.")] = -12.0,
    y_max: Annotated[float, typer.Option("--y-max", help="Y-axis maximum.")] = 20.0,
    compile_tex: Annotated[  # noqa: FBT002
        bool, typer.Option("--compile/--no-compile", help="Compile standalone LaTeX with pdflatex.")
    ] = True,
) -> None:
    """Write data and LaTeX for the IFN-gamma hydrophobic shift panels."""
    requested_rows = tuple(row or ROW_ORDER)
    invalid_rows = sorted(set(requested_rows) - set(ROW_LABELS))
    if invalid_rows:
        raise typer.BadParameter(f"Unknown row(s): {', '.join(invalid_rows)}")
    rows = requested_rows
    fragment_path = fragment_output or latex_output.with_name(f"{latex_output.stem}_fragment.tex")
    csv_dir = data_dir or latex_output.parent / "data"
    combined_data_path = data_output or latex_output.with_suffix(".tsv")

    adata = load_immunopeptidome(h5ad_path, peptide_report)
    plot_data = build_plot_data(adata, rows, x_source, proteome_report, proteome_metadata)
    combined_data_path.parent.mkdir(parents=True, exist_ok=True)
    plot_data.to_csv(combined_data_path, sep="\t", index=False)
    panel_paths = write_panel_csvs(plot_data, csv_dir)
    write_latex(fragment_path, latex_output, plot_data, panel_paths, rows, fit_terminus, x_min, x_max, y_min, y_max)

    if compile_tex:
        for _ in range(2):
            subprocess.run(  # noqa: S603
                ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", latex_output.name],  # noqa: S607
                cwd=latex_output.parent,
                check=True,
            )
        for suffix in (".aux", ".log"):
            aux_file = latex_output.with_suffix(suffix)
            if aux_file.exists():
                aux_file.unlink()


if __name__ == "__main__":
    app()
