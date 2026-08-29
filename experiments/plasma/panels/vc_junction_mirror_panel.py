"""Draw four variable-to-constant junction mirror spectra as one Figure 4 panel."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from matplotlib.axes import Axes

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.spectrum_mirror import MirrorStyle, mirror_plot
from experiments.plasma.panels.figure import PANEL_TITLE_PAD_PT, create_figure
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import DEFAULT_OUT_DIR, TICK_LABEL_SIZE, VC_JUNCTION_MIRROR_DIR
from experiments.plasma.plasma_config import VC_JUNCTION_MIRROR_COUNT, VC_JUNCTION_MIRROR_PEPTIDES

app = typer.Typer(add_completion=False)
DISPLAY_PEPTIDES = (VC_JUNCTION_MIRROR_PEPTIDES[0], VC_JUNCTION_MIRROR_PEPTIDES[-1])
GRID_RECTS = (
    (0.11, 0.55, 0.86, 0.34),
    (0.11, 0.08, 0.86, 0.34),
)
MIRROR_STYLE = MirrorStyle(
    matched_linewidth=plot_settings.linewidths["medium"],
    unmatched_linewidth=plot_settings.linewidths["small"],
    baseline_linewidth=plot_settings.linewidths["small"],
    annotation_fontsize=plot_settings.font_sizes["small"],
    title_fontsize=plot_settings.font_sizes["medium"],
    legend_fontsize=plot_settings.font_sizes["small"],
    show_legend=False,
)


@dataclass(frozen=True)
class JunctionMirror:
    """One V-C junction spectrum and the prediction drawn beneath it."""

    peptide: str
    v_residues: int
    c_residues: int
    charge: int
    tolerance_ppm: float
    experimental_mz: np.ndarray
    experimental_intensity: np.ndarray
    fragment_mz: pd.DataFrame
    fragment_intensity: pd.DataFrame


def _load_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Load one mirror's observed and predicted arrays from a bounded NPZ artifact."""
    with np.load(path, allow_pickle=False) as arrays:
        required = {
            "experimental_mz",
            "experimental_intensity",
            "fragment_mz",
            "fragment_intensity",
            "fragment_columns",
        }
        missing = required - set(arrays.files)
        if missing:
            raise ValueError(f"{path} lacks arrays {sorted(missing)}")
        columns = arrays["fragment_columns"].astype(str).tolist()
        fragment_mz = pd.DataFrame(arrays["fragment_mz"], columns=columns)
        fragment_intensity = pd.DataFrame(arrays["fragment_intensity"], columns=columns)
        return (
            arrays["experimental_mz"].copy(),
            arrays["experimental_intensity"].copy(),
            fragment_mz,
            fragment_intensity,
        )


def load_junction_mirrors(mirror_dir: Path) -> list[JunctionMirror]:
    """Validate four evidence records and load the two displayed mirrors."""
    evidence_path = mirror_dir / "mirror_evidence.tsv"
    columns = ["peptide", "v_residues", "c_residues", "charge", "tolerance_ppm", "arrays"]
    evidence = pd.read_csv(evidence_path, sep="\t", usecols=columns)
    if len(evidence) != VC_JUNCTION_MIRROR_COUNT or evidence["peptide"].duplicated().any():
        raise ValueError(f"{evidence_path} must contain {VC_JUNCTION_MIRROR_COUNT} distinct selected peptides")
    for row in evidence.itertuples(index=False):
        peptide = str(row.peptide)
        if row.v_residues <= 0 or row.c_residues <= 0 or row.v_residues + row.c_residues != len(peptide):
            raise ValueError(f"invalid V-C split for {peptide}: {row.v_residues}+{row.c_residues}")
    missing = set(DISPLAY_PEPTIDES) - set(evidence["peptide"])
    if missing:
        raise ValueError(f"{evidence_path} lacks display peptides: {sorted(missing)}")
    selected = evidence.set_index("peptide").loc[list(DISPLAY_PEPTIDES)].reset_index()

    mirrors = []
    for row in selected.itertuples(index=False):
        experimental_mz, experimental_intensity, fragment_mz, fragment_intensity = _load_arrays(Path(row.arrays))
        mirrors.append(
            JunctionMirror(
                peptide=str(row.peptide),
                v_residues=int(row.v_residues),
                c_residues=int(row.c_residues),
                charge=int(row.charge),
                tolerance_ppm=float(row.tolerance_ppm),
                experimental_mz=experimental_mz,
                experimental_intensity=experimental_intensity,
                fragment_mz=fragment_mz,
                fragment_intensity=fragment_intensity,
            )
        )
    return mirrors


def _draw_one(ax: Axes, mirror: JunctionMirror, *, show_x_label: bool, show_y_label: bool) -> None:
    """Draw one compact mirror with its V-C split written in the title."""
    split = f"{mirror.peptide[: mirror.v_residues]}|{mirror.peptide[mirror.v_residues :]}"
    mirror_plot(
        mirror.experimental_mz,
        mirror.experimental_intensity,
        mirror.fragment_mz,
        mirror.fragment_intensity,
        peptide=mirror.peptide,
        charge=mirror.charge,
        ax=ax,
        tolerance_ppm=mirror.tolerance_ppm,
        title=f"{split}  (V|C)",
        annotate_threshold=0.12,
        style=MIRROR_STYLE,
    )
    ax.set_xlabel("m/z" if show_x_label else "", fontsize=plot_settings.font_sizes["small"])
    ax.set_ylabel("relative intensity" if show_y_label else "", fontsize=plot_settings.font_sizes["small"])
    ax.tick_params(axis="both", labelsize=TICK_LABEL_SIZE, width=plot_settings.linewidths["small"], length=2)
    if not show_x_label:
        ax.tick_params(axis="x", labelbottom=False)
    if not show_y_label:
        ax.tick_params(axis="y", labelleft=False)
    for spine in ax.spines.values():
        spine.set_linewidth(plot_settings.linewidths["small"])


def draw_junction_mirror_panel(ax: Axes, mirrors: list[JunctionMirror]) -> None:
    """Draw one heavy-chain and one light-chain V-C mirror in a half-width panel."""
    if [mirror.peptide for mirror in mirrors] != list(DISPLAY_PEPTIDES):
        raise ValueError("junction mirrors are not in the configured display order")
    ax.set_title("Variable-to-constant junction spectra", loc="left", pad=PANEL_TITLE_PAD_PT, y=1.0)
    ax.axis("off")
    for index, (mirror, rect) in enumerate(zip(mirrors, GRID_RECTS, strict=True)):
        child = ax.inset_axes(rect)
        _draw_one(child, mirror, show_x_label=index == len(mirrors) - 1, show_y_label=True)


@app.command()
def render(
    mirror_dir: Path = typer.Option(VC_JUNCTION_MIRROR_DIR, help="Directory containing mirror evidence and arrays."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Panel output directory."),
) -> None:
    """Render the heavy- and light-chain V-C mirror panel."""
    mirrors = load_junction_mirrors(mirror_dir)
    figure, axes = create_figure(figsize=("0.5", "0.25"), subplots_kwargs={"constrained_layout": False})
    axis = axes.next()
    figure.subplots_adjust(left=0.06, right=0.98, bottom=0.04, top=0.88)
    draw_junction_mirror_panel(axis, mirrors)
    save_panel(figure, out_dir, "plasma_vc_junction_mirrors")


if __name__ == "__main__":
    app()
