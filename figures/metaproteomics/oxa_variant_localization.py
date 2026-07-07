"""oxa_variant_localization.py.

Single-residue localization of the OXA-48 / OXA-162 Thr<->Ala variant directly from
AlphaNovo de novo spectra (janko carbapenemase DDA). For each spectrum the called
sequence is tested against the alternative-residue hypothesis, and only the fragment
ions that *span* the variant position discriminate them (their masses differ by
Thr-Ala = 30 Da). This is mass-based, so it uses no fragment-intensity predictor and
runs in the main alphanovo environment.

Each panel shows the de novo sequence as a fragment-coverage ladder (observed b/y
cleavages, variant residue boxed) above the annotated spectrum. Writes
``plots/oxa_variant_localization.png`` next to this script.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D

from alphanovo.utils.spectrum_mirror import extract_experimental_peaks, localize_variant, theoretical_by_ions

HDF_DIR = Path("/fs/pool/pool-mann-projects/Peter/PeTr_Janko/mzML_DDA/alphanovo_inference/hdf")
FILE_STEM = "20251030_OA2_Eno14_22p4min_JBMR_Janko_DDA_"
PLOT_DIR = Path(__file__).resolve().parent / "plots"
TOLERANCE_PPM = 15.0
B_COLOR, Y_COLOR, CALLED_COLOR, ALT_COLOR, BACKBONE_COLOR = "#1f77b4", "#d62728", "#2ca02c", "#d62728", "#4c72b0"

# (well, spec_idx, called, called_name, alternative, alternative_name, variant_position, isolate)
CASES = [
    ("A12", 10695, "TGYSARIEPK", "Ala (OXA-162)", "TGYSTRIEPK", "Thr (OXA-48)", 5, "MMC-K-0266 / OXA-162"),
    ("C12", 7975, "AKTGYSTRIEPK", "Thr (OXA-48)", "AKTGYSARIEPK", "Ala (OXA-162)", 7, "MMC-K-0051 / OXA-48"),
]


def _spans(series: str, index: int, n_residues: int, variant_position: int) -> bool:
    return index >= variant_position if series == "b" else index >= n_residues - variant_position + 1


def _nearest(exp_mz: np.ndarray, mz: float) -> tuple[int | None, float]:
    j = int(np.argmin(np.abs(exp_mz - mz)))
    error = (exp_mz[j] - mz) / mz * 1e6
    return (j, error) if abs(error) <= TOLERANCE_PPM else (None, error)


def annotate_spectrum(  # noqa: PLR0913 # figure helper with several inputs
    ax: Axes, exp_mz: np.ndarray, exp_intensity: np.ndarray, called: str, alternative: str, variant_position: int
) -> tuple[set[int], set[int]]:
    """Draw the spectrum, colour variant-spanning ions by residue, return observed b/y indices."""
    n = len(called)
    called_ions, alt_ions = theoretical_by_ions(called), theoretical_by_ions(alternative)
    ax.vlines(exp_mz, 0, exp_intensity, color="0.82", lw=0.7)
    observed_b: set[int] = set()
    observed_y: set[int] = set()
    for key, called_mz in called_ions.items():
        series, index, charge = key
        alt_mz = alt_ions[key]
        tag = f"{series}{index}" + ("" if charge == 1 else "$^{2+}$")
        jc, dc = _nearest(exp_mz, called_mz)
        ja, da = _nearest(exp_mz, alt_mz)
        if jc is not None:
            (observed_b if series == "b" else observed_y).add(index)
        if abs(called_mz - alt_mz) < 1e-4 or not _spans(series, index, n, variant_position):
            if jc is not None:
                ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=BACKBONE_COLOR, lw=1.0)
            continue
        if jc is not None and (ja is None or abs(dc) <= abs(da)):
            ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=CALLED_COLOR, lw=1.8)
            ax.annotate(
                tag,
                (exp_mz[jc], exp_intensity[jc]),
                fontsize=12,
                color=CALLED_COLOR,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        elif ja is not None:
            ax.vlines(exp_mz[ja], 0, exp_intensity[ja], color=ALT_COLOR, lw=1.8)
            ax.annotate(tag, (exp_mz[ja], exp_intensity[ja]), fontsize=12, color=ALT_COLOR, ha="center", va="bottom")
    ax.set_ylim(0, 1.35)
    ax.set_ylabel("rel. int.", fontsize=15)
    ax.tick_params(labelsize=13)
    return observed_b, observed_y


def draw_ladder(ax: Axes, sequence: str, observed_b: set[int], observed_y: set[int], variant_position: int) -> None:
    """Draw the sequence with observed b/y cleavage ticks and the variant residue boxed."""
    n = len(sequence)
    ax.set_xlim(0.3, n + 0.7)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for k, residue in enumerate(sequence, 1):
        if k == variant_position:
            ax.text(
                k,
                0.5,
                residue,
                ha="center",
                va="center",
                fontsize=26,
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.3", "fc": "#c7e9c0", "ec": CALLED_COLOR, "lw": 2},
            )
        else:
            ax.text(k, 0.5, residue, ha="center", va="center", fontsize=22)
    for i in observed_b:
        x = i + 0.5
        ax.plot([x, x], [0.55, 0.82], color=B_COLOR, lw=1.8)
        ax.plot([x, x - 0.22], [0.82, 0.82], color=B_COLOR, lw=1.8)
        ax.text(x - 0.24, 0.9, f"b{i}", color=B_COLOR, fontsize=13, ha="right", va="center")
    for j in observed_y:
        x = (n - j) + 0.5
        ax.plot([x, x], [0.18, 0.45], color=Y_COLOR, lw=1.8)
        ax.plot([x, x + 0.22], [0.18, 0.18], color=Y_COLOR, lw=1.8)
        ax.text(x + 0.24, 0.1, f"y{j}", color=Y_COLOR, fontsize=13, ha="left", va="center")


def main() -> None:
    """Generate the two-panel single-residue localization + fragment-coverage figure."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(16, 13))
    grid = GridSpec(4, 1, height_ratios=[1.1, 4, 1.1, 4], hspace=0.35)
    for row, case in enumerate(CASES):
        well, spec_idx, called, called_name, alternative, alternative_name, variant_position, isolate = case
        exp_mz, exp_intensity = extract_experimental_peaks(str(HDF_DIR / f"{FILE_STEM}{well}.hdf"), spec_idx)
        exp_intensity = exp_intensity / exp_intensity.max()
        result = localize_variant(
            exp_mz, exp_intensity, called, alternative, variant_position, tolerance_ppm=TOLERANCE_PPM
        )

        ax_spec = fig.add_subplot(grid[row * 2 + 1])
        observed_b, observed_y = annotate_spectrum(
            ax_spec, exp_mz, exp_intensity, called, alternative, variant_position
        )
        ax_spec.set_xlabel("m/z", fontsize=15)

        ax_ladder = fig.add_subplot(grid[row * 2])
        draw_ladder(ax_ladder, called, observed_b, observed_y, variant_position)
        ax_ladder.set_title(
            f"{called}   [{isolate}]   variant residue #{variant_position} = {called_name.split()[0]}   "
            f"({result.called_spanning_matches} variant-spanning ions support {called_name.split()[0]} "
            f"over {alternative_name.split()[0]})",
            fontsize=16,
            pad=6,
        )

    fig.legend(
        handles=[
            Line2D([0], [0], color=B_COLOR, lw=2, label="b-ion cleavage observed"),
            Line2D([0], [0], color=Y_COLOR, lw=2, label="y-ion cleavage observed"),
            Line2D([0], [0], color=CALLED_COLOR, lw=2, label="peak matches variant residue"),
            Line2D([0], [0], color=BACKBONE_COLOR, lw=2, label="non-discriminating b/y"),
            Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor="#c7e9c0",
                markeredgecolor=CALLED_COLOR,
                markersize=16,
                label="variant residue",
            ),
        ],
        loc="upper center",
        ncol=3,
        fontsize=14,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "OXA-48 / OXA-162: fragment coverage of the de novo sequence, variant residue highlighted",
        fontweight="bold",
        y=1.015,
        fontsize=18,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = PLOT_DIR / "oxa_variant_localization.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
