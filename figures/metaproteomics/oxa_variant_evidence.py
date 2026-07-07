"""oxa_variant_evidence.py.

Replicate-spectrum evidence for the OXA-162 single-residue (Thr->Ala) variant.

The OXA-162 isolate (A12 / MMC-K-0266) yields four independent de novo spectra that
all cover the variant region -- two charge states and different tryptic / de novo
forms -- and every one localizes to Ala. The wild-type OXA-48 isolate (C12 /
MMC-K-0051) is shown for contrast. Localization is mass-based
(`alphanovo.utils.spectrum_mirror`), so this runs in the main alphanovo environment.

Writes ``plots/oxa_variant_evidence.png`` next to this script.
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
B_COLOR, Y_COLOR, CALLED_COLOR, ALT_COLOR = "#1f77b4", "#d62728", "#2ca02c", "#d62728"

# (well, spec_idx, called, alternative, variant_position, called_residue, isolate)
CASES = [
    ("A12", 10695, "TGYSARIEPK", "TGYSTRIEPK", 5, "Ala", "OXA-162 (A12) z2"),
    ("A12", 10731, "GYSARIEPK", "GYSTRIEPK", 4, "Ala", "OXA-162 (A12) z2"),
    ("A12", 10683, "TGYSARLEPK", "TGYSTRLEPK", 5, "Ala", "OXA-162 (A12) z3"),
    ("A12", 10618, "VGYSARIEPK", "VGYSTRIEPK", 5, "Ala", "OXA-162 (A12) z3"),
    ("C12", 7975, "AKTGYSTRIEPK", "AKTGYSARIEPK", 7, "Thr", "OXA-48 (C12) z2, reference"),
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
                ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=B_COLOR if series == "b" else Y_COLOR, lw=0.9)
            continue
        if jc is not None and (ja is None or abs(dc) <= abs(da)):
            ax.vlines(exp_mz[jc], 0, exp_intensity[jc], color=CALLED_COLOR, lw=2.0)
            ax.annotate(
                tag,
                (exp_mz[jc], exp_intensity[jc]),
                fontsize=10,
                color=CALLED_COLOR,
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        elif ja is not None:
            ax.vlines(exp_mz[ja], 0, exp_intensity[ja], color=ALT_COLOR, lw=2.0)
    ax.set_ylim(0, 1.32)
    ax.set_ylabel("rel. int.", fontsize=12)
    ax.tick_params(labelsize=11)
    return observed_b, observed_y


def draw_ladder(ax: Axes, sequence: str, observed_b: set[int], observed_y: set[int], variant_position: int) -> None:
    """Draw the sequence with observed b/y cleavage ticks and the variant residue boxed."""
    n = len(sequence)
    ax.set_xlim(0.3, n + 0.7)
    ax.set_ylim(0, 1)
    ax.axis("off")
    for k, residue in enumerate(sequence, 1):
        boxed = k == variant_position
        ax.text(
            k,
            0.5,
            residue,
            ha="center",
            va="center",
            fontsize=20,
            fontweight="bold" if boxed else "normal",
            bbox={"boxstyle": "round,pad=0.25", "fc": "#c7e9c0", "ec": CALLED_COLOR, "lw": 2} if boxed else None,
        )
    for i in observed_b:
        x = i + 0.5
        ax.plot([x, x], [0.58, 0.82], color=B_COLOR, lw=1.6)
        ax.text(x - 0.2, 0.9, f"b{i}", color=B_COLOR, fontsize=10, ha="right", va="center")
    for j in observed_y:
        x = (n - j) + 0.5
        ax.plot([x, x], [0.18, 0.42], color=Y_COLOR, lw=1.6)
        ax.text(x + 0.2, 0.1, f"y{j}", color=Y_COLOR, fontsize=10, ha="left", va="center")


def main() -> None:
    """Generate the replicate-spectrum evidence figure (four Ala spectra + one Thr reference)."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(15, 22))
    grid = GridSpec(10, 1, height_ratios=[1, 3.2] * 5, hspace=0.4)
    for row, case in enumerate(CASES):
        well, spec_idx, called, alternative, variant_position, called_residue, isolate = case
        exp_mz, exp_intensity = extract_experimental_peaks(str(HDF_DIR / f"{FILE_STEM}{well}.hdf"), spec_idx)
        exp_intensity = exp_intensity / exp_intensity.max()
        result = localize_variant(
            exp_mz, exp_intensity, called, alternative, variant_position, tolerance_ppm=TOLERANCE_PPM
        )

        ax_spec = fig.add_subplot(grid[row * 2 + 1])
        observed_b, observed_y = annotate_spectrum(
            ax_spec, exp_mz, exp_intensity, called, alternative, variant_position
        )
        ax_spec.set_xlabel("m/z", fontsize=12)

        ax_ladder = fig.add_subplot(grid[row * 2])
        draw_ladder(ax_ladder, called, observed_b, observed_y, variant_position)
        ax_ladder.set_title(
            f"{called}   [{isolate}, spec {spec_idx}]   →  localizes to {called_residue}   "
            f"({result.called_spanning_matches} vs {result.alternative_spanning_matches} variant-spanning ions)",
            fontsize=13,
            pad=4,
        )

    fig.legend(
        handles=[
            Line2D([0], [0], color=CALLED_COLOR, lw=3, label="variant-spanning ion (matches called residue)"),
            Line2D([0], [0], color=B_COLOR, lw=3, label="b ion"),
            Line2D([0], [0], color=Y_COLOR, lw=3, label="y ion"),
            Line2D([0], [0], color="0.82", lw=3, label="unannotated"),
        ],
        loc="upper center",
        ncol=4,
        fontsize=12,
        bbox_to_anchor=(0.5, 1.0),
    )
    fig.suptitle(
        "OXA-162 variant evidence: four independent A12 spectra all localize to Ala (OXA-48 C12 = Thr reference)",
        fontweight="bold",
        y=1.005,
        fontsize=17,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    out_path = PLOT_DIR / "oxa_variant_evidence.png"
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
