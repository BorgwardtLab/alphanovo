import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from figures.five_species import EDGE_COLORS, FACE_COLORS

# extracted from tqdm of each tool
times_sec = {
    "AlphaNovo": 4 * 60 + 51,  # 04:51
    "InstaNovo": 6 * 60 + 27,  # 06:27
    "CasaNovo": 4 * 60 + 26,  # 04:26
    "PiPrimenovo": 3 * 60 + 7,  # 03:07
}

total_spectra = 65557
throughput = {name: total_spectra / t for name, t in times_sec.items()}

fig, ax = plt.subplots(figsize=(8, 6))
x_pos = range(len(throughput))
bar_width = 0.6

for i, (name, sps) in enumerate(throughput.items()):
    ax.bar(
        i,
        sps,
        width=bar_width,
        color=FACE_COLORS[name],
        edgecolor=EDGE_COLORS[name],
        linewidth=1.3,
        label=name,
    )
    ax.text(i, sps + max(throughput.values()) * 0.02, f"{sps:.1f}", ha="center", va="bottom", fontsize=10, rotation=45)

ax.set_xticks(list(x_pos))
ax.set_xticklabels(list(throughput.keys()), rotation=30, ha="right", fontsize=12)
ax.set_ylabel("Spectra per second", fontsize=12)
ax.set_title("Throughput Comparison (65557 spectra)", fontsize=14, pad=10)
ax.set_ylim(0, max(throughput.values()) * 1.15)
ax.grid(axis="y", alpha=0.3, linestyle="--")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()

output_path = "figures/speed_comparison.pdf"
fig.savefig(output_path, dpi=300, bbox_inches="tight")
