"""Re-render the A375 dark-proteome Sankeys (Fig 2c) from the bundle breakdown tables.

The bundle ships *wide* pre-rendered Sankey PDFs; scaled into Fig 2's narrow panel-c slots
their labels collapse to ~2 pt. This rebuilds the conditions at the panel-c slot size with
SHORT one-line labels (name + exact count) and a small node set, so the type stays legible
at the slot width. Link width = sqrt(peptides) so small strata stay visible; counts on nodes.

Fig 2 panel c now ships **two columns** -- IFN-gamma control + treated (the reference/overall
Sankey was dropped per the manuscript) -- so the defaults are the 2-up slot size (172.6 x
133.6 pt, logged by ``_stamp_combined_sankeys``). ``dark_overall.pdf`` is still rendered for
reference but is no longer stamped into the figure. For the old 3-up layout pass
``--width 113 --height 87 --font 7``.

    uv run --with pandas --with plotly --with kaleido python dark_sankey.py \
        --tables-dir ../bundle/tables --out-dir ./rendered --width 173 --height 134 --font 8
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import typer

app = typer.Typer(add_completion=False)

# (table annotation key, short label, node colour) -- order top -> bottom
CATS = [
    ("CDS", "CDS", "#b8c2c8"),
    ("UTR5", "5'UTR", "#6ba3d6"),
    ("OffFrame", "Off-fr.", "#e8857d"),
    ("ncRNA", "ncRNA", "#74b97a"),
]
# (tsv, short title, output filename)
PANELS = [
    ("a375_dark_proteome_breakdown.tsv", "Reference", "dark_overall.pdf"),
    ("a375_ifng_baseline_breakdown.tsv", "Control", "dark_control.pdf"),
    ("a375_ifng_treated_breakdown.tsv", "+ IFN-γ", "dark_ifng.pdf"),  # noqa: RUF001
]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _nodes(table_path: Path) -> list[tuple[str, int, str]]:
    # the 4 informative strata only; the long tail (3'UTR/intronic/intergenic, <=14, at the
    # decoy floor) is dropped so 4 nodes fit the 87 pt slot legibly (noted in the caption).
    df = pd.read_csv(table_path, sep="\t")
    counts = {str(k): int(v) for k, v in zip(df["annotation"], df["n_peptides"], strict=False)}
    rows = [(label, counts.get(key, 0), color) for key, label, color in CATS]
    return [(label, count, color) for label, count, color in rows if count > 0]


def sankey_figure(table_path: Path, title: str, font_pt: float) -> go.Figure:
    cats = _nodes(table_path)
    n = len(cats)
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                # source label blank (obvious from title); 1-line "name count" on the targets
                "label": ["", *[f"{label} {count:,}" for label, count, _ in cats]],
                "color": ["#5a6b78"] + [color for _, _, color in cats],
                "pad": 2,
                "thickness": 6,
                "line": {"color": "white", "width": 0.4},
            },
            link={
                "source": [0] * n,
                "target": list(range(1, n + 1)),
                "value": [math.sqrt(count) for _, count, _ in cats],
                "color": [_rgba(color, 0.55) for _, _, color in cats],
            },
            textfont={"family": "DejaVu Sans, Arial", "size": font_pt, "color": "#3f3f3f"},
        )
    )
    # Title as a floating annotation (reserves no vertical space, so all 4 nodes fit); generous
    # right margin so the target labels ("CDS 13,142") sit beside the nodes, not clipped.
    fig.update_layout(
        margin={"l": 2, "r": 38, "t": 2, "b": 11},
        annotations=[
            {
                "text": f"<b>{title}</b>",
                "x": 0.13,
                "y": 1.0,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "top",
                "showarrow": False,
                "font": {"family": "DejaVu Sans, Arial", "size": font_pt + 0.5, "color": "#3f3f3f"},
            }
        ],
        paper_bgcolor="white",
    )
    return fig


@app.command()
def main(
    tables_dir: Path = typer.Option(..., "--tables-dir"),
    out_dir: Path = typer.Option(..., "--out-dir"),
    width: float = typer.Option(173.0, "--width"),
    height: float = typer.Option(134.0, "--height"),
    font: float = typer.Option(8.0, "--font"),
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for tsv, title, out_name in PANELS:
        fig = sankey_figure(tables_dir / tsv, title, font)
        fig.write_image(str(out_dir / out_name), format="pdf", width=round(width), height=round(height))
        print(f"wrote {out_dir / out_name}")


if __name__ == "__main__":
    app()
