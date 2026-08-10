"""Re-render the A375 dark-proteome Sankeys (Fig 2c) from the bundle breakdown tables.

The bundled wide Sankey PDFs become illegible in Fig. 2's narrow panel-c slots.
This renderer uses one-line labels, exact node counts, and square-root link widths
at the final slot size.

Fig. 2 panel c uses two columns for IFN-gamma control and treatment, so the defaults
target the 172.6 by 133.6 point two-column layout. ``dark_overall.pdf`` is rendered
for reference but is not included in the figure. A three-column export can use
``--width 113 --height 87 --font 7``.

    uv run --with pandas --with plotly --with kaleido python dark_sankey.py \
        --tables-dir ../bundle/tables --out-dir ./rendered --width 173 --height 134 --font 8
"""

import math
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import typer

app = typer.Typer(add_completion=False)

CATS = [
    ("CDS", "CDS", "#b8c2c8"),
    ("UTR5", "5'UTR", "#6ba3d6"),
    ("OffFrame", "Off-fr.", "#e8857d"),
    ("ncRNA", "ncRNA", "#74b97a"),
]
PANELS = [
    ("a375_dark_proteome_breakdown.tsv", "Reference", "dark_overall.pdf"),
    ("a375_ifng_baseline_breakdown.tsv", "Control", "dark_control.pdf"),
    ("a375_ifng_treated_breakdown.tsv", "+ IFN-γ", "dark_ifng.pdf"),  # noqa: RUF001
]


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def _nodes(table_path: Path) -> list[tuple[str, int, str]]:
    # Omit the long-tail strata (at most 14 peptides, at the decoy floor) so four
    # nodes fit the 87 pt slot legibly; the figure caption documents the omission.
    df = pd.read_csv(table_path, sep="\t")
    counts = {str(k): int(v) for k, v in zip(df["annotation"], df["n_peptides"], strict=False)}
    rows = [(label, counts.get(key, 0), color) for key, label, color in CATS]
    return [(label, count, color) for label, count, color in rows if count > 0]


def sankey_figure(table_path: Path, title: str, font_pt: float) -> go.Figure:
    """Build a fixed-slot dark-proteome Sankey.

    Parameters
    ----------
    table_path : Path
        Breakdown table with annotation and peptide-count columns.
    title : str
        Figure title.
    font_pt : float
        Label size in points.

    Returns
    -------
    plotly.graph_objects.Figure
        Configured Sankey figure.
    """
    cats = _nodes(table_path)
    n = len(cats)
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node={
                # The title identifies the source; targets retain names and exact counts.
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
    # A floating title preserves space for all four nodes; the right margin prevents
    # target-label clipping.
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
    """Render the configured dark-proteome Sankey panels.

    Parameters
    ----------
    tables_dir : Path
        Directory containing the breakdown tables.
    out_dir : Path
        Destination directory for rendered PDFs.
    width : float
        Figure width in pixels.
    height : float
        Figure height in pixels.
    font : float
        Label size in points.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    for tsv, title, out_name in PANELS:
        fig = sankey_figure(tables_dir / tsv, title, font)
        fig.write_image(str(out_dir / out_name), format="pdf", width=round(width), height=round(height))
        print(f"wrote {out_dir / out_name}")


if __name__ == "__main__":
    app()
