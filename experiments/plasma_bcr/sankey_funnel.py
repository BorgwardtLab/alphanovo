"""Plotly Sankey renderer for the AlphaNovo peptide-disposition funnel (Fig 3b).

Data-driven from ``panels.load_alphanovo_flow`` so counts/colours stay in sync with the
pipeline. Link widths use ``sqrt(count)``: the 741,867 -> 391 dynamic range makes a
linear Sankey hide the branches that carry the story (donor-specific 340 -> retained
294), so every node is annotated with its exact count and the panel states the sqrt
scaling -- the visual is transparent rather than misleading.

``render_funnel_pdf`` writes a vector PDF sized to a given point box, for compositing
into the combined Fig 3 (see main_figure_combined.py). Needs plotly + kaleido:

    uv run --with-requirements ../requirements.txt --with plotly --with kaleido \
        python sankey_funnel.py            # standalone preview to /tmp
"""

from __future__ import annotations

import math
from pathlib import Path

import plotly.graph_objects as go
from panels import FlowDiagram, load_alphanovo_flow
from plasma_bcr_data import RESULTS_DIR

NOTE = "Ribbon width ∝ √count (741,867→391 spans ~1,900×); node labels show exact counts."  # noqa: RUF001

# Short labels for the tight panel slot (the FlowDiagram labels are multi-line, sized for
# the standalone matplotlib panel). Exact counts are appended at render time.
SHORT_LABELS = {
    "total": "all AlphaNovo pairs",
    "reference": "reference match",
    "noncanonical": "non-canonical",
    "canonical_other": "non-Ig human",
    "canonical_ig_variable": "germline V/D/J",
    "canonical_ig_other": "Ig constant",
    "lower_confidence": "low score / <7 aa",
    "candidates": "high-conf non-canon.",
    "no_same_donor": "no same-donor hit",
    "shared": "shared (public)",
    "specific": "donor-specific",
    "retained": "retained Ab-V",
    "filtered": "filtered",
}


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha:.2f})"


def funnel_figure(flow: FlowDiagram, font_pt: float = 6.0, note: bool = True) -> go.Figure:
    """Build the disposition Sankey from a FlowDiagram (sqrt link widths, counts on nodes)."""
    ids = list(flow.nodes)
    idx = {nid: i for i, nid in enumerate(ids)}
    nodes = [flow.nodes[nid] for nid in ids]
    labels = [f"{SHORT_LABELS.get(nid, flow.nodes[nid].label)}<br><b>{flow.nodes[nid].count:,}</b>" for nid in ids]
    fig = go.Figure(
        go.Sankey(
            arrangement="fixed",  # honour the hand-tuned x/y from the matplotlib layout
            node={
                "label": labels,
                "x": [n.x for n in nodes],
                "y": [1.0 - n.y for n in nodes],
                "color": [n.color for n in nodes],
                "pad": 9,
                "thickness": 10,
                "line": {"color": "white", "width": 0.6},
            },
            link={
                "source": [idx[link.source] for link in flow.links],
                "target": [idx[link.target] for link in flow.links],
                "value": [math.sqrt(link.count) for link in flow.links],
                "color": [_rgba(link.color, min(link.alpha + 0.08, 0.85)) for link in flow.links],
            },
            textfont={"family": "DejaVu Sans, Arial", "size": font_pt, "color": "#3f3f3f"},
        )
    )
    annotations = []
    if note:
        annotations.append(
            {
                "x": 0.0,
                "y": -0.04,
                "xref": "paper",
                "yref": "paper",
                "xanchor": "left",
                "yanchor": "top",
                "text": NOTE,
                "showarrow": False,
                "font": {"family": "DejaVu Sans, Arial", "size": max(font_pt - 1.6, 4.5), "color": "#6a747b"},
            }
        )
    # generous right margin: Sankey node labels render to the right of the node, so the
    # right-most column ("retained Ab-V 294", "filtered 46") needs room or it clips.
    fig.update_layout(
        margin={"l": 4, "r": 46, "t": 6, "b": 16 if note else 6},
        paper_bgcolor="white",
        plot_bgcolor="white",
        annotations=annotations,
        font={"family": "DejaVu Sans, Arial"},
    )
    return fig


def render_funnel_pdf(
    out_path: Path,
    width_pt: float,
    height_pt: float,
    results_dir: Path = RESULTS_DIR,
    font_pt: float = 7.0,
    note: bool = True,
) -> Path:
    """Render the funnel to a vector PDF of exactly ``width_pt`` x ``height_pt`` points."""
    flow = load_alphanovo_flow(results_dir)
    fig = funnel_figure(flow, font_pt=font_pt, note=note)
    fig.write_image(str(out_path), format="pdf", width=round(width_pt), height=round(height_pt))
    return out_path


if __name__ == "__main__":
    out = Path("/tmp/fig3_sankey/funnel_slot.pdf")  # noqa: S108
    out.parent.mkdir(parents=True, exist_ok=True)
    render_funnel_pdf(out, width_pt=372, height_pt=158, results_dir=Path("../peptdeep_2pp/data"))
    print(f"wrote {out}")
