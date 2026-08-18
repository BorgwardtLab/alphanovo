import inspect
import math
from pathlib import Path

import pandas as pd
import pytest

from experiments.peptide_prism import plasma_panel_data, plasma_sankey_plotly
from experiments.peptide_prism.plasma_sankey_plotly import _layout_nodes


def test_group_ribbons_follow_group_totals_and_conserve_flow() -> None:
    groups = [
        ("Group A", "#4477AA", [("A1", 60, "#4477AA"), ("A2", 40, "#66CCEE"), ("A3", 1, "#228833")]),
        ("Group B", "#EE6677", [("B1", 110, "#EE6677")]),
    ]

    layout = _layout_nodes(groups, total=211, height=228)
    source_links = [
        (target, value)
        for source, target, value in zip(layout.sources, layout.targets, layout.values, strict=True)
        if source == 0
    ]

    assert [value for _, value in source_links] == pytest.approx([math.log10(102), math.log10(111)])
    assert source_links[1][1] > source_links[0][1]
    for group_index, incoming_width in source_links:
        outgoing_width = sum(
            value for source, value in zip(layout.sources, layout.values, strict=True) if source == group_index
        )
        assert outgoing_width == pytest.approx(incoming_width)


def test_build_discloses_transformed_width_and_omitted_assignments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    groups = [
        ("Coding sequence", "#4477AA", [("coding", 12, "#4477AA")]),
        ("Unknown", "#BBBBBB", [("Unknown", 7, "#BBBBBB")]),
    ]
    monkeypatch.setattr(plasma_sankey_plotly, "assert_manuscript_font", lambda: None)

    figure = plasma_sankey_plotly.build_plotly_sankey(
        groups,
        shown_total=19,
        accepted_total=21,
        width=336,
        height=228,
    )

    assert figure.data[0].node.label[0] == "19<br>accepted<br>peptides"
    annotations = [annotation.text for annotation in figure.layout.annotations]
    assert any("19/21 shown; 2 Dark/CDS-variant assignments omitted" in text for text in annotations)
    assert any("Group width ∝ log10(group n + 1)" in text for text in annotations)
    assert any("Child share ∝ log10(child n + 1)" in text for text in annotations)


def test_grouped_origin_loader_conserves_counts_and_omits_zero_children(tmp_path: Path) -> None:
    personal_origins = tmp_path / "personal_origins"
    prism_dark = tmp_path / "prism_dark"
    personal_origins.mkdir()
    prism_dark.mkdir()
    pd.DataFrame(
        [
            ("CDS", "shared_reference"),
            ("CDS", "shared_reference"),
            ("CDS_variant", "public"),
            ("IG", "private"),
            ("IG", "private"),
            *[("unassigned", "none")] * 5,
        ],
        columns=["origin", "sharing"],
    ).to_csv(personal_origins / "peptide_origins.tsv", sep="\t", index=False)
    pd.DataFrame(
        [("CDS", 1), ("ncRNA", 1), ("UTR3", 0)],
        columns=["annotation", "n_peptides"],
    ).to_csv(prism_dark / "dark_categories.tsv", sep="\t", index=False)

    groups, total = plasma_panel_data.load_grouped_origins(tmp_path)
    grouped_counts = {group: {child: count for child, count, _ in children} for group, _, children in groups}

    assert total == 10
    assert grouped_counts == {
        "Coding sequence": {"SwissProt": 2, "not in SwissProt": 1, "variant public": 1},
        "Immunoglobulin": {"private": 2},
        "Dark": {"non-coding RNA": 1},
        "Unknown": {"Unknown": 3},
    }
    assert sum(sum(children.values()) for children in grouped_counts.values()) == total


class _FakeFigure:
    def __init__(self) -> None:
        self.paths: list[Path] = []
        self.images: list[tuple[Path, dict[str, object]]] = []

    def write_image(self, path: str, **kwargs: object) -> None:
        image_path = Path(path)
        self.paths.append(image_path)
        self.images.append((image_path, kwargs))
        if image_path.suffix == ".svg":
            image_path.write_text(
                '<?xml version="1.0" encoding="utf-8"?>\n'
                '<svg xmlns="http://www.w3.org/2000/svg"><text>static Sankey</text></svg>\n',
                encoding="utf-8",
            )


def test_static_svg_html_is_deterministic_and_contains_only_svg(tmp_path: Path) -> None:
    svg_path = tmp_path / "panel.svg"
    html_path = tmp_path / "panel.html"
    svg_path.write_text(
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg"><text>static Sankey</text></svg>\n',
        encoding="utf-8",
    )

    plasma_sankey_plotly._write_static_svg_html(svg_path, html_path)
    first = html_path.read_bytes()
    plasma_sankey_plotly._write_static_svg_html(svg_path, html_path)

    assert html_path.read_bytes() == first
    assert first.count(b"<svg") == 1
    assert b"<script" not in first
    assert b"plotly-graph-div" not in first
    assert b"<iframe" not in first
    assert b'src="' not in first


def test_render_includes_unmatched_peptides_and_uses_local_default(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    groups = [
        (
            "Coding sequence",
            "#4477AA",
            [
                ("coding", 12, "#4477AA"),
                ("variant public", 1, "#228833"),
                ("variant private", 1, "#CCBB44"),
            ],
        ),
        ("Dark", "#5a6b78", [("dark", 2, "#5a6b78")]),
        ("Unknown", "#BBBBBB", [("Unknown", 7, "#BBBBBB")]),
    ]
    captured: dict[str, object] = {}
    figure = _FakeFigure()

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(plasma_sankey_plotly, "load_grouped_origins", lambda _: (groups, 23))

    def build(
        rendered_groups: list[tuple[str, str, list[tuple[str, int, str]]]],
        shown_total: int,
        accepted_total: int,
        width: int,
        height: int,
    ) -> _FakeFigure:
        captured.update(
            groups=rendered_groups,
            shown_total=shown_total,
            accepted_total=accepted_total,
            width=width,
            height=height,
        )
        return figure

    monkeypatch.setattr(plasma_sankey_plotly, "build_plotly_sankey", build)
    expected_out_dir = Path("runs/peptide_prism/plasma_panels")
    default = inspect.signature(plasma_sankey_plotly.render).parameters["out_dir"].default.default
    assert default == expected_out_dir
    plasma_sankey_plotly.render(data_root=tmp_path / "cohort", out_dir=expected_out_dir, width=336, height=228)

    assert captured["groups"] == [
        ("Coding sequence", "#4477AA", [("coding", 12, "#4477AA")]),
        groups[2],
    ]
    assert captured["shown_total"] == 19
    assert captured["accepted_total"] == 23
    expected_stem = expected_out_dir / "plasma_sankey_plotly"
    assert figure.paths == [
        expected_stem.with_suffix(".pdf"),
        expected_stem.with_suffix(".svg"),
        expected_stem.with_suffix(".png"),
    ]
    assert figure.images == [
        (expected_stem.with_suffix(".pdf"), {"width": 336, "height": 228}),
        (expected_stem.with_suffix(".svg"), {"width": 336, "height": 228}),
        (
            expected_stem.with_suffix(".png"),
            {"width": 336, "height": 228, "scale": plasma_sankey_plotly.PNG_SCALE},
        ),
    ]
    html = expected_stem.with_suffix(".html").read_text(encoding="utf-8")
    assert html.count("<svg") == 1
    assert "<text>static Sankey</text>" in html
    assert "<script" not in html
    assert "plotly-graph-div" not in html
    assert "iframe" not in html
