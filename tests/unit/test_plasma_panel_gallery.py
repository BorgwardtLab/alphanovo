import re
from pathlib import Path

import pytest

from experiments.plasma.panels import plasma_panel_gallery

EXPECTED_GROUPS = (
    (
        "Samples and search",
        (
            "plasma_all_peptide_sample_distance_matrix",
            "plasma_prep_replication",
            "plasma_search_yield",
        ),
    ),
    (
        "Literature-grounded analyses",
        (
            "plasma_alphanovo_confirmation_curve",
            "plasma_origin_rarefaction",
            "plasma_origin_prep_complementarity",
            "plasma_bcr_null_model_comparison",
        ),
    ),
    (
        "Peptide origins",
        (
            "plasma_sankey_plotly",
            "plasma_sankey",
            "plasma_sankey_grouped",
            "plasma_origin_strata_pie",
            "unknown_explanation_ladder",
            "unknown_reassignment_null",
            "unknown_protein_census",
            "unknown_misread_family",
            "plasma_grouped_origins_pie",
            "plasma_dia_confirmed_origins",
            "plasma_alphanovo_origin_flow",
            "plasma_alphanovo_origins_pie",
        ),
    ),
    ("IG overview", ("ig_origin_shares", "ig_donor_concordance", "ig_donor_spread")),
    (
        "Private IG donor matching",
        (
            "plasma_ig_by_donor",
            "plasma_private_ig_owner_heatmap",
            "plasma_private_ig_by_donor",
            "plasma_private_ig_owner_concordance",
            "plasma_private_ig_detection_multiplicity",
        ),
    ),
    (
        "BCR validation controls",
        (
            "plasma_bcr_validation_funnel",
            "plasma_bcr_depth_specificity",
        ),
    ),
    (
        "BCR peptide evidence",
        (
            "plasma_bcr_cdr_tracks",
            "plasma_bcr_overlapping_peptides",
            "plasma_bcr_cdr_localization",
            "plasma_bcr_imgt_coverage",
            "plasma_bcr_retained_by_donor",
            "plasma_bcr_ig_germline_sharing",
        ),
    ),
)
EXPECTED_STEMS = tuple(stem for _, stems in EXPECTED_GROUPS for stem in stems)


def _write_panel_inputs(panel_dir: Path) -> None:
    panel_dir.mkdir()
    for stem in EXPECTED_STEMS:
        document = (
            "<!doctype html><html><head><title>panel</title></head><body>"
            f'<svg xmlns="http://www.w3.org/2000/svg"><text>{stem}</text></svg>'
            "</body></html>"
        )
        (panel_dir / f"{stem}.html").write_text(document)


def test_write_panel_gallery_embeds_complete_ordered_series(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)

    output = plasma_panel_gallery.write_panel_gallery(panel_dir)
    document = output.read_text()

    assert output == panel_dir / "plasma_panels.html"
    assert (
        tuple((name, tuple(stem for stem, _ in panels)) for name, panels in plasma_panel_gallery.PANEL_GROUPS)
        == EXPECTED_GROUPS
    )
    assert set(plasma_panel_gallery.PANEL_EXPLANATIONS) == set(EXPECTED_STEMS)
    assert document.startswith("<!doctype html>")
    assert document.count('class="panel-card"') == len(EXPECTED_STEMS)
    assert document.count('class="panel-artwork"') == len(EXPECTED_STEMS)
    assert document.count('<div class="panel-explanation">') == len(EXPECTED_STEMS)
    assert document.count('<section class="panel-claim">') == len(EXPECTED_STEMS)
    assert document.count('<section class="panel-axes">') == len(EXPECTED_STEMS)
    assert document.count("<svg ") == len(EXPECTED_STEMS)
    assert 'class="plotly-graph-div"' not in document
    assert "<script" not in document
    assert "26,830 search-validated peptides with no match" in document
    assert "48,975 of 48,995 accepted peptides are shown" in document
    assert "20 CDS-variant assignments are omitted" in document
    assert "The outer ring subdivides that unassigned block" in document
    assert "Reassignment claims 17,004 of the 26,830" in document
    assert "<h3>Static peptide-origin Sankey</h3>" in document
    assert "interactive" not in document.casefold()
    for stem in EXPECTED_STEMS:
        assert f"<text>{stem}</text>" in document
    assert "#2e3440" in document
    assert "<iframe" not in document
    assert 'src="' not in document
    assert [document.index(f'id="{stem}"') for stem in EXPECTED_STEMS] == sorted(
        document.index(f'id="{stem}"') for stem in EXPECTED_STEMS
    )


def test_write_panel_gallery_is_deterministic(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)

    first = plasma_panel_gallery.write_panel_gallery(panel_dir).read_bytes()
    second = plasma_panel_gallery.write_panel_gallery(panel_dir).read_bytes()

    assert first == second


def test_atomic_gallery_write_preserves_previous_output_on_publish_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    output = tmp_path / "plasma_panels.html"
    output.write_text("previous gallery")

    def fail_replace(_source: Path, _target: Path) -> None:
        raise OSError("synthetic publish failure")

    monkeypatch.setattr(Path, "replace", fail_replace)

    with pytest.raises(OSError, match="synthetic publish failure"):
        plasma_panel_gallery._write_atomic_text(output, "replacement gallery")

    assert output.read_text() == "previous gallery"
    assert not tuple(tmp_path.glob(".plasma_panels.html.*.tmp"))


def test_write_panel_gallery_remains_complete_without_source_files(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    output = plasma_panel_gallery.write_panel_gallery(panel_dir)
    download_dir = tmp_path / "download"
    download_dir.mkdir()
    downloaded = output.replace(download_dir / "plasma_panels.html")
    for source in panel_dir.glob("*.html"):
        source.unlink()

    document = downloaded.read_text()
    plasma_panel_gallery._validated_assets(document, downloaded)
    assert document.count('class="panel-card"') == len(EXPECTED_STEMS)
    assert document.count("<svg ") == len(EXPECTED_STEMS)
    assert "<script" not in document
    assert document.count('<section class="panel-claim">') == len(EXPECTED_STEMS)
    assert document.count('<section class="panel-axes">') == len(EXPECTED_STEMS)


def test_write_panel_gallery_allows_matching_stem_outside_source_directory(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    output = tmp_path / "download" / f"{EXPECTED_STEMS[0]}.html"

    assert plasma_panel_gallery.write_panel_gallery(panel_dir, output) == output
    assert output.is_file()


def test_write_panel_gallery_rejects_missing_series(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    (panel_dir / f"{EXPECTED_STEMS[0]}.html").unlink()

    with pytest.raises(ValueError, match=r"missing panels: plasma_all_peptide"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


def test_write_panel_gallery_rejects_unexpected_series(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    (panel_dir / "stale_panel.html").write_text("<html></html>")

    with pytest.raises(ValueError, match=r"unexpected panels: stale_panel"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


@pytest.mark.parametrize(
    ("document", "reference"),
    [
        ('<html><body><img src="panel.png"></body></html>', "panel.png"),
        (
            '<html><body><svg style="background-image:url(https://example.invalid/panel.png)"></svg></body></html>',
            "https://example.invalid/panel.png",
        ),
        (
            '<html><body><object data="https://example.invalid/panel"></object><svg></svg></body></html>',
            "https://example.invalid/panel",
        ),
    ],
)
def test_write_panel_gallery_rejects_external_panel_assets(
    tmp_path: Path,
    document: str,
    reference: str,
) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text(document)

    with pytest.raises(ValueError, match=rf"references external assets.*{re.escape(reference)}"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


def test_write_panel_gallery_rejects_multiple_svg_roots(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text("<html><body><svg></svg><svg></svg></body></html>")

    with pytest.raises(ValueError, match=r"exactly one svg root; found 2"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


def test_write_panel_gallery_ignores_commented_svg_markup(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text('<html><body><!-- <svg><image href="https://example.invalid/panel"/></svg> --></body></html>')

    with pytest.raises(ValueError, match=r"exactly one svg root; found 0"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


def test_write_panel_gallery_preserves_nested_svg_root(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    nested_svg = '<svg id="outer"><svg id="inner"></svg></svg>'
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text(f"<html><body>{nested_svg}</body></html>")

    document = plasma_panel_gallery.write_panel_gallery(panel_dir).read_text()

    assert nested_svg in document


def test_write_panel_gallery_rejects_unterminated_svg_in_linear_parser(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text("<html><body>" + "<svg>" * 1_024 + "</body></html>")

    with pytest.raises(ValueError, match=r"malformed svg markup"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


def test_write_panel_gallery_rejects_scripted_panel(tmp_path: Path) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{plasma_panel_gallery.PLOTLY_STEM}.html"
    source.write_text("<html><body><svg></svg><script>window.Plotly = {};</script></body></html>")

    with pytest.raises(ValueError, match=r"not a static SVG panel"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)


@pytest.mark.parametrize(
    "svg",
    [
        '<svg onload="alert(1)"></svg>',
        "<svg><foreignObject><div>active HTML</div></foreignObject></svg>",
        '<svg><animate attributeName="opacity" values="0;1"></animate></svg>',
    ],
)
def test_write_panel_gallery_rejects_active_svg_content(tmp_path: Path, svg: str) -> None:
    panel_dir = tmp_path / "panels"
    _write_panel_inputs(panel_dir)
    source = panel_dir / f"{EXPECTED_STEMS[0]}.html"
    source.write_text(f"<html><body>{svg}</body></html>")

    with pytest.raises(ValueError, match=r"not a static SVG panel"):
        plasma_panel_gallery.write_panel_gallery(panel_dir)
