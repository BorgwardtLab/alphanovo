import json
from pathlib import Path

import pytest

from experiments.plasma.panels import figure_room


def _figure_room_inputs(tmp_path: Path) -> tuple[Path, Path]:
    panel_dir = tmp_path / "panels"
    panel_dir.mkdir(parents=True)
    science = {}
    for stem in figure_room.CURATED_STEMS:
        (panel_dir / f"{stem}.png").write_bytes(f"png:{stem}".encode())
        science[stem] = {
            "question": f"Question for {stem}",
            "read": f"Read {stem}",
            "takeaway": f"Takeaway for {stem}",
            "caution": f"Limit for {stem}",
        }
    science_path = tmp_path / "panel_science.json"
    science_path.write_text(json.dumps(science))
    return panel_dir, science_path


def test_figure_room_uses_partial_outer_ring_and_excludes_legacy_template_exploration(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)
    output = tmp_path / "report" / "plasma_figure_room.html"

    figure_room.render(panel_dir, science_path, tmp_path, output)

    html = output.read_text()
    assert html.count('class="panel-card"') == len(figure_room.CURATED_STEMS)
    assert "plasma_partial_origins_pie" in html
    assert "plasma_grouped_origins_pie" not in html
    assert "outer_ring_template_tiers" not in html
    assert "ledger-data" not in html
    assert "Partial outer ring" in html


def test_figure_room_asset_urls_are_relative_to_the_report(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)
    output = tmp_path / "report" / "plasma_figure_room.html"

    html = figure_room.build_html(panel_dir, science_path, output, tmp_path)

    assert "../panels/plasma_partial_origins_pie.png?v=" in html
    assert "__PANEL_" not in html


def test_figure_room_static_links_resolve_to_bundle_inputs(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)
    output = tmp_path / "report" / "plasma_figure_room.html"

    html = figure_room.build_html(panel_dir, science_path, output, tmp_path / "bundle")

    assert "../bundle/results/partial_origins_resolved9/partial_origin_assignments.tsv" in html
    assert "../bundle/results/bcr/04_match_repertoires/peptide_matches.tsv" in html
    assert "../bundle/provenance/bundle_summary.json" in html


def test_figure_room_escapes_script_terminators_in_science_text(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)
    science = json.loads(science_path.read_text())
    science["plasma_partial_origins_pie"]["caution"] = "the </script> tag is data"
    science_path.write_text(json.dumps(science))
    output = tmp_path / "report" / "plasma_figure_room.html"

    html = figure_room.build_html(panel_dir, science_path, output, tmp_path)

    assert "the <\\/script> tag is data" in html
    assert "the </script> tag is data" not in html


def test_figure_room_category_does_not_depend_on_parent_directory_name(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path / "johannes_rederived")
    output = tmp_path / "report" / "plasma_figure_room.html"

    html = figure_room.build_html(panel_dir, science_path, output, tmp_path)

    assert html.count('class="panel-card"') == len(figure_room.CURATED_STEMS)
    assert {figure_room.panel_category(path) for path in panel_dir.glob("*.png")} <= set(figure_room.CATEGORY_ORDER)


def test_figure_room_rejects_missing_panel_and_science_inputs(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)
    science = json.loads(science_path.read_text())
    (panel_dir / "plasma_partial_origins_pie.png").unlink()
    output = tmp_path / "report" / "plasma_figure_room.html"
    with pytest.raises(FileNotFoundError, match="plasma_partial_origins_pie"):
        figure_room.build_html(panel_dir, science_path, output, tmp_path)

    (panel_dir / "plasma_partial_origins_pie.png").write_bytes(b"png")
    science_path.write_text("[]")
    with pytest.raises(TypeError, match="JSON object"):
        figure_room.build_html(panel_dir, science_path, output, tmp_path)
    science.pop("plasma_partial_origins_pie")
    science_path.write_text(json.dumps(science))
    with pytest.raises(KeyError, match="plasma_partial_origins_pie"):
        figure_room.build_html(panel_dir, science_path, output, tmp_path)


def test_figure_room_rejects_non_html_output(tmp_path: Path) -> None:
    panel_dir, science_path = _figure_room_inputs(tmp_path)

    with pytest.raises(ValueError, match="must be HTML"):
        figure_room.render(panel_dir, science_path, tmp_path, tmp_path / "report.txt")
