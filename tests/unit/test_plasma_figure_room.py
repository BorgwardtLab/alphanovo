import json
from pathlib import Path

from experiments.plasma.panels import figure_room


def _figure_room_inputs(tmp_path: Path) -> tuple[Path, Path]:
    panel_dir = tmp_path / "panels"
    panel_dir.mkdir()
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

    figure_room.render(panel_dir, science_path, output)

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

    html = figure_room.build_html(panel_dir, science_path, output)

    assert "../panels/plasma_partial_origins_pie.png?v=" in html
    assert "__PANEL_" not in html
