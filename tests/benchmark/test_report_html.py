import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.benchmark import report as benchmark_report
from experiments.benchmark.report import FigureRecord, discover_supplementary_records, render_html


def _table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": "AlphaNovo",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "chromera_velia",
                "pep_recall": 0.48,
                "status_pep_recall": "observed",
            },
            {
                "model": "RNoVA",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "chromera_velia",
                "pep_recall": np.nan,
                "status_pep_recall": "missing",
            },
        ]
    )


def _record(tmp_path: Path) -> FigureRecord:
    paths = {}
    for suffix in ("pdf", "png"):
        path = tmp_path / f"benchmark_landscape.{suffix}"
        path.write_bytes(b"publication-figure-preview")
        paths[suffix] = path
    return FigureRecord(
        slug="benchmark-landscape",
        title="Benchmark landscape",
        question="Which models generalize beyond training-like spectra?",
        takeaway="AlphaNovo leads every headline benchmark with complete coverage.",
        interpretation="Results are shown per dataset without unequal-coverage averaging.",
        caveat="Only real scored values are plotted; an \N{MULTIPLICATION SIGN} marks a missing result.",
        alt="Aligned peptide-recall dots for models across the headline datasets.",
        paths=paths,
        section="main",
    )


def test_report_is_accessible_exhaustive_and_links_vector_assets(tmp_path: Path) -> None:
    html = render_html(
        _table(),
        "20260628",
        tmp_path,
        [_record(tmp_path)],
        report_path=tmp_path / "benchmark_report.html",
    )

    assert '<html lang="en">' in html
    assert '<meta name="viewport"' in html
    assert "Exhaustive benchmark engineering gallery" in html
    assert 'id="dataset-five-deleaked"' in html
    assert 'id="dataset-five-deleaked-species-chromera-velia"' in html
    assert 'class="figure-catalog"' in html
    assert "<figure" in html
    assert "<figcaption>" in html
    assert "benchmark_landscape.pdf" in html
    primary_image_sources = re.findall(r'<img\b[^>]*\ssrc="([^"]+)"', html)
    assert primary_image_sources
    assert all(not source.startswith("file://") for source in primary_image_sources)


def test_figure_asset_links_are_relative_to_the_report(tmp_path: Path) -> None:
    report_dir = tmp_path / "docs"
    asset_dir = tmp_path / "outputs" / "benchmark_report" / "figures"
    report_dir.mkdir()
    asset_dir.mkdir(parents=True)
    html = render_html(
        _table(),
        "20260628",
        tmp_path,
        [_record(asset_dir)],
        report_path=report_dir / "benchmark_report.html",
    )

    png_path = "../outputs/benchmark_report/figures/benchmark_landscape.png"
    png_file_uri = (asset_dir / "benchmark_landscape.png").resolve().as_uri()
    assert f'src="{png_path}"' in html
    assert f'data-file-src="{png_file_uri}"' in html
    assert 'document.addEventListener("error", (event) =>' in html
    assert "image.src = fallback;" in html
    assert "image.src === fallback" in html
    assert "}, true);" in html
    for suffix in ("pdf", "png"):
        path = f"../outputs/benchmark_report/figures/benchmark_landscape.{suffix}"
        absolute = (asset_dir / f"benchmark_landscape.{suffix}").resolve().as_posix()
        assert f'<a href="{path}"><code>{path}</code></a>' in html
        assert f'href="{absolute}"' not in html
    assert "report-relative PDF and PNG source links" in html
    assert ">PDF</a>" not in html


def test_report_nests_species_race_in_dataset_hierarchy(tmp_path: Path) -> None:
    race = _record(tmp_path)
    race = FigureRecord(
        slug="race-pep-recall-five-deleaked",
        title="Five species peptide-recall race",
        question=race.question,
        takeaway=race.takeaway,
        interpretation=race.interpretation,
        caveat=race.caveat,
        alt=race.alt,
        paths=race.paths,
        section="race",
        dataset="five_deleaked",
        species="chromera_velia",
        metric="pep_recall",
        variant="race",
    )

    html = render_html(_table(), "20260628", tmp_path, [race])

    assert 'id="dataset-five-deleaked"' in html
    assert 'id="dataset-five-deleaked-species-chromera-velia"' in html
    assert html.index('id="dataset-five-deleaked"') < html.index('id="dataset-five-deleaked-species-chromera-velia"')
    assert 'href="#race-pep-recall-five-deleaked"' in html


def test_dataset_sections_follow_configured_mapping_order(tmp_path: Path) -> None:
    report = render_html(
        _table(),
        "20260628",
        tmp_path,
        [_record(tmp_path)],
        dataset_species={
            "nine_species": (),
            "five_leaked": (),
        },
    )

    nine = '<section class="block dataset-section" id="dataset-nine-species">'
    leaked = '<section class="block dataset-section" id="dataset-five-leaked">'
    extra = '<section class="block dataset-section" id="dataset-five-deleaked">'
    assert report.index(nine) < report.index(leaked) < report.index(extra)


def test_figure_numbers_follow_rendered_hierarchy_order(tmp_path: Path) -> None:
    base = _record(tmp_path)
    figures = [
        replace(base, slug="legacy-figure"),
        replace(
            base,
            slug="nine-species-b",
            dataset="nine_species",
            species="species_b",
            variant="zeta",
        ),
        replace(
            base,
            slug="leaked-species-b",
            dataset="five_leaked",
            species="species_b",
            variant="zeta",
        ),
        replace(
            base,
            slug="leaked-species-a",
            dataset="five_leaked",
            species="species_a",
            variant="alpha",
        ),
        replace(
            base,
            slug="nine-species-dataset",
            dataset="nine_species",
            variant="omega",
        ),
    ]

    report = render_html(
        _table(),
        "20260628",
        tmp_path,
        figures,
        dataset_species={
            "nine_species": ["species_b", "species_a"],
            "five_leaked": ["species_b"],
        },
    )

    assert re.findall(r'<span class="figure-number">Figure (\d+)</span>', report) == [
        str(index) for index in range(1, len(figures) + 1)
    ]
    assert report.count('<article class="evidence"') == len(figures)
    for figure in figures:
        assert report.count(f'id="{figure.slug}"') == 1


def test_cleavage_coverage_definition_describes_observable_backbone_evidence() -> None:
    definition = getattr(benchmark_report, "CLEAVAGE_COVERAGE_DEFINITION", "")

    assert definition.startswith("Sequence coverage")
    assert "fraction of peptide backbone cleavage sites" in definition
    assert "matching b- or y-ion" in definition
    assert "not a model score" in definition


def test_report_never_describes_synthetic_or_hatched_results(tmp_path: Path) -> None:
    html = render_html(_table(), "20260628", tmp_path, [_record(tmp_path)])

    lowered = html.lower()
    assert "synthetic data" not in lowered
    assert "placeholder" not in lowered
    assert "hatched" not in lowered
    assert "\N{MULTIPLICATION SIGN}" in html
    assert "no result" in lowered


def test_mobile_report_collapses_the_long_figure_navigation(tmp_path: Path) -> None:
    html = render_html(_table(), "20260628", tmp_path, [_record(tmp_path)])

    assert "nav li.minor{display:none}" in html
    assert "nav ol{columns:2}" in html


def test_dataset_table_renders_partial_aggregate_confidence_interval(tmp_path: Path) -> None:
    table = pd.DataFrame(
        [
            {
                "model": "Casanovo",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "a",
                "pep_recall": 0.5,
                "status_pep_recall": "observed",
            },
            {
                "model": "Casanovo",
                "dataset": "five_deleaked",
                "variant": "deleaked",
                "species": "b",
                "pep_recall": np.nan,
                "status_pep_recall": "missing",
            },
        ]
    )
    aggregate_intervals = pd.DataFrame(
        [
            {
                "model": "Casanovo",
                "dataset": "five_deleaked",
                "metric": "pep_recall",
                "point": 0.5,
                "ci_low": 0.45,
                "ci_high": 0.55,
                "n_observed": 1,
                "n_expected": 2,
            }
        ]
    )

    report = render_html(
        table,
        "20260628",
        tmp_path,
        [_record(tmp_path)],
        aggregate_intervals=aggregate_intervals,
        dataset_species={"five_deleaked": ["a", "b"]},
    )

    assert "0.500 [0.450, 0.550]" in report
    assert "1/2 partial" in report
    assert "CI unavailable" in report


def test_supplementary_discovery_requires_a_complete_static_bundle(tmp_path: Path) -> None:
    stem = tmp_path / "five_species_v08" / "peptide_recall_five_species_v08"
    stem.parent.mkdir(parents=True)
    for suffix in ("pdf", "png"):
        stem.with_suffix(f".{suffix}").write_bytes(b"figure")

    records = discover_supplementary_records(tmp_path)

    assert [record.slug for record in records] == ["five-species-v08"]
    stem.with_suffix(".png").unlink()
    assert discover_supplementary_records(tmp_path) == []
