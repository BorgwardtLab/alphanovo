from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments.benchmark import merge_five_v083_predictions as merge
from experiments.benchmark.registry import ModelSpec

SMALL_COUNTS = {
    "Chromera_Velia": (4, 2),
    "Monodelphis_domestica": (2, 1),
    "N_crassa": (1, 1),
    "Oryzias_latipes": (2, 1),
    "Phaeodactylum_tricornutum": (1, 1),
}


def _model(name: str, output_format: str) -> ModelSpec:
    return ModelSpec(
        name=name,
        kind="competitor",
        tier=1,
        output_format=output_format,
        score_sub="casanovo" if output_format == "mztab" else "instanovo",
        env="test",
        checkpoint=None,
        prediction_column=(
            "predictions" if name in {"InstaNovo", "InstaNovo+"} else "prediction" if output_format == "csv" else None
        ),
    )


def _manifest() -> pd.DataFrame:
    rows = [
        {
            "species": species,
            "retained": True,
            "source_mgf_row": target_row if target_row < matched_rows else pd.NA,
            "target_mgf_row": target_row,
        }
        for species, (full_rows, matched_rows) in SMALL_COUNTS.items()
        for target_row in range(full_rows)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def suite(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path]:
    monkeypatch.setattr(merge, "EXPECTED_SPECIES_COUNTS", SMALL_COUNTS)
    monkeypatch.setattr(merge, "EXPECTED_FULL_ROWS", sum(full for full, _matched in SMALL_COUNTS.values()))
    curated_root = tmp_path / "curated"
    curated_root.mkdir()
    _manifest().to_csv(curated_root / "manifest.csv", index=False)
    predictions_root = tmp_path / "predictions"
    return curated_root, predictions_root


def _roots(predictions_root: Path, model: ModelSpec) -> tuple[Path, Path]:
    matched_root = predictions_root / merge.MATCHED_ROOT_NAME / model.name
    missing_root = predictions_root / merge.MISSING_ROOT_NAME / model.name
    matched_root.mkdir(parents=True)
    missing_root.mkdir(parents=True)
    return matched_root, missing_root


def _install_model(monkeypatch: pytest.MonkeyPatch, model: ModelSpec) -> None:
    monkeypatch.setattr(merge, "load_models", lambda _path: {model.name: model})


def _write_instanovo_inputs(predictions_root: Path, model: ModelSpec) -> None:
    matched_root, missing_root = _roots(predictions_root, model)
    for species, (full_rows, matched_rows) in SMALL_COUNTS.items():
        pd.DataFrame(
            {
                "scan_number": range(matched_rows),
                "spectrum_id": [f"{species}:{row}" for row in range(matched_rows)],
                "prediction_id": range(matched_rows),
                "predictions": [f"MATCHED-{row}" for row in range(matched_rows)],
            }
        ).to_csv(matched_root / f"{species}.csv", index=False)
        missing_rows = full_rows - matched_rows
        if missing_rows:
            pd.DataFrame(
                {
                    "scan_number": range(missing_rows),
                    "spectrum_id": [f"{species}:{row}" for row in range(missing_rows)],
                    "prediction_id": range(missing_rows),
                    "predictions": [f"MISSING-{row}" for row in range(missing_rows)],
                }
            ).to_csv(missing_root / f"{species}.csv", index=False)


def _write_ordered_inputs(predictions_root: Path, model: ModelSpec) -> None:
    matched_root, missing_root = _roots(predictions_root, model)
    separator = "\t" if model.output_format == "tsv" else ","
    extension = model.output_format
    identifier = "label" if model.output_format == "tsv" else "title"
    for species, (full_rows, matched_rows) in SMALL_COUNTS.items():
        pd.DataFrame(
            {
                identifier: [f"Index={row},SourceFile={species}" for row in range(matched_rows)],
                "prediction": [f"MATCHED-{row}" for row in range(matched_rows)],
                "score": [0.9] * matched_rows,
            }
        ).to_csv(matched_root / f"{species}.{extension}", sep=separator, index=False)
        missing_rows = full_rows - matched_rows
        if missing_rows:
            pd.DataFrame(
                {
                    identifier: [f"Index={row},SourceFile={species}" for row in range(missing_rows)],
                    "prediction": [f"MISSING-{row}" for row in range(missing_rows)],
                    "score": [0.8] * missing_rows,
                }
            ).to_csv(missing_root / f"{species}.{extension}", sep=separator, index=False)


def _write_indexed_mztab(path: Path, indices: list[int] | range, prefix: str) -> None:
    lines = [
        "MTD\tmzTab-version\t1.0.0\n",
        "PSH\tsequence\tPSM_ID\tspectra_ref\tsearch_engine_score[1]\n",
    ]
    lines.extend(f"PSM\t{prefix}-{row}\t{row}\tms_run[1]:index={row}\t0.9\n" for row in indices)
    path.write_text("".join(lines))


def _write_casanovo_inputs(predictions_root: Path, model: ModelSpec) -> None:
    matched_root, missing_root = _roots(predictions_root, model)
    for species, (full_rows, matched_rows) in SMALL_COUNTS.items():
        _write_indexed_mztab(matched_root / f"{species}.mztab", range(matched_rows), "MATCHED")
        missing_rows = full_rows - matched_rows
        if missing_rows:
            _write_indexed_mztab(missing_root / f"{species}.mztab", range(missing_rows), "MISSING")


def _modanovo_psm(species: str, row: int, *, matched: bool, output_index: int | None = None) -> str:
    title = f"controller scan={100 + row}" if matched else f"Index={row},SourceFile={species}"
    return (
        f"PSM\tPEPTIDE\t0.9\t{species}.mgf\t{title}\t2\t500.0\t"
        f"{row if output_index is None else output_index}\t{title}\n"
    )


def _write_modanovo(path: Path, species: str, rows: int, *, matched: bool) -> None:
    lines = [
        "MTD\tmzTab-version\t1.0.0\n",
        "PSH\tsequence\tsearch_engine_score[1]\tspectra_ref\topt_title\tcharge\texp_mass_to_charge\tidx\tPSM_ID\n",
    ]
    lines.extend(_modanovo_psm(species, row, matched=matched) for row in range(rows))
    path.write_text("".join(lines))


def _write_modanovo_inputs(predictions_root: Path, model: ModelSpec) -> None:
    matched_root, missing_root = _roots(predictions_root, model)
    for species, (full_rows, matched_rows) in SMALL_COUNTS.items():
        _write_modanovo(matched_root / f"{species}.mztab", species, matched_rows, matched=True)
        missing_rows = full_rows - matched_rows
        if missing_rows:
            _write_modanovo(missing_root / f"{species}.mztab", species, missing_rows, matched=False)


def test_cli_merges_csv_with_three_augmentations_and_two_explicit_zero_cases(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("InstaNovo", "csv")
    _install_model(monkeypatch, model)
    _write_instanovo_inputs(predictions_root, model)

    result = CliRunner().invoke(
        merge.app,
        [
            "--curated-root",
            str(curated_root),
            "--predictions-root",
            str(predictions_root),
            "--models",
            str(curated_root / "models.yaml"),
        ],
    )

    assert result.exit_code == 0, result.output
    canonical = predictions_root / model.name / merge.TARGET_CELL
    assert {path.stem for path in canonical.glob("*.csv")} == set(SMALL_COUNTS)
    total_rows = 0
    for species, (full_rows, _matched_rows) in SMALL_COUNTS.items():
        frame = pd.read_csv(canonical / f"{species}.csv")
        assert frame["scan_number"].tolist() == list(range(full_rows))
        assert frame["prediction_id"].tolist() == list(range(full_rows))
        assert frame["spectrum_id"].tolist() == [f"{species}:{row}" for row in range(full_rows)]
        total_rows += len(frame)
    assert total_rows == merge.EXPECTED_FULL_ROWS


def test_merge_preserves_tsv_header_and_target_order(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("DerivedTSV", "tsv")
    _install_model(monkeypatch, model)
    _write_ordered_inputs(predictions_root, model)

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    canonical = predictions_root / model.name / merge.TARGET_CELL
    for species, (full_rows, _matched_rows) in SMALL_COUNTS.items():
        frame = pd.read_csv(canonical / f"{species}.tsv", sep="\t")
        assert frame.columns.tolist() == ["label", "prediction", "score"]
        assert frame["label"].tolist() == [f"Index={row},SourceFile={species}" for row in range(full_rows)]


def test_merge_rewrites_mztab_spectra_ref_without_concatenating_headers(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("Casanovo", "mztab")
    _install_model(monkeypatch, model)
    _write_casanovo_inputs(predictions_root, model)

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    canonical = predictions_root / model.name / merge.TARGET_CELL
    for species, (full_rows, _matched_rows) in SMALL_COUNTS.items():
        text = (canonical / f"{species}.mztab").read_text()
        assert text.count("PSH\t") == 1
        psm_rows = [line.split("\t") for line in text.splitlines() if line.startswith("PSM\t")]
        assert [int(row[2]) for row in psm_rows] == list(range(full_rows))
        assert [int(row[3].rsplit("=", maxsplit=1)[1]) for row in psm_rows] == list(range(full_rows))


def test_merge_preserves_sparse_indexed_mztab_scan_positions(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("Casanovo", "mztab")
    _install_model(monkeypatch, model)
    _write_casanovo_inputs(predictions_root, model)
    sparse = predictions_root / merge.MISSING_ROOT_NAME / model.name / "Chromera_Velia.mztab"
    _write_indexed_mztab(sparse, [1], "MISSING")

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    output = predictions_root / model.name / merge.TARGET_CELL / "Chromera_Velia.mztab"
    rows = [line.split("\t") for line in output.read_text().splitlines() if line.startswith("PSM\t")]
    assert [int(row[2]) for row in rows] == [0, 1, 2]
    assert [int(row[3].rsplit("=", maxsplit=1)[1]) for row in rows] == [0, 1, 3]


def test_merge_projects_supplemental_optional_mztab_columns(monkeypatch: pytest.MonkeyPatch, suite: tuple[Path, Path]):
    curated_root, predictions_root = suite
    model = _model("Casanovo", "mztab")
    _install_model(monkeypatch, model)
    _write_casanovo_inputs(predictions_root, model)
    supplemental = predictions_root / merge.MISSING_ROOT_NAME / model.name / "Chromera_Velia.mztab"
    lines = supplemental.read_text().splitlines()
    lines = [
        f"{line}\topt_global_cv_MS:1003057_scan_number"
        if line.startswith("PSH\t")
        else f"{line}\tms_run[1]:scan=0"
        if line.startswith("PSM\t")
        else line
        for line in lines
    ]
    supplemental.write_text("\n".join(lines) + "\n")

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    output = predictions_root / model.name / merge.TARGET_CELL / "Chromera_Velia.mztab"
    output_lines = output.read_text().splitlines()
    header = next(line for line in output_lines if line.startswith("PSH\t"))
    rows = [line for line in output_lines if line.startswith("PSM\t")]
    assert "opt_global_cv_MS:1003057_scan_number" not in header
    assert len(rows) == SMALL_COUNTS["Chromera_Velia"][0]


def test_merge_rejects_supplemental_required_mztab_header_change(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("Casanovo", "mztab")
    _install_model(monkeypatch, model)
    _write_casanovo_inputs(predictions_root, model)
    supplemental = predictions_root / merge.MISSING_ROOT_NAME / model.name / "Chromera_Velia.mztab"
    supplemental.write_text(supplemental.read_text().replace("search_engine_score[1]", "confidence"))

    with pytest.raises(ValueError, match="required columns"):
        merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    assert not (predictions_root / model.name / merge.TARGET_CELL).exists()


def test_merge_rewrites_modanovo_native_identifiers_to_curation_titles(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("ModaNovo", "mztab")
    _install_model(monkeypatch, model)
    _write_modanovo_inputs(predictions_root, model)

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    output = predictions_root / model.name / merge.TARGET_CELL / "Chromera_Velia.mztab"
    lines = [line.split("\t") for line in output.read_text().splitlines() if line.startswith("PSM\t")]
    expected_rows = range(SMALL_COUNTS["Chromera_Velia"][0])
    assert [row[7] for row in lines] == [str(row) for row in expected_rows]
    assert [row[4] for row in lines] == [f"Index={row},SourceFile=Chromera_Velia" for row in expected_rows]
    assert [row[8] for row in lines] == [str(row) for row in expected_rows]


def test_merge_preserves_sparse_modanovo_target_positions(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    model = _model("ModaNovo", "mztab")
    _install_model(monkeypatch, model)
    _write_modanovo_inputs(predictions_root, model)
    matched = predictions_root / merge.MATCHED_ROOT_NAME / model.name / "Chromera_Velia.mztab"
    missing = predictions_root / merge.MISSING_ROOT_NAME / model.name / "Chromera_Velia.mztab"
    _write_modanovo(matched, "Chromera_Velia", 0, matched=True)
    with matched.open("a") as handle:
        handle.write(_modanovo_psm("Chromera_Velia", 1, matched=True))
    _write_modanovo(missing, "Chromera_Velia", 0, matched=False)
    with missing.open("a") as handle:
        handle.write(_modanovo_psm("Chromera_Velia", 1, matched=False, output_index=0))

    merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    output = predictions_root / model.name / merge.TARGET_CELL / "Chromera_Velia.mztab"
    rows = [line.split("\t") for line in output.read_text().splitlines() if line.startswith("PSM\t")]
    assert [row[7] for row in rows] == ["1", "3"]
    assert [row[4] for row in rows] == [
        "Index=1,SourceFile=Chromera_Velia",
        "Index=3,SourceFile=Chromera_Velia",
    ]


@pytest.mark.parametrize("malformation", ["short", "duplicate", "header"])
def test_malformed_inputs_fail_without_partial_canonical_publication(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
    malformation: str,
):
    curated_root, predictions_root = suite
    model = _model("DerivedTSV", "tsv")
    _install_model(monkeypatch, model)
    _write_ordered_inputs(predictions_root, model)
    missing = predictions_root / merge.MISSING_ROOT_NAME / model.name / "Oryzias_latipes.tsv"
    if malformation == "short":
        frame = pd.read_csv(missing, sep="\t").iloc[0:0]
        frame.to_csv(missing, sep="\t", index=False)
    elif malformation == "duplicate":
        matched = predictions_root / merge.MATCHED_ROOT_NAME / model.name / "Chromera_Velia.tsv"
        frame = pd.read_csv(matched, sep="\t")
        frame.loc[:, "label"] = "Index=0,SourceFile=Chromera_Velia"
        frame.to_csv(matched, sep="\t", index=False)
    else:
        frame = pd.read_csv(missing, sep="\t").rename(columns={"score": "confidence"})
        frame.to_csv(missing, sep="\t", index=False)

    with pytest.raises(ValueError):
        merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    assert not (predictions_root / model.name / merge.TARGET_CELL).exists()


def test_late_publication_failure_rolls_back_and_preserves_native_outputs(
    monkeypatch: pytest.MonkeyPatch,
    suite: tuple[Path, Path],
):
    curated_root, predictions_root = suite
    piprimenovo = _model("PiPrimeNovo", "tsv")
    first = _model("InstaNovo", "csv")
    refinenovo = _model("RefineNovo", "csv")
    second = _model("ContraNovo", "csv")
    models = (piprimenovo, first, refinenovo, second)
    monkeypatch.setattr(merge, "load_models", lambda _path: {model.name: model for model in models})
    _write_instanovo_inputs(predictions_root, first)
    _write_ordered_inputs(predictions_root, second)
    native_markers = []
    for model in (piprimenovo, refinenovo):
        native = predictions_root / model.name / merge.TARGET_CELL
        native.mkdir(parents=True)
        marker = native / "native.txt"
        marker.write_text(model.name)
        native_markers.append(marker)

    second_destination = predictions_root / second.name / merge.TARGET_CELL
    original_replace = Path.replace

    def fail_second_publication(path: Path, target: Path) -> Path:
        if Path(target) == second_destination:
            raise RuntimeError("injected late publication failure")
        return original_replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_second_publication)
    with pytest.raises(RuntimeError, match="injected late publication failure"):
        merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")

    assert not (predictions_root / first.name / merge.TARGET_CELL).exists()
    assert not second_destination.exists()
    assert [marker.read_text() for marker in native_markers] == ["PiPrimeNovo", "RefineNovo"]

    monkeypatch.setattr(Path, "replace", original_replace)
    audit = merge.merge_predictions(curated_root, predictions_root, curated_root / "models.yaml")
    assert set(audit["model"]) == {first.name, second.name}
    assert all((predictions_root / model.name / merge.TARGET_CELL).is_dir() for model in (first, second))
    assert [marker.read_text() for marker in native_markers] == ["PiPrimeNovo", "RefineNovo"]
