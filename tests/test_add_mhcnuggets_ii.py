"""Behavioral tests for fail-loud MHCnuggets class-II part publication."""

import importlib.util
import sys
import types
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "immunopeptidomics" / "hla_2" / "add_mhcnuggets_ii.py"
ALLELE = "DRB1*01:01"
PEPTIDES = ["ACDEFGHIK", "LMNPQRSTV"]


@pytest.fixture
def mhcnuggets_script(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """Import the isolated-environment script with a replaceable predictor stub."""
    mhcnuggets = types.ModuleType("mhcnuggets")
    source = types.ModuleType("mhcnuggets.src")
    predictor = types.ModuleType("mhcnuggets.src.predict")
    predictor.predict = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "mhcnuggets", mhcnuggets)
    monkeypatch.setitem(sys.modules, "mhcnuggets.src", source)
    monkeypatch.setitem(sys.modules, "mhcnuggets.src.predict", predictor)

    spec = importlib.util.spec_from_file_location("_test_add_mhcnuggets_ii", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_base(path: Path, peptides: list[str], allele: str = ALLELE) -> None:
    pd.DataFrame({"allele": [allele] * len(peptides), "peptide": peptides}).to_parquet(path, index=False)


def _install_csv_predictor(
    monkeypatch: pytest.MonkeyPatch,
    module: types.ModuleType,
    rows: list[dict[str, object]],
) -> None:
    def predict_to_csv(**kwargs: object) -> None:
        pd.DataFrame(rows).to_csv(Path(str(kwargs["output"])), index=False)

    monkeypatch.setattr(module, "predict", predict_to_csv)


def _part_path(out_dir: Path) -> Path:
    return out_dir / "mhcnuggets_ii_HLA-DRB10101.parquet"


def test_build_atomically_publishes_complete_positive_predictions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
) -> None:
    base = tmp_path / "base.parquet"
    out_dir = tmp_path / "parts"
    _write_base(base, PEPTIDES)
    _install_csv_predictor(
        monkeypatch,
        mhcnuggets_script,
        [{"peptide": PEPTIDES[1], "ic50": 250.0}, {"peptide": PEPTIDES[0], "ic50": 12.5}],
    )

    published = mhcnuggets_script.build(ALLELE, out_dir, base)

    assert published == _part_path(out_dir)
    result = pd.read_parquet(published)
    assert result.to_dict("records") == [
        {"peptide": PEPTIDES[0], "mhcnuggets_ic50": 12.5, "allele": ALLELE},
        {"peptide": PEPTIDES[1], "mhcnuggets_ic50": 250.0, "allele": ALLELE},
    ]


def test_build_propagates_predictor_failure_without_replacing_existing_part(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
) -> None:
    base = tmp_path / "base.parquet"
    out_dir = tmp_path / "parts"
    out_dir.mkdir()
    _write_base(base, PEPTIDES)
    previous = pd.DataFrame({"sentinel": ["previous-complete-part"]})
    previous.to_parquet(_part_path(out_dir), index=False)

    def fail_predictor(**_kwargs: object) -> None:
        raise RuntimeError("unsupported by predictor")

    monkeypatch.setattr(mhcnuggets_script, "predict", fail_predictor)
    with pytest.raises(RuntimeError, match="unsupported by predictor"):
        mhcnuggets_script.build(ALLELE, out_dir, base)

    pd.testing.assert_frame_equal(pd.read_parquet(_part_path(out_dir)), previous)


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        ([{"peptide": PEPTIDES[0], "ic50": 12.5}], "coverage mismatch"),
        (
            [
                {"peptide": PEPTIDES[0], "ic50": 12.5},
                {"peptide": PEPTIDES[1], "ic50": 250.0},
                {"peptide": "AAAAAAAAA", "ic50": 50.0},
            ],
            "coverage mismatch",
        ),
        (
            [{"peptide": PEPTIDES[0], "ic50": 12.5}, {"peptide": PEPTIDES[0], "ic50": 250.0}],
            "duplicate peptides",
        ),
    ],
)
def test_build_rejects_inexact_peptide_coverage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
    rows: list[dict[str, object]],
    error: str,
) -> None:
    base = tmp_path / "base.parquet"
    out_dir = tmp_path / "parts"
    _write_base(base, PEPTIDES)
    _install_csv_predictor(monkeypatch, mhcnuggets_script, rows)

    with pytest.raises(ValueError, match=error):
        mhcnuggets_script.build(ALLELE, out_dir, base)

    assert not _part_path(out_dir).exists()


@pytest.mark.parametrize("bad_ic50", [float("nan"), float("inf"), 0.0, -1.0])
def test_build_rejects_nonfinite_or_nonpositive_ic50(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
    bad_ic50: float,
) -> None:
    base = tmp_path / "base.parquet"
    out_dir = tmp_path / "parts"
    _write_base(base, PEPTIDES)
    _install_csv_predictor(
        monkeypatch,
        mhcnuggets_script,
        [{"peptide": PEPTIDES[0], "ic50": bad_ic50}, {"peptide": PEPTIDES[1], "ic50": 250.0}],
    )

    with pytest.raises(ValueError, match="non-finite or non-positive ic50"):
        mhcnuggets_script.build(ALLELE, out_dir, base)

    assert not _part_path(out_dir).exists()


def test_build_rejects_missing_predictor_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
) -> None:
    base = tmp_path / "base.parquet"
    out_dir = tmp_path / "parts"
    _write_base(base, PEPTIDES)
    _install_csv_predictor(monkeypatch, mhcnuggets_script, [{"peptide": peptide} for peptide in PEPTIDES])

    with pytest.raises(ValueError, match="lacks required columns.*ic50"):
        mhcnuggets_script.build(ALLELE, out_dir, base)

    assert not _part_path(out_dir).exists()


def test_build_rejects_unregistered_allele_before_prediction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
) -> None:
    base = tmp_path / "base.parquet"
    _write_base(base, PEPTIDES, allele="DRB1*99:99")
    called = False

    def record_call(**_kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(mhcnuggets_script, "predict", record_call)
    with pytest.raises(ValueError, match="not registered"):
        mhcnuggets_script.build("DRB1*99:99", tmp_path / "parts", base)

    assert not called


def test_build_rejects_empty_supported_peptide_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mhcnuggets_script: types.ModuleType,
) -> None:
    base = tmp_path / "base.parquet"
    _write_base(base, ["SHORT", "PEPTIDE-INVALID"])
    called = False

    def record_call(**_kwargs: object) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(mhcnuggets_script, "predict", record_call)
    with pytest.raises(ValueError, match="no supported peptides"):
        mhcnuggets_script.build(ALLELE, tmp_path / "parts", base)

    assert not called
