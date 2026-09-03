"""Tests for the CV-plot cache-invalidation helpers (experiments/immunopeptidomics/hla_1/plot_cv.py)."""

import json
import os
import sys
from pathlib import Path

import pytest

# plot_cv reads the IFN-gamma `.h5ad` container, so importing it needs anndata -- which is
# deliberately confined to the optional `hla` extra rather than dev. Without the skip the
# module raises at collection and takes the whole run down with it, which is how CI failed
# on a dependency no test on that machine could have had.
pytest.importorskip("anndata", reason="requires the optional `hla` extra")

_EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments" / "immunopeptidomics"
for _dir in (_EXPERIMENTS / "shared", _EXPERIMENTS / "hla_1"):
    sys.path.insert(0, str(_dir))

import plot_cv  # noqa: E402


def test_inputs_signature_path_and_mtime(tmp_path: Path) -> None:
    """The signature carries the resolved path and nanosecond mtime, and changes with mtime."""
    f = tmp_path / "report.parquet"
    f.write_text("x")
    os.utime(f, ns=(1_000_000_000, 1_000_000_000))
    sig1 = plot_cv._inputs_signature({"report": f})
    assert sig1["report"] == [str(f.resolve()), 1_000_000_000]

    os.utime(f, ns=(2_000_000_000, 2_000_000_000))
    sig2 = plot_cv._inputs_signature({"report": f})
    assert sig1 != sig2
    assert sig2["report"][1] == 2_000_000_000


def test_cache_is_valid_happy_path(tmp_path: Path) -> None:
    """Valid when every cache file exists and the stored signature matches."""
    inp = tmp_path / "in.parquet"
    inp.write_text("data")
    cache_a = tmp_path / "a.tsv"
    cache_a.write_text("1")
    cache_b = tmp_path / "b.tsv"
    cache_b.write_text("2")
    meta = tmp_path / "meta.json"
    signature = plot_cv._inputs_signature({"in": inp})
    meta.write_text(json.dumps(signature))

    assert plot_cv._cache_is_valid(meta, [cache_a, cache_b], signature) is True


def test_cache_is_valid_missing_or_corrupt(tmp_path: Path) -> None:
    """Invalid when meta is missing/corrupt or any cache file is absent."""
    inp = tmp_path / "in.parquet"
    inp.write_text("data")
    cache_a = tmp_path / "a.tsv"
    cache_a.write_text("1")
    meta = tmp_path / "meta.json"
    signature = plot_cv._inputs_signature({"in": inp})
    meta.write_text(json.dumps(signature))

    assert plot_cv._cache_is_valid(tmp_path / "absent.json", [cache_a], signature) is False
    assert plot_cv._cache_is_valid(meta, [cache_a, tmp_path / "absent.tsv"], signature) is False
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not valid json")
    assert plot_cv._cache_is_valid(corrupt, [cache_a], signature) is False


def test_cache_is_valid_invalidates_on_mtime_change(tmp_path: Path) -> None:
    """A changed input mtime makes the previously stored signature stale."""
    inp = tmp_path / "in.parquet"
    inp.write_text("data")
    os.utime(inp, ns=(1_000_000_000, 1_000_000_000))
    cache_a = tmp_path / "a.tsv"
    cache_a.write_text("1")
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps(plot_cv._inputs_signature({"in": inp})))

    os.utime(inp, ns=(5_000_000_000, 5_000_000_000))
    new_signature = plot_cv._inputs_signature({"in": inp})
    assert plot_cv._cache_is_valid(meta, [cache_a], new_signature) is False
