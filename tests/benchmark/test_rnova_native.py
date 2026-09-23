"""Exercise the real author sampler; its read-only runtime must be installed."""

import json
import types
from pathlib import Path

import numpy as np
import pytest

from experiments.benchmark.rnova_native import prepare_source


def _load(path: Path, name: str):
    module = types.ModuleType(name)
    # Execute source directly: loading the read-only author runtime must never
    # create or refresh its __pycache__ while other jobs use that tree.
    exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)  # noqa: S102
    return module


@pytest.fixture
def native_backgrounds(tmp_path):
    source = Path(__file__).resolve().parents[2] / "experiments/benchmark/envs/rnova/RNovA/src/null_background_ngram.py"
    if not source.is_file():
        pytest.skip("requires the read-only author RNoVA runtime")
    prepared = prepare_source(source, tmp_path / "prepared")
    return _load(source, "rnova_original_background"), _load(prepared, "rnova_repaired_background")


def _score(a, b):
    # Nonconstant, asymmetric score reveals changes in sequence or RNG selection.
    return float(np.dot(a, b[: len(a)]) + b[-1]), None


@pytest.mark.parametrize("longest", [14, 15])
def test_native_null_background_uses_only_supported_upper_pools(native_backgrounds, capsys, longest):
    original, repaired = native_backgrounds
    nodes = [np.arange(1, length + 1, dtype=np.float32) * (length + 1) for length in range(6, longest + 1)]
    settings = {"score_fn": _score, "min_ngram": 6, "max_ngram": 15, "target_per_L": 16, "random_state": 42}
    if longest == 14:
        with pytest.raises(RuntimeError, match="No n-grams available for k=15"):
            original.build_null_distribution(nodes, **settings)
    expected = original.build_null_distribution(nodes, **(settings | {"max_ngram": longest}))
    observed = repaired.build_null_distribution(nodes, **settings)
    assert observed["L_min"] == 6
    assert observed["L_max"] == longest
    for length in range(6, longest + 1):
        np.testing.assert_array_equal(observed["scores_per_L"][length], expected["scores_per_L"][length])
    records = [
        json.loads(line.removeprefix("RNOVA_NGRAM_EVIDENCE="))
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("RNOVA_NGRAM_EVIDENCE=")
    ]
    assert len(records) == 1
    evidence = records[0]
    assert evidence["requested"] == {"min_ngram": 6, "max_ngram": 15}
    assert evidence["effective"] == {"min_ngram": 6, "max_ngram": longest}
    assert evidence["pool_counts"]["14"] == (1 if longest == 14 else 3)
    assert evidence["pool_counts"]["15"] == (0 if longest == 14 else 1)
    # Sampling unchanged when the full 6..15 pool is present; when sparse,
    # scores are exactly the author's own supported-bound empirical bootstrap.
    assert observed["max_ngram"] == longest
