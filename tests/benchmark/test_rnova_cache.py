import json
from pathlib import Path

import pytest

from experiments.benchmark.rnova_cache import _output_value


def _mgf(path: Path, count: int = 2) -> Path:
    path.write_text(
        "".join(f"BEGIN IONS\nTITLE=scan={index}\nPEPMASS=500\n100 10\nEND IONS\n" for index in range(count))
    )
    return path


@pytest.fixture
def runtime(tmp_path: Path) -> Path:
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"runtime": "exact"}))
    return path


@pytest.fixture
def runner(tmp_path: Path) -> Path:
    path = tmp_path / "runner.sh"
    path.write_text("topk=3\nbatch_size=1\n")
    return path


def test_output_manifest_refuses_row_count_only_completion(tmp_path: Path, runtime: Path, runner: Path):
    source = _mgf(tmp_path / "source.mgf", count=2)
    output = tmp_path / "predictions.csv"
    output.write_text("title,sequence,score\n0,PEP,0.9\n")

    with pytest.raises(ValueError, match="row mismatch"):
        _output_value(source, output, runtime, runner, None, None)
