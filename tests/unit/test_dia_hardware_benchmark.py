import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from scripts.dia_search import benchmark_hardware
from scripts.dia_search.benchmark_hardware import (
    assert_allocation_matches,
    cpu_efficiency,
    select_spread_files,
)


@pytest.fixture
def stub_dataset(monkeypatch):
    """Stand in for Hydra composition and the curated DIA file list."""
    monkeypatch.setattr(benchmark_hardware, "_compose_config", lambda *args, **kwargs: None)
    monkeypatch.setattr(benchmark_hardware, "read_dia_files", lambda config: [Path(f"{i}.raw") for i in range(236)])


@pytest.fixture
def sized_files(tmp_path: Path) -> list[Path]:
    files = []
    for index, size in enumerate((10, 50, 20, 40, 30)):
        path = tmp_path / f"run_{index}.raw"
        path.write_bytes(b"0" * size)
        files.append(path)
    return files


def _record(
    arm: str,
    cores: int,
    wall: float,
    rss: float = 20.0,
    report: str = "r.parquet",
    raw_file_count: int = 236,
) -> dict:
    return {
        "arm": arm,
        "dataset": "humanp1",
        "raw_file_count": raw_file_count,
        "physical_cores": cores,
        "diann_threads": cores * 2,
        "search_wall_seconds": wall,
        "peak_rss_gib": rss,
        "cpu_core_seconds": wall * cores * 0.9,
        "cpu_efficiency": 0.9,
        "temp_peak_gib": 1.0,
        "completed": 1,
        "report": report,
    }


def test_select_spread_files_spans_the_size_distribution(sized_files: list[Path]) -> None:
    selected = select_spread_files(sized_files, 3)

    assert [path.stat().st_size for path in selected] == [10, 30, 50]


def test_select_spread_files_is_deterministic(sized_files: list[Path]) -> None:
    assert select_spread_files(sized_files, 4) == select_spread_files(list(reversed(sized_files)), 4)


def test_select_spread_files_takes_the_median_for_a_single_file(sized_files: list[Path]) -> None:
    assert select_spread_files(sized_files, 1)[0].stat().st_size == 30


def test_select_spread_files_refuses_more_files_than_available(sized_files: list[Path]) -> None:
    with pytest.raises(ValueError, match="only 5 distinct inputs"):
        select_spread_files(sized_files, 6)


def test_assert_allocation_matches_rejects_a_mislabelled_arm(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "16")

    with pytest.raises(RuntimeError, match="claims 64 cores but SLURM allocated 16"):
        assert_allocation_matches(64)


def test_assert_allocation_matches_accepts_the_granted_allocation(monkeypatch) -> None:
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "64")

    assert_allocation_matches(64)


def test_assert_allocation_matches_is_inert_outside_slurm(monkeypatch) -> None:
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)

    assert_allocation_matches(64)


def test_cpu_efficiency_detects_an_underused_allocation() -> None:
    assert cpu_efficiency(core_seconds=6400.0, wall_seconds=100.0, logical_cpus=128) == 0.5
    assert cpu_efficiency(core_seconds=12800.0, wall_seconds=100.0, logical_cpus=128) == 1.0


def test_cpu_efficiency_stays_a_fraction_on_a_hyperthreaded_node() -> None:
    """rusage counts both hyperthread siblings, so a core-count denominator exceeds 1.0."""
    assert cpu_efficiency(core_seconds=200485.0, wall_seconds=8461.0, logical_cpus=32) < 1.0


def test_run_records_the_allocation_and_a_fractional_efficiency(tmp_path, monkeypatch) -> None:
    """A 64-core arm binds 128 threads; efficiency must divide by threads, not cores."""
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "64")
    monkeypatch.setattr(benchmark_hardware.os, "sched_getaffinity", lambda pid: set(range(128)), raising=False)
    monkeypatch.setattr(benchmark_hardware, "_compose_config", lambda *a, **k: None)
    monkeypatch.setattr(benchmark_hardware, "read_dia_files", lambda config: [Path(f"{i}.raw") for i in range(236)])
    monkeypatch.setattr(benchmark_hardware, "select_spread_files", lambda files, count: files[:count])
    monkeypatch.setattr(benchmark_hardware, "validate_dotnet_runtime", lambda config: None)
    monkeypatch.setattr(benchmark_hardware, "_prepare_arm_output", lambda output_dir, artifact_root: None)
    monkeypatch.setattr(benchmark_hardware, "build_diann_command", lambda config, raw, temp: ["diann"])
    monkeypatch.setattr(benchmark_hardware, "_prepare_search_directory", lambda command: Path("report.parquet"))
    monkeypatch.setattr(benchmark_hardware, "diann_environment", lambda config: {})
    monkeypatch.setattr(benchmark_hardware, "_recursive_bytes", lambda path: 0)
    monkeypatch.setattr(benchmark_hardware, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(benchmark_hardware, "_git_provenance", lambda: {"commit": "abc", "dirty": False})
    monkeypatch.setattr(
        benchmark_hardware,
        "_execute_command",
        lambda command, environment: benchmark_hardware._Execution(
            peak_rss_kb=20 * 1048576, user_seconds=6000.0, system_seconds=400.0
        ),
    )
    output = tmp_path / "64c.json"

    benchmark_hardware.run(
        dataset="humanp1",
        artifact_root=tmp_path / "artifacts",
        output_root=tmp_path / "scratch",
        cores=64,
        raw_file_count=8,
        replicate=0,
        output=output,
        dotnet_root=None,
    )

    record = json.loads(output.read_text())
    assert record["arm"] == "64c-128t"
    assert record["physical_cores"] == 64
    assert record["diann_threads"] == 128
    assert record["raw_file_count"] == 8
    assert record["cpu_core_seconds"] == 6400.0
    wall = record["search_wall_seconds"]
    assert record["cpu_efficiency"] == pytest.approx(6400.0 / (wall * 128))
    assert record["cpu_efficiency"] != pytest.approx(6400.0 / (wall * 64))


def test_decide_prefers_the_smallest_arm_within_the_threshold() -> None:
    decision = benchmark_hardware._decide(
        [
            _record("16c-32t", 16, wall=418.0),
            _record("32c-64t", 32, wall=400.0),
            _record("64c-128t", 64, wall=380.0),
        ],
        dataset_file_count=236,
    )

    assert decision["chosen_arm"] == "16c-32t"
    assert decision["production_cpus_per_task"] == 16
    assert decision["production_diann_threads"] == 32


def test_decide_rejects_an_arm_outside_the_threshold() -> None:
    decision = benchmark_hardware._decide(
        [
            _record("16c-32t", 16, wall=419.0),
            _record("64c-128t", 64, wall=380.0),
        ],
        dataset_file_count=236,
    )

    assert decision["chosen_arm"] == "64c-128t"


def test_decide_sizes_production_from_the_chosen_arm() -> None:
    decision = benchmark_hardware._decide(
        [_record("64c-128t", 64, wall=3600.0, rss=100.0)],
        dataset_file_count=236,
    )

    assert decision["sized_from_full_run"] is True
    assert decision["production_mem_gb"] == 125
    assert decision["production_timeout_min"] == 90


def test_decide_refuses_to_size_production_from_a_subset() -> None:
    """A subset never reaches the cross-run MBR phase, so its peak RSS under-sizes memory."""
    decision = benchmark_hardware._decide(
        [_record("64c-128t", 64, wall=3600.0, rss=100.0, raw_file_count=8)],
        dataset_file_count=236,
    )

    assert decision["sized_from_full_run"] is False
    assert decision["production_mem_gb"] is None
    assert decision["production_timeout_min"] is None
    assert decision["chosen_arm"] == "64c-128t"


def test_decide_takes_the_worst_replicate_for_sizing() -> None:
    decision = benchmark_hardware._decide(
        [
            _record("64c-128t", 64, wall=3600.0, rss=100.0),
            _record("64c-128t", 64, wall=3000.0, rss=160.0),
        ],
        dataset_file_count=236,
    )

    assert decision["arms"][0]["replicates"] == 2
    assert decision["arms"][0]["search_wall_seconds"] == 3000.0
    assert decision["production_mem_gb"] == 200


def test_summarize_reports_identical_outputs(tmp_path: Path, monkeypatch, stub_dataset) -> None:
    monkeypatch.setattr(benchmark_hardware, "assert_exact_table", lambda first, second: None)
    for index, record in enumerate((_record("16c-32t", 16, 418.0), _record("64c-128t", 64, 380.0))):
        (tmp_path / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")

    result = CliRunner().invoke(benchmark_hardware.app, ["summarize", "--root", str(tmp_path)])

    assert result.exit_code == 0
    report = json.loads(result.stdout)
    assert report["outputs_identical"] == 1
    assert report["completed"] == 1
    assert report["chosen_arm"] == "16c-32t"


def test_summarize_flags_diverging_outputs(tmp_path: Path, monkeypatch, stub_dataset) -> None:
    def diverge(first: Path, second: Path) -> None:
        raise AssertionError("tables differ")

    monkeypatch.setattr(benchmark_hardware, "assert_exact_table", diverge)
    for index, record in enumerate((_record("16c-32t", 16, 418.0), _record("64c-128t", 64, 380.0))):
        (tmp_path / f"{index}.json").write_text(json.dumps(record), encoding="utf-8")

    result = CliRunner().invoke(benchmark_hardware.app, ["summarize", "--root", str(tmp_path)])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["outputs_identical"] == 0


def test_summarize_refuses_an_empty_root(tmp_path: Path, stub_dataset) -> None:
    result = CliRunner().invoke(benchmark_hardware.app, ["summarize", "--root", str(tmp_path)])

    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)
