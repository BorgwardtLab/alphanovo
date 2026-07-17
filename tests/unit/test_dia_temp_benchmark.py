import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from alphanovo.cli import dia_search as dia_search_core
from scripts.dia_search import benchmark_temp
from scripts.dia_search.benchmark_temp import (
    paired_improvements,
    scratch_qualifies,
    select_percentile_files,
)


@pytest.fixture(autouse=True)
def _valid_dotnet_runtime(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dia_search_core.os, "sched_getaffinity", lambda pid: set(range(16)), raising=False)
    temp_root = tmp_path / "dotnet-temp"
    temp_root.mkdir()
    monkeypatch.setenv("TMPDIR", str(temp_root))
    monkeypatch.setattr(
        benchmark_temp,
        "validate_dotnet_runtime",
        lambda _config: Path("/usr/bin/dotnet"),
    )


def _records(
    persistent_seconds: tuple[float, float, float],
    scratch_seconds: tuple[float, float, float],
) -> list[dict[str, object]]:
    records = []
    for name, persistent, scratch in zip(
        ("a", "b", "c"),
        persistent_seconds,
        scratch_seconds,
        strict=True,
    ):
        records.extend(
            (
                {
                    "input": name,
                    "arm": "persistent",
                    "elapsed_seconds": persistent,
                    "outputs_identical": True,
                },
                {
                    "input": name,
                    "arm": "scratch",
                    "elapsed_seconds": scratch,
                    "outputs_identical": True,
                },
            )
        )
    return records


def _config(raw_list: Path, output_dir: Path, diann_exe: Path):
    return OmegaConf.create(
        {
            "paths": {
                "dia_files": str(raw_list),
                "output_dir": str(output_dir),
            },
            "tools": {
                "diann_exe": str(diann_exe),
                "dotnet_root": None,
            },
            "workflow": {
                "stages": {
                    "search": {
                        "launcher": {
                            "cpus_per_task": 1,
                        }
                    }
                }
            },
            "speclib": {
                "mode": "hla",
                "min_len": 8,
                "max_len": 14,
                "charge_min": 1,
                "charge_max": 3,
                "missed_cleavages": 1,
                "max_var_mods": 0,
                "var_mods": [],
            },
            "diann": {
                "mass_acc": 0,
                "mass_acc_ms1": 0,
                "scan_window": 0,
                "reanalyse": True,
                "gen_lib": True,
                "use_quant": False,
                "min_pep_len": 8,
                "max_pep_len": 14,
                "min_pr_mz": 300,
                "max_pr_mz": 1800,
                "min_fr_mz": 200,
                "max_fr_mz": 1800,
                "min_pr_charge": 1,
                "max_pr_charge": 4,
                "full_unimod": False,
            },
        }
    )


def _assert_dotnet_environment(environment: dict[str, str], tmp_path: Path) -> None:
    expected_cli_home = tmp_path / "dotnet-temp" / f"alphanovo-dotnet-{os.getuid()}"
    assert environment["DOTNET_CLI_HOME"] == str(expected_cli_home)
    assert environment["DOTNET_SKIP_FIRST_TIME_EXPERIENCE"] == "1"
    assert environment["DOTNET_NOLOGO"] == "1"
    assert environment["DOTNET_CLI_TELEMETRY_OPTOUT"] == "1"


def test_select_percentile_files_uses_size_quartiles(tmp_path: Path) -> None:
    files = []
    for index, size in enumerate((10, 20, 30, 40, 50, 60, 70, 80, 90)):
        path = tmp_path / f"{index}.raw"
        path.write_bytes(b"x" * size)
        files.append(path)

    assert [path.stat().st_size for path in select_percentile_files(files)] == [30, 50, 70]


def test_select_percentile_files_rejects_fewer_than_three_distinct_inputs(tmp_path: Path) -> None:
    first = tmp_path / "first.raw"
    second = tmp_path / "second.raw"
    first.touch()
    second.touch()

    with pytest.raises(ValueError, match="three distinct"):
        select_percentile_files([first, second, first])


def test_paired_improvements_pairs_exact_input_paths() -> None:
    records = _records((100.0, 200.0, 300.0), (89.0, 180.0, 273.0))

    assert paired_improvements(records) == pytest.approx([0.11, 0.10, 0.09])


@pytest.mark.parametrize(
    ("records", "message"),
    [
        (
            [
                {
                    "input": "a",
                    "arm": "persistent",
                    "elapsed_seconds": 100.0,
                    "outputs_identical": True,
                }
            ],
            "both persistent and scratch",
        ),
        (
            [
                {
                    "input": "a",
                    "arm": "persistent",
                    "elapsed_seconds": 100.0,
                    "outputs_identical": True,
                },
                {
                    "input": "a",
                    "arm": "persistent",
                    "elapsed_seconds": 99.0,
                    "outputs_identical": True,
                },
                {
                    "input": "a",
                    "arm": "scratch",
                    "elapsed_seconds": 90.0,
                    "outputs_identical": True,
                },
            ],
            "Duplicate",
        ),
    ],
)
def test_paired_improvements_rejects_invalid_pairs(
    records: list[dict[str, object]],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        paired_improvements(records)


def test_scratch_qualifies_at_ten_percent_median() -> None:
    records = _records((100.0, 200.0, 300.0), (89.0, 180.0, 273.0))

    assert scratch_qualifies(records)


def test_scratch_does_not_qualify_at_9_99_percent_median() -> None:
    records = _records((100.0, 100.0, 100.0), (90.0, 90.01, 90.02))

    assert not scratch_qualifies(records)


def test_scratch_does_not_qualify_when_any_output_mismatches() -> None:
    records = _records((100.0, 200.0, 300.0), (89.0, 180.0, 273.0))
    records[-1]["outputs_identical"] = False

    assert not scratch_qualifies(records)


def test_compose_config_applies_optional_dotnet_root(tmp_path: Path) -> None:
    dotnet_root = tmp_path / "dotnet"

    config = benchmark_temp._compose_config("humanp1", tmp_path / "output", dotnet_root)

    assert config.tools.dotnet_root == str(dotnet_root)


def test_run_preflights_dotnet_before_creating_invocation_directories(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "extended.fasta").touch()
    (artifact_root / "speclib.tsv").touch()
    raw_files = []
    for name in ("a", "b", "c"):
        raw_file = tmp_path / f"{name}.raw"
        raw_file.touch()
        raw_files.append(raw_file)
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(
        "name,path\n" + "".join(f"{path.stem},{path}\n" for path in raw_files),
        encoding="utf-8",
    )
    diann_exe = tmp_path / "diann"
    diann_exe.touch()
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    persistent_root.mkdir()
    scratch_root.mkdir()
    dotnet_root = tmp_path / "dotnet"
    output = tmp_path / "benchmark.json"

    def fake_compose(_dataset, output_dir, configured_dotnet_root=None):
        config = _config(raw_list, output_dir, diann_exe)
        config.tools.dotnet_root = configured_dotnet_root
        return config

    monkeypatch.setattr(benchmark_temp, "_compose_config", fake_compose)
    monkeypatch.setattr(
        benchmark_temp,
        "validate_dotnet_runtime",
        lambda _config: (_ for _ in ()).throw(RuntimeError("invalid .NET runtime")),
    )

    with pytest.raises(RuntimeError, match=r"invalid \.NET runtime"):
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=0,
            output=output,
            dotnet_root=dotnet_root,
        )

    assert list(persistent_root.iterdir()) == []
    assert list(scratch_root.iterdir()) == []


def test_run_counterbalances_arms_and_cleans_only_unique_scratch_child(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "extended.fasta").write_text(">protein\nPEPTIDE\n", encoding="utf-8")
    (artifact_root / "speclib.tsv").write_text("library\n", encoding="utf-8")
    diann_exe = tmp_path / "diann"
    diann_exe.write_bytes(b"diann")
    raw_files = []
    for index, size in enumerate((10, 20, 30)):
        raw_file = tmp_path / f"{index}.raw"
        raw_file.write_bytes(b"x" * size)
        raw_files.append(raw_file)
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(
        "name,path\n" + "".join(f"{path.stem},{path}\n" for path in raw_files),
        encoding="utf-8",
    )
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    persistent_root.mkdir()
    scratch_root.mkdir()
    scratch_sentinel = scratch_root / "pre-existing"
    scratch_sentinel.mkdir()
    output = tmp_path / "benchmark.json"

    monkeypatch.setattr(
        benchmark_temp,
        "_compose_config",
        lambda _dataset, output_dir, _dotnet_root=None: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: {"commit": "abc123", "dirty": False},
    )
    commands = []

    def fake_execute(command, environment):
        commands.append(command)
        _assert_dotnet_environment(environment, tmp_path)
        report = Path(command[command.index("--out") + 1]).with_suffix(".parquet")
        assert report.parent.is_dir()
        pd.DataFrame({"value": [1]}).to_parquet(report)
        return SimpleNamespace(peak_rss_kb=100 + len(commands))

    monkeypatch.setattr(benchmark_temp, "_execute_command", fake_execute)

    benchmark_temp.run(
        dataset="humanp1_ifng",
        artifact_root=artifact_root,
        persistent_root=persistent_root,
        scratch_root=scratch_root,
        minimum_free_gb=0,
        output=output,
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert [(record["input"], record["arm"]) for record in report["records"]] == [
        (str(raw_files[0]), "persistent"),
        (str(raw_files[0]), "scratch"),
        (str(raw_files[1]), "scratch"),
        (str(raw_files[1]), "persistent"),
        (str(raw_files[2]), "persistent"),
        (str(raw_files[2]), "scratch"),
    ]
    assert len(commands) == 6
    assert [command[command.index("--f") + 1] for command in commands] == [
        str(raw_files[0]),
        str(raw_files[0]),
        str(raw_files[1]),
        str(raw_files[1]),
        str(raw_files[2]),
        str(raw_files[2]),
    ]
    assert all(record["outputs_identical"] is True for record in report["records"])
    assert all(record["command"] == command for record, command in zip(report["records"], commands, strict=True))
    assert [record["peak_rss_kb"] for record in report["records"]] == [101, 102, 103, 104, 105, 106]
    assert report["sha256"]["diann"] == benchmark_temp._sha256(diann_exe)
    assert report["sha256"]["fasta"] == benchmark_temp._sha256(artifact_root / "extended.fasta")
    assert report["sha256"]["library"] == benchmark_temp._sha256(artifact_root / "speclib.tsv")
    assert scratch_sentinel.is_dir()
    assert list(scratch_root.iterdir()) == [scratch_sentinel]
    invocation_roots = list(persistent_root.iterdir())
    assert len(invocation_roots) == 1
    arm_output_dirs = sorted((invocation_roots[0] / "outputs").iterdir())
    assert len(arm_output_dirs) == 6
    assert all((arm_dir / "extended.fasta").is_symlink() for arm_dir in arm_output_dirs)
    assert all((arm_dir / "speclib.tsv").is_symlink() for arm_dir in arm_output_dirs)
    assert not any(path.name in {"extended.fasta", "speclib.tsv"} for path in scratch_root.rglob("*"))


def test_run_refuses_existing_output_before_creating_benchmark_directories(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifacts"
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    artifact_root.mkdir()
    persistent_root.mkdir()
    scratch_root.mkdir()
    output = tmp_path / "benchmark.json"
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Benchmark output already exists"):
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=0,
            output=output,
        )

    assert list(persistent_root.iterdir()) == []
    assert list(scratch_root.iterdir()) == []


def test_run_rejects_insufficient_scratch_before_creating_benchmark_directories(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    artifact_root.mkdir()
    persistent_root.mkdir()
    scratch_root.mkdir()
    output = tmp_path / "benchmark.json"
    usage = shutil.disk_usage(scratch_root)
    monkeypatch.setattr(
        benchmark_temp.shutil,
        "disk_usage",
        lambda _path: usage._replace(free=0),
    )

    with pytest.raises(RuntimeError, match="Insufficient scratch capacity"):
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=1,
            output=output,
        )

    assert list(persistent_root.iterdir()) == []
    assert list(scratch_root.iterdir()) == []


def test_run_cleans_unique_scratch_child_after_execution_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "extended.fasta").touch()
    (artifact_root / "speclib.tsv").touch()
    raw_file = tmp_path / "input.raw"
    raw_file.touch()
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(
        f"name,path\na,{raw_file}\nb,{raw_file.with_name('b.raw')}\nc,{raw_file.with_name('c.raw')}\n",
        encoding="utf-8",
    )
    raw_file.with_name("b.raw").touch()
    raw_file.with_name("c.raw").touch()
    diann_exe = tmp_path / "diann"
    diann_exe.touch()
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    persistent_root.mkdir()
    scratch_root.mkdir()
    sentinel = scratch_root / "pre-existing"
    sentinel.mkdir()
    monkeypatch.setattr(
        benchmark_temp,
        "_compose_config",
        lambda _dataset, output_dir, _dotnet_root=None: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: {"commit": "abc123", "dirty": False},
    )
    error = subprocess.CalledProcessError(9, [str(diann_exe)])
    monkeypatch.setattr(
        benchmark_temp,
        "_execute_command",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(error),
    )

    with pytest.raises(subprocess.CalledProcessError) as raised:
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=0,
            output=tmp_path / "benchmark.json",
        )

    assert raised.value is error
    assert list(scratch_root.iterdir()) == [sentinel]


def test_run_arm_creates_search_directory_before_execution(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "extended.fasta").touch()
    (artifact_root / "speclib.tsv").touch()
    raw_file = tmp_path / "input.raw"
    raw_file.touch()
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(f"name,path\ninput,{raw_file}\n", encoding="utf-8")
    diann_exe = tmp_path / "diann"
    diann_exe.touch()
    output_dir = tmp_path / "output"
    temp_dir = tmp_path / "temp"
    context = benchmark_temp._ArmContext(
        dataset="humanp1_ifng",
        raw_file=raw_file,
        artifact_root=artifact_root,
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_compose_config",
        lambda _dataset, arm_output, _dotnet_root=None: _config(raw_list, arm_output, diann_exe),
    )

    def assert_search_directory(command, _environment):
        report = Path(command[command.index("--out") + 1]).with_suffix(".parquet")
        assert report.parent.is_dir()
        pd.DataFrame({"value": [1]}).to_parquet(report)
        return SimpleNamespace(peak_rss_kb=512)

    monkeypatch.setattr(
        benchmark_temp,
        "_execute_command",
        assert_search_directory,
    )

    record = benchmark_temp._run_arm(
        context=context,
        arm="persistent",
        output_dir=output_dir,
        temp_dir=temp_dir,
    )

    assert record["peak_rss_kb"] == 512


def test_prepare_search_directory_refuses_existing_directory(tmp_path: Path) -> None:
    search_dir = tmp_path / "search"
    search_dir.mkdir()
    command = ["diann", "--out", str(search_dir / "report.tsv")]

    with pytest.raises(FileExistsError, match="search directory already exists"):
        benchmark_temp._prepare_search_directory(command)


def test_execute_command_records_each_child_peak_rss(monkeypatch) -> None:
    pids = iter((101, 102))

    class FakeProcess:
        def __init__(self, command, env):
            self.args = command
            self.env = env
            self.pid = next(pids)
            self.returncode = None

    usages = {
        101: SimpleNamespace(ru_maxrss=8192),
        102: SimpleNamespace(ru_maxrss=1024),
    }
    processes = []

    def fake_popen(command, env):
        process = FakeProcess(command, env)
        processes.append(process)
        return process

    monkeypatch.setattr(benchmark_temp.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        benchmark_temp.os,
        "wait4",
        lambda pid, _options: (pid, 0, usages[pid]),
        raising=False,
    )

    first = benchmark_temp._execute_command(["first"], {"PATH": "/bin"})
    second = benchmark_temp._execute_command(["second"], {"PATH": "/bin"})

    assert [first.peak_rss_kb, second.peak_rss_kb] == [8192, 1024]
    assert [process.returncode for process in processes] == [0, 0]


def test_execute_command_raises_for_nonzero_child_status(monkeypatch) -> None:
    process = SimpleNamespace(pid=101, returncode=None)
    monkeypatch.setattr(
        benchmark_temp.subprocess,
        "Popen",
        lambda _command, env: process,
    )
    monkeypatch.setattr(
        benchmark_temp.os,
        "wait4",
        lambda _pid, _options: (101, 7 << 8, SimpleNamespace(ru_maxrss=512)),
        raising=False,
    )

    with pytest.raises(subprocess.CalledProcessError) as raised:
        benchmark_temp._execute_command(["diann"], {"PATH": "/bin"})

    assert raised.value.returncode == 7
    assert raised.value.cmd == ["diann"]
    assert process.returncode == 7


def test_execute_command_kills_and_reaps_child_before_reraising_interrupt(
    monkeypatch,
) -> None:
    events = []
    interruption = KeyboardInterrupt()

    class FakeProcess:
        pid = 101
        returncode = None

        def kill(self):
            events.append("kill")

    process = FakeProcess()
    wait_results = iter(
        (
            interruption,
            InterruptedError(),
            (101, 9, SimpleNamespace(ru_maxrss=512)),
        )
    )

    def fake_wait4(_pid, _options):
        events.append("wait")
        result = next(wait_results)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(
        benchmark_temp.subprocess,
        "Popen",
        lambda _command, env: process,
    )
    monkeypatch.setattr(benchmark_temp.os, "wait4", fake_wait4)

    with pytest.raises(KeyboardInterrupt) as raised:
        benchmark_temp._execute_command(["diann"], {"PATH": "/bin"})

    assert raised.value is interruption
    assert events == ["wait", "kill", "wait", "wait"]
    assert process.returncode == -9


def test_execute_command_retries_interrupted_wait_without_killing(monkeypatch) -> None:
    events = []

    class FakeProcess:
        pid = 101
        returncode = None

        def kill(self):
            events.append("kill")

    process = FakeProcess()
    wait_results = iter(
        (
            InterruptedError(),
            (101, 0, SimpleNamespace(ru_maxrss=256)),
        )
    )

    def fake_wait4(_pid, _options):
        events.append("wait")
        result = next(wait_results)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(
        benchmark_temp.subprocess,
        "Popen",
        lambda _command, env: process,
    )
    monkeypatch.setattr(benchmark_temp.os, "wait4", fake_wait4)

    execution = benchmark_temp._execute_command(["diann"], {"PATH": "/bin"})

    assert execution.peak_rss_kb == 256
    assert events == ["wait", "wait"]
    assert process.returncode == 0


def test_run_reaps_interrupted_child_before_scratch_cleanup(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / "extended.fasta").touch()
    (artifact_root / "speclib.tsv").touch()
    raw_files = []
    for name in ("a", "b", "c"):
        raw_file = tmp_path / f"{name}.raw"
        raw_file.touch()
        raw_files.append(raw_file)
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(
        "name,path\n" + "".join(f"{path.stem},{path}\n" for path in raw_files),
        encoding="utf-8",
    )
    diann_exe = tmp_path / "diann"
    diann_exe.touch()
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    persistent_root.mkdir()
    scratch_root.mkdir()
    sentinel = scratch_root / "pre-existing"
    sentinel.mkdir()
    events = []
    interruption = KeyboardInterrupt()

    class FakeProcess:
        pid = 101
        returncode = None

        def kill(self):
            events.append("kill")

    process = FakeProcess()
    wait_results = iter(
        (
            interruption,
            (101, 9, SimpleNamespace(ru_maxrss=512)),
        )
    )

    def fake_wait4(_pid, _options):
        result = next(wait_results)
        if isinstance(result, BaseException):
            events.append("wait-interrupted")
            raise result
        events.append("reap")
        return result

    real_rmtree = shutil.rmtree

    def tracked_rmtree(path):
        assert process.returncode == -9
        events.append("cleanup")
        real_rmtree(path)

    monkeypatch.setattr(
        benchmark_temp,
        "_compose_config",
        lambda _dataset, output_dir, _dotnet_root=None: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: {"commit": "abc123", "dirty": False},
    )
    monkeypatch.setattr(
        benchmark_temp.subprocess,
        "Popen",
        lambda _command, env: process,
    )
    monkeypatch.setattr(benchmark_temp.os, "wait4", fake_wait4)
    monkeypatch.setattr(benchmark_temp.shutil, "rmtree", tracked_rmtree)

    with pytest.raises(KeyboardInterrupt) as raised:
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=0,
            output=tmp_path / "benchmark.json",
        )

    assert raised.value is interruption
    assert events == ["wait-interrupted", "kill", "reap", "cleanup"]
    assert list(scratch_root.iterdir()) == [sentinel]


def test_run_captures_immutable_provenance_before_execution(
    monkeypatch,
    tmp_path: Path,
) -> None:
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    fasta = artifact_root / "extended.fasta"
    library = artifact_root / "speclib.tsv"
    fasta.write_bytes(b"fasta-before")
    library.write_bytes(b"library-before")
    diann_exe = tmp_path / "diann"
    diann_exe.write_bytes(b"diann-before")
    raw_files = []
    for index in range(3):
        raw_file = tmp_path / f"{index}.raw"
        raw_file.write_bytes(f"raw-before-{index}".encode())
        raw_files.append(raw_file)
    raw_list = tmp_path / "raw.csv"
    raw_list.write_text(
        "name,path\n" + "".join(f"{path.stem},{path}\n" for path in raw_files),
        encoding="utf-8",
    )
    persistent_root = tmp_path / "persistent"
    scratch_root = tmp_path / "scratch"
    persistent_root.mkdir()
    scratch_root.mkdir()
    events = []
    snapshot = {
        "git": {"commit": "pre-run", "dirty": False},
        "input_sha256": {str(path): f"raw-pre-{index}" for index, path in enumerate(raw_files)},
        "sha256": {
            "diann": "diann-pre",
            "fasta": "fasta-pre",
            "library": "library-pre",
        },
    }
    monkeypatch.setattr(
        benchmark_temp,
        "_compose_config",
        lambda _dataset, output_dir, _dotnet_root=None: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_capture_provenance",
        lambda _inputs: (events.append("snapshot"), snapshot)[1],
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: (events.append("late-git"), {"commit": "late", "dirty": True})[1],
    )

    def fake_execute(_inputs, _invocation):
        events.append("execute")
        fasta.write_bytes(b"fasta-after")
        library.write_bytes(b"library-after")
        diann_exe.write_bytes(b"diann-after")
        for raw_file in raw_files:
            raw_file.write_bytes(b"raw-after")
        return _records((100.0, 200.0, 300.0), (90.0, 180.0, 270.0))

    monkeypatch.setattr(benchmark_temp, "_execute_pairs", fake_execute)
    output = tmp_path / "benchmark.json"

    benchmark_temp.run(
        dataset="humanp1_ifng",
        artifact_root=artifact_root,
        persistent_root=persistent_root,
        scratch_root=scratch_root,
        minimum_free_gb=0,
        output=output,
    )

    report = json.loads(output.read_text(encoding="utf-8"))
    assert events == ["snapshot", "execute"]
    assert report["git"] == snapshot["git"]
    assert report["input_sha256"] == snapshot["input_sha256"]
    assert report["sha256"] == snapshot["sha256"]


def test_dia_search_package_module_forwards_existing_entrypoint() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "scripts.dia_search", "--help"],
        check=False,
        capture_output=True,
        text=True,
        cwd=benchmark_temp.REPOSITORY_ROOT,
    )

    assert result.returncode == 0, result.stderr
    assert "dia_search/dataset" in result.stdout


def test_decide_emits_machine_readable_decision(tmp_path: Path) -> None:
    input_path = tmp_path / "benchmark.json"
    input_path.write_text(
        json.dumps({"records": _records((100.0, 200.0, 300.0), (89.0, 180.0, 273.0))}),
        encoding="utf-8",
    )

    result = CliRunner().invoke(benchmark_temp.app, ["decide", "--input", str(input_path)])

    assert result.exit_code == 0
    assert json.loads(result.stdout) == {
        "all_outputs_identical": True,
        "median_paired_improvement": pytest.approx(0.10),
        "paired_improvements": pytest.approx([0.11, 0.10, 0.09]),
        "qualifies": True,
        "threshold": 0.10,
    }
