import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf
from typer.testing import CliRunner

from scripts.dia_search import benchmark_temp
from scripts.dia_search.benchmark_temp import (
    paired_improvements,
    scratch_qualifies,
    select_percentile_files,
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
        lambda _dataset, output_dir: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: {"commit": "abc123", "dirty": False},
    )
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        report = Path(command[command.index("--out") + 1]).with_suffix(".parquet")
        report.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"value": [1]}).to_parquet(report)

    monkeypatch.setattr(benchmark_temp.subprocess, "run", fake_run)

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
        lambda _dataset, output_dir: _config(raw_list, output_dir, diann_exe),
    )
    monkeypatch.setattr(
        benchmark_temp,
        "_git_provenance",
        lambda: {"commit": "abc123", "dirty": False},
    )
    monkeypatch.setattr(
        benchmark_temp.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("DIA-NN failed")),
    )

    with pytest.raises(RuntimeError, match="DIA-NN failed"):
        benchmark_temp.run(
            dataset="humanp1_ifng",
            artifact_root=artifact_root,
            persistent_root=persistent_root,
            scratch_root=scratch_root,
            minimum_free_gb=0,
            output=tmp_path / "benchmark.json",
        )

    assert list(scratch_root.iterdir()) == [sentinel]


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
