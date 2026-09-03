import re
import shlex
from functools import partial
from pathlib import Path

import pytest

from experiments.benchmark import submit_helixnovo2
from experiments.benchmark.registry import DatasetCell
from experiments.benchmark.submit_helixnovo2 import (
    ARTIFACT_ROOT,
    CELLS,
    _absolute,
    build_score_sbatch,
    build_smoke_sbatch,
    build_suite_sbatch,
    dataset_jobs,
    unfinished_dataset_jobs,
)

_FORBIDDEN_EXECUTABLE = re.compile(
    r"(?im)^[ \t]*(?:(?:[A-Za-z_][A-Za-z0-9_]*=[^ \t\r\n]+|command|env)[ \t]+)*"
    r"(?:curl|wget|git|sbatch|pip[ \t]+install|pixi[ \t]+install|"
    r"python[0-9.]*[ \t]+-m[ \t]+pip[ \t]+install)\b"
)
_EXECUTABLE_SBATCH = re.compile(r"(?im)^[ \t]*(?:(?:[A-Za-z_][A-Za-z0-9_]*=[^ \t\r\n]+|command|env)[ \t]+)*sbatch\b")


def verify_runtime_command(runtime_root: Path) -> str:
    return (
        "uv run --offline --frozen --no-sync python -m "
        "experiments.benchmark.helixnovo2_audit verify-runtime "
        f"{shlex.quote(str(runtime_root))}"
    )


def assert_offline_script(script: str) -> None:
    assert not re.search(r"(?i)(?:https?|ftp)://|\bwww\.", script)
    assert _FORBIDDEN_EXECUTABLE.search(script) is None
    assert _EXECUTABLE_SBATCH.search(script) is None
    assert "uv run --offline --frozen --no-sync" in script
    assert "#SBATCH --export=NONE" in script


def write_mgf(path: Path, rows: int = 1) -> None:
    path.write_text("".join("BEGIN IONS\nTITLE=test\nEND IONS\n" for _ in range(rows)))


def write_completed_prediction(root: Path, cell: str, species: str, rows: int = 1) -> None:
    pred = root / "predictions" / "PiHelixNovo2" / cell
    pred.mkdir(parents=True, exist_ok=True)
    native_row = "\t".join(["title", *("x" for _ in range(8)), "PEPTIDE", "0.9"])
    (pred / f"{species}_denovo.txt").write_text("".join(f"{native_row}\n" for _ in range(rows)))
    (pred / f"{species}.csv").write_text(
        "title,prediction,score\n" + "".join("title,PEPTIDE,0.9\n" for _ in range(rows))
    )
    (pred / f"{species}.log").write_text("Finished!\n")


@pytest.fixture
def suite_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "suite_20260628"
    monkeypatch.setattr(
        submit_helixnovo2,
        "bench_root",
        lambda runtag: tmp_path / f"suite_{runtag}",
    )
    return root


def test_dataset_jobs_are_deterministic_per_cell_and_species(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    for name in ("zeta.mgf", "alpha.mgf"):
        write_mgf(first / name)
    write_mgf(second / "mouse.mgf")
    datasets = {
        "five_deleaked": DatasetCell("five_deleaked", "five", None, first),
        "five_leaked": DatasetCell("five_leaked", "five", None, second),
    }

    assert dataset_jobs(datasets) == [
        "five_deleaked:alpha",
        "five_deleaked:zeta",
        "five_leaked:mouse",
    ]


def test_unfinished_dataset_jobs_skip_valid_completed_outputs(tmp_path: Path) -> None:
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    write_mgf(mgf_dir / "alpha.mgf")
    write_mgf(mgf_dir / "zeta.mgf")
    datasets = {
        "five_deleaked": DatasetCell("five_deleaked", "five", None, mgf_dir),
    }
    write_completed_prediction(tmp_path, "five_deleaked", "alpha")

    assert unfinished_dataset_jobs(tmp_path, datasets) == ["five_deleaked:zeta"]


def test_unfinished_dataset_jobs_reject_partial_rank_outputs(tmp_path: Path) -> None:
    mgf_dir = tmp_path / "mgf"
    mgf_dir.mkdir()
    write_mgf(mgf_dir / "alpha.mgf")
    datasets = {
        "five_deleaked": DatasetCell("five_deleaked", "five", None, mgf_dir),
    }
    pred = tmp_path / "predictions" / "PiHelixNovo2" / "five_deleaked"
    pred.mkdir(parents=True)
    (pred / "alpha_0_denovo.txt").write_text("partial\n")

    with pytest.raises(RuntimeError, match="incomplete output for five_deleaked:alpha"):
        unfinished_dataset_jobs(tmp_path, datasets)


def test_smoke_script_is_one_l40s_job(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    (artifact_root / "logs").mkdir(parents=True)
    script = build_smoke_sbatch(tmp_path, artifact_root)

    assert "#SBATCH --partition=p.hpcl93" in script
    assert "#SBATCH --gres=gpu:l40s:1" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --mem=32G" in script
    assert "#SBATCH --time=00:30:00" in script
    assert "#SBATCH --array" not in script
    assert "SLURM_TMPDIR" not in script
    assert 'JOB_TMP="/tmp/pihelixnovo2-${SLURM_JOB_ID}"' in script
    assert 'UV_CACHE_DIR="$JOB_TMP/uv-cache"' in script
    assert "--no-filesystem-sandbox" in script
    assert "--no-network-sandbox" in script
    assert "torch.cuda.is_available()" in script
    assert "sample_data/denovo_sample/sample.mgf" in script
    assert str(artifact_root / "runtime" / "source") in script
    assert str(artifact_root / "smoke" / "sample.csv") in script
    runtime_python = tmp_path / "experiments/benchmark/envs/.pixi/envs/adanovo/bin/python"
    assert script.count("--runtime-python") == 1
    assert f"--runtime-python {shlex.quote(str(runtime_python))}" in script
    verify_runtime = verify_runtime_command(artifact_root / "runtime")
    assert script.count(verify_runtime) == 1
    assert script.index(verify_runtime) < script.index("experiments.benchmark.run_helixnovo2")
    # The smoke job takes a single card, so its floor is 1 rather than the suite's 4.
    assert "FREE_L40S" in script
    assert "FREE_L40S < 1" in script
    assert_offline_script(script)


def test_suite_script_packs_every_registered_cell_across_four_l40s(tmp_path: Path, suite_root: Path) -> None:
    (suite_root / "logs").mkdir(parents=True)
    script, jobs = build_suite_sbatch(tmp_path)

    assert jobs == ["PiHelixNovo2:five_deleaked", "PiHelixNovo2:five_leaked", "PiHelixNovo2:nine_species"]
    assert "#SBATCH --array" not in script
    assert "#SBATCH --partition=p.hpcl93" in script
    assert "#SBATCH --nodes=1" in script
    assert "#SBATCH --ntasks=4" in script
    assert "#SBATCH --gres=gpu:l40s:4" in script
    assert "#SBATCH --cpus-per-task=4" in script
    assert "#SBATCH --mem=256G" in script
    assert "#SBATCH --time=36:00:00" in script
    assert script.count("PiHelixNovo2:") == len(CELLS)
    assert "xargs -r -n1 -P4" in script
    assert "srun --exclusive --exact" in script
    assert "export SLURM_EXPORT_ENV=ALL" in script
    assert script.index("export SLURM_EXPORT_ENV=ALL") < script.index("srun --exclusive --exact")
    assert "--gres=gpu:l40s:1" in script
    assert "PIHELIXNOVO2_TMPDIR" in script
    assert "SLURM_TMPDIR" not in script
    assert 'JOB_TMP="/tmp/pihelixnovo2-${SLURM_JOB_ID}"' in script
    verify_runtime = verify_runtime_command(ARTIFACT_ROOT / "runtime")
    assert script.count(verify_runtime) == 1
    assert script.index(verify_runtime) < script.index("experiments.benchmark.submit dispatch")
    assert "FREE_L40S" in script
    assert "FREE_L40S < 4" in script
    assert_offline_script(script)


def test_neither_script_can_place_the_helixnovo_family_on_hopper(tmp_path: Path, suite_root: Path) -> None:
    """No generated script may request an H100.

    This is the invariant whose absence produced silently wrong published numbers. The `helixnovo`
    env pins torch 1.13.1+cu117, whose gencode ends at sm_86 with no PTX, so on sm_90 the CUB
    prefix-scan behind masked indexing returns garbage while the job still exits 0: 29 of 58 PTM
    strata came back with a 100%-empty prediction column, and one was scored as a `pep_precision`
    of 1.0 built from zero predictions. Placement is therefore a correctness property of these
    scripts, not a scheduling preference, and it is asserted rather than left to a comment.
    """
    (suite_root / "logs").mkdir(parents=True)
    artifact_root = tmp_path / "artifact"
    (artifact_root / "logs").mkdir(parents=True)

    suite_script, _ = build_suite_sbatch(tmp_path)
    smoke_script = build_smoke_sbatch(tmp_path, artifact_root)

    for name, script in (("suite", suite_script), ("smoke", smoke_script)):
        assert "gpu:h100" not in script, f"{name} script requests a Hopper card"
        assert "p.hpcl91" not in script, f"{name} script may land on a Hopper partition"
        assert "p.hpcl94g" not in script, f"{name} script may land on a Hopper partition"
        assert "p.hpcl93" in script, f"{name} script must pin the L40S partition"


def test_suite_script_can_start_after_maintenance(tmp_path: Path, suite_root: Path) -> None:
    (suite_root / "logs").mkdir(parents=True)

    script, _ = build_suite_sbatch(tmp_path, begin="2026-07-15T18:05:00")

    assert "#SBATCH --begin=2026-07-15T18:05:00" in script


def test_suite_script_rejects_unsafe_begin_time(tmp_path: Path, suite_root: Path) -> None:
    (suite_root / "logs").mkdir(parents=True)

    with pytest.raises(ValueError, match="begin"):
        build_suite_sbatch(tmp_path, begin="now\n#SBATCH --export=ALL")


def test_scoring_script_is_cpu_only_and_exactly_five_cells(tmp_path: Path, suite_root: Path) -> None:
    (suite_root / "logs").mkdir(parents=True)
    script, jobs = build_score_sbatch(tmp_path)

    assert jobs == [f"PiHelixNovo2:{cell}" for cell in CELLS]
    assert "#SBATCH --array=0-4%3" in script
    assert "#SBATCH --partition=p.hpcl94c" in script
    assert "#SBATCH --gres" not in script
    assert "#SBATCH --cpus-per-task=8" in script
    assert "#SBATCH --mem=192G" in script
    assert "#SBATCH --time=04:00:00" in script
    assert 'score-cell "$CELL"' in script
    assert "helixnovo2_audit verify-runtime" not in script
    assert_offline_script(script)


@pytest.mark.parametrize("builder", [build_suite_sbatch, build_score_sbatch])
def test_array_builders_reject_unsafe_runtags(tmp_path: Path, builder) -> None:
    with pytest.raises(ValueError, match="runtag"):
        builder(tmp_path, "../../escape")


def test_builders_require_absolute_roots(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="absolute"):
        build_smoke_sbatch(Path("relative"), tmp_path)
    with pytest.raises(ValueError, match="absolute"):
        build_suite_sbatch(Path("relative"))


def test_smoke_rejects_unsafe_repo_root_before_deriving_runtime_python(tmp_path: Path) -> None:
    artifact_root = tmp_path / "artifact"
    (artifact_root / "logs").mkdir(parents=True)

    with pytest.raises(ValueError, match="repo_root"):
        build_smoke_sbatch(Path(f"{tmp_path}\n#SBATCH --export=ALL"), artifact_root)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/path/space path",
        "/path/injected\n#SBATCH --partition=evil",
        "/path/control\x1bescape",
        "/path/semicolon;touch",
        "/path/substitution$(touch_pwned)",
    ],
)
def test_absolute_rejects_unsafe_sbatch_path_characters(unsafe_path: str) -> None:
    with pytest.raises(ValueError, match="unsafe"):
        _absolute(Path(unsafe_path), "path")


@pytest.mark.parametrize("builder_name", ["smoke", "suite", "score"])
@pytest.mark.parametrize("log_entry", ["missing", "file"])
def test_builders_require_existing_real_log_directories(
    tmp_path: Path,
    suite_root: Path,
    builder_name: str,
    log_entry: str,
) -> None:
    artifact_root = tmp_path / "artifact"
    log_dir = artifact_root / "logs" if builder_name == "smoke" else suite_root / "logs"
    if log_entry == "file":
        log_dir.parent.mkdir(parents=True, exist_ok=True)
        log_dir.write_text("not a directory")

    if builder_name == "smoke":
        build = partial(build_smoke_sbatch, tmp_path, artifact_root)
    elif builder_name == "suite":
        build = partial(build_suite_sbatch, tmp_path)
    else:
        build = partial(build_score_sbatch, tmp_path)

    with pytest.raises(NotADirectoryError, match="log directory"):
        build()


@pytest.mark.parametrize(
    "command",
    [
        "command git status",
        "env wget artifact.whl",
        "python -m pip install package",
        "sbatch generated.sbatch",
    ],
)
def test_offline_policy_detects_executable_commands(command: str) -> None:
    assert _FORBIDDEN_EXECUTABLE.search(command) is not None


def test_offline_policy_allows_git_path_segment() -> None:
    assert _FORBIDDEN_EXECUTABLE.search("cd /workspace/Documents/Git/alphanovo") is None
