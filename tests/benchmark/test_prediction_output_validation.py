import os
import subprocess
from pathlib import Path

import pytest

PIPRIME_SCRIPT = Path("experiments/benchmark/run_piprimenovo_species.sbatch").resolve()


def _write_mgf(path: Path, scans: int = 2) -> None:
    blocks = []
    for scan in range(1, scans + 1):
        blocks.extend(["BEGIN IONS", f"TITLE={path.stem}.{scan}.{scan}.2", "END IONS"])
    path.write_text("\n".join(blocks) + "\n")


def _piprime_command(tmp_path: Path, mode: str, existing_output: str | None = None):
    repo = tmp_path / "repo"
    bench = tmp_path / "bench"
    venv = tmp_path / "venv"
    source = tmp_path / "pi-PrimeNovo"
    mgf_dir = tmp_path / "mgf"
    repo.mkdir()
    (venv / "bin").mkdir(parents=True)
    (source / "PrimeNovo").mkdir(parents=True)
    mgf_dir.mkdir()
    (source / "PrimeNovo" / "config.yaml").write_text("n_beams: 5\n")
    _write_mgf(mgf_dir / "species.mgf", scans=2)
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("cell|species\n")
    (venv / "bin" / "activate").write_text(
        """python() {
  case "$FAKE_PIPRIME_MODE" in
    absent) return 0 ;;
    short) printf 'label\\tprediction\\tcharge\\tscore\\nscan1\\tPEP\\t2\\t1\\n' > denovo.tsv ;;
    malformed) printf 'bad\\theader\\n1\\t2\\n3\\t4\\n' > denovo.tsv ;;
    malformed_row)
      printf 'label\\tprediction\\tcharge\\tscore\\n' > denovo.tsv
      printf 'scan1\\tPEP\\t2\\t1\\textra\\nscan2\\tPEP\\t2\\t1\\n' >> denovo.tsv
      ;;
    complete)
      printf 'label\\tprediction\\tcharge\\tscore\\n' > denovo.tsv
      printf 'scan1\\tPEP\\t2\\t1\\nscan2\\tPEP\\t2\\t1\\n' >> denovo.tsv
      ;;
  esac
}
"""
    )
    output = bench / "predictions" / "PiPrimeNovo" / "cell" / "species.tsv"
    if existing_output is not None:
        output.parent.mkdir(parents=True)
        output.write_text(existing_output)
    checkpoint = tmp_path / "model.ckpt"
    checkpoint.touch()
    env = os.environ.copy()
    env.update(
        {
            "SLURM_ARRAY_TASK_ID": "0",
            "REPO": str(repo),
            "BENCH": str(bench),
            "VENV": str(venv),
            "SRC_REPO": str(source),
            "CKPT": str(checkpoint),
            "MGF_DIR": str(mgf_dir),
            "TMPDIR": str(tmp_path),
            "FAKE_PIPRIME_MODE": mode,
        }
    )
    result = subprocess.run(  # noqa: S603
        ["bash", str(PIPRIME_SCRIPT), str(manifest)],  # noqa: S607
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return result, output


def test_piprime_species_fails_when_successful_child_produces_no_output(tmp_path: Path) -> None:
    result, output = _piprime_command(tmp_path, "absent")

    assert result.returncode != 0
    assert "rc=0 (denovo.tsv is absent or malformed)" in result.stdout
    assert not output.exists()


@pytest.mark.parametrize("mode", ["short", "malformed", "malformed_row"])
def test_piprime_species_preserves_existing_output_when_candidate_is_invalid(tmp_path: Path, mode: str) -> None:
    result, output = _piprime_command(tmp_path, mode, existing_output="previous output\n")

    assert result.returncode != 0
    assert output.read_text() == "previous output\n"
    assert not list(output.parent.glob(".species.tsv.partial.*"))


def test_piprime_species_atomically_publishes_exact_complete_output(tmp_path: Path) -> None:
    result, output = _piprime_command(tmp_path, "complete", existing_output="previous output\n")

    assert result.returncode == 0
    assert output.read_text().splitlines() == [
        "label\tprediction\tcharge\tscore",
        "scan1\tPEP\t2\t1",
        "scan2\tPEP\t2\t1",
    ]
    assert not list(output.parent.glob(".species.tsv.partial.*"))
