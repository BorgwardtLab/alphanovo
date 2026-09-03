import importlib
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from click import unstyle
from typer.testing import CliRunner

HLA_MODULE = "experiments.benchmark.envs.rnova.hla.score_hla_search"
HLA_SUFFIX = "_rnova_denovo_seq.csv"
PIPRIME_SCRIPT = Path("experiments/benchmark/run_piprimenovo_species.sbatch").resolve()


@pytest.fixture
def hla_score_module(monkeypatch):
    scorer = types.ModuleType("score_graphnovo")
    scorer.AA_MASS = dict.fromkeys("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 1.0)
    scorer.parse_rnova = lambda sequence: [1.0] * len(sequence)
    scorer.score_pairs = lambda pairs, denominator: {
        "aa_recall": 1.0,
        "aa_precision": 1.0,
        "pep_recall": len(pairs) / denominator,
        "correct_pep": len(pairs),
    }
    monkeypatch.setitem(sys.modules, "score_graphnovo", scorer)
    sys.modules.pop(HLA_MODULE, None)
    module = importlib.import_module(HLA_MODULE)
    yield module
    sys.modules.pop(HLA_MODULE, None)


def _write_mgf(path: Path, scans: int = 2) -> None:
    blocks = []
    for scan in range(1, scans + 1):
        blocks.extend(["BEGIN IONS", f"TITLE={path.stem}.{scan}.{scan}.2", "END IONS"])
    path.write_text("\n".join(blocks) + "\n")


def _write_prediction(path: Path, rows: int = 2, header: str = "title,sequence") -> None:
    body = [header]
    body.extend(f"{index},PEP" for index in range(rows))
    path.write_text("\n".join(body) + "\n")


def _invoke_hla(module, pred_dir: Path, mgf_dir: Path, manifest: Path, out: Path):
    return CliRunner().invoke(
        module.app,
        [
            "--pred-dir",
            str(pred_dir),
            "--mgf-dir",
            str(mgf_dir),
            "--psm",
            str(pred_dir / "unused.tsv"),
            "--manifest",
            str(manifest),
            "--out",
            str(out),
        ],
    )


@pytest.mark.parametrize(
    ("manifest_text", "prediction_names", "message"),
    [
        ("sample\nmissing\n", ["sample"], "missing:"),
        ("sample\n", ["sample", "extra"], "unexpected:"),
        ("sample\nsample\n", ["sample"], "Duplicate stems"),
        ("nested/sample\n", [], "Malformed expected-prediction manifest"),
    ],
)
def test_hla_cli_rejects_non_exact_prediction_manifest_before_publication(
    tmp_path: Path,
    hla_score_module,
    manifest_text: str,
    prediction_names: list[str],
    message: str,
) -> None:
    pred_dir = tmp_path / "predictions"
    mgf_dir = tmp_path / "mgf"
    pred_dir.mkdir()
    mgf_dir.mkdir()
    for stem in ("sample", "missing", "extra"):
        _write_mgf(mgf_dir / f"{stem}.mgf")
    for stem in prediction_names:
        _write_prediction(pred_dir / f"{stem}{HLA_SUFFIX}")
    manifest = tmp_path / "expected.txt"
    manifest.write_text(manifest_text)
    out = pred_dir / "scores.csv"
    out.write_text("previous complete score\n")

    result = _invoke_hla(hla_score_module, pred_dir, mgf_dir, manifest, out)

    assert result.exit_code != 0
    assert message in result.output
    assert out.read_text() == "previous complete score\n"


@pytest.mark.parametrize(
    ("header", "rows", "message"),
    [
        ("wrong,columns", 2, "missing columns"),
        ("title,sequence", 1, "Wrong prediction cardinality"),
    ],
)
def test_hla_cli_rejects_malformed_or_wrong_cardinality_prediction_before_publication(
    tmp_path: Path,
    hla_score_module,
    header: str,
    rows: int,
    message: str,
) -> None:
    pred_dir = tmp_path / "predictions"
    mgf_dir = tmp_path / "mgf"
    pred_dir.mkdir()
    mgf_dir.mkdir()
    _write_mgf(mgf_dir / "sample.mgf", scans=2)
    _write_prediction(pred_dir / f"sample{HLA_SUFFIX}", rows=rows, header=header)
    manifest = tmp_path / "expected.txt"
    manifest.write_text("sample\n")
    out = pred_dir / "scores.csv"
    out.write_text("previous complete score\n")

    result = _invoke_hla(hla_score_module, pred_dir, mgf_dir, manifest, out)

    assert result.exit_code != 0
    assert message in result.output
    assert out.read_text() == "previous complete score\n"


def test_hla_cli_requires_every_title_exactly_once(tmp_path: Path, hla_score_module) -> None:
    pred_dir = tmp_path / "predictions"
    mgf_dir = tmp_path / "mgf"
    pred_dir.mkdir()
    mgf_dir.mkdir()
    _write_mgf(mgf_dir / "sample.mgf", scans=2)
    (pred_dir / f"sample{HLA_SUFFIX}").write_text("title,sequence\n0,PEP\n0,PEP\n")
    manifest = tmp_path / "expected.txt"
    manifest.write_text("sample\n")

    result = _invoke_hla(hla_score_module, pred_dir, mgf_dir, manifest, pred_dir / "scores.csv")

    assert result.exit_code != 0
    normalized_output = " ".join(unstyle(result.output).replace("│", " ").split())
    assert "each index from 0 through 1 exactly once" in normalized_output


def test_hla_cli_publishes_score_only_after_exact_manifest_validation(
    tmp_path: Path,
    hla_score_module,
    monkeypatch,
) -> None:
    pred_dir = tmp_path / "predictions"
    mgf_dir = tmp_path / "mgf"
    pred_dir.mkdir()
    mgf_dir.mkdir()
    _write_mgf(mgf_dir / "sample.mgf", scans=2)
    _write_prediction(pred_dir / f"sample{HLA_SUFFIX}", rows=2)
    (pred_dir / "unused.tsv").write_text("Spectrum\tPeptide\nsample.1.1.2\tPEP\nsample.2.2.2\tPEP\n")
    manifest = tmp_path / "expected.txt"
    manifest.write_text("sample\n")
    out = pred_dir / "scores.csv"
    replacements = []
    real_replace = os.replace

    def record_replace(source, destination):
        replacements.append((Path(source), Path(destination)))
        real_replace(source, destination)

    monkeypatch.setattr(hla_score_module.os, "replace", record_replace)
    result = _invoke_hla(hla_score_module, pred_dir, mgf_dir, manifest, out)

    assert result.exit_code == 0
    assert replacements
    assert replacements[0][1] == out
    assert replacements[0][0].parent == out.parent
    assert "OVERALL" in out.read_text()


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
