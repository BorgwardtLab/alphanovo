import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def isolated_runner(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    env = tmp_path / "repo/experiments/benchmark/envs/rnova"
    env.mkdir(parents=True)
    for name in ("run_isolated.sh", "run_isolated_pinned.sh"):
        shutil.copy(root / "experiments/benchmark/envs/rnova" / name, env / name)
    (env / "runtime_manifest.json").write_text("{}\n")
    native = env / "RNovA"
    seq = native / "RNovA_SeqFiller_Inference"
    (seq / "configs/train").mkdir(parents=True)
    (seq / "configs/train/train.yaml").write_text("batch_size: 1\n")
    (seq / "utils").mkdir()
    (seq / "utils/AA_PTM_Mol_Formula").write_text("PTM_AA,Composition\nC|UniMod:4,C5H10N2O3S\nM|UniMod:35,C5H11NO3S\n")
    path_searcher = native / "RNovA_PathSearcher_Inference"
    path_searcher.mkdir()
    (native / "decoy_spectrum_generator.py").write_text("pass\n")
    (path_searcher / "Inference_Node.py").write_text("pass\n")
    (native / "FDR_stage1.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "payload = 'index\\n' if os.environ['EMPTY_DISCOVERY'] == '1' else 'index\\n0\\n'\n"
        "(Path(sys.argv[1]) / 'staged_rnova_denovo_path_node_path001fdr.csv').write_text(payload)\n"
    )
    (native / "workflow.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert sys.argv[2:] == ['--topk-ptm', '3']\n"
        "(Path(sys.argv[1]).parent / 'filled_peptides.csv').write_text('filled_sequence\\nAM|UniMod:35K\\nAC|UniMod:4K\\n')\n"
        "print('topk_ptm_annotation: D[97.053];M[73.016];E[97.054]')\n"
    )
    (seq / "Inference_Sequence.py").write_text(
        "import os, sys\nfrom pathlib import Path\n"
        "Path(os.environ['CANDIDATE_CAPTURE']).write_text(sys.argv[2])\n"
        "source = Path(sys.argv[1])\n"
        "assert 'SCANS=1' in source.read_text()\n"
        "source.with_name(source.stem + '_rnova_denovo_seq.csv').write_text('title,sequence,score\\n0,AM[15.995]K,1;2;3\\n')\n"
    )
    binaries = tmp_path / "bin"
    binaries.mkdir()
    shim = binaries / "uv"
    shim.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\nwhile [[ "$1" != python ]]; do shift; done\nshift\n'
        'if [[ "$*" == "-m experiments.benchmark.rnova_cache validate-runtime "* ]]; then exit 0; fi\n'
        'exec "$TEST_PYTHON" "$@"\n'
    )
    shim.chmod(0o755)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setenv("TMPDIR", str(scratch))
    monkeypatch.setenv("PATH", f"{binaries}:{Path(sys.executable).parent}:{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(root))
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("CANDIDATE_CAPTURE", str(tmp_path / "passed_candidates.txt"))
    return env, scratch


@pytest.mark.parametrize("entry", ["canonical", "pinned"])
@pytest.mark.parametrize("empty", [False, True])
def test_runner_passes_retained_candidates_and_cleans_scratch(tmp_path, monkeypatch, isolated_runner, entry, empty):
    env, scratch = isolated_runner
    monkeypatch.setenv("EMPTY_DISCOVERY", str(int(empty)))
    source = tmp_path / "source.mgf"
    original = "BEGIN IONS\nPEPMASS=500\n100 20\nEND IONS\n"
    source.write_text(original)
    output = tmp_path / "prediction.csv"
    pin = Path(f"{output}.pin")
    if entry == "canonical":
        commands = [["bash", str(env / "run_isolated.sh"), str(source), str(output)]]
    else:
        runner = ["bash", str(env / "run_isolated_pinned.sh")]
        commands = [
            [*runner, "pin", str(source), str(pin)],
            [*runner, "seqfill", str(pin / "staged.mgf"), str(output), str(pin / "candidate.txt")],
        ]
    for command in commands:
        result = subprocess.run(  # noqa: S603 - fixed runner and test-owned paths
            command, capture_output=True, text=True, timeout=30, check=False
        )
        assert result.returncode == 0, result.stdout + result.stderr
    expected = "A;C|UniMod:4;D;E;F;G;H;K;L;M;N;P;Q;R;S;T;V;W;Y"
    if not empty:
        expected += ";D[97.053];M[73.016];E[97.054];M|UniMod:35"
    assert (tmp_path / "passed_candidates.txt").read_text() == expected
    assert (pin / "candidate.txt").read_text().strip() == expected
    evidence = json.loads((pin / "candidate_evidence.json").read_text())
    assert evidence["added_candidates"] == ([] if empty else ["M|UniMod:35"])
    assert evidence["discovery_rows"] == (0 if empty else 2)
    assert source.read_text() == original
    assert output.read_text().splitlines() == ["title,sequence,score", "0,AM[15.995]K,1;2;3"]
    assert list(scratch.iterdir()) == []
