from pathlib import Path

import pytest
from typer.testing import CliRunner

from experiments.benchmark import rnova_fdr_stage1
from experiments.benchmark.rnova_fdr_stage1 import _select_fdr_cutoff


def test_select_fdr_cutoff_uses_largest_eligible_prefix():
    tagged = [(float(200 - index), 0) for index in range(100)]
    tagged.extend([(99.5, 1), (0.0, 1)])

    cutoff, retained, fdr = _select_fdr_cutoff(tagged)

    assert cutoff == 99.5
    assert retained == 101
    assert fdr == pytest.approx(1 / 101)


def test_select_fdr_cutoff_never_splits_equal_score_ties():
    tagged = [(float(200 - index), 0) for index in range(99)]
    tagged.extend([(50.0, 1), (50.0, 1)])

    cutoff, retained, fdr = _select_fdr_cutoff(tagged)

    assert cutoff == 102.0
    assert retained == 99
    assert fdr == 0.0


def test_select_fdr_cutoff_returns_none_when_no_prefix_is_eligible():
    assert _select_fdr_cutoff([(1.0, 1)]) == (None, 0, None)


def test_select_fdr_cutoff_rejects_invalid_decoy_tags():
    with pytest.raises(ValueError, match="zero or one"):
        _select_fdr_cutoff([(1.0, 2)])


def test_typer_cli_logs_to_stdout_and_configured_file(tmp_path: Path):
    target_dir = tmp_path / "target"
    decoy_dir = tmp_path / "decoy"
    target_dir.mkdir()
    decoy_dir.mkdir()
    target_name = "sample_rnova_denovo_path.csv"
    decoy_name = "sample.mgf.decoy_random0.40_rnova_denovo_path.csv"
    header = "scan,node_mass,node_score,score\n"
    (target_dir / target_name).write_text(f'{header}1,"0;100;200","0;1;0","0;1;0"\n')
    (decoy_dir / decoy_name).write_text(f'{header}1,"0;100;200","0;0;0","0;0;0"\n')
    log_file = tmp_path / "stage1.log"

    result = CliRunner().invoke(
        rnova_fdr_stage1.app,
        [str(target_dir), str(decoy_dir), "--log-file", str(log_file)],
    )

    assert result.exit_code == 0
    assert "processing" in result.stdout
    assert "processing" in log_file.read_text()
