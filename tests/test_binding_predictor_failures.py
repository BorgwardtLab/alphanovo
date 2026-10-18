"""A predictor failure must never become a nonbinder or a smaller population."""

import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest

from experiments.immunopeptidomics.hla_2 import materialize_nmii_cores
from experiments.immunopeptidomics.shared import binder_by_allele, denovo_spectra, nmii


@pytest.fixture(params=["class_i", "class_ii_ranks", "class_ii_cores"])
def predictor(request, tmp_path, monkeypatch):
    executable = tmp_path / "predictor"
    executable.write_text(
        f"#!{sys.executable}\n"
        "import os\nimport sys\nfrom pathlib import Path\n"
        "mode = os.environ['PREDICTOR_TEST_MODE']\n"
        "if mode == 'failure':\n    print('license unavailable', file=sys.stderr)\n    sys.exit(7)\n"
        "if mode == 'missing':\n    sys.exit(0)\n"
        "if mode == 'bounded_paths':\n"
        "    names = [os.environ['TMPDIR'], sys.argv[sys.argv.index('-xlsfile') + 1]]\n"
        "    names.append(sys.argv[sys.argv.index('-p' if '-p' in sys.argv else '-f') + 1])\n"
        "    if any(len(name) >= 128 for name in names):\n"
        "        print('native path buffer overflow', file=sys.stderr)\n"
        "        sys.exit(0)\n"
        "class_i = '-p' in sys.argv\n"
        "flag = '-p' if class_i else '-f'\n"
        "peptides = Path(sys.argv[sys.argv.index(flag) + 1]).read_text().splitlines()\n"
        "if mode == 'partial':\n    peptides = peptides[:1]\n"
        "header = '#alleles\\nPeptide\\tRank\\n' if class_i else '#command\\n#allele\\nPeptide\\tCore\\tRank_EL\\n'\n"
        "rows = []\n"
        "for index, peptide in enumerate(peptides):\n"
        "    rank = 'nan' if mode == 'nonfinite' else str(1 + 2 * index)\n"
        "    fields = [peptide, rank] if class_i else [peptide, peptide[:9], rank]\n"
        "    rows.append('\\t'.join(fields) + '\\n')\n"
        "Path(sys.argv[sys.argv.index('-xlsfile') + 1]).write_text(header + ''.join(rows))\n"
    )
    executable.chmod(0o755)
    monkeypatch.setattr(binder_by_allele, "NMI", str(executable))
    monkeypatch.setattr(binder_by_allele, "NMII", str(executable))
    monkeypatch.setattr(nmii, "NMII", str(executable))
    peptides = ["AAAAAAAAA", "CCCCCCCCC"]

    def invoke():
        if request.param == "class_i":
            return binder_by_allele.nmi_rank_matrix(peptides, ["A*02:01"]).iloc[:, 0].to_numpy()
        if request.param == "class_ii_ranks":
            return binder_by_allele.nmii_ranks(peptides, "DRB1_1101")
        return nmii.score_peptides(peptides, "DRB1_1101")["rank_el"].to_numpy()

    return invoke


@pytest.mark.parametrize(
    ("mode", "error"),
    [
        ("failure", subprocess.CalledProcessError),
        ("missing", FileNotFoundError),
        ("partial", ValueError),
        ("nonfinite", ValueError),
    ],
)
def test_failed_or_incomplete_predictor_cannot_supply_binding_rates(predictor, monkeypatch, mode, error):
    monkeypatch.setenv("PREDICTOR_TEST_MODE", mode)
    with pytest.raises(error):
        predictor()


def test_complete_predictor_preserves_every_peptide_rank(predictor, monkeypatch):
    monkeypatch.setenv("PREDICTOR_TEST_MODE", "complete")
    np.testing.assert_array_equal(predictor(), [1.0, 3.0])


def test_native_predictor_supports_long_private_output_roots(predictor, tmp_path, monkeypatch):
    directory = tmp_path / ("private-runtime-" * 12)
    directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(directory))
    monkeypatch.setenv("PREDICTOR_TEST_MODE", "bounded_paths")
    np.testing.assert_array_equal(predictor(), [1.0, 3.0])


def test_class_two_rejects_unsupported_residues_before_predictor_execution(tmp_path, monkeypatch):
    monkeypatch.setattr(nmii, "NMII", str(tmp_path / "predictor-must-not-run"))

    with pytest.raises(ValueError, match=r"unsupported NetMHCIIpan residues.*U"):
        nmii.score_peptides(["ACDEFGHIKU"], "DRB1_0404")


def test_class_two_materialization_retains_explicit_unscored_rows(monkeypatch):
    def score_supported(peptides, _allele, *, chunk_size, jobs):
        assert peptides == ["ACDEFGHIK"]
        assert chunk_size == 2500
        assert jobs == 8
        return pd.DataFrame({"peptide": peptides, "core": peptides, "rank_el": [1.0]})

    monkeypatch.setattr(materialize_nmii_cores, "score_peptides", score_supported)
    scored = materialize_nmii_cores._score_peptide_set(["ACDEFGHIK", "ACDEFGHIU"], "DRB1_0404", chunk_size=2500, jobs=8)

    assert scored["peptide"].tolist() == ["ACDEFGHIK", "ACDEFGHIU"]
    assert scored["scoring_status"].tolist() == ["scored", "unsupported_residue"]
    assert pd.isna(scored.loc[1, "core"])
    assert pd.isna(scored.loc[1, "rank_el"])
    assert scored.loc[1, "scoring_reason"] == "U"


def test_class_two_reference_and_prediction_inputs_share_il_normalization(tmp_path, monkeypatch):
    source = tmp_path / "predictions"
    source.mkdir()
    (source / "run_predictions.csv").write_text("spec_idx,score,prediction_raw\n1,1,ACDEFGHIK\n2,1,ACDEFGHLK\n")
    monkeypatch.setattr(denovo_spectra, "CACHE_ROOT", tmp_path / "cache")
    labels = pd.DataFrame(
        {
            "sample": ["carrying", "carrying", "other", "carrying"],
            "peptide_unmod": ["ACDEFGHIK", "ACDEFGHLK", "CCCCCCCCC", "TOOSHORT"],
        }
    )

    reference = materialize_nmii_cores._gt_peptides(labels, ["carrying"])
    prediction = materialize_nmii_cores._model_peptides(
        str(source), {("run", 1): "carrying", ("run", 2): "carrying"}, ["carrying"]
    )

    assert reference == prediction == ["ACDEFGHLK"]
    assert labels["peptide_unmod"].tolist() == ["ACDEFGHIK", "ACDEFGHLK", "CCCCCCCCC", "TOOSHORT"]
