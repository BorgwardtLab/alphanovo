import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.kaleidoscope.spectral_agreement.analysis import (
    _prediction_source_name,
    accepted_spectrum_groups,
    cosine_against_observed,
    select_representatives,
)
from experiments.kaleidoscope.spectral_agreement.summarize import build_summary


def test_unmatched_predicted_fragments_reduce_cosine() -> None:
    cosine, matched = cosine_against_observed(
        predicted_mz=np.array([100.0, 200.0]),
        predicted_intensity=np.array([1.0, 1.0]),
        observed_mz=np.array([100.0]),
        observed_intensity=np.array([2.0]),
    )

    assert cosine == pytest.approx(1 / np.sqrt(2))
    assert matched == 1


def test_accepted_non_cds_identity_takes_precedence_over_cds() -> None:
    psms = pd.DataFrame(
        {
            "sample": ["sample-a"] * 4,
            "spec_idx": [0, 1, 2, 3],
            "Sequence": ["PEPTIDE", "PEPTIDE", "CONTROL", "REJECTED"],
            "Annotation": ["CDS", "intronic", "CDS", "intergenic"],
            "competition_state": ["target"] * 4,
            "cohort_accepted": [True, True, True, False],
        }
    )

    groups = accepted_spectrum_groups(psms)

    assert groups[["spec_idx", "key", "group"]].to_dict("records") == [
        {"spec_idx": 1, "key": "PEPTLDE", "group": "non-CDS"},
        {"spec_idx": 2, "key": "CONTROL", "group": "CDS control"},
    ]


def test_prediction_source_name_accepts_raw_and_enriched_outputs() -> None:
    assert _prediction_source_name("/data/run_predictions.csv") == "run"
    assert _prediction_source_name("/data/run_predictions_enriched.csv") == "run"


def test_representatives_match_length_and_charge_exactly() -> None:
    predictions = pd.DataFrame(
        {
            "key": ["DARK", "DARK", "NONDARK", "CDSONE", "CDSTWO", "CDSTHREE"],
            "score": [0.8, 0.9, 0.7, 0.6, 0.5, 0.4],
            "nAA": [4, 4, 7, 4, 4, 7],
            "charge": [2, 2, 3, 2, 2, 3],
            "spec_idx": [1, 2, 3, 4, 5, 6],
            "group": ["non-CDS", "non-CDS", "non-CDS", "CDS control", "CDS control", "CDS control"],
        }
    )

    selected = select_representatives(predictions)

    dark = selected[selected["group"].eq("non-CDS")]
    control = selected[selected["group"].eq("CDS control")]
    assert dark.loc[dark["key"].eq("DARK"), "spec_idx"].item() == 2
    pd.testing.assert_series_equal(
        dark.groupby(["nAA", "charge"]).size(),
        control.groupby(["nAA", "charge"]).size(),
    )


def test_representative_selection_refuses_an_unmatched_control_stratum() -> None:
    predictions = pd.DataFrame(
        {
            "key": ["DARK", "CONTROL"],
            "score": [0.9, 0.8],
            "nAA": [4, 5],
            "charge": [2, 2],
            "group": ["non-CDS", "CDS control"],
        }
    )

    with pytest.raises(ValueError, match="no CDS control"):
        select_representatives(predictions)


def test_summary_checks_that_dark_representatives_are_accepted_calls() -> None:
    scored = pd.DataFrame(
        {
            "source_file": ["run", "run"],
            "spec_idx": [7, 8],
            "key": ["PEPTLDE", "CONTROL"],
            "group": ["non-CDS", "CDS control"],
            "nAA": [7, 7],
            "charge": [2, 2],
            "cosine": [0.9, 0.8],
            "matched_fragments": [10, 9],
        }
    )
    psms = pd.DataFrame(
        {
            "sample": ["sample-a", "sample-a"],
            "spec_idx": [7, 8],
            "Sequence": ["PEPTIDE", "CONTROL"],
            "Annotation": ["intronic", "CDS"],
            "cohort_accepted": [True, True],
            "competition_state": ["target", "target"],
        }
    )
    manifest = pd.DataFrame(
        {
            "sample": ["sample-a"],
            "predictions": ["/data/run_predictions.csv"],
        }
    )

    summary, eligible = build_summary(
        scored,
        psms,
        manifest,
        min_matched=3,
        bootstrap_replicates=100,
    )

    assert len(eligible) == 2
    assert summary["scored_representatives_are_accepted_calls"] is True
    assert summary["median_difference_non_cds_minus_control"] == pytest.approx(0.1)


def test_summary_rejects_an_unaccepted_cds_control() -> None:
    scored = pd.DataFrame(
        {
            "source_file": ["run", "run"],
            "spec_idx": [7, 8],
            "key": ["PEPTLDE", "CONTROL"],
            "group": ["non-CDS", "CDS control"],
            "nAA": [7, 7],
            "charge": [2, 2],
            "cosine": [0.9, 0.8],
            "matched_fragments": [10, 9],
        }
    )
    psms = pd.DataFrame(
        {
            "sample": ["sample-a", "sample-a"],
            "spec_idx": [7, 8],
            "Sequence": ["PEPTIDE", "CONTROL"],
            "Annotation": ["intronic", "CDS"],
            "cohort_accepted": [True, False],
            "competition_state": ["target", "target"],
        }
    )
    manifest = pd.DataFrame({"sample": ["sample-a"], "predictions": ["/data/run_predictions.csv"]})

    with pytest.raises(ValueError, match="selected representative is not an accepted cohort call"):
        build_summary(scored, psms, manifest, min_matched=3, bootstrap_replicates=100)


def _run_spectral_launcher(tmp_path: Path, *, fail_summary: bool) -> tuple[subprocess.CompletedProcess[str], Path]:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_uv = fake_bin / "uv"
    fake_uv.write_text(
        f"""#!{sys.executable}
import os
import sys
from pathlib import Path

arguments = sys.argv[1:]
out_dir = Path(arguments[arguments.index("--out-dir") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
if any(argument.endswith("/score.py") for argument in arguments):
    (out_dir / "spectral_agreement.tsv").write_text("group\\nnon-CDS\\n")
else:
    (out_dir / "validation_summary.json").write_text("{{}}\\n")
    if os.environ.get("FAIL_SUMMARY") == "1":
        raise SystemExit(7)
    (out_dir / "spectral_agreement.png").write_bytes(b"png")
    (out_dir / "spectral_agreement.pdf").write_bytes(b"pdf")
"""
    )
    fake_uv.chmod(0o755)
    output = tmp_path / "published"
    repository = Path(__file__).parents[2]
    environment = {
        **os.environ,
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "SPECTRAL_REPO": str(repository),
        "COHORT_RESULTS": str(tmp_path / "cohort.parquet"),
        "MANIFEST": str(tmp_path / "manifest.tsv"),
        "OUT": str(output),
        "FAIL_SUMMARY": "1" if fail_summary else "0",
    }
    launcher = repository / "experiments" / "kaleidoscope" / "spectral_agreement" / "run.sbatch"
    completed = subprocess.run(  # noqa: S603
        ["/bin/bash", str(launcher)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed, output


def test_spectral_launcher_publishes_only_a_complete_result(tmp_path: Path) -> None:
    completed, output = _run_spectral_launcher(tmp_path, fail_summary=False)

    assert completed.returncode == 0, completed.stderr
    assert {path.name for path in output.iterdir()} == {
        "spectral_agreement.tsv",
        "validation_summary.json",
        "spectral_agreement.png",
        "spectral_agreement.pdf",
    }
    assert not list(tmp_path.glob(".spectral-agreement.*.tmp"))


def test_spectral_launcher_removes_a_failed_staged_result(tmp_path: Path) -> None:
    completed, output = _run_spectral_launcher(tmp_path, fail_summary=True)

    assert completed.returncode == 7
    assert not output.exists()
    assert not list(tmp_path.glob(".spectral-agreement.*.tmp"))
