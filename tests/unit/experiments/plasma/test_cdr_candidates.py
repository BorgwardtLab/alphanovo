"""Ranking of the extracted Figure 4 example candidates."""

import json

import pandas as pd

from experiments.plasma.figures.cdr_candidates import candidate_evidence


def _candidate(root, name, pearson, ppm_range, trace):
    directory = root / name
    directory.mkdir()
    receipt = {
        "sequence": f"PEPTIDE{name}K",
        "charge": 2,
        "raw_name": "run",
        "pep": 0.004,
        "mirror_pearson": pearson,
        "ppm_range": ppm_range,
    }
    (directory / "panel_f_dia_evidence_receipt.json").write_text(json.dumps(receipt))
    (directory / "example.json").write_text(json.dumps({"dia_pep_percentile": 50.0}))
    pd.DataFrame({"rt_min": range(len(trace)), "y3": trace, "b2": [value / 2 for value in trace]}).to_csv(
        directory / "panel_f_dia_xic.csv", index=False
    )
    return directory


def test_centered_apex_and_small_mass_errors_rank_before_correlation(tmp_path):
    candidates = [
        _candidate(tmp_path, "00", 0.99, [-2.0, 3.0], [1, 2, 3, 5]),
        _candidate(tmp_path, "01", 0.98, [-4.0, 19.1], [1, 5, 3, 1]),
        _candidate(tmp_path, "02", 0.90, [-1.0, 2.0], [1, 5, 3, 1]),
        _candidate(tmp_path, "03", 0.95, [-3.0, 4.0], [1, 4, 6, 2]),
        _candidate(tmp_path, "04", None, None, [0, 0, 0, 0]),
    ]
    ranking = candidate_evidence(candidates)
    assert ranking.candidate.tolist() == ["03", "02", "01", "00", "04"]
    assert ranking.set_index("candidate").loc["01", "mass_error_ppm_abs_max"] == 19.1
    assert ranking.set_index("candidate").loc["00", "apex_at_window_edge"]
