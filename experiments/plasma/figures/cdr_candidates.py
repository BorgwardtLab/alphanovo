"""Rank extracted CDR example candidates by the evidence Figure 4 displays.

The illustrated observation is the candidate whose summed b/y chromatogram peaks inside DIA-NN's
retention window, whose fragment apex mass errors stay within ``MASS_ERROR_PPM_MAX``, and whose
integrated fragment intensities correlate best with the predicted spectrum. Candidates failing a
condition rank after those meeting it. The module needs only pandas, so it runs both in the
raw-data environment and in tests.
"""

import json
from pathlib import Path

import pandas as pd

# Subdirectory of the selected evidence holding one directory per candidate observation.
CANDIDATES = "candidates"
MASS_ERROR_PPM_MAX = 10.0


def candidate_evidence(candidates: list[Path]) -> pd.DataFrame:
    """Rank extracted candidates by the evidence the figure displays.

    Parameters
    ----------
    candidates : list[pathlib.Path]
        Candidate directories holding the selected example, extraction receipt and chromatograms.

    Returns
    -------
    pandas.DataFrame
        One row per candidate, best first.
    """
    rows = []
    for candidate in candidates:
        receipt = json.loads((candidate / "panel_f_dia_evidence_receipt.json").read_text())
        example = json.loads((candidate / "example.json").read_text())
        summed = pd.read_csv(candidate / "panel_f_dia_xic.csv").drop(columns="rt_min").sum(axis=1)
        apex = int(summed.to_numpy().argmax())
        # A precursor without fragment signal has no mass errors and fails the limit.
        ppm_range = receipt["ppm_range"] or [float("inf")]
        rows.append(
            {
                "candidate": candidate.name,
                "sequence": receipt["sequence"],
                "charge": receipt["charge"],
                "run": receipt["raw_name"],
                "pep": receipt["pep"],
                "pep_percentile": example["dia_pep_percentile"],
                "mirror_pearson": receipt["mirror_pearson"],
                "mass_error_ppm_abs_max": max(abs(value) for value in ppm_range),
                "apex_at_window_edge": apex in (0, len(summed) - 1),
            }
        )
    table = pd.DataFrame(rows)
    table["mass_error_outside_limit"] = table.mass_error_ppm_abs_max > MASS_ERROR_PPM_MAX
    order = table.assign(pearson_order=-table.mirror_pearson.fillna(-1.0)).sort_values(
        ["apex_at_window_edge", "mass_error_outside_limit", "pearson_order", "mass_error_ppm_abs_max", "candidate"]
    )
    return order.drop(columns="pearson_order").reset_index(drop=True)
