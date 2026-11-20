"""Accepted literal plasma occurrences shared by the independent analyses."""

import re

import pandas as pd
import pyarrow.parquet as pq

from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report


def accepted_occurrences(settings: dict) -> pd.DataFrame:
    """Read configured reports, retaining unmapped runs and workflow membership.

    Parameters
    ----------
    settings : dict
        Explicit reports, acceptance policy and cohort donor labels.

    Returns
    -------
    pandas.DataFrame
        Unique workflow/search/peptide/run/sample-donor occurrences. Missing donor
        labels are empty strings; ambiguous or unknown labels are errors.
    """
    policy = DIAReportPolicy(**settings["acceptance_policy"])
    frames = []
    for report in settings["reports"]:
        columns = ["Run", "Stripped.Sequence", *policy.enabled_thresholds]
        if "Decoy" in pq.read_schema(report["path"]).names:
            columns.append("Decoy")
        frame = filter_accepted_report(pd.read_parquet(report["path"], columns=columns), policy)
        if not frame["Stripped.Sequence"].str.fullmatch("[A-Z]+", na=False).all():
            raise ValueError("Accepted peptides must be literal uppercase sequences")
        donor_by_run = {}
        for run in frame.Run.unique():
            if not isinstance(run, str) or not run:
                raise ValueError("Accepted occurrence lacks a run identity")
            labels = re.findall(r"(?:^|_)(Ind[0-9]+)(?=_|$)", run)
            if len(labels) > 1 or (labels and labels[0] not in settings["donors"]):
                raise ValueError(f"Ambiguous or unknown sample donor in {run!r}")
            donor_by_run[run] = labels[0] if labels else ""
        frame = frame.rename(columns={"Stripped.Sequence": "peptide", "Run": "run"})
        frames.append(
            frame.assign(
                workflow=report["workflow"], search=report["search"], sample_donor=frame.run.map(donor_by_run)
            )[["workflow", "search", "peptide", "run", "sample_donor"]]
        )
    result = pd.concat(frames, ignore_index=True).drop_duplicates()
    if result.empty:
        raise ValueError("No accepted plasma occurrences")
    return result.sort_values(list(result.columns)).reset_index(drop=True)
