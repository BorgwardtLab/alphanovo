"""Prepare source-backed UniProt donor-specific CDR evidence for Figure 4."""

import json
from pathlib import Path

import pandas as pd
import typer

from alphanovo.utils.dia_report import DIAReportPolicy, filter_accepted_report
from experiments.plasma.figures.cdr_example.build_cdr_evidence import (
    _example_record,
    _validate_airr,
    _validate_membership,
)
from experiments.plasma.figures.cdr_example.prepare_library_evidence import selected_fragments

REPORT_COLUMNS = [
    "Run",
    "Modified.Sequence",
    "Precursor.Charge",
    "Stripped.Sequence",
    "Decoy",
    "PEP",
    "Q.Value",
    "Global.Q.Value",
    "Precursor.Mz",
    "RT",
    "RT.Start",
    "RT.Stop",
]


def _candidate(row: dict, report: pd.DataFrame, raw_dir: Path) -> tuple[dict, dict, dict]:
    matches = report.loc[
        report.Run.eq(row["Run"])
        & report["Modified.Sequence"].eq(row["Modified.Sequence"])
        & report["Precursor.Charge"].eq(row["Precursor.Charge"])
    ]
    if len(matches) != 1:
        raise ValueError("Selected DIA precursor does not have one source report row")
    hit = matches.iloc[0]
    policy = DIAReportPolicy(global_q_value_max=None, pep_value_max=0.01, min_peptide_length=9)
    if filter_accepted_report(matches, policy).empty:
        raise ValueError("Candidate does not pass the canonical Figure 4 acceptance policy")
    donor = f"Ind{int(row['individual'])}"
    if f"_{donor}_" not in hit.Run:
        raise ValueError("DIA run does not belong to the candidate donor")
    if hit["Stripped.Sequence"] != row["Stripped.Sequence"]:
        raise ValueError("DIA sequence differs from its source identity witness")
    example = {
        "donor": donor,
        "peptide": row["peptide_original"],
        "region": row["consensus_region"],
        "locus": row["locus"],
        "dda": {
            "prediction_csv": row["prediction_csv"],
            "spectrum_hdf": row["spectrum_hdf"],
            "spec_idx": int(row["spec_idx"]),
            "charge": int(row["prec_charge"]),
            "score": row["score"],
        },
        "airr": {
            "records_path": row["airr_records_path"],
            "sequence_id": row["sequence_id"],
            "parent_sequence": row["parent_sequence"],
            "matched_spelling": row["matched_spelling"],
            "match_layer": row["match_layer"],
            "matched_start": int(row["peptide_start"]),
            "matched_end": int(row["peptide_end"]),
            "region_spans": json.loads(row["region_spans"]),
        },
    }
    dia = {
        "precursor_charge": int(hit["Precursor.Charge"]),
        "precursor_mz": float(hit["Precursor.Mz"]),
        "q_value": float(hit["Q.Value"]),
        "global_q_value": float(hit["Global.Q.Value"]),
        "rt": float(hit.RT),
        "rt_start": float(hit["RT.Start"]),
        "rt_stop": float(hit["RT.Stop"]),
        "run": hit.Run,
        "modified_sequence": hit["Modified.Sequence"],
        "report": row["report_path"],
        "raw": str((raw_dir / (hit.Run + ".raw")).resolve(strict=True)),
    }
    return example, dia, hit.to_dict()


def _request(dia: dict, library: pd.DataFrame, directory: Path, tolerance_ppm: float) -> dict:
    fragments = selected_fragments(library, dia["modified_sequence"], dia["precursor_charge"])
    fragments["fragment"] = [f"{p.series}{p.number}(+{p.charge})" for p in fragments.itertuples()]
    targets = fragments.rename(columns={"mz": "library_mz", "intensity": "predicted_intensity"})
    path = directory / "dia_targets.csv"
    targets[["fragment", "library_mz", "predicted_intensity"]].to_csv(path, index=False)
    return {
        "raw": dia["raw"],
        "precursor_mz": dia["precursor_mz"],
        "rt_start_min": dia["rt_start"],
        "rt_stop_min": dia["rt_stop"],
        "tolerance_ppm": tolerance_ppm,
        "fragments": str(path.resolve()),
        "output_dir": str(directory.resolve()),
    }


def _prepare_one(row: dict, inputs: dict, output_dir: Path, tolerance_ppm: float) -> tuple[dict, dict]:
    example, dia, hit = _candidate(row, inputs["report"], inputs["raw_dir"])
    _validate_membership(
        {"peptide": row["peptide_current"], "donor": example["donor"]}, inputs["observations"], inputs["support"]
    )
    identifier = f"{example['donor']}_{example['peptide']}"
    directory = output_dir / identifier
    directory.mkdir(parents=True, exist_ok=True)
    v_call = _validate_airr(example)
    display = _example_record(example, dia, v_call)
    literal_match = row["parent_sequence"][int(row["peptide_start"]) : int(row["peptide_end"])]
    display.update(
        {
            "id": identifier,
            "xic_file": "dia_xic.csv",
            "dia_report_rt": dia["rt"],
            "dia_sequence": dia["modified_sequence"],
            "library_sequence": dia["modified_sequence"],
            "dda_prediction_sequence": row["modified_prediction"],
            "peptide": row["peptide_current"],
            "peptide_current": row["peptide_current"],
            "historical_match_spelling": row["matched_spelling"],
            "matched_spelling": literal_match,
            "match_layer": "exact" if row["peptide_current"] == literal_match else row["current_to_airr_method"],
            "max_fragment_error_ppm": inputs["max_fragment_error_ppm"],
            "dia_pep": hit["PEP"],
        }
    )
    selected = {
        "example": example,
        "dia": dia,
        "workflow": row["workflow"],
        "peptide_current": row["peptide_current"],
        "candidate_row": row,
    }
    (directory / "selected_evidence.json").write_text(json.dumps(selected, indent=2) + "\n")
    metadata = {
        "workflow": row["workflow"],
        "example_id": identifier,
        "report": str(Path(dia["report"]).resolve()),
        "identity": {key: hit[key] for key in ("Run", "Modified.Sequence", "Stripped.Sequence", "Precursor.Charge")},
        "report_row": hit,
        "dia_pep": hit["PEP"],
        "definition": "DIA-NN report PEP for this exact nondecoy run and precursor, distinct from Q.Value",
    }
    (directory / "dia_report_metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return display, _request(dia, inputs["library"], directory, tolerance_ppm)


def prepare(
    settings: Path = typer.Option(...),
    output_dir: Path = typer.Option(...),
) -> None:
    """Prepare configured candidates, spectrum tables and RAW extraction requests."""
    options = json.loads(settings.read_text())
    candidates, library = Path(options["candidates"]), Path(options["library"])
    matching_dir, raw_dir = Path(options["matching_dir"]), Path(options["raw_dir"])
    workflow, tolerance_ppm = "uniprot", options["tolerance_ppm"]
    rows = pd.read_csv(candidates, sep="\t", keep_default_na=False, float_precision="round_trip")
    rows = rows.loc[rows.workflow.eq(workflow)]
    if not 1 <= len(rows) <= 100 or rows.peptide_current.duplicated().any():
        raise ValueError("Require distinct current peptide identities within one workflow")
    reports = rows.report_path.unique()
    if len(reports) != 1:
        raise ValueError("Candidates must belong to one current workflow report")
    inputs = {
        "report": pd.read_parquet(reports[0], columns=REPORT_COLUMNS),
        "library": pd.read_csv(library, sep="\t"),
        "observations": pd.read_csv(matching_dir / "observations.tsv", sep="\t"),
        "support": pd.read_csv(matching_dir / "airr_support.tsv", sep="\t"),
        "raw_dir": raw_dir,
        "max_fragment_error_ppm": options["max_fragment_error_ppm"],
    }
    displays, requests = [], []
    for row in rows.to_dict("records"):
        display, request = _prepare_one(row, inputs, output_dir, tolerance_ppm)
        displays.append(display)
        requests.append(request)
    (output_dir / "examples.json").write_text(json.dumps(displays, indent=2) + "\n")
    (output_dir / "dia_requests.json").write_text(json.dumps(requests, indent=2) + "\n")
    (output_dir / "input_manifest.json").write_text(
        json.dumps(
            {
                "workflow": workflow,
                "tolerance_ppm": tolerance_ppm,
                "selection": "All supplied CDR candidates; existing current workflow acceptance and full matching retained",
                "comparison": "Displayed bond coverage, fragment apex coincidence and mass errors; no composite score",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    typer.run(prepare)
