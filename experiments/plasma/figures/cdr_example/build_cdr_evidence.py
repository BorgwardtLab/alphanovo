"""Build AIRR region and donor annotations for Figure 4 evidence."""

import pandas as pd


def residue_differences(example: dict) -> list[dict]:
    """Locate the recorded D/N differences without changing either source sequence.

    Parameters
    ----------
    example : dict
        Literal AIRR alignment, matched spelling, half-open peptide coordinates,
        DIA sequence and recorded matching method.

    Returns
    -------
    list of dict
        Literal differing residues with zero-based peptide and AIRR positions.
        I/L differences are omitted because artwork displays both as L.
    """
    sequence, dia = example["alignment_sequence"], example["dia_sequence"]
    start, stop = example["peptide_start"], example["peptide_end"]
    if not 0 <= start < stop <= len(sequence) or stop - start != len(dia):
        raise ValueError("Residue display requires a valid equal-length AIRR span")
    matched = sequence[start:stop]
    if matched != example["matched_spelling"]:
        raise ValueError("Matched spelling must preserve the literal AIRR span")
    differences = [
        {"peptide_offset": offset, "airr_position": start + offset, "airr_residue": airr, "dia_residue": observed}
        for offset, (airr, observed) in enumerate(zip(matched, dia, strict=True))
        if airr.replace("I", "L") != observed.replace("I", "L")
    ]
    if differences and (
        "match_layer" not in example
        or example["match_layer"] != "mass_equivalent"
        or any((row["dia_residue"], row["airr_residue"]) != ("D", "N") for row in differences)
    ):
        raise ValueError("Residue display requires exact/I-L or a recorded DIA D to AIRR N relation")
    return differences


def _validate_airr(example: dict) -> str:
    airr = example["airr"]
    rows = pd.read_parquet(
        airr["records_path"],
        filters=[("sequence_id", "==", airr["sequence_id"])],
        columns=["sequence_id", "sequence_alignment_aa", "v_call"],
    )
    if len(rows) != 1:
        raise ValueError("Selected AIRR read is not unique in its source records")
    row = rows.iloc[0]
    return row.v_call.split(",", 1)[0]


def _validate_membership(example: dict, observations: pd.DataFrame, support: pd.DataFrame) -> None:
    own = support.loc[support.workflow.eq("uniprot") & support.peptide.eq(example["peptide"]), "airr_donor"]
    if not own.eq(example["donor"]).any():
        raise ValueError("Selected peptide has no AIRR support in its own donor")
    rows = observations.loc[observations.workflow.eq("uniprot") & observations.peptide.eq(example["peptide"])]
    if not rows.plasma_donor.eq(example["donor"]).any():
        raise ValueError("Selected peptide was not observed in its own plasma donor")


def _example_record(example: dict, dia: dict, v_call: str) -> dict:
    airr, dda = example["airr"], example["dda"]
    start, end = airr["matched_start"], airr["matched_end"]
    if airr["parent_sequence"][start:end].replace("I", "L") != airr["matched_spelling"].replace("I", "L"):
        raise ValueError("AIRR track does not spell the matched sequence at recorded coordinates")
    return {
        "id": example["region"],
        "cdr": example["region"].upper(),
        "donor": example["donor"],
        "peptide": example["peptide"],
        "charge": dda["charge"],
        "dia_charge": dia["precursor_charge"],
        "locus": example["locus"],
        "v_call": v_call.split("*", 1)[0],
        "sequence_id": airr["sequence_id"],
        "alignment_sequence": airr["parent_sequence"],
        "regions": [
            {"name": r["region"], "start": r["start"], "end": r["end"]}
            for r in airr["region_spans"]
            if r["end"] > r["start"]
        ],
        "peptide_start": start,
        "peptide_end": end,
        "dda_spec_idx": dda["spec_idx"],
        "dda_score": dda["score"],
        "dia_q": dia["q_value"],
        "dia_global_q": dia["global_q_value"],
        "dia_run": dia["run"],
        "dia_rt_start": dia["rt_start"],
        "dia_rt_stop": dia["rt_stop"],
        "xic_file": "dia_xic.csv",
        "matched_spelling": airr["matched_spelling"],
        "match_layer": airr["match_layer"],
        "truncated_read": any(r["start"] == r["end"] for r in airr["region_spans"]),
    }
