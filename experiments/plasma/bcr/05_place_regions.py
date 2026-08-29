"""Place retained donor-specific peptides in antibody framework and CDR regions.

For each peptide, the stage locates the repertoire spelling in every matched AIRR record, samples
at most the requested cap, and reports region fractions plus a consensus call.

Inputs are ``donor_specific_peptides.tsv`` and
``04_match_repertoires/peptide_matches.tsv``. Outputs are
``05_place_regions/peptide_regions.tsv`` and ``05_place_regions/region_summary.tsv``.
"""

import random
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.bcr.plasma_bcr_data import RESULTS_DIR, load_records

app = typer.Typer(add_completion=False)

REGIONS = ("fwr1", "cdr1", "fwr2", "cdr2", "fwr3", "cdr3", "fwr4")
REGION_CLASSES = ["framework", "cdr1", "cdr2", "cdr3", "uncertain"]


def region_spans(record: Mapping[str, object]) -> list[tuple[int, int, str]]:
    """Locate ordered framework/CDR fields in an aligned AIRR sequence."""
    sequence = record.get("sequence_alignment_aa")
    if not isinstance(sequence, str) or not sequence:
        return []
    sequence_il = normalize_peptide_sequence(sequence)
    spans: list[tuple[int, int, str]] = []
    position = 0
    for region in REGIONS:
        region_sequence = record.get(f"{region}_aa")
        if not isinstance(region_sequence, str) or not region_sequence:
            continue
        start = sequence_il.find(normalize_peptide_sequence(region_sequence), position)
        if start < 0:
            continue
        spans.append((start, start + len(region_sequence), region))
        position = start + len(region_sequence)
    return spans


def region_labels(record: Mapping[str, object]) -> tuple[str, list[str]]:
    """Return the aligned sequence and one framework/CDR label per residue."""
    sequence = record.get("sequence_alignment_aa")
    if not isinstance(sequence, str):
        return "", []
    labels = ["?"] * len(sequence)
    for start, end, region in region_spans(record):
        labels[start : min(end, len(labels))] = [region] * (min(end, len(labels)) - start)
    return sequence, labels


def peptide_region_class(peptide: str, sequence: str, labels: list[str]) -> dict[str, bool] | None:
    """Return the CDR/framework membership of one repertoire spelling."""
    start = normalize_peptide_sequence(sequence).find(normalize_peptide_sequence(peptide))
    if start < 0:
        return None
    seen = set(labels[start : start + len(peptide)])
    mapped = seen - {"?"}
    return {
        "in_cdr1": "cdr1" in seen,
        "in_cdr2": "cdr2" in seen,
        "in_cdr3": "cdr3" in seen,
        "framework_only": bool(mapped) and all(region.startswith("fwr") for region in mapped),
    }


def airr_lookup(ind: int, needed_ids: set[str]) -> dict[str, dict]:
    """Return ``sequence_id -> record`` for the matched records only.

    Reads the per-donor record table rather than the AIRR table, which avoids re-parsing
    the multi-GB AIRR; at full depth the full productive set is millions of records per
    individual.
    """
    records = load_records(
        ind,
        usecols=["sequence_id", "sequence_alignment_aa", *(f"{region}_aa" for region in REGIONS)],
    )
    records = records[records["sequence_id"].isin(needed_ids)]
    return records.set_index("sequence_id").to_dict("index")


def record_region(peptide: str, rec: dict) -> str:
    """Single region label for ``peptide`` within one record (most variable wins)."""
    seq, labels = region_labels(rec)
    cls = peptide_region_class(peptide, seq, labels)
    if cls is None:
        return "uncertain"
    if cls["in_cdr3"]:
        return "cdr3"
    if cls["in_cdr2"]:
        return "cdr2"
    if cls["in_cdr1"]:
        return "cdr1"
    if cls["framework_only"]:
        return "framework"
    return "uncertain"


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    max_records: int = typer.Option(500, "--max-records", help="Max matched records sampled per peptide"),
    seed: int = typer.Option(0, "--seed", help="RNG seed for record sub-sampling"),
) -> None:
    """Annotate retained peptides with their FR/CDR region distribution over all matches."""
    out_dir = results_dir / "05_place_regions"
    out_dir.mkdir(parents=True, exist_ok=True)
    retained = pd.read_csv(results_dir / "donor_specific_peptides.tsv", sep="\t")
    matches = pd.read_csv(
        results_dir / "04_match_repertoires" / "peptide_matches.tsv",
        sep="\t",
        usecols=["individual", "peptide", "sequence_id", "matched_spelling"],
    )

    rng = random.Random(seed)  # noqa: S311 - record sampling is not cryptographic
    matches_by_peptide = {
        key: list(zip(group["sequence_id"], group["matched_spelling"], strict=True))
        for key, group in matches.groupby(["individual", "peptide"])
    }
    sampled: dict[tuple[int, str], list[tuple[str, str]]] = {}
    needed_by_individual: dict[int, set[str]] = {}
    for retained_row in retained.itertuples(index=False):
        key = (int(retained_row.individual), str(retained_row.peptide))
        available = [
            (str(sequence_id), str(spelling))
            for sequence_id, spelling in matches_by_peptide.get(key, [])
            if isinstance(sequence_id, str)
        ]
        selected = available if len(available) <= max_records else rng.sample(available, max_records)
        sampled[key] = selected
        needed_by_individual.setdefault(key[0], set()).update(sequence_id for sequence_id, _ in selected)

    cache: dict[int, dict] = {}
    rows = []
    for retained_row in retained.itertuples(index=False):
        ind, pep = int(retained_row.individual), str(retained_row.peptide)
        if ind not in cache:
            cache[ind] = airr_lookup(ind, needed_by_individual.get(ind, set()))
        labels = [
            record_region(spelling, cache[ind][sequence_id])
            for sequence_id, spelling in sampled[(ind, pep)]
            if sequence_id in cache[ind]
        ]
        counts = Counter(labels)
        n = len(labels)
        observed = {c for c in REGION_CLASSES if counts.get(c, 0)}
        result = {
            "individual": ind,
            "peptide": pep,
            "locus": getattr(retained_row, "locus", ""),
            "v_call": getattr(retained_row, "v_call", ""),
            "n_records_matched": len(matches_by_peptide.get((ind, pep), [])),
            "n_records_scored": n,
            "consensus_region": counts.most_common(1)[0][0] if n else "uncertain",
            "ever_cdr3": counts.get("cdr3", 0) > 0,
            "ambiguous": len(observed - {"uncertain"}) > 1,
        }
        for c in REGION_CLASSES:
            result[f"n_{c}"] = counts.get(c, 0)
            result[f"frac_{c}"] = round(counts.get(c, 0) / n, 4) if n else 0.0
        rows.append(result)

    out = pd.DataFrame(rows)
    out.to_csv(out_dir / "peptide_regions.tsv", sep="\t", index=False)

    # Per-locus aggregate: consensus composition, CDR3 reach, and ambiguity.
    agg_rows = []
    for locus, sub in [*out.groupby("locus"), ("ALL", out)]:
        n = len(sub)
        agg_rows.append(
            {
                "locus": locus,
                "n_peptides": n,
                "consensus_framework": int((sub["consensus_region"] == "framework").sum()),
                "consensus_cdr1": int((sub["consensus_region"] == "cdr1").sum()),
                "consensus_cdr2": int((sub["consensus_region"] == "cdr2").sum()),
                "consensus_cdr3": int((sub["consensus_region"] == "cdr3").sum()),
                "ever_cdr3": int(sub["ever_cdr3"].sum()),
                "ambiguous": int(sub["ambiguous"].sum()),
                "mean_frac_cdr3": round(float(sub["frac_cdr3"].mean()), 4) if n else 0.0,
            }
        )
    summary = pd.DataFrame(agg_rows)
    summary.to_csv(out_dir / "region_summary.tsv", sep="\t", index=False)
    logger.info(
        "Wrote {:,} peptide placements ({} ambiguous) to {}",
        len(out),
        int(out["ambiguous"].sum()),
        out_dir,
    )


if __name__ == "__main__":
    app()
