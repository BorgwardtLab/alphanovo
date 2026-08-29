"""Compare retained repertoire matches with germline alignments and somatic mutation.

For each retained match, the stage compares the matched spelling with the co-aligned germline
sequence from the published AIRR record. It combines that evidence with stage 05's framework/CDR
placement and writes ``06_compare_germline/peptide_strata.tsv``, the Figure 4 BCR input.
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.peptides import normalize_peptide_sequence as il
from experiments.plasma.airr_to_fasta import record_path
from experiments.plasma.bcr.plasma_bcr_data import IG_FASTA_DIR, RESULTS_DIR
from experiments.plasma.fasta_match import matched_span

app = typer.Typer(add_completion=False)
STD_AA = set("ACDEFGHIKLMNPQRSTVWY")


def extract_germline(
    ig_fasta_dir: Path,
    ind: int,
    needed_ids: set[str],
) -> dict[str, tuple[str, str, str, str]]:
    """Load germline alignment evidence for selected records from one published parquet."""
    if not needed_ids:
        return {}
    path = record_path(ig_fasta_dir / f"Ind{ind}.ig.fasta")
    if not path.is_file():
        raise FileNotFoundError(f"missing AIRR record parquet for individual {ind}: {path}")
    columns = ["sequence_id", "sequence_alignment_aa", "germline_alignment_aa", "v_call", "j_call"]
    records = pd.read_parquet(
        path,
        columns=columns,
        filters=[("sequence_id", "in", sorted(needed_ids))],
    )
    if records["sequence_id"].duplicated().any():
        duplicated = sorted(records.loc[records["sequence_id"].duplicated(), "sequence_id"].astype(str).unique())
        raise ValueError(f"{path} repeats AIRR sequence identifiers: {duplicated[:5]}")
    return {
        str(row.sequence_id): (
            str(row.sequence_alignment_aa),
            str(row.germline_alignment_aa),
            str(row.v_call),
            str(row.j_call),
        )
        for row in records.itertuples(index=False)
    }


def nearest_germline(spelling: str, layer: str, records: list[tuple[str, str, str, str]]) -> dict:
    """Return the nearest-germline substitution distance for one repertoire match witness.

    ``spelling`` is the matched sequence for exact and mass-equivalent matches, or the
    unresolved-region pattern. The original query is not used for placement.
    """
    assert spelling, "a match witness cannot be empty"
    best_distance, best_junctional, best_v, best_j, n_scored = None, False, "", "", 0
    for sequence, germline, v_call, j_call in records:
        if not isinstance(sequence, str) or not isinstance(germline, str):
            continue
        located = matched_span(il(sequence), il(spelling), layer)
        if located is None:
            continue
        start, end = located
        if end > len(germline):
            continue
        observed = il(sequence[start:end])
        germline_span = il(germline[start:end])
        n_scored += 1
        distance = sum(
            1
            for residue, germline_residue in zip(observed, germline_span, strict=True)
            if germline_residue in STD_AA and residue != germline_residue
        )
        junctional = any(residue not in STD_AA for residue in germline_span)
        if best_distance is None or distance < best_distance:
            best_distance, best_junctional, best_v, best_j = distance, junctional, v_call, j_call
    return {
        "min_subs": best_distance if best_distance is not None else -1,
        "junctional": best_junctional,
        "n_scored": n_scored,
        "v_call": best_v,
        "j_call": best_j,
    }


def nearest_germline_evidence(
    evidence: list[tuple[str, str, tuple[str, str, str, str]]],
) -> dict:
    """Return the nearest result across matched sequences and unresolved-region witnesses."""
    best = {"min_subs": -1, "junctional": False, "n_scored": 0, "v_call": "", "j_call": ""}
    for spelling, layer, record in evidence:
        result = nearest_germline(spelling, layer, [record])
        best["n_scored"] += result["n_scored"]
        if result["min_subs"] < 0:
            continue
        if best["min_subs"] < 0 or result["min_subs"] < best["min_subs"]:
            scored = best["n_scored"]
            best = result
            best["n_scored"] = scored
    return best


def classify_region(consensus: object) -> str:
    """Coarse FR/CDR class from the cdr_overlap consensus region."""
    if consensus in {"cdr1", "cdr2", "cdr3"}:
        return "cdr"
    if consensus == "framework":
        return "framework"
    return "uncertain"


def limit_match_records(matches: pd.DataFrame, max_records: int) -> pd.DataFrame:
    """Select the first ``max_records`` matched reads for each donor-peptide pair."""
    return matches.groupby(["individual", "peptide"], sort=False, group_keys=False).head(max_records)


@app.command()
def main(
    results_dir: Path = typer.Option(RESULTS_DIR, "--results-dir", help="Results directory (input and output)"),
    ig_fasta_dir: Path = typer.Option(IG_FASTA_DIR, "--ig-fasta-dir", help="Published AIRR FASTAs and records."),
    max_records: int = typer.Option(200, "--max-records", help="Max matched reads scored per peptide for SHM"),
) -> None:
    """Partition retained peptides into germline/SHM x FR/CDR strata."""
    matches_path = results_dir / "04_match_repertoires" / "peptide_matches.tsv"
    if not matches_path.exists():
        raise FileNotFoundError(f"Missing {matches_path}; run stage 04 first.")
    out_dir = results_dir / "06_compare_germline"
    out_dir.mkdir(parents=True, exist_ok=True)

    val = pd.read_csv(results_dir / "donor_specific_peptides.tsv", sep="\t")
    val["peptide_il"] = val["peptide"].map(il)
    matches = pd.read_csv(matches_path, sep="\t")
    required_match_columns = {"matched_spelling", "match_layer", "sequence_id"}
    missing_match_columns = sorted(required_match_columns - set(matches.columns))
    if missing_match_columns:
        raise ValueError(
            f"{matches_path} lacks {missing_match_columns}; rerun immunoglobulin repertoire matching "
            "so placement receives matched sequence evidence"
        )
    # Matched reads of the retained peptides only.
    matches = matches.merge(val[["individual", "peptide"]], on=["individual", "peptide"], how="inner")
    matches = limit_match_records(matches, max_records)
    region = pd.read_csv(results_dir / "05_place_regions" / "peptide_regions.tsv", sep="\t")[
        ["individual", "peptide", "consensus_region"]
    ]
    logger.info(f"Retained peptides: {len(val):,} | matched reads (retained): {len(matches):,}")

    ids_by_ind = {int(i): set(sub["sequence_id"].astype(str)) for i, sub in matches.groupby("individual")}
    logger.info("Loading germline_alignment_aa for {:,} matched AIRR records ...", sum(map(len, ids_by_ind.values())))
    germ = {ind: extract_germline(ig_fasta_dir, ind, needed_ids) for ind, needed_ids in ids_by_ind.items()}
    for ind, needed_ids in ids_by_ind.items():
        logger.info("  Ind{:02d}: germline for {:,}/{:,} matched records", ind, len(germ[ind]), len(needed_ids))

    # Carry each record's matched sequence or unresolved-region witness into placement.
    evidence_by_peptide: dict[tuple[int, str], list[tuple[str, str, tuple[str, str, str, str]]]] = {}
    for ind, sub in matches.groupby("individual"):
        gmap = germ.get(int(ind), {})
        for peptide, group in sub.groupby("peptide"):
            evidence = []
            for row in group.itertuples():
                sequence_id = str(row.sequence_id)
                if sequence_id in gmap:
                    evidence.append((str(row.matched_spelling), str(row.match_layer), gmap[sequence_id]))
            evidence_by_peptide[int(ind), str(peptide)] = evidence

    rows = []
    for _, r in val.iterrows():
        ind, pep = int(r["individual"]), r["peptide"]
        ng = nearest_germline_evidence(evidence_by_peptide.get((ind, pep), []))
        subs = ng["min_subs"]
        if subs < 0:
            germline_status = "unscored"
        elif subs == 0 and not ng["junctional"]:
            germline_status = "germline"
        elif ng["junctional"]:
            germline_status = "junctional"
        else:
            germline_status = "shm"
        rows.append(
            {
                "individual": ind,
                "peptide": pep,
                "peptide_il": r["peptide_il"],
                "locus": r.get("locus", ""),
                "nearest_germline_subs": subs,
                "junctional": ng["junctional"],
                "n_reads_scored": ng["n_scored"],
                "germline_v_call": ng["v_call"],
                "germline_j_call": ng["j_call"],
                "germline_status": germline_status,
            }
        )
    strata_df = pd.DataFrame(rows).merge(region, on=["individual", "peptide"], how="left")
    strata_df["region_class"] = strata_df["consensus_region"].map(classify_region)
    strata_df.to_csv(out_dir / "peptide_strata.tsv", sep="\t", index=False)
    logger.info(
        "germline_status:\n"
        + strata_df["germline_status"].value_counts().to_string()
        + "\nregion_class:\n"
        + strata_df["region_class"].value_counts().to_string()
    )
    logger.info(f"Wrote {out_dir / 'peptide_strata.tsv'}")


if __name__ == "__main__":
    app()
