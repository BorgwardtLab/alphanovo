"""Assemble per-peptide provenance and raw mapping summaries."""

import json
from collections.abc import Mapping

import pandas as pd

from kaleidoscope.annotate import GtfIndex, collapse_priority
from kaleidoscope.coordinate_map import RefPos, overlapping_variant_ids
from kaleidoscope.search import Hit, normalize_il
from kaleidoscope.translate import translate_frame

_COMP = str.maketrans("ACGTN", "TGCAN")

PROVENANCE_COLUMNS = [
    "sample",
    "peptide",
    "pattern",
    "query_sequence",
    "resolved_seq",
    "match_mode",
    "length",
    "score",
    "locus_type",
    "allele_path",
    "chrom",
    "start",
    "end",
    "segments",
    "strand",
    "frame",
    "category",
    "variant_ids",
    "variant_supported",
]

REALIZATION_COLUMNS = [
    "pattern",
    "query_sequence",
    "resolved_seq",
    "match_mode",
    "category",
    "is_decoy",
    "locus_type",
    "allele_path",
]


def _combine_match_modes(modes: pd.Series) -> str:
    evidence: set[str] = set()
    for mode in modes:
        if mode == "both":
            evidence.update(("resolved_sequence", "bag_resolved"))
        elif mode in {"resolved_sequence", "bag_resolved"}:
            evidence.add(mode)
        else:
            raise ValueError(f"unknown match mode: {mode}")
    if evidence == {"resolved_sequence", "bag_resolved"}:
        return "both"
    return next(iter(evidence))


def collapse_match_modes(table: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate rows while retaining resolved and bag search evidence.

    Parameters
    ----------
    table : pandas.DataFrame
        Table with a ``match_mode`` column. All other columns define row identity.

    Returns
    -------
    pandas.DataFrame
        One row per non-mode identity in the input column order. Duplicate
        resolved/bag paths are represented by ``match_mode=\"both\"``.
    """
    if table.empty:
        return table.copy()
    identity = [column for column in table.columns if column != "match_mode"]
    collapsed = table.groupby(identity, dropna=False, sort=False)["match_mode"].agg(_combine_match_modes).reset_index()
    return collapsed[table.columns]


def _variant_supported(matched_aa: str, rp: list[RefPos], ref: dict[str, str], gstrand: str) -> bool:
    """Spec §6: True iff the personalized translation differs from the reference here.

    Compares the reference-allele translation over these codons to the matched **personalized**
    ORF residues (``matched_aa``), both I/L-normalized — so an isobaric reading of a reference
    residue is not counted as variant-supported, only a genuine personalized != reference change.
    Any inserted or frameshift base without a reference codon is variant-supported. ``rp`` is in
    5'->3' read order, so a minus strand needs the bases complemented.
    """
    bases: list[str] = []
    for r in rp:
        if r.is_inserted or r.pos < 0:
            return True
        bases.append(ref[r.chrom][r.pos])
    nt = "".join(bases)
    if gstrand == "-":
        nt = nt.translate(_COMP)
    ref_aa = translate_frame(nt, 0)
    return normalize_il(ref_aa) != normalize_il(matched_aa)


def _coordinate_segments(ref_positions: list[RefPos]) -> list[dict[str, str | int]]:
    """Collapse an ordered nucleotide path into exact half-open genomic segments."""
    segments: list[dict[str, str | int]] = []
    current: list[RefPos] = []
    direction: int | None = None

    def flush() -> None:
        nonlocal current, direction
        if not current:
            return
        first = current[0]
        if first.is_inserted:
            segments.append({"chrom": first.chrom, "start": first.pos, "end": first.pos})
        else:
            positions = [pos.pos for pos in current]
            segments.append({"chrom": first.chrom, "start": min(positions), "end": max(positions) + 1})
        current = []
        direction = None

    for ref_pos in ref_positions:
        if not current:
            current = [ref_pos]
            continue
        previous = current[-1]
        same_kind = ref_pos.chrom == previous.chrom and ref_pos.is_inserted == previous.is_inserted
        if ref_pos.is_inserted:
            contiguous = ref_pos.pos == previous.pos
        else:
            step = ref_pos.pos - previous.pos
            contiguous = abs(step) == 1 and (direction is None or step == direction)
        if same_kind and contiguous:
            if not ref_pos.is_inserted and direction is None:
                direction = ref_pos.pos - previous.pos
            current.append(ref_pos)
        else:
            flush()
            current = [ref_pos]
    flush()
    return segments


def build_provenance_table(
    hits_by_pattern: dict[str, list[Hit]],
    query_scores: Mapping[tuple[str, str], float],
    gtf: GtfIndex,
    ref: dict[str, str],
    sample: str,
) -> pd.DataFrame:
    """Build one provenance row per target locus, without collapsing peptide origin."""
    rows = []
    for pat, hits in hits_by_pattern.items():
        target_hits = [h for h in hits if not h.orf.locus.is_decoy]
        if not target_hits:
            continue
        for h in target_hits:
            abs_start = h.orf.aa_offset + h.aa_start
            rp = h.orf.locus.resolve(abs_start, h.match_len)
            first = next((ref_pos for ref_pos in rp if ref_pos.pos >= 0), rp[0])
            gstrand = h.orf.locus.genomic_strand or h.orf.locus.strand
            cat = gtf.categorize_locus(first, gstrand)
            matched_aa = h.orf.seq[h.aa_start : h.aa_start + h.match_len]
            variant_ids = overlapping_variant_ids(rp)
            segments = _coordinate_segments(rp)
            ref_chrom = first.chrom
            same_chrom_segments = [segment for segment in segments if segment["chrom"] == ref_chrom]
            rows.append(
                {
                    "sample": sample,
                    "peptide": h.query_sequence,
                    "pattern": pat,
                    "query_sequence": h.query_sequence,
                    # I/L-canonical so this is a stable Q_realization join key consistent with parallel._reduce.
                    "resolved_seq": normalize_il(h.resolved_seq),
                    "match_mode": h.match_mode,
                    "length": len(h.resolved_seq),
                    "score": query_scores.get((pat, h.query_sequence), float("nan")),
                    "locus_type": h.orf.locus.track,
                    "allele_path": "alternate" if variant_ids else "reference",
                    "chrom": first.chrom,
                    "start": min(int(segment["start"]) for segment in same_chrom_segments),
                    "end": max(int(segment["end"]) for segment in same_chrom_segments),
                    "segments": json.dumps(segments, separators=(",", ":")),
                    "strand": gstrand,
                    "frame": h.orf.locus.frame,
                    "category": cat,
                    "variant_ids": ";".join(variant_ids),
                    "variant_supported": _variant_supported(matched_aa, rp, ref, gstrand),
                }
            )
    # keep the schema even with zero mapped peptides so downstream column access never KeyErrors
    return pd.DataFrame(rows, columns=PROVENANCE_COLUMNS)


def category_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Count provenance rows (per locus) per category x ``variant_supported``."""
    return table.groupby(["category", "variant_supported"]).size().reset_index(name="count")


def assigned_origin_rows(prov: pd.DataFrame) -> pd.DataFrame:
    """Select realization rows belonging to each peptide's priority origin.

    Parameters
    ----------
    prov : pandas.DataFrame
        Per-locus provenance rows with ``peptide`` and ``category`` columns.

    Returns
    -------
    pandas.DataFrame
        Provenance rows whose category equals the peptide's selected origin, with
        that origin stored in an ``origin`` column.
    """
    if len(prov) == 0:
        return prov.assign(origin=pd.Series(dtype="object"))
    origins = prov.groupby("peptide")["category"].agg(collapse_priority).rename("origin")
    with_origin = prov.join(origins, on="peptide")
    return with_origin[with_origin["category"] == with_origin["origin"]]


def peptide_origin_summary(prov: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-locus provenance to one row per de novo peptide.

    Origin priority is applied before the minimum realization Q-value and genomic
    variant flags are calculated, preventing lower-priority hits from contributing
    evidence to the selected assignment.

    Parameters
    ----------
    prov : pandas.DataFrame
        Per-locus provenance rows.

    Returns
    -------
    pandas.DataFrame
        Peptide-indexed origin summary with ``Q``, ``origin``,
        ``personal_strict``, and ``personal_inclusive`` columns. Strict status
        requires every selected genomic realization to carry a variant; inclusive
        status requires at least one.
    """
    if len(prov) == 0:
        return pd.DataFrame(columns=["Q", "origin", "personal_strict", "personal_inclusive"])
    selected = assigned_origin_rows(prov)
    has_variant = selected["variant_ids"].astype(str).ne("")
    is_genomic = selected["locus_type"].ne("airr")
    return (
        selected.assign(
            _has_variant=has_variant & is_genomic,
            _strict_variant=has_variant | ~is_genomic,
            _has_genomic=is_genomic,
        )
        .groupby("peptide")
        .agg(
            Q=("Q_realization", "min"),
            origin=("origin", "first"),
            _has_genomic=("_has_genomic", "any"),
            personal_strict=("_strict_variant", "all"),
            personal_inclusive=("_has_variant", "any"),
        )
        .assign(personal_strict=lambda table: table["personal_strict"] & table["_has_genomic"])
        .drop(columns="_has_genomic")
    )


def _accepted_peptides(
    psms: pd.DataFrame,
    prov: pd.DataFrame,
    q_cutoff: float,
    min_score: float,
) -> set[str]:
    """Return peptides with one assigned-origin realization passing both gates."""
    selected = assigned_origin_rows(prov)
    if selected.empty:
        return set()
    q_ok = selected["Q_realization"] <= q_cutoff
    if "pattern" in selected and "Pattern" in psms:
        score_keys = set(
            psms.loc[psms["Score"] >= min_score, ["Sequence", "Pattern"]].itertuples(index=False, name=None)
        )
        score_ok = pd.Series(
            (
                (peptide, pattern) in score_keys
                for peptide, pattern in selected[["peptide", "pattern"]].itertuples(index=False, name=None)
            ),
            index=selected.index,
        )
    elif "score" in selected:
        score_ok = selected["score"] >= min_score
    else:
        score_peptides = set(psms.loc[psms["Score"] >= min_score, "Sequence"])
        score_ok = selected["peptide"].isin(score_peptides)
    return set(selected.loc[q_ok & score_ok, "peptide"])


PEPTIDE_CANDIDATE_COLUMNS = [
    "peptide",
    "n_spectra",
    "max_score",
    "mapped",
    "accepted",
    "min_q_realization",
    "origin",
]


def peptide_candidates(psms: pd.DataFrame, prov: pd.DataFrame) -> pd.DataFrame:
    """Build the stable peptide-level handoff table for downstream database searches.

    Every length-valid normalized prediction is retained, including peptides with no match.
    Mapping, acceptance, and assigned origin are annotations only.

    Parameters
    ----------
    psms : pandas.DataFrame
        PSM-level predictions with ``Sequence`` and ``Score`` columns.
    prov : pandas.DataFrame
        Per-locus provenance after genomic FDR and acceptance have been assigned.

    Returns
    -------
    pandas.DataFrame
        One row per normalized peptide with spectrum count, maximum score, and mapping status.
    """
    candidates = (
        psms.groupby("Sequence", sort=False)
        .agg(n_spectra=("Sequence", "size"), max_score=("Score", "max"))
        .rename_axis("peptide")
        .reset_index()
    )
    if candidates.empty:
        return pd.DataFrame(columns=PEPTIDE_CANDIDATE_COLUMNS)

    selected = assigned_origin_rows(prov)
    status = selected.groupby("peptide").agg(
        min_q_realization=("Q_realization", "min"),
        accepted=("accepted", "any"),
        origin=("origin", "first"),
    )
    candidates["mapped"] = candidates["peptide"].isin(status.index)
    candidates = candidates.join(status, on="peptide")
    candidates["accepted"] = candidates["accepted"].astype("boolean").fillna(value=False)
    return candidates[PEPTIDE_CANDIDATE_COLUMNS]


MAPPING_SUMMARY_COLUMNS = ["metric", "count", "q_cutoff", "min_score"]


def mapping_summary(
    psms: pd.DataFrame,
    prov: pd.DataFrame,
    raw_n: int,
    q_cutoff: float,
    *,
    min_score: float = 0.0,
) -> pd.DataFrame:
    """Report raw mapping counts before and after realization FDR control."""
    required = {"score", "Q_realization", "accepted"}
    missing = required - set(prov.columns)
    if missing:
        raise KeyError(f"provenance is missing required columns: {', '.join(sorted(missing))}")

    score_psms = psms[psms["Score"] >= min_score]
    selected = assigned_origin_rows(prov)
    mapped_peptides = set(prov["peptide"])

    if "Pattern" in score_psms.columns and "pattern" in prov.columns:
        mapped_keys = set(prov[["peptide", "pattern"]].itertuples(index=False, name=None))
        accepted_keys = set(
            selected.loc[selected["accepted"], ["peptide", "pattern"]].itertuples(index=False, name=None)
        )
        mapped_psm_count = 0
        accepted_psm_count = 0
        mapped_psm_peptides: set[str] = set()
        accepted_psm_peptides: set[str] = set()
        for peptide, pattern in score_psms[["Sequence", "Pattern"]].itertuples(index=False, name=None):
            key = (peptide, pattern)
            if key in mapped_keys:
                mapped_psm_count += 1
                mapped_psm_peptides.add(peptide)
            if key in accepted_keys:
                accepted_psm_count += 1
                accepted_psm_peptides.add(peptide)
    else:
        accepted_peptides = _accepted_peptides(psms, prov, q_cutoff, min_score)
        mapped_psm_count = int(score_psms["Sequence"].isin(mapped_peptides).sum())
        accepted_psm_count = int(score_psms["Sequence"].isin(accepted_peptides).sum())
        mapped_psm_peptides = set(score_psms["Sequence"]) & mapped_peptides
        accepted_psm_peptides = set(score_psms["Sequence"]) & accepted_peptides

    counts = {
        "input_psms": raw_n,
        "length_valid_psms": len(psms),
        "score_passing_psms": len(score_psms),
        "mapped_psms_before_fdr": mapped_psm_count,
        "accepted_psms_after_fdr": accepted_psm_count,
        "length_valid_peptides": psms["Sequence"].nunique(),
        "score_passing_peptides": score_psms["Sequence"].nunique(),
        "mapped_peptides_before_fdr": len(mapped_psm_peptides),
        "accepted_peptides_after_fdr": len(accepted_psm_peptides),
        "mapping_rows_before_fdr": int((prov["score"] >= min_score).sum()),
        "mapping_rows_after_fdr": int(prov["accepted"].sum()),
    }
    return pd.DataFrame(
        [(metric, int(count), q_cutoff, min_score) for metric, count in counts.items()],
        columns=MAPPING_SUMMARY_COLUMNS,
    )


CATEGORY_SPLIT_COLUMNS = [
    "category",
    "n_spectra",
    "n_peptides",
    "personal_strict_spectra",
    "personal_strict_peptides",
    "personal_inclusive_spectra",
    "personal_inclusive_peptides",
]


def category_public_personal(
    psms: pd.DataFrame,
    prov: pd.DataFrame,
    q_cutoff: float,
    *,
    min_score: float = 0.0,
) -> pd.DataFrame:
    """Accepted spectra & peptides per origin category, with the personal count under BOTH definitions.

    Reports, per category, the totals plus the *personal* count (spectra and peptides) under both the
    strict (every realization carries a VCF variant; no canonical mapping) and inclusive (any realization
    carries a variant) DNA-level definitions; public counts are ``n_spectra/peptides`` minus the personal
    ones. AIRR-assigned IG peptides have no genomic variant evidence. Only spectra with
    ``Score >= min_score`` count, and a peptide with no passing spectra is omitted. Columns:
    :data:`CATEGORY_SPLIT_COLUMNS`.
    """
    per_pep = peptide_origin_summary(prov)
    accepted_peptides = _accepted_peptides(psms, prov, q_cutoff, min_score)
    acc = per_pep.loc[per_pep.index.intersection(accepted_peptides, sort=False)]
    counts = psms.loc[psms["Score"] >= min_score, "Sequence"].value_counts()
    if acc.empty:
        return pd.DataFrame(columns=CATEGORY_SPLIT_COLUMNS)
    acc = acc.assign(
        category=acc["origin"],
        n_spectra=[int(counts[p]) for p in acc.index],
    )
    acc = acc.assign(
        _ps_spec=acc["n_spectra"].where(acc["personal_strict"], 0),
        _pi_spec=acc["n_spectra"].where(acc["personal_inclusive"], 0),
    )
    g = (
        acc.groupby("category")
        .agg(
            n_spectra=("n_spectra", "sum"),
            n_peptides=("n_spectra", "size"),
            personal_strict_spectra=("_ps_spec", "sum"),
            personal_strict_peptides=("personal_strict", "sum"),
            personal_inclusive_spectra=("_pi_spec", "sum"),
            personal_inclusive_peptides=("personal_inclusive", "sum"),
        )
        .reset_index()
    )
    return g[CATEGORY_SPLIT_COLUMNS].astype({c: int for c in CATEGORY_SPLIT_COLUMNS if c != "category"})
