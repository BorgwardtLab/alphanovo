"""Assemble per-peptide provenance and raw mapping summaries."""

import hashlib
import json
from collections.abc import Mapping

import pandas as pd

from kaleidoscope.annotate import CATEGORY_PRIORITY, GtfIndex, collapse_priority
from kaleidoscope.coordinate_map import RefPos, overlapping_variant_ids
from kaleidoscope.search import Hit, normalize_il
from kaleidoscope.translate import is_mitochondrial_contig, translate_frame

_COMP = str.maketrans("ACGTN", "TGCAN")

PROVENANCE_COLUMNS = [
    "sample",
    "peptide",
    "pattern",
    "query_sequence",
    "resolved_seq",
    "match_mode",
    "length",
    "max_source_score",
    "locus_type",
    "allele_path",
    "source_record_id",
    "source_locus",
    "source_sequence_hash",
    "source_start",
    "source_end",
    "chrom",
    "start",
    "end",
    "segments",
    "strand",
    "frame",
    "category",
    "variant_ids",
    "variant_display_ids",
    "variant_supported",
]

PROVENANCE_DTYPES = {
    **dict.fromkeys(
        (
            "sample",
            "peptide",
            "pattern",
            "query_sequence",
            "resolved_seq",
            "match_mode",
            "locus_type",
            "allele_path",
            "source_record_id",
            "source_locus",
            "source_sequence_hash",
            "chrom",
            "segments",
            "strand",
            "category",
            "variant_ids",
            "variant_display_ids",
        ),
        "string",
    ),
    **dict.fromkeys(("length", "source_start", "source_end", "start", "end", "frame"), "int64"),
    "max_source_score": "float64",
    "variant_supported": "bool",
}

REALIZATION_COLUMNS = [
    "pattern",
    "query_sequence",
    "resolved_seq",
    "match_mode",
    "fragment_exact",
    "bag_seeded",
    "category",
    "is_decoy",
    "locus_type",
    "allele_path",
]

REALIZATION_DTYPES = {
    **dict.fromkeys(
        ("pattern", "query_sequence", "resolved_seq", "match_mode", "category", "locus_type", "allele_path"), "string"
    ),
    **dict.fromkeys(("fragment_exact", "bag_seeded", "is_decoy"), "bool"),
}


def cast_provenance_schema(table: pd.DataFrame) -> pd.DataFrame:
    """Cast target provenance to its stable published schema."""
    return table.astype(PROVENANCE_DTYPES)


def cast_realization_schema(table: pd.DataFrame) -> pd.DataFrame:
    """Cast search realizations to their stable internal schema."""
    return table.astype(REALIZATION_DTYPES)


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
    overlapped_variant_ids = set(overlapping_variant_ids(rp))
    if any(event_id in overlapped_variant_ids for ref_pos in rp for event_id, _start, _end in ref_pos.deletion_spans):
        return True
    bases: list[str] = []
    for r in rp:
        if r.is_inserted or r.pos < 0:
            return True
        bases.append(ref[r.chrom][r.pos])
    nt = "".join(bases)
    if gstrand == "-":
        nt = nt.translate(_COMP)
    ref_aa = translate_frame(nt, 0, mitochondrial=is_mitochondrial_contig(rp[0].chrom))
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
            cat = gtf.categorize_path(rp, gstrand)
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
                    "resolved_seq": normalize_il(h.resolved_seq),
                    "match_mode": h.match_mode,
                    "length": len(h.resolved_seq),
                    "max_source_score": query_scores.get((pat, h.query_sequence), float("nan")),
                    "locus_type": h.orf.locus.track,
                    "allele_path": "alternate" if variant_ids else "reference",
                    "source_record_id": "",
                    "source_locus": "",
                    "source_sequence_hash": "",
                    "source_start": -1,
                    "source_end": -1,
                    "chrom": first.chrom,
                    "start": min(int(segment["start"]) for segment in same_chrom_segments),
                    "end": max(int(segment["end"]) for segment in same_chrom_segments),
                    "segments": json.dumps(segments, separators=(",", ":")),
                    "strand": gstrand,
                    "frame": h.orf.locus.frame,
                    "category": cat,
                    "variant_ids": ";".join(variant_ids),
                    "variant_display_ids": "",
                    "variant_supported": _variant_supported(matched_aa, rp, ref, gstrand),
                }
            )
    # keep the schema even with zero mapped peptides so downstream column access never KeyErrors
    return cast_provenance_schema(pd.DataFrame(rows, columns=PROVENANCE_COLUMNS))


def _digest(values: list[object]) -> str:
    payload = json.dumps([None if pd.isna(value) else str(value) for value in values], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def add_mapping_ids(provenance: pd.DataFrame) -> pd.DataFrame:
    """Add stable mapping and physical-locus identifiers to provenance.

    Parameters
    ----------
    provenance : pandas.DataFrame
        Target-only mapping provenance.

    Returns
    -------
    pandas.DataFrame
        Provenance with ``mapping_id`` and ``physical_locus_id`` columns.
        Mapping identity includes the candidate, search track, allele path, reading
        frame, and exact path representation. Physical identity collapses genome and
        transcript representations sharing the same ordered genomic segments.
    """
    missing = set(PROVENANCE_COLUMNS) - set(provenance.columns)
    if missing:
        raise ValueError(f"provenance is missing required columns: {sorted(missing)}")
    result = provenance.copy(deep=False)
    mapping_fields = [
        "peptide",
        "pattern",
        "query_sequence",
        "resolved_seq",
        "length",
        "locus_type",
        "allele_path",
        "source_record_id",
        "source_locus",
        "source_sequence_hash",
        "source_start",
        "source_end",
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
    mapping_ids: list[str] = []
    physical_ids: list[str] = []
    for row in provenance.itertuples(index=False):
        mapping_ids.append(_digest([getattr(row, field) for field in mapping_fields]))
        physical_identity = (
            [
                "airr",
                row.source_record_id,
                row.source_locus,
                row.source_sequence_hash,
                row.source_start,
                row.source_end,
            ]
            if row.locus_type == "airr"
            else ["genomic", row.chrom, row.strand, row.segments]
        )
        physical_ids.append(_digest(physical_identity))
    result.insert(0, "mapping_id", mapping_ids)
    result.insert(1, "physical_locus_id", physical_ids)
    if result["mapping_id"].duplicated().any():
        raise RuntimeError("provenance contains duplicate mapping identities")
    return result.astype({"mapping_id": "string", "physical_locus_id": "string", **PROVENANCE_DTYPES})


PSM_MAPPING_COLUMNS = ["spec_idx", "mapping_id", "physical_locus_id"]
PSM_MAPPING_DTYPES = {
    "spec_idx": "int64",
    "mapping_id": "string",
    "physical_locus_id": "string",
}


def cast_psm_mapping_schema(table: pd.DataFrame) -> pd.DataFrame:
    """Cast spectrum-to-mapping links to their stable published schema."""
    return table.astype(PSM_MAPPING_DTYPES)


def build_psm_mapping_links(compatible: pd.DataFrame, provenance: pd.DataFrame) -> pd.DataFrame:
    """Link every spectrum to all compatible target mapping locations.

    Parameters
    ----------
    compatible : pandas.DataFrame
        Expanded spectrum-realization memberships from the competition stage.
    provenance : pandas.DataFrame
        Target provenance carrying stable mapping identifiers.

    Returns
    -------
    pandas.DataFrame
        Unique ``spec_idx`` x ``mapping_id`` links. No Q-value is copied to a
        mapping row.
    """
    if compatible.empty:
        return cast_psm_mapping_schema(pd.DataFrame(columns=PSM_MAPPING_COLUMNS))
    target_candidates = compatible.loc[~compatible["is_decoy"]].rename(
        columns={"Pattern": "pattern", "Sequence": "query_sequence"}
    )
    if target_candidates.empty:
        return cast_psm_mapping_schema(pd.DataFrame(columns=PSM_MAPPING_COLUMNS))
    if provenance.empty:
        raise RuntimeError("a compatible target realization has no provenance mapping")
    required_provenance = {"mapping_id", "physical_locus_id", *PROVENANCE_COLUMNS}
    missing = required_provenance - set(provenance.columns)
    if missing:
        raise ValueError(f"provenance is missing mapping-link columns: {sorted(missing)}")
    join_fields = ["pattern", "query_sequence", "resolved_seq", "category", "locus_type", "allele_path"]
    candidate_keys = target_candidates[["spec_idx", *join_fields]].drop_duplicates()
    linked = candidate_keys.merge(
        provenance[[*join_fields, "mapping_id", "physical_locus_id"]],
        on=join_fields,
        how="left",
        validate="many_to_many",
    )
    if linked["mapping_id"].isna().any():
        raise RuntimeError("a compatible target realization has no provenance mapping")
    return cast_psm_mapping_schema(linked[PSM_MAPPING_COLUMNS].reset_index(drop=True))


def annotate_psm_locations(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
) -> pd.DataFrame:
    """Attach origin, location-count, and variant-support summaries to PSMs.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum competition and FDR results.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    provenance : pandas.DataFrame
        Target mapping provenance.

    Returns
    -------
    pandas.DataFrame
        PSM results with mapping counts and conservative personal-status flags.
        A primary physical locus is emitted only when exactly one locus remains
        in the preferred origin.
    """
    result = psm_results.copy()
    defaults: dict[str, object] = {
        "n_target_mappings": 0,
        "n_target_physical_loci": 0,
        "n_primary_mappings": 0,
        "n_primary_physical_loci": 0,
        "primary_physical_locus_id": pd.NA,
        "locus_ambiguous": False,
        "variant_compatible": False,
        "variant_dependent": False,
    }
    for column, default in defaults.items():
        result[column] = default
    if psm_mappings.empty:
        return result

    mapping_rows = psm_mappings.merge(
        provenance[["mapping_id", "category", "locus_type", "variant_supported"]],
        on="mapping_id",
        how="left",
        validate="many_to_one",
    )
    target_counts = mapping_rows.groupby("spec_idx").agg(
        n_target_mappings=("mapping_id", "nunique"),
        n_target_physical_loci=("physical_locus_id", "nunique"),
    )
    origins = result[["spec_idx", "primary_origin"]]
    selected = mapping_rows.merge(origins, on="spec_idx", how="left", validate="many_to_one")
    selected = selected.loc[selected["category"].eq(other=selected["primary_origin"]).fillna(value=False)]
    if not selected.empty:
        primary_counts = selected.groupby("spec_idx").agg(
            n_primary_mappings=("mapping_id", "nunique"),
            n_primary_physical_loci=("physical_locus_id", "nunique"),
        )
        primary_id = selected.groupby("spec_idx")["physical_locus_id"].agg(
            lambda values: values.iloc[0] if values.iloc[1:].eq(values.iloc[0]).all() else pd.NA
        )
        genomic = selected.loc[selected["locus_type"].ne("airr")]
        if not genomic.empty:
            variant_status = genomic.groupby("spec_idx")["variant_supported"].agg(
                variant_compatible="any",
                variant_dependent="all",
            )
            result = result.join(variant_status, on="spec_idx", rsuffix="_computed")
            for column in ("variant_compatible", "variant_dependent"):
                computed = f"{column}_computed"
                result[column] = result[computed].eq(other=True) | (result[computed].isna() & result[column])
                result = result.drop(columns=computed)
        result = result.join(primary_counts, on="spec_idx", rsuffix="_computed")
        for column in ("n_primary_mappings", "n_primary_physical_loci"):
            computed = f"{column}_computed"
            result[column] = result[computed].fillna(result[column]).astype(int)
            result = result.drop(columns=computed)
        result["primary_physical_locus_id"] = result["spec_idx"].map(primary_id)

    result = result.join(target_counts, on="spec_idx", rsuffix="_computed")
    for column in ("n_target_mappings", "n_target_physical_loci"):
        computed = f"{column}_computed"
        result[column] = result[computed].fillna(result[column]).astype(int)
        result = result.drop(columns=computed)
    result["locus_ambiguous"] = result["n_primary_physical_loci"].gt(1)
    return result


_ANNOTATED_ORIGINS = frozenset({"CDS", "IG"})
PEPTIDE_CANDIDATE_COLUMNS = [
    "peptide",
    "n_spectra",
    "max_score",
    "mapped",
    "accepted",
    "origin",
    "compatible_origins",
    "precursor_origins",
    "fragment_unresolved_origins",
    "dark_precursor_exclusive",
    "dark_fragment_exclusive",
    "origin_ambiguous",
]


def _json_union(values: pd.Series) -> str:
    union: set[str] = set()
    for value in values:
        if isinstance(value, str):
            union.update(json.loads(value))
    rank = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}
    return json.dumps(sorted(union, key=lambda category: (rank.get(category, len(rank)), category)))


def peptide_candidates(psm_results: pd.DataFrame) -> pd.DataFrame:
    """Build a peptide-level descriptive handoff from calibrated PSM results.

    Statistical confidence remains exclusively in the spectrum-level results.
    """
    rows: list[dict[str, object]] = []
    for peptide, group in psm_results.groupby("Sequence", sort=False):
        accepted = group.loc[group["accepted"]]
        origins = accepted["primary_origin"].dropna()
        if origins.empty:
            origins = group.loc[group["has_target"], "primary_origin"].dropna()
        origin = collapse_priority(origins) if len(origins) else pd.NA
        precursor_origins = _json_union(group["precursor_origins"])
        fragment_origins = _json_union(group["fragment_unresolved_origins"])
        compatible_origins = _json_union(group["compatible_origins"])
        accepted_precursor = _json_union(accepted["precursor_origins"])
        accepted_fragment = _json_union(accepted["fragment_unresolved_origins"])
        origin_values = json.loads(compatible_origins)
        rows.append(
            {
                "peptide": peptide,
                "n_spectra": len(group),
                "max_score": group["Score"].max(),
                "mapped": bool(group["has_target"].any()),
                "accepted": bool(group["accepted"].any()),
                "origin": origin,
                "compatible_origins": compatible_origins,
                "precursor_origins": precursor_origins,
                "fragment_unresolved_origins": fragment_origins,
                "dark_precursor_exclusive": bool(accepted_precursor != "[]")
                and set(json.loads(accepted_precursor)).isdisjoint(_ANNOTATED_ORIGINS),
                "dark_fragment_exclusive": bool(accepted_fragment != "[]")
                and set(json.loads(accepted_fragment)).isdisjoint(_ANNOTATED_ORIGINS),
                "origin_ambiguous": len(origin_values) > 1 or precursor_origins != fragment_origins,
            }
        )
    return pd.DataFrame(rows, columns=PEPTIDE_CANDIDATE_COLUMNS)


MAPPING_SUMMARY_COLUMNS = ["metric", "count", "q_cutoff"]


def mapping_summary(
    psm_results: pd.DataFrame,
    *,
    raw_n: int,
    rank0_n: int,
    q_cutoff: float,
) -> pd.DataFrame:
    """Report spectrum-level mapping, competition, and FDR counts."""
    target = psm_results["has_target"]
    valid_target = psm_results["competition_state"].eq("target") & psm_results["calibration_valid"]
    accepted = psm_results["accepted"]
    collisions = psm_results["competition_state"].eq("target_decoy_collision")
    cross_pool = psm_results["competition_state"].isin(("cross_pool_target", "cross_pool_decoy"))
    counts = {
        "input_prediction_rows": raw_n,
        "rank0_psms": rank0_n,
        "length_valid_psms": len(psm_results),
        "mapped_psms_before_fdr": int(target.sum()),
        "target_only_psms_before_fdr": int(psm_results["competition_state"].eq("target").sum()),
        "decoy_only_psms_before_fdr": int(psm_results["competition_state"].eq("decoy").sum()),
        "unmapped_psms": int(psm_results["competition_state"].eq("unmapped").sum()),
        "target_decoy_collision_psms": int(collisions.sum()),
        "cross_pool_no_call_psms": int(cross_pool.sum()),
        "validly_calibrated_target_psms": int(valid_target.sum()),
        "calibration_failed_psms": int(
            (psm_results["competition_state"].isin(("target", "decoy")) & ~psm_results["calibration_valid"]).sum()
        ),
        "accepted_psms_after_fdr": int(accepted.sum()),
        "length_valid_peptides": psm_results["Sequence"].nunique(),
        "mapped_peptides_before_fdr": psm_results.loc[target, "Sequence"].nunique(),
        "accepted_peptides_after_fdr": psm_results.loc[accepted, "Sequence"].nunique(),
    }
    return pd.DataFrame(
        [(metric, int(count), q_cutoff) for metric, count in counts.items()],
        columns=MAPPING_SUMMARY_COLUMNS,
    )


def mapping_location_summary(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
    q_cutoff: float,
) -> pd.DataFrame:
    """Report mapping, physical-locus, and spectrum-link multiplicities.

    Parameters
    ----------
    psm_results : pandas.DataFrame
        One-row-per-spectrum statistical results.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    provenance : pandas.DataFrame
        Complete target mapping provenance.
    q_cutoff : float
        Applied PSM Q-value threshold.

    Returns
    -------
    pandas.DataFrame
        Mapping summary rows before and after PSM acceptance.
    """
    accepted_spectra = set(psm_results.loc[psm_results["accepted"], "spec_idx"])
    accepted_links = psm_mappings.loc[psm_mappings["spec_idx"].isin(accepted_spectra)]
    counts = {
        "target_mappings_before_fdr": provenance["mapping_id"].nunique(),
        "physical_loci_before_fdr": provenance["physical_locus_id"].nunique(),
        "psm_mapping_links_before_fdr": len(psm_mappings),
        "target_mappings_after_fdr": accepted_links["mapping_id"].nunique(),
        "physical_loci_after_fdr": accepted_links["physical_locus_id"].nunique(),
        "psm_mapping_links_after_fdr": len(accepted_links),
    }
    return pd.DataFrame(
        [(metric, int(count), q_cutoff) for metric, count in counts.items()],
        columns=MAPPING_SUMMARY_COLUMNS,
    )


CATEGORY_SPLIT_COLUMNS = [
    "category",
    "n_spectra",
    "n_peptides",
    "variant_dependent_spectra",
    "variant_dependent_peptides",
    "variant_compatible_spectra",
    "variant_compatible_peptides",
]


def category_public_personal(psm_results: pd.DataFrame) -> pd.DataFrame:
    """Count accepted spectrum-level calls by preferred origin and variant status."""
    accepted = psm_results.loc[psm_results["accepted"]].copy()
    if accepted.empty:
        return pd.DataFrame(columns=CATEGORY_SPLIT_COLUMNS)
    accepted["category"] = accepted["primary_origin"]
    peptide_status = accepted.groupby(["category", "Sequence"], sort=False).agg(
        variant_dependent=("variant_dependent", "all"),
        variant_compatible=("variant_compatible", "any"),
    )
    spectra = accepted.groupby("category", sort=False).agg(
        n_spectra=("spec_idx", "size"),
        variant_dependent_spectra=("variant_dependent", "sum"),
        variant_compatible_spectra=("variant_compatible", "sum"),
    )
    peptides = peptide_status.groupby("category", sort=False).agg(
        n_peptides=("variant_dependent", "size"),
        variant_dependent_peptides=("variant_dependent", "sum"),
        variant_compatible_peptides=("variant_compatible", "sum"),
    )
    result = spectra.join(peptides).reset_index()
    return result[CATEGORY_SPLIT_COLUMNS].astype(
        {column: int for column in CATEGORY_SPLIT_COLUMNS if column != "category"}
    )


def category_summary(
    psm_results: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    provenance: pd.DataFrame,
) -> pd.DataFrame:
    """Count accepted spectrum-to-mapping links by category and variant support."""
    accepted_ids = set(psm_results.loc[psm_results["accepted"], "spec_idx"])
    accepted_links = psm_mappings.loc[psm_mappings["spec_idx"].isin(accepted_ids)]
    if accepted_links.empty:
        return pd.DataFrame(columns=["category", "variant_supported", "count"])
    rows = accepted_links.merge(
        provenance[["mapping_id", "category", "variant_supported"]],
        on="mapping_id",
        how="left",
        validate="many_to_one",
    )
    return rows.groupby(["category", "variant_supported"]).size().reset_index(name="count")
