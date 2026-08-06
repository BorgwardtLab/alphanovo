"""Assemble per-peptide provenance and raw mapping summaries."""

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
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


@dataclass(frozen=True, slots=True)
class _HitProjection:
    """Immutable annotation and coordinate projection shared by all rows for one hit."""

    hit: Hit
    ref_positions: tuple[RefPos, ...]
    resolved_seq: str
    matched_aa: str
    strand: str
    category: str
    variant_ids: tuple[str, ...]
    segments: str
    chrom: str
    start: int
    end: int
    allele_path: str
    fragment_exact: bool
    bag_seeded: bool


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


def _variant_supported(
    matched_aa: str,
    ref_positions: Sequence[RefPos],
    variant_ids: Sequence[str],
    ref: dict[str, str],
    genomic_strand: str,
) -> bool:
    """Return whether the personalized translation differs from the reference here."""
    if not variant_ids:
        return False
    if any(event_id in variant_ids for ref_pos in ref_positions for event_id, _start, _end in ref_pos.deletion_spans):
        return True
    bases: list[str] = []
    for ref_pos in ref_positions:
        if ref_pos.is_inserted or ref_pos.pos < 0:
            return True
        bases.append(ref[ref_pos.chrom][ref_pos.pos])
    nucleotide_sequence = "".join(bases)
    if genomic_strand == "-":
        nucleotide_sequence = nucleotide_sequence.translate(_COMP)
    reference_aa = translate_frame(
        nucleotide_sequence,
        0,
        mitochondrial=is_mitochondrial_contig(ref_positions[0].chrom),
    )
    return normalize_il(reference_aa) != normalize_il(matched_aa)


def _coordinate_segments(ref_positions: Sequence[RefPos]) -> list[dict[str, str | int]]:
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
            segments.append(
                {
                    "chrom": first.chrom,
                    "start": min(pos.pos for pos in current),
                    "end": max(pos.pos for pos in current) + 1,
                }
            )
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


def _resolve_hit_positions(hit: Hit) -> list[RefPos]:
    """Resolve one hit to its ordered reference-coordinate path."""
    absolute_start = hit.orf.aa_offset + hit.aa_start
    return hit.orf.locus.resolve(absolute_start, hit.match_len)


def _project_hit(
    hit: Hit,
    gtf: GtfIndex,
    *,
    resolved_positions: list[RefPos] | None = None,
    variant_ids: Sequence[str] | None = None,
) -> _HitProjection:
    """Annotate one hit, optionally reusing coordinates resolved for ownership."""
    if resolved_positions is None:
        resolved_positions = _resolve_hit_positions(hit)
    projected_variant_ids = tuple(overlapping_variant_ids(resolved_positions) if variant_ids is None else variant_ids)
    first = next((ref_pos for ref_pos in resolved_positions if ref_pos.pos >= 0), resolved_positions[0])
    genomic_strand = hit.orf.locus.genomic_strand or hit.orf.locus.strand
    category = gtf.categorize_path(resolved_positions, genomic_strand)
    segments = _coordinate_segments(resolved_positions)
    locus_start: int | None = None
    locus_end: int | None = None
    for segment in segments:
        if segment["chrom"] != first.chrom:
            continue
        segment_start = int(segment["start"])
        segment_end = int(segment["end"])
        locus_start = segment_start if locus_start is None else min(locus_start, segment_start)
        locus_end = segment_end if locus_end is None else max(locus_end, segment_end)
    if locus_start is None or locus_end is None:
        raise ValueError("resolved hit has no segment on its primary chromosome")
    return _HitProjection(
        hit=hit,
        ref_positions=tuple(resolved_positions),
        resolved_seq=normalize_il(hit.resolved_seq),
        matched_aa=hit.orf.seq[hit.aa_start : hit.aa_start + hit.match_len],
        strand=genomic_strand,
        category=category,
        variant_ids=projected_variant_ids,
        segments=json.dumps(segments, separators=(",", ":")),
        chrom=first.chrom,
        start=locus_start,
        end=locus_end,
        allele_path="alternate" if projected_variant_ids else "reference",
        fragment_exact="fragment_exact" in hit.search_routes,
        bag_seeded="bag_seeded" in hit.search_routes,
    )


def _provenance_row(
    projection: _HitProjection,
    query_scores: Mapping[tuple[str, str], float],
    ref: dict[str, str],
    sample: str,
    *,
    pattern: str | None = None,
) -> tuple[object, ...]:
    """Build one schema-ordered compact provenance row from a projected target hit."""
    hit = projection.hit
    row_pattern = hit.pattern if pattern is None else pattern
    return (
        sample,
        hit.query_sequence,
        row_pattern,
        hit.query_sequence,
        projection.resolved_seq,
        hit.match_mode,
        len(hit.resolved_seq),
        float(query_scores.get((row_pattern, hit.query_sequence), float("nan"))),
        hit.orf.locus.track,
        projection.allele_path,
        "",
        "",
        "",
        -1,
        -1,
        projection.chrom,
        projection.start,
        projection.end,
        projection.segments,
        projection.strand,
        hit.orf.locus.frame,
        projection.category,
        ";".join(projection.variant_ids),
        "",
        _variant_supported(
            projection.matched_aa,
            projection.ref_positions,
            projection.variant_ids,
            ref,
            projection.strand,
        ),
    )


def _realization_row(projection: _HitProjection) -> tuple[object, ...]:
    """Build one schema-ordered compact realization row from a projected hit."""
    hit = projection.hit
    return (
        hit.pattern,
        hit.query_sequence,
        projection.resolved_seq,
        hit.match_mode,
        projection.fragment_exact,
        projection.bag_seeded,
        projection.category,
        hit.orf.locus.is_decoy,
        hit.orf.locus.track,
        projection.allele_path,
    )


def build_provenance_table(
    hits_by_pattern: dict[str, list[Hit]],
    query_scores: Mapping[tuple[str, str], float],
    gtf: GtfIndex,
    ref: dict[str, str],
    sample: str,
) -> pd.DataFrame:
    """Build one provenance row per target locus, without collapsing peptide origin."""
    rows = [
        _provenance_row(_project_hit(hit, gtf), query_scores, ref, sample, pattern=pattern)
        for pattern, hits in hits_by_pattern.items()
        for hit in hits
        if not hit.orf.locus.is_decoy
    ]
    # Keep the schema even with zero mapped peptides so downstream column access never KeyErrors.
    return cast_provenance_schema(pd.DataFrame(rows, columns=PROVENANCE_COLUMNS))


def _digest(values: list[object]) -> str:
    payload = json.dumps([None if pd.isna(value) else str(value) for value in values], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _encode_column(values: pd.Series) -> list[str | None]:
    """Render one column the way :func:`_digest` renders a scalar, in one vectorized pass.

    ``pd.isna`` costs ~190 ns per scalar call and ``_digest`` made one per value, so a
    twenty-field identity over three million rows spent tens of seconds inside pandas
    dispatch alone. Hoisting the null test to one vectorized call per column preserves the
    rendered payload byte for byte, so every ``mapping_id`` is unchanged.

    Parameters
    ----------
    values : pandas.Series
        Column to render.

    Returns
    -------
    list[str | None]
        ``None`` where the value is missing, otherwise ``str(value)``.
    """
    missing = values.isna().to_numpy()
    raw = values.to_numpy(dtype=object)
    assert len(missing) == len(raw)
    return [None if missing[index] else str(raw[index]) for index in range(len(raw))]


def _digest_encoded(parts: list[str | None]) -> str:
    """Digest an already-rendered identity, matching :func:`_digest` exactly."""
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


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
    encoded = [_encode_column(provenance[field]) for field in mapping_fields]
    mapping_ids = [_digest_encoded([column[index] for column in encoded]) for index in range(len(provenance))]

    # Physical identity collapses to far fewer distinct values than rows, so digest each distinct
    # identity once and map it back rather than hashing three million times. Its nine columns are
    # a subset of the twenty-one encoded above, taken from the same unmutated frame, so they are
    # reused rather than re-encoded: the second pass measured 0.882 s of a 9.075 s stage at
    # 401,854 rows and held a further 474 MB, for byte-identical digests.
    physical_encoded = dict(zip(mapping_fields, encoded, strict=True))
    physical_ids: list[str] = []
    digest_cache: dict[tuple[str | None, ...], str] = {}
    for index in range(len(provenance)):
        if physical_encoded["locus_type"][index] == "airr":
            identity: tuple[str | None, ...] = (
                "airr",
                physical_encoded["source_record_id"][index],
                physical_encoded["source_locus"][index],
                physical_encoded["source_sequence_hash"][index],
                physical_encoded["source_start"][index],
                physical_encoded["source_end"][index],
            )
        else:
            identity = (
                "genomic",
                physical_encoded["chrom"][index],
                physical_encoded["strand"][index],
                physical_encoded["segments"][index],
            )
        cached = digest_cache.get(identity)
        if cached is None:
            cached = _digest_encoded(list(identity))
            digest_cache[identity] = cached
        physical_ids.append(cached)
    assert len(mapping_ids) == len(provenance)
    assert len(physical_ids) == len(provenance)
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


_PACKED_KEY_SPAN = 2**62


def _join_key_codes(right: pd.DataFrame, left: pd.DataFrame, fields: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Pack an equality join over many string columns into one integer key per side.

    Joining on six object-dtype columns makes pandas factorize all six on both sides and
    then carry all six into a result of several million rows, which is where this stage
    spent its time. Packing the same equality classes into a single ``int64`` key leaves
    the join one integer column to hash and only the published columns to materialize.

    Parameters
    ----------
    right : pandas.DataFrame
        Frame whose distinct values define the shared code space.
    left : pandas.DataFrame
        Frame mapped into that code space. A value absent from ``right`` takes a code no
        right row can carry, so it stays unmatched exactly as an equality join leaves it.
    fields : list of str
        Equality-join columns, present in both frames.

    Returns
    -------
    tuple of numpy.ndarray
        Left and right integer keys, equal exactly when every field is equal.
    """
    assert fields, "an equality join needs at least one field"
    assert len(set(fields)) == len(fields), "join fields must be distinct"
    left_key = np.zeros(len(left), dtype=np.int64)
    right_key = np.zeros(len(right), dtype=np.int64)
    span = 1
    for field in fields:
        codes, values = pd.factorize(right[field], use_na_sentinel=False)
        stride = len(values) + 1
        if span * stride > _PACKED_KEY_SPAN:
            right_key, packed = pd.factorize(right_key, use_na_sentinel=False)
            repacked = pd.Index(packed).get_indexer(left_key)
            left_key = np.where(repacked < 0, len(packed), repacked)
            span = len(packed) + 1
        assert span * stride <= _PACKED_KEY_SPAN, "packed join key would overflow int64"
        left_codes = pd.Index(values).get_indexer(left[field])
        left_key = left_key * stride + np.where(left_codes < 0, len(values), left_codes)
        right_key = right_key * stride + codes
        span *= stride
    return left_key, right_key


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
    left_key, right_key = _join_key_codes(provenance, candidate_keys, join_fields)
    linked = pd.DataFrame({"spec_idx": candidate_keys["spec_idx"].to_numpy(), "join_key": left_key}).merge(
        pd.DataFrame(
            {
                "join_key": right_key,
                "mapping_id": provenance["mapping_id"].array,
                "physical_locus_id": provenance["physical_locus_id"].array,
            }
        ),
        on="join_key",
        how="left",
    )
    assert len(left_key) == len(candidate_keys)
    assert len(linked) >= len(candidate_keys), "a left join cannot drop a candidate spectrum"
    if linked["mapping_id"].isna().any():
        raise RuntimeError("a compatible target realization has no provenance mapping")
    return cast_psm_mapping_schema(linked[PSM_MAPPING_COLUMNS].reset_index(drop=True))


@dataclass(frozen=True, slots=True)
class _LinkArrays:
    """Integer-coded columns for every spectrum-to-mapping link.

    ``groups`` indexes PSM rows and carries one bucket past the last PSM row for links
    whose spectrum is absent from the PSM frame, so every reduction can run over the flat
    arrays and discard that one trailing bucket instead of filtering millions of rows.
    """

    groups: np.ndarray
    mapping_codes: np.ndarray
    physical_codes: np.ndarray
    selected: np.ndarray
    genomic: np.ndarray
    supported: np.ndarray
    # `selected`, `genomic` and `supported` are all scoped to the spectrum's preferred origin.
    # `reference_only` is not: it covers every resolved genomic link, in any category, that
    # explains the peptide without a variant. Asking "does a reference explanation exist" has to
    # look outside the preferred origin, or a peptide the reference already explains in a
    # lower-priority category gets published as variant-dependent.
    reference_only: np.ndarray


def _mapping_codes(
    mapping_ids: pd.Series,
    rows: np.ndarray,
    matched: np.ndarray,
    provenance_size: int,
) -> np.ndarray:
    """Number every link by mapping identity, leaving absent identities uncounted.

    Provenance row positions already number each identity uniquely, so only links whose
    identity is missing from provenance need numbering of their own, and links carrying no
    identity keep ``-1`` so that no distinct-value count includes them.

    Parameters
    ----------
    mapping_ids : pandas.Series
        Mapping identity of every link.
    rows : numpy.ndarray
        Provenance row position per link, ``-1`` where the identity was not found.
    matched : numpy.ndarray
        Whether each link resolved to a provenance row.
    provenance_size : int
        Number of provenance rows, used to offset codes for absent identities.

    Returns
    -------
    numpy.ndarray
        One code per link, distinct per identity and ``-1`` where the identity is missing.
    """
    assert len(rows) == len(matched)
    assert provenance_size >= 0
    codes = rows.astype(np.int64)
    if matched.all():
        return codes
    absent, _ = pd.factorize(mapping_ids.to_numpy(dtype=object)[~matched])
    codes[~matched] = np.where(absent < 0, -1, absent + provenance_size)
    return codes


def _link_arrays(result: pd.DataFrame, psm_mappings: pd.DataFrame, provenance: pd.DataFrame) -> _LinkArrays:
    """Resolve every spectrum-to-mapping link to integer codes with one pass per column.

    This stage used to merge millions of links against millions of provenance rows on a
    sixty-four character digest and then group the merged frame four times. The merge built
    five object columns nobody reads; hashing the digest once into provenance row positions
    answers the same lookup and leaves every later reduction an integer gather.

    Parameters
    ----------
    result : pandas.DataFrame
        PSM frame carrying ``spec_idx`` and ``primary_origin``.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    provenance : pandas.DataFrame
        Target mapping provenance.

    Returns
    -------
    _LinkArrays
        Group index, identity codes, and origin and variant masks, one entry per link.
    """
    provenance_ids = pd.Index(provenance["mapping_id"])
    if not provenance_ids.is_unique:
        raise RuntimeError("provenance contains duplicate mapping identities")
    spectra = pd.Index(result["spec_idx"])
    if not spectra.is_unique:
        raise RuntimeError("psm_results must contain exactly one row per spec_idx")
    rows = provenance_ids.get_indexer(psm_mappings["mapping_id"])
    matched = rows >= 0
    located = np.where(matched, rows, len(provenance))
    spec_positions = spectra.get_indexer(psm_mappings["spec_idx"])
    groups = np.where(spec_positions < 0, len(result), spec_positions)
    category_codes, categories = pd.factorize(provenance["category"])
    origins = np.append(pd.Index(categories).get_indexer(result["primary_origin"]), -1)
    link_categories = np.append(category_codes, -1)[located]
    selected = (link_categories >= 0) & (link_categories == origins[groups])
    airr = np.append(provenance["locus_type"].eq(other="airr").fillna(value=False).to_numpy(dtype=bool), False)
    supported = np.append(provenance["variant_supported"].to_numpy(dtype=bool), False)
    assert len(airr) == len(provenance) + 1
    assert not np.any(located > len(provenance)), "a link cannot point past the padded provenance slot"
    physical_codes, _ = pd.factorize(psm_mappings["physical_locus_id"])
    return _LinkArrays(
        groups=groups,
        mapping_codes=_mapping_codes(psm_mappings["mapping_id"], rows, matched, len(provenance)),
        physical_codes=physical_codes,
        selected=selected,
        genomic=selected & ~airr[located],
        supported=supported[located],
        reference_only=(link_categories >= 0) & ~airr[located] & ~supported[located],
    )


def _group_distinct_counts(
    groups: np.ndarray,
    codes: np.ndarray,
    selected: np.ndarray,
    group_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Count distinct present codes per group, over all links and over selected links.

    ``groupby(...).nunique()`` factorizes its value column and sorts the links once per
    call, so the four counts this stage reports used to cost four passes over millions of
    rows. Both counts for one value column fall out of a single sort here: the packed key
    marks where each ``(group, code)`` run starts and the runs reduce to integer bin counts.

    Parameters
    ----------
    groups : numpy.ndarray
        Group index per link in ``[0, group_count]``, where ``group_count`` is discarded.
    codes : numpy.ndarray
        Value code per link; ``-1`` marks a missing value, which no count includes.
    selected : numpy.ndarray
        Links belonging to their spectrum's preferred origin.
    group_count : int
        Number of reported groups.

    Returns
    -------
    tuple of numpy.ndarray
        Distinct codes per group over all links, and over selected links only.
    """
    assert len(groups) == len(codes)
    assert len(groups) == len(selected)
    assert len(groups) > 0, "empty link arrays have no groups to reduce"
    stride = int(codes.max()) + 2
    assert (group_count + 1) * stride < _PACKED_KEY_SPAN, "packed group key would overflow int64"
    order = np.argsort(groups * stride + codes, kind="stable")
    sorted_groups = groups[order]
    sorted_codes = codes[order]
    opens = np.empty(len(order), dtype=bool)
    opens[0] = True
    np.not_equal(sorted_groups[1:], sorted_groups[:-1], out=opens[1:])
    opens[1:] |= sorted_codes[1:] != sorted_codes[:-1]
    starts = np.flatnonzero(opens)
    present = sorted_codes[starts] >= 0
    run_groups = sorted_groups[starts]
    total = np.bincount(run_groups[present], minlength=group_count + 1)
    chosen = present & np.logical_or.reduceat(selected[order], starts)
    primary = np.bincount(run_groups[chosen], minlength=group_count + 1)
    return total[:group_count], primary[:group_count]


def _first_selected_position(groups: np.ndarray, selected: np.ndarray, group_count: int) -> np.ndarray:
    """Locate each group's earliest selected link, or ``-1`` when it selects none.

    The reported physical locus is the first one a spectrum's preferred origin reaches, so
    the position has to come from link order and not from any sorted reduction.

    Parameters
    ----------
    groups : numpy.ndarray
        Group index per link in ``[0, group_count]``.
    selected : numpy.ndarray
        Links belonging to their spectrum's preferred origin.
    group_count : int
        Number of reported groups.

    Returns
    -------
    numpy.ndarray
        Earliest selected link position per group, or ``-1`` when none is selected.
    """
    assert len(groups) == len(selected)
    assert group_count >= 0
    positions = np.flatnonzero(selected)[::-1]
    first = np.full(group_count + 1, -1, dtype=np.int64)
    first[groups[positions]] = positions
    return first[:group_count]


def _primary_locus_ids(
    result: pd.DataFrame,
    psm_mappings: pd.DataFrame,
    first: np.ndarray,
    distinct: np.ndarray,
) -> pd.Series:
    """Name each spectrum's single preferred-origin physical locus, or nothing.

    A spectrum reports a locus only when its preferred origin resolves to exactly one
    present locus, so an ambiguous group, a group whose first link has no locus, and a
    group that selects nothing all stay missing rather than take one locus out of several.

    Parameters
    ----------
    result : pandas.DataFrame
        PSM frame carrying ``spec_idx``.
    psm_mappings : pandas.DataFrame
        Spectrum-to-target mapping links.
    first : numpy.ndarray
        Earliest selected link position per PSM row, or ``-1``.
    distinct : numpy.ndarray
        Distinct selected physical loci per PSM row.

    Returns
    -------
    pandas.Series
        Physical locus identifier per PSM row, in the identifier column's own dtype.
    """
    assert len(first) == len(distinct)
    assert len(first) == len(result)
    present = first >= 0
    values = psm_mappings["physical_locus_id"].array.take(first[present])
    values[distinct[present] != 1] = pd.NA
    located = pd.Series(values, index=result["spec_idx"].to_numpy()[present])
    return result["spec_idx"].map(located)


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

    links = _link_arrays(result, psm_mappings, provenance)
    spectra = len(result)
    target_mappings, primary_mappings = _group_distinct_counts(
        links.groups, links.mapping_codes, links.selected, spectra
    )
    target_loci, primary_loci = _group_distinct_counts(links.groups, links.physical_codes, links.selected, spectra)
    assert len(target_mappings) == spectra
    assert not np.any(primary_loci > target_loci), "a preferred origin cannot reach more loci than the spectrum does"
    if links.selected.any():
        first = _first_selected_position(links.groups, links.selected, spectra)
        genomic = np.bincount(links.groups[links.genomic], minlength=spectra + 1)[:spectra]
        unsupported = np.bincount(links.groups[links.genomic & ~links.supported], minlength=spectra + 1)[:spectra]
        # `variant_compatible` asks about the preferred origin, so it stays scoped to it.
        # `variant_dependent` claims no reference explanation exists at all, so it has to look at
        # every category. Measured on 8 MPNST samples, 3 of 9 variant-dependent spectra had a
        # plain reference explanation sitting in a lower-priority category.
        reference_only = np.bincount(links.groups[links.reference_only], minlength=spectra + 1)[:spectra]
        result["variant_compatible"] = genomic > unsupported
        result["variant_dependent"] = (genomic > 0) & (reference_only == 0)
        result["n_primary_mappings"] = primary_mappings
        result["n_primary_physical_loci"] = primary_loci
        result["primary_physical_locus_id"] = _primary_locus_ids(result, psm_mappings, first, primary_loci)

    result["n_target_mappings"] = target_mappings
    result["n_target_physical_loci"] = target_loci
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


_CATEGORY_RANK = {category: position for position, category in enumerate(CATEGORY_PRIORITY)}


def _json_union(values: Iterable[object]) -> str:
    """Union JSON category lists into one ordered JSON array.

    Takes any iterable rather than a Series so callers can pass a plain list sliced out of
    a column array; building a pandas object per peptide group is what made this stage slow.
    """
    union: set[str] = set()
    for value in values:
        if isinstance(value, str):
            union.update(json.loads(value))
    return json.dumps(sorted(union, key=lambda category: (_CATEGORY_RANK.get(category, len(_CATEGORY_RANK)), category)))


def peptide_candidates(psm_results: pd.DataFrame) -> pd.DataFrame:
    """Build a peptide-level descriptive handoff from calibrated PSM results.

    Statistical confidence remains exclusively in the spectrum-level results.
    """
    # Grouping with pandas here cost 50 s on only 47k rows: every peptide built a group
    # DataFrame plus an `accepted` slice plus six Series operations, and a pandas slice costs
    # ~100-300 us of block-manager overhead whatever its length. Column arrays plus integer
    # index groups do the same work without constructing a single intermediate pandas object.
    sequences = psm_results["Sequence"].to_numpy(dtype=object)
    scores = psm_results["Score"].to_numpy(dtype=float)
    accepted_flags = psm_results["accepted"].to_numpy(dtype=bool)
    target_flags = psm_results["has_target"].to_numpy(dtype=bool)
    primary_origins = psm_results["primary_origin"].to_numpy(dtype=object)
    compatible_column = psm_results["compatible_origins"].to_numpy(dtype=object)
    precursor_column = psm_results["precursor_origins"].to_numpy(dtype=object)
    fragment_column = psm_results["fragment_unresolved_origins"].to_numpy(dtype=object)
    assert len(sequences) == len(psm_results)
    assert len(scores) == len(psm_results)

    # dict preserves first-appearance order, matching groupby(..., sort=False)
    groups: dict[object, list[int]] = {}
    for index, sequence in enumerate(sequences):
        groups.setdefault(sequence, []).append(index)

    rows: list[dict[str, object]] = []
    for peptide, indexes in groups.items():
        assert indexes
        accepted_indexes = [index for index in indexes if accepted_flags[index]]
        origins = [primary_origins[index] for index in accepted_indexes if not pd.isna(primary_origins[index])]
        if not origins:
            origins = [
                primary_origins[index]
                for index in indexes
                if target_flags[index] and not pd.isna(primary_origins[index])
            ]
        origin = collapse_priority(origins) if origins else pd.NA
        precursor_origins = _json_union(precursor_column[index] for index in indexes)
        fragment_origins = _json_union(fragment_column[index] for index in indexes)
        compatible_origins = _json_union(compatible_column[index] for index in indexes)
        accepted_precursor = _json_union(precursor_column[index] for index in accepted_indexes)
        accepted_fragment = _json_union(fragment_column[index] for index in accepted_indexes)
        finite_scores = [scores[index] for index in indexes if scores[index] == scores[index]]
        rows.append(
            {
                "peptide": peptide,
                "n_spectra": len(indexes),
                "max_score": max(finite_scores) if finite_scores else float("nan"),
                "mapped": any(target_flags[index] for index in indexes),
                "accepted": bool(accepted_indexes),
                "origin": origin,
                "compatible_origins": compatible_origins,
                "precursor_origins": precursor_origins,
                "fragment_unresolved_origins": fragment_origins,
                "dark_precursor_exclusive": bool(accepted_precursor != "[]")
                and set(json.loads(accepted_precursor)).isdisjoint(_ANNOTATED_ORIGINS),
                "dark_fragment_exclusive": bool(accepted_fragment != "[]")
                and set(json.loads(accepted_fragment)).isdisjoint(_ANNOTATED_ORIGINS),
                "origin_ambiguous": len(json.loads(compatible_origins)) > 1 or precursor_origins != fragment_origins,
            }
        )
    assert len(rows) == len(groups)
    return pd.DataFrame(rows, columns=PEPTIDE_CANDIDATE_COLUMNS)


MAPPING_SUMMARY_COLUMNS = ["metric", "count", "q_cutoff"]


def mapping_summary(
    psm_results: pd.DataFrame,
    *,
    raw_n: int,
    rank0_n: int,
    q_cutoff: float,
) -> pd.DataFrame:
    """Report spectrum-level mapping, competition, and FDR counts.

    Error control is applied per spectrum. `accepted_peptides_after_fdr` and the other collapsed
    counts are therefore "distinct X among PSMs accepted at the PSM-level q_cutoff", not counts
    controlled at their own unit. Collapsing inflates the realized rate by the spectra-per-peptide
    multiplicity, which is published implicitly as
    `accepted_psms_after_fdr / accepted_peptides_after_fdr`; it measured 1.083 on the eight MPNST
    samples, so the peptide-level rate is 1.08% at a 1% PSM-level cutoff.
    """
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
        Mapping summary rows before and after PSM acceptance. Like `mapping_summary`, these are
        collapsed counts over spectra accepted at the PSM-level cutoff, not counts controlled at
        the mapping or locus unit. They inherit the PSM error rate only while fan-out is
        independent of confidence, which measured true on the MPNST cohort (1.93 physical loci per
        accepted PSM, flat across every confidence decile, Spearman rho 0.02 against Q). A change
        to candidate generation that made low-confidence spectra fan out more would break that
        inheritance silently, so the ratio is worth re-measuring whenever the searcher changes.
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
    # No `validate="many_to_one"` here: it rescans all three million provenance mapping_ids
    # for uniqueness on every call (12.9 s of this stage's 14.5 s) to join a few thousand
    # accepted links. `add_mapping_ids` already raises on a duplicate mapping_id at the point
    # the column is built, which is the one place the invariant can actually be violated.
    rows = accepted_links.merge(
        provenance[["mapping_id", "category", "variant_supported"]],
        on="mapping_id",
        how="left",
    )
    return rows.groupby(["category", "variant_supported"]).size().reset_index(name="count")
