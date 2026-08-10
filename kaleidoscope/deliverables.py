"""Build the published provenance and mapping-identity tables.

The module has two halves, and they run at opposite ends of the pipeline.

Per-hit row construction runs *inside* the search, not after it. ``_resolve_hit_positions``,
``_project_hit``, ``_HitProjection``, ``_provenance_row`` and ``_realization_row`` are called once
per search hit inside every fork-pool worker; ``parallel._reduce`` is their only caller. They are
the hottest code in the package: one whole projection benchmarks at 639.2 us per hit for a
12-residue hit against a chr1-density GTF index, 85.9% of that inside ``gtf.categorize_path``.
Anyone profiling the search has to read this file, not only ``parallel.py`` and ``search.py``.

Publish-time identity and annotation run once in the parent process, after the search:
``add_mapping_ids``, ``build_psm_mapping_links`` and ``annotate_psm_locations``. Their cost scales
with published rows, not with hits. The descriptive tables built on top of them -- peptide
candidates, mapping and category summaries -- live in ``kaleidoscope.reporting``.

The provenance table is the audit trail of where peptides come from. A locus is one place in the
reference where a peptide's residues can be read off. One provenance row is one (peptide, locus)
pair, carrying the exact genomic segments, strand, reading frame and category. A ``mapping_id``
names one such row; a ``physical_locus_id`` merges rows that name the same stretch of genome
reached by different routes, so a plain chromosome and a spliced transcript laid over it are one
physical locus but two mappings. ``allele_path`` records which copy of the reference the residues
were read off: ``reference`` for the published genome, ``alternate`` for a copy carrying this
donor's own sequence variants, and ``not_applicable`` for AIRR rows, which have no genomic allele.

Two published flags do not mean what their names suggest. Read these before using them.

``variant_compatible`` (one per spectrum, set in :func:`annotate_psm_locations`) means variant
*required*, at the preferred origin only. It is true when at least one preferred-origin genomic
mapping spells the peptide only off the donor's alternate allele. It is not the weak claim
"consistent with a variant".

``variant_dependent`` (same table) is true when the spectrum has at least one preferred-origin
genomic mapping and no genomic mapping in any category spells the peptide off the reference.
``variant_dependent`` implies ``variant_compatible``: with no reference-only mapping anywhere,
every preferred-origin genomic mapping must be variant-supported. The two names read as
independent facts; they are not.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kaleidoscope.annotate import GtfIndex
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
    """Annotation and coordinates shared by every row of one hit."""

    hit: Hit
    ref_positions: tuple[RefPos, ...]
    resolved_seq: str
    matched_aa: str
    strand: str
    category: str
    variant_ids: tuple[str, ...]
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
    """Deduplicate rows while keeping resolved and bag search evidence.

    Parameters
    ----------
    table : pandas.DataFrame
        Table with a ``match_mode`` column. All other columns define row identity.

    Returns
    -------
    pandas.DataFrame
        One row per non-mode identity, in input column order. Rows found by both the
        resolved and bag paths get ``match_mode=\"both\"``.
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
    genomic_strand = hit.orf.locus.genomic_strand or hit.orf.locus.strand
    category = gtf.categorize_path(resolved_positions, genomic_strand)
    return _HitProjection(
        hit=hit,
        ref_positions=tuple(resolved_positions),
        resolved_seq=normalize_il(hit.resolved_seq),
        matched_aa=hit.orf.seq[hit.aa_start : hit.aa_start + hit.match_len],
        strand=genomic_strand,
        category=category,
        variant_ids=projected_variant_ids,
        allele_path="alternate" if projected_variant_ids else "reference",
        fragment_exact="fragment_exact" in hit.search_routes,
        bag_seeded="bag_seeded" in hit.search_routes,
    )


def _locus_extent(ref_positions: Sequence[RefPos]) -> tuple[str, str, int, int]:
    """Build the published coordinate fields of one resolved hit.

    Called from :func:`_provenance_row` rather than :func:`_project_hit` because only target hits
    publish coordinates: collapsing the path into segments and encoding it costs 28.6 us per hit,
    and a decoy hit has no provenance row to spend that on.

    Parameters
    ----------
    ref_positions : sequence of RefPos
        The hit's ordered reference-coordinate path.

    Returns
    -------
    tuple of (str, str, int, int)
        Compact JSON of the genomic segments, the primary chromosome, and the half-open extent
        of the segments lying on that chromosome.
    """
    first = next((ref_pos for ref_pos in ref_positions if ref_pos.pos >= 0), ref_positions[0])
    segments = _coordinate_segments(ref_positions)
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
    return json.dumps(segments, separators=(",", ":")), first.chrom, locus_start, locus_end


def _provenance_row(
    projection: _HitProjection,
    query_scores: Mapping[tuple[str, str], float],
    ref: dict[str, str],
    sample: str,
) -> tuple[object, ...]:
    """Build one schema-ordered compact provenance row from a projected target hit.

    Runs once per non-decoy hit inside every fork-pool worker, from ``parallel._reduce``.
    """
    hit = projection.hit
    segments, chrom, start, end = _locus_extent(projection.ref_positions)
    return (
        sample,
        hit.query_sequence,
        hit.pattern,
        hit.query_sequence,
        projection.resolved_seq,
        hit.match_mode,
        len(hit.resolved_seq),
        float(query_scores.get((hit.pattern, hit.query_sequence), float("nan"))),
        hit.orf.locus.locus_type,
        projection.allele_path,
        "",
        "",
        "",
        -1,
        -1,
        chrom,
        start,
        end,
        segments,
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
        hit.orf.locus.locus_type,
        projection.allele_path,
    )


def _encode_column(values: pd.Series) -> list[str | None]:
    """Render one column of the mapping identity to JSON-ready text, in one vectorized pass.

    One null test per column, never one ``pd.isna`` call per value: at ~190 ns a call, per-value
    testing put tens of seconds of pandas dispatch into a twenty-one-field identity over three
    million rows. The rendered text is a digest input for every published ``mapping_id``, so it
    must stay ``str(value)`` byte for byte.

    Returns ``None`` where the value is missing, otherwise ``str(value)``.
    """
    missing = values.isna().to_numpy()
    raw = values.to_numpy(dtype=object)
    assert len(missing) == len(raw)
    return [None if missing[index] else str(raw[index]) for index in range(len(raw))]


def _digest_encoded(parts: list[str | None]) -> str:
    """Hash one already-rendered identity into the hexadecimal id published for it.

    The compact JSON separators are part of the identity: widening them would change every
    published ``mapping_id`` and ``physical_locus_id``.
    """
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


# A ``mapping_id`` is the digest of these fields rendered in this order. Adding, removing or
# reordering one changes every id in every published provenance table.
_MAPPING_IDENTITY_FIELDS = (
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
)

# Rows rendered at a time. Rendering all twenty-one identity columns for three million rows at
# once held ~500 MB of Python strings that only one row at a time is ever read from.
_MAPPING_ID_CHUNK_ROWS = 65_536


def _physical_identity(encoded: dict[str, list[str | None]], offset: int) -> tuple[str | None, ...]:
    """Name the stretch of sequence one rendered provenance row reads its residues off.

    Genome and transcript rows over the same ordered segments share one identity. An AIRR row has
    no genomic coordinates, so it is named by its source record instead.
    """
    if encoded["locus_type"][offset] == "airr":
        return (
            "airr",
            encoded["source_record_id"][offset],
            encoded["source_locus"][offset],
            encoded["source_sequence_hash"][offset],
            encoded["source_start"][offset],
            encoded["source_end"][offset],
        )
    return ("genomic", encoded["chrom"][offset], encoded["strand"][offset], encoded["segments"][offset])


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
        Mapping identity covers the candidate, sequence source, allele path, reading frame,
        and exact path. Physical identity merges genome and transcript rows that share the
        same ordered genomic segments.

    Raises
    ------
    ValueError
        If a required provenance column is absent.
    RuntimeError
        If two rows carry the same mapping identity.

    Notes
    -----
    Identities are rendered one row chunk at a time, so peak memory holds the rendered columns of
    one chunk rather than of the whole table. Chunking cannot move a published id: rendering is
    per value, the physical-identity cache and the duplicate check span every row, and ids are
    appended in row order.
    """
    missing = set(PROVENANCE_COLUMNS) - set(provenance.columns)
    if missing:
        raise ValueError(f"provenance is missing required columns: {sorted(missing)}")
    rows = len(provenance)
    mapping_ids: list[str] = []
    physical_ids: list[str] = []
    # Far fewer distinct physical identities than rows, so digest each one once instead of hashing
    # three million times. Its nine fields are a subset of the twenty-one rendered above, from the
    # same unmutated frame, so they are reused rather than rendered again.
    physical_digests: dict[tuple[str | None, ...], str] = {}
    for start in range(0, rows, _MAPPING_ID_CHUNK_ROWS):
        stop = min(start + _MAPPING_ID_CHUNK_ROWS, rows)
        encoded = {field: _encode_column(provenance[field].iloc[start:stop]) for field in _MAPPING_IDENTITY_FIELDS}
        columns = [encoded[field] for field in _MAPPING_IDENTITY_FIELDS]
        for offset in range(stop - start):
            mapping_ids.append(_digest_encoded([column[offset] for column in columns]))
            identity = _physical_identity(encoded, offset)
            digest = physical_digests.get(identity)
            if digest is None:
                digest = _digest_encoded(list(identity))
                physical_digests[identity] = digest
            physical_ids.append(digest)
    assert len(mapping_ids) == rows
    assert len(physical_ids) == rows
    result = provenance.copy(deep=False)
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

    Joining on six object columns makes pandas factorize all six on both sides and carry all six
    into a result of several million rows, which is where this stage spent its time. One packed
    ``int64`` key leaves the join one column to hash and only the published columns to build.

    ``right`` defines the code space over ``fields``; ``left`` is mapped into it. A left value
    absent from ``right`` gets a code no right row carries, so it stays unmatched, exactly as an
    equality join leaves it. The two returned keys are equal exactly when every field is equal.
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
        Unique ``spec_idx`` x ``mapping_id`` links. No Q-value is copied to a mapping row.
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

    ``groups`` indexes PSM rows plus one extra bucket for links whose spectrum is not in the PSM
    frame, so reductions run over the flat arrays and drop that trailing bucket instead of
    filtering millions of rows.
    """

    groups: np.ndarray
    mapping_codes: np.ndarray
    physical_codes: np.ndarray
    selected: np.ndarray
    genomic: np.ndarray
    supported: np.ndarray
    # `selected`, `genomic` and `supported` are scoped to the spectrum's preferred origin.
    # `reference_only` is not: it covers every resolved genomic link, in any category, that
    # explains the peptide without a variant. Asking whether a reference explanation exists must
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

    Provenance row positions already number each identity uniquely, so only identities missing
    from provenance need numbers of their own, offset past ``provenance_size``. Links carrying no
    identity keep ``-1`` so that no distinct-value count includes them.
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

    Links and provenance are both counted in millions, so nothing here joins or groups on the
    64-character digest. Hashing each digest once into a provenance row position answers the same
    lookup and leaves every later reduction an integer gather over one array per column.

    Returns one entry per link: group index, identity codes, and the origin and variant masks.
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

    ``groupby(...).nunique()`` factorizes and sorts its value column once per call, so the four
    counts this stage reports cost four passes over millions of rows. Here both counts for one
    column fall out of a single sort: the packed key marks where each ``(group, code)`` run
    starts, and the runs reduce to integer bin counts.

    Group indexes run over ``[0, group_count]`` and the last bucket is discarded. A code of ``-1``
    is missing and counts for nothing. ``selected`` marks links in their spectrum's preferred
    origin, which is the only difference between the two returned counts.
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

    The reported physical locus is the first one the preferred origin reaches, so the position
    must come from link order, not from a sorted reduction.

    ``selected`` marks links in their spectrum's preferred origin; group indexes run over
    ``[0, group_count]``.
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

    A spectrum reports a locus only when its preferred origin resolves to exactly one present
    locus. An ambiguous group, a group whose first link has no locus, and a group that selects
    nothing all stay missing rather than pick one locus out of several.

    ``first`` is the earliest selected link position per PSM row and ``distinct`` the count of
    selected loci there. The result keeps the identifier column's own dtype.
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
        PSM results with mapping counts and two variant flags. A primary physical locus is
        emitted only when exactly one locus remains in the preferred origin.

        ``variant_compatible`` is named more weakly than it behaves: it means variant *required*,
        and only at the preferred origin. It is true when at least one of the spectrum's
        preferred-origin genomic mappings spells the peptide only off the donor's alternate
        allele. A spectrum the reference already explains at its preferred origin is false,
        however many variants sit nearby.

        ``variant_dependent`` is true when the spectrum has at least one preferred-origin genomic
        mapping and no genomic mapping in any category spells the peptide off the reference. It
        implies ``variant_compatible``; the comment on the computation gives the argument.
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
        # `variant_compatible` asks about the preferred origin, so it stays scoped to it: true
        # means the preferred origin has a genomic mapping the reference cannot spell, which is
        # variant-required there, not merely variant-consistent.
        # `variant_dependent` claims no reference explanation exists anywhere, so it must look at
        # every category. On 8 MPNST samples, 3 of 9 variant-dependent spectra had a plain
        # reference explanation in a lower-priority category.
        # `variant_dependent` implies `variant_compatible`: `reference_only` counts every
        # categorized non-AIRR link the reference explains, a superset of the unsupported
        # preferred-origin genomic links, so `reference_only == 0` forces `unsupported == 0`,
        # and `genomic > 0` then gives `genomic > unsupported`.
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
