"""Sequence-resolved junction paths from Manta structural-variant VCF records."""

import bisect
import re
from dataclasses import dataclass, replace
from pathlib import Path

from loguru import logger

from kaleidoscope.coordinate_map import RefPos
from kaleidoscope.orf import revcomp
from kaleidoscope.variant_paths import PositionMap, SequenceVariant, enumerate_variant_paths
from kaleidoscope.variants import SmallVariant

_BND = re.compile(r"^([ACGTNacgtn]*)([\[\]])([^\[\]:]+):(\d+)([\[\]])([ACGTNacgtn]*)$")
_SUPPORTED_TYPES = {"DEL", "DUP", "INS", "BND"}


@dataclass(frozen=True)
class StructuralVariant:
    """One PASS Manta structural-variant record in 0-based coordinates."""

    chrom: str
    pos: int
    sv_id: str
    svtype: str
    ref: str
    alt: str
    end: int | None
    inserted_sequence: str | None = None
    left_inserted_sequence: str | None = None
    right_inserted_sequence: str | None = None
    mate_chrom: str | None = None
    mate_pos: int | None = None
    mate_bracket: str | None = None
    local_before_mate: bool | None = None
    mate_id: str | None = None


@dataclass(frozen=True)
class JunctionPath:
    """One searchable rearranged contig with exact coordinate provenance."""

    sequence: str
    coordinate_map: PositionMap
    sv_id: str
    svtype: str
    breakpoints: tuple[int, ...]
    inserted_indices: frozenset[int]


def _parse_info(info: str) -> dict[str, str]:
    return {key: value for item in info.split(";") if "=" in item for key, value in [item.split("=", 1)]}


def _stable_id(chrom: str, pos1: int, svtype: str, alt: str) -> str:
    return f"{chrom}:{pos1}:{svtype}:{alt}"


def _bnd_inserted_sequence(pre: str, suffix: str, ref: str) -> tuple[bool, str]:
    if pre:
        if not pre.upper().startswith(ref.upper()):
            raise ValueError(f"BND ALT local prefix {pre!r} does not start with REF {ref!r}")
        return True, pre[len(ref) :].upper()
    if not suffix.upper().endswith(ref.upper()):
        raise ValueError(f"BND ALT local suffix {suffix!r} does not end with REF {ref!r}")
    return False, suffix[: len(suffix) - len(ref)].upper()


def read_manta_svs(path: str) -> list[StructuralVariant]:  # noqa: C901, PLR0912
    """Read and canonicalize PASS Manta DEL, DUP, INS, and BND records.

    Paired BND rows describe the same adjacency from opposite sides. When both mates pass,
    only the lexicographically first record is retained; six-frame junction translation already
    searches both orientations. Literal replacement alleles and Manta's complete or partial
    insertion-sequence INFO fields are preserved.

    Parameters
    ----------
    path : str
        Path to an uncompressed Manta ``.vcf`` file.

    Returns
    -------
    list[StructuralVariant]
        Canonical structural events in file order.
    """
    vcf_path = Path(path)
    if vcf_path.suffix.lower() != ".vcf":
        raise ValueError(f"structural-variant input must be an uncompressed .vcf file: {path}")
    with vcf_path.open("rb") as handle:
        if handle.read(2) == b"\x1f\x8b":
            raise ValueError(f"structural-variant input must be uncompressed: {path}")

    parsed: list[StructuralVariant] = []
    with vcf_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 8:
                raise ValueError(f"malformed Manta VCF row {line_number}: expected at least 8 columns")
            chrom, pos_text, raw_id, ref, alt, _qual, filt, info_text = fields[:8]
            if filt != "PASS":
                continue
            if "," in alt:
                raise ValueError(f"multiallelic structural variant at {chrom}:{pos_text} is not supported")
            info = _parse_info(info_text)
            svtype = info.get("SVTYPE", "")
            if svtype not in _SUPPORTED_TYPES:
                raise ValueError(f"unsupported PASS structural variant type {svtype!r} at {chrom}:{pos_text}")
            pos1 = int(pos_text)
            sv_id = raw_id if raw_id != "." else _stable_id(chrom, pos1, svtype, alt)
            end = int(info["END"]) if "END" in info else None
            mate_chrom = None
            mate_pos = None
            mate_bracket = None
            local_before_mate = None
            inserted_sequence = info.get("SVINSSEQ")
            if svtype == "BND":
                match = _BND.fullmatch(alt)
                if match is None:
                    raise ValueError(f"invalid BND ALT {alt!r} at {chrom}:{pos_text}")
                pre, first_bracket, mate_chrom, mate_pos_text, second_bracket, suffix = match.groups()
                if first_bracket != second_bracket:
                    raise ValueError(f"mismatched BND brackets in ALT {alt!r} at {chrom}:{pos_text}")
                mate_pos = int(mate_pos_text) - 1
                mate_bracket = first_bracket
                local_before_mate, alt_inserted = _bnd_inserted_sequence(pre, suffix, ref)
                if inserted_sequence is not None and inserted_sequence.upper() != alt_inserted:
                    raise ValueError(
                        f"BND {sv_id} ALT insertion {alt_inserted!r} disagrees with SVINSSEQ {inserted_sequence!r}"
                    )
                inserted_sequence = alt_inserted or None
            elif svtype in {"DEL", "DUP"} and end is None:
                raise ValueError(f"{svtype} {sv_id} is missing required END")
            parsed.append(
                StructuralVariant(
                    chrom=chrom,
                    pos=pos1 - 1,
                    sv_id=sv_id,
                    svtype=svtype,
                    ref=ref.upper(),
                    alt=alt.upper(),
                    end=end,
                    inserted_sequence=inserted_sequence.upper() if inserted_sequence else None,
                    left_inserted_sequence=info.get("LEFT_SVINSSEQ", "").upper() or None,
                    right_inserted_sequence=info.get("RIGHT_SVINSSEQ", "").upper() or None,
                    mate_chrom=mate_chrom,
                    mate_pos=mate_pos,
                    mate_bracket=mate_bracket,
                    local_before_mate=local_before_mate,
                    mate_id=info.get("MATEID"),
                )
            )

    passing_ids = {variant.sv_id for variant in parsed}
    return [
        variant
        for variant in parsed
        if variant.svtype != "BND" or variant.mate_id not in passing_ids or variant.sv_id < variant.mate_id
    ]


def _reference_part(
    reference: dict[str, str],
    chrom: str,
    start: int,
    end: int,
    *,
    reverse: bool = False,
) -> tuple[str, list[RefPos]]:
    if chrom not in reference:
        raise ValueError(f"structural variant references contig {chrom!r}, absent from the reference FASTA")
    sequence = reference[chrom]
    bounded_start = max(0, start)
    bounded_end = min(len(sequence), end)
    if bounded_start >= bounded_end:
        return "", []
    part = sequence[bounded_start:bounded_end]
    positions = [RefPos(chrom, pos, None, is_inserted=False) for pos in range(bounded_start, bounded_end)]
    if reverse:
        return revcomp(part), positions[::-1]
    return part, positions


def _ending_at(
    reference: dict[str, str], chrom: str, pos: int, flank: int, *, reverse: bool = False
) -> tuple[str, list[RefPos]]:
    return _reference_part(reference, chrom, pos - flank + 1, pos + 1, reverse=reverse)


def _starting_at(
    reference: dict[str, str], chrom: str, pos: int, flank: int, *, reverse: bool = False
) -> tuple[str, list[RefPos]]:
    return _reference_part(reference, chrom, pos, pos + flank, reverse=reverse)


def _trim_literal(pos: int, ref: str, alt: str) -> tuple[int, int, str]:
    prefix = 0
    while prefix < len(ref) and prefix < len(alt) and ref[prefix] == alt[prefix]:
        prefix += 1
    suffix = 0
    while (
        suffix < len(ref) - prefix
        and suffix < len(alt) - prefix
        and ref[len(ref) - suffix - 1] == alt[len(alt) - suffix - 1]
    ):
        suffix += 1
    alt_end = len(alt) - suffix if suffix else len(alt)
    return pos + prefix, pos + len(ref) - suffix, alt[prefix:alt_end]


def _join(  # noqa: PLR0913
    sv: StructuralVariant,
    left: tuple[str, list[RefPos]],
    inserted: str,
    right: tuple[str, list[RefPos]],
    *,
    deletion_span: tuple[int, int] | None = None,
    event_pos: int | None = None,
) -> JunctionPath:
    left_sequence, left_positions = left
    right_sequence, right_positions = right
    inserted_start = len(left_sequence)
    inserted_positions = [
        RefPos(sv.chrom, sv.pos if event_pos is None else event_pos, sv.sv_id, is_inserted=True) for _ in inserted
    ]
    positions = left_positions + inserted_positions + right_positions
    right_start = inserted_start + len(inserted)
    if right_positions:
        marker = right_positions[0]
        deletion_spans = marker.deletion_spans
        if deletion_span is not None:
            deletion_spans += ((sv.sv_id, deletion_span[0], deletion_span[1]),)
        positions[right_start] = replace(marker, variant_id=sv.sv_id, deletion_spans=deletion_spans)
    breakpoints = tuple(
        dict.fromkeys(boundary for boundary in (inserted_start, right_start) if 0 < boundary < len(positions))
    )
    inserted_indices = frozenset(range(inserted_start, right_start))
    return JunctionPath(
        sequence=left_sequence + inserted + right_sequence,
        coordinate_map=PositionMap(tuple(positions)),
        sv_id=sv.sv_id,
        svtype=sv.svtype,
        breakpoints=breakpoints,
        inserted_indices=inserted_indices,
    )


def _literal_path(sv: StructuralVariant, reference: dict[str, str], flank: int) -> JunctionPath:
    observed = reference[sv.chrom][sv.pos : sv.pos + len(sv.ref)]
    if observed.upper() != sv.ref:
        raise ValueError(
            f"structural variant {sv.sv_id} REF mismatch at {sv.chrom}:{sv.pos + 1}: "
            f"VCF has {sv.ref!r}, FASTA has {observed!r}"
        )
    start, end, inserted = _trim_literal(sv.pos, sv.ref, sv.alt)
    left = _reference_part(reference, sv.chrom, start - flank, start)
    right = _reference_part(reference, sv.chrom, end, end + flank)
    deletion_span = (start, end) if end > start else None
    return _join(sv, left, inserted, right, deletion_span=deletion_span, event_pos=start)


def build_junction_paths(  # noqa: C901, PLR0912, PLR0915
    structural_variants: list[StructuralVariant],
    reference: dict[str, str],
    flank: int,
) -> list[JunctionPath]:
    """Build every sequence-resolved rearranged junction required for peptide search.

    Literal REF/ALT records are represented exactly. Symbolic DEL and tandem-DUP records use
    POS/END breakpoint semantics. BND orientation follows the four VCF breakend forms. Complete
    insertions use ``SVINSSEQ``; when Manta reports only ``LEFT_SVINSSEQ`` and
    ``RIGHT_SVINSSEQ``, two boundary paths are emitted without inventing an adjacency across the
    unresolved middle sequence.

    Parameters
    ----------
    structural_variants : list[StructuralVariant]
        Canonical PASS Manta events.
    reference : dict[str, str]
        Reference chromosome sequences.
    flank : int
        Nucleotide context retained on each side of a junction.

    Returns
    -------
    list[JunctionPath]
        Searchable structural-ALT paths with per-base coordinate provenance.
    """
    paths: list[JunctionPath] = []
    for sv in structural_variants:
        if sv.chrom not in reference:
            raise ValueError(f"structural variant {sv.sv_id} uses contig {sv.chrom!r}, absent from the FASTA")
        observed_anchor = reference[sv.chrom][sv.pos : sv.pos + len(sv.ref)]
        if observed_anchor.upper() != sv.ref:
            raise ValueError(
                f"structural variant {sv.sv_id} REF mismatch at {sv.chrom}:{sv.pos + 1}: "
                f"VCF has {sv.ref!r}, FASTA has {observed_anchor!r}"
            )
        is_literal = not sv.alt.startswith("<") and sv.svtype != "BND"
        if is_literal:
            paths.append(_literal_path(sv, reference, flank))
            continue
        if sv.svtype == "DEL":
            start = sv.pos + 1
            end = sv.end
            assert end is not None
            left = _reference_part(reference, sv.chrom, start - flank, start)
            right = _reference_part(reference, sv.chrom, end, end + flank)
            paths.append(
                _join(
                    sv,
                    left,
                    sv.inserted_sequence or "",
                    right,
                    deletion_span=(start, end),
                    event_pos=start,
                )
            )
        elif sv.svtype == "DUP":
            start = sv.pos + 1
            end = sv.end
            assert end is not None
            left = _reference_part(reference, sv.chrom, end - flank, end)
            right = _reference_part(reference, sv.chrom, start, start + flank)
            paths.append(_join(sv, left, sv.inserted_sequence or "", right, event_pos=start))
        elif sv.svtype == "INS":
            insertion_point = sv.pos + 1
            left = _reference_part(reference, sv.chrom, insertion_point - flank, insertion_point)
            right = _reference_part(reference, sv.chrom, insertion_point, insertion_point + flank)
            if sv.inserted_sequence:
                paths.append(_join(sv, left, sv.inserted_sequence, right, event_pos=insertion_point))
            elif sv.left_inserted_sequence or sv.right_inserted_sequence:
                if sv.left_inserted_sequence:
                    paths.append(_join(sv, left, sv.left_inserted_sequence, ("", []), event_pos=insertion_point))
                if sv.right_inserted_sequence:
                    paths.append(_join(sv, ("", []), sv.right_inserted_sequence, right, event_pos=insertion_point))
            else:
                logger.warning("INS {} has no resolved insertion sequence; skipping", sv.sv_id)
        else:
            assert sv.svtype == "BND"
            assert sv.mate_chrom is not None
            assert sv.mate_pos is not None
            assert sv.mate_bracket is not None
            assert sv.local_before_mate is not None
            if sv.local_before_mate:
                left = _ending_at(reference, sv.chrom, sv.pos, flank)
                right = (
                    _starting_at(reference, sv.mate_chrom, sv.mate_pos, flank)
                    if sv.mate_bracket == "["
                    else _ending_at(reference, sv.mate_chrom, sv.mate_pos, flank, reverse=True)
                )
            else:
                right = _starting_at(reference, sv.chrom, sv.pos, flank)
                left = (
                    _ending_at(reference, sv.mate_chrom, sv.mate_pos, flank)
                    if sv.mate_bracket == "]"
                    else _starting_at(reference, sv.mate_chrom, sv.mate_pos, flank, reverse=True)
                )
            event_pos = sv.pos + 1 if sv.local_before_mate else sv.pos
            paths.append(_join(sv, left, sv.inserted_sequence or "", right, event_pos=event_pos))
    return paths


def _project_small_variant(path: JunctionPath, chrom: str, variant: SmallVariant) -> list[SequenceVariant]:
    projected: list[SequenceVariant] = []
    positions = path.coordinate_map.positions
    ref_length = len(variant.ref)
    if ref_length == 0:
        for axis_pos in range(1, len(positions)):
            left = positions[axis_pos - 1]
            right = positions[axis_pos]
            if left.chrom != chrom or right.chrom != chrom:
                continue
            if left.pos + 1 == variant.pos == right.pos:
                alt = variant.alt
            elif right.pos + 1 == variant.pos == left.pos:
                alt = revcomp(variant.alt)
            else:
                continue
            projected.append(
                SequenceVariant(
                    axis_pos,
                    "",
                    alt,
                    variant.vid,
                    chrom,
                    variant.pos,
                    variant.pos,
                    variant.pos,
                )
            )
        return projected

    for axis_pos in range(len(positions) - ref_length + 1):
        span = positions[axis_pos : axis_pos + ref_length]
        if any(position.is_inserted or position.chrom != chrom for position in span):
            continue
        forward = all(position.pos == variant.pos + offset for offset, position in enumerate(span))
        reverse = all(position.pos == variant.pos + ref_length - offset - 1 for offset, position in enumerate(span))
        ref = variant.ref if forward else revcomp(variant.ref) if reverse else ""
        if not ref or path.sequence[axis_pos : axis_pos + ref_length].upper() != ref.upper():
            continue
        projected.append(
            SequenceVariant(
                axis_pos,
                ref,
                variant.alt if forward else revcomp(variant.alt),
                variant.vid,
                chrom,
                variant.pos,
                variant.pos + ref_length,
                variant.pos,
            )
        )
    return projected


def _has_variant_id(position: RefPos, variant_id: str) -> bool:
    return variant_id in (position.variant_id or "").split(";")


def _candidate_small_variants(
    path: JunctionPath,
    variants: dict[str, list[SmallVariant]],
) -> list[tuple[str, SmallVariant]]:
    candidates: dict[tuple[str, int, str, str, str], tuple[str, SmallVariant]] = {}
    run_chrom: str | None = None
    run_positions: list[int] = []

    def add_run() -> None:
        if run_chrom is None or not run_positions:
            return
        chrom_variants = variants.get(run_chrom, [])
        low = min(run_positions)
        high = max(run_positions) + 1
        first = bisect.bisect_left(chrom_variants, low, key=lambda variant: variant.pos)
        last = bisect.bisect_right(chrom_variants, high, key=lambda variant: variant.pos)
        for variant in chrom_variants[first:last]:
            key = (run_chrom, variant.pos, variant.ref, variant.alt, variant.vid)
            candidates[key] = (run_chrom, variant)

    previous_pos: int | None = None
    for position in path.coordinate_map.positions:
        if position.is_inserted:
            add_run()
            run_chrom = None
            run_positions = []
            previous_pos = None
            continue
        continues = run_chrom == position.chrom and previous_pos is not None and abs(position.pos - previous_pos) == 1
        if not continues:
            add_run()
            run_chrom = position.chrom
            run_positions = []
        run_positions.append(position.pos)
        previous_pos = position.pos
    add_run()
    return list(candidates.values())


def enumerate_junction_variant_paths(
    path: JunctionPath,
    variants: dict[str, list[SmallVariant]],
) -> list[JunctionPath]:
    """Enumerate REF/ALT combinations for small variants on an SV junction path.

    Structural ALT sequence is fixed while every projected nearby small variant branches
    independently. This matches the local sequence-DAG model used by Peptide-PRISM rather than
    imposing one all-ALT pseudohaplotype.

    Parameters
    ----------
    path : JunctionPath
        Sequence-resolved structural-ALT path.
    variants : dict[str, list[SmallVariant]]
        Small variants keyed by reference chromosome.

    Returns
    -------
    list[JunctionPath]
        The unchanged junction plus every distinct reachable small-variant combination.
    """
    projected = [
        sequence_variant
        for chrom, variant in _candidate_small_variants(path, variants)
        for sequence_variant in _project_small_variant(path, chrom, variant)
    ]
    if not projected:
        return [path]

    sentinel_id = "\0structural-anchor"
    sentinel = SequenceVariant(0, "", "", sentinel_id, "", 0, 0, 0)
    reach = len(path.sequence) + sum(len(variant.alt) for variant in projected) + 1
    expanded: list[JunctionPath] = []
    seen: set[tuple[str, tuple[RefPos, ...]]] = set()
    for variant_path in enumerate_variant_paths(
        path.sequence,
        [sentinel, *projected],
        reach,
        path.coordinate_map.personalized_to_ref,
    ):
        key = (variant_path.sequence, variant_path.coordinate_map.positions)
        if key in seen:
            continue
        seen.add(key)
        positions = variant_path.coordinate_map.positions
        inserted_indices = frozenset(
            index
            for index, position in enumerate(positions)
            if position.is_inserted and _has_variant_id(position, path.sv_id)
        )
        breakpoints = tuple(
            index for index, position in enumerate(positions) if index > 0 and _has_variant_id(position, path.sv_id)
        )
        expanded.append(
            JunctionPath(
                variant_path.sequence,
                variant_path.coordinate_map,
                path.sv_id,
                path.svtype,
                breakpoints,
                inserted_indices,
            )
        )
    return expanded
