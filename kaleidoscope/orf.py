"""ORFs that can resolve amino-acid ranges back to reference coordinates."""

from __future__ import annotations

from dataclasses import dataclass

from kaleidoscope.coordinate_map import RefPos, SupportsRefLookup
from kaleidoscope.translate import iter_orfs, translate_frame

_COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq: str) -> str:
    """Return the reverse complement of ``seq`` (N maps to N)."""
    return seq.translate(_COMP)[::-1]


@dataclass(frozen=True)
class OrfLocus:
    track: str
    strand: str
    frame: int
    chrom_len: int
    coord_map: SupportsRefLookup
    is_decoy: bool = False
    genomic_strand: str | None = None
    local_frame: int | None = None

    def _personalized_pos(self, nt_index_in_frame: int) -> int:
        """Map a translated-frame offset to this locus's coordinate-map axis."""
        local_frame = self.frame if self.local_frame is None else self.local_frame
        rc_pos = local_frame + nt_index_in_frame
        if self.strand == "+":
            return rc_pos
        return self.chrom_len - 1 - rc_pos

    def resolve(self, aa_start: int, aa_len: int) -> list[RefPos]:
        return [
            self.coord_map.personalized_to_ref(self._personalized_pos(k))
            for k in range(aa_start * 3, (aa_start + aa_len) * 3)
        ]


@dataclass(frozen=True)
class Orf:
    seq: str
    aa_offset: int
    locus: OrfLocus


def six_frame_orfs(  # noqa: PLR0913  (sequence-axis translation contract)
    seq: str,
    coord_map: SupportsRefLookup,
    min_len: int,
    *,
    is_decoy: bool = False,
    axis_start: int = 0,
    axis_length: int | None = None,
    mapping_reversed: bool = False,
) -> list[Orf]:
    """Return all stop-free ORFs (both strands, three frames each) of ``seq``.

    Parameters
    ----------
    seq : str
        Sequence slice to translate.
    coord_map : SupportsRefLookup
        Map from positions in ``seq`` back to the reference.
    min_len : int
        Minimum ORF length in amino acids.
    is_decoy : bool, optional
        Mark the produced loci as decoy, by default ``False``.
    axis_start : int, optional
        Start of ``seq`` on its full source axis. The default is ``0``.
    axis_length : int, optional
        Length of the full source axis. Defaults to ``len(seq)``.
    mapping_reversed : bool, optional
        Whether increasing ``seq`` positions map to decreasing genomic positions.
        This only affects the reported genomic strand. The default is ``False``.

    Returns
    -------
    list[Orf]
        ORFs with loci able to resolve amino-acid ranges to reference coordinates.
    """
    out: list[Orf] = []
    n = len(seq)
    full_length = n if axis_length is None else axis_length
    for strand, translated_seq in (("+", seq), ("-", revcomp(seq))):
        strand_start = axis_start if strand == "+" else full_length - axis_start - n
        for local_frame in (0, 1, 2):
            aa = translate_frame(translated_seq, local_frame)
            global_frame = (strand_start + local_frame) % 3
            genomic_strand = ("-" if strand == "+" else "+") if mapping_reversed else strand
            locus = OrfLocus(
                "genome",
                strand,
                global_frame,
                n,
                coord_map,
                is_decoy,
                genomic_strand=genomic_strand,
                local_frame=local_frame,
            )
            for aa_offset, orf in iter_orfs(aa, min_len):
                out.append(Orf(orf, aa_offset, locus))
    return out
