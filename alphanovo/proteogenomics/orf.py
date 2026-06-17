"""ORFs that can resolve amino-acid ranges back to reference coordinates."""

from __future__ import annotations

from dataclasses import dataclass, field

from alphanovo.proteogenomics.coordinate_map import CoordinateMap, RefPos, SupportsRefLookup
from alphanovo.proteogenomics.translate import iter_orfs, translate_frame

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
    extra: dict = field(default_factory=dict)

    def _personalized_pos(self, nt_index_in_frame: int) -> int:
        """nt_index_in_frame is 0-based within the translated (possibly rc) sequence after `frame`."""
        rc_pos = self.frame + nt_index_in_frame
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


def six_frame_orfs(
    chrom: str, seq: str, coord_map: CoordinateMap, min_len: int, *, is_decoy: bool = False
) -> list[Orf]:
    """Return all stop-free ORFs (both strands, three frames each) of ``seq``.

    Parameters
    ----------
    chrom : str
        Chromosome name (unused for resolution but kept for symmetry).
    seq : str
        Personalized chromosome sequence.
    coord_map : CoordinateMap
        Map from personalized positions back to the reference.
    min_len : int
        Minimum ORF length in amino acids.
    is_decoy : bool, optional
        Mark the produced loci as decoy, by default ``False``.

    Returns
    -------
    list[Orf]
        ORFs with loci able to resolve amino-acid ranges to reference coordinates.
    """
    out: list[Orf] = []
    n = len(seq)
    for strand, s in (("+", seq), ("-", revcomp(seq))):
        for frame in (0, 1, 2):
            aa = translate_frame(s, frame)
            locus = OrfLocus("genome", strand, frame, n, coord_map, is_decoy)
            for aa_offset, orf in iter_orfs(aa, min_len):
                out.append(Orf(orf, aa_offset, locus))
    return out
