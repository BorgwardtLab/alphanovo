"""ORFs that can resolve amino-acid ranges back to reference coordinates."""

from collections.abc import Iterator
from dataclasses import dataclass

from kaleidoscope.coordinate_map import RefPos, SupportsRefLookup
from kaleidoscope.translate import iter_orfs, translate_frame

_COMP = str.maketrans("ACGTN", "TGCAN")


def revcomp(seq: str) -> str:
    """Return the reverse complement of ``seq`` (N maps to N)."""
    return seq.translate(_COMP)[::-1]


@dataclass(frozen=True)
class OrfLocus:
    locus_type: str
    strand: str
    frame: int
    chrom_len: int
    coord_map: SupportsRefLookup | None
    is_decoy: bool = False
    genomic_strand: str | None = None
    local_frame: int | None = None

    def axis_positions(self, aa_start: int, aa_len: int) -> list[int]:
        """Return source-axis nucleotide positions for an amino-acid interval."""
        local_frame = self.frame if self.local_frame is None else self.local_frame
        positions = range(
            local_frame + aa_start * 3,
            local_frame + (aa_start + aa_len) * 3,
        )
        if self.strand == "+":
            return list(positions)
        return [self.chrom_len - 1 - position for position in positions]

    def resolve(self, aa_start: int, aa_len: int) -> list[RefPos]:
        assert self.coord_map is not None, "AIRR ORFs have no reference-coordinate axis"
        return [self.coord_map.personalized_to_ref(position) for position in self.axis_positions(aa_start, aa_len)]


@dataclass(frozen=True)
class Orf:
    seq: str
    aa_offset: int
    locus: OrfLocus


def iter_six_frame_orfs(  # noqa: PLR0913  (sequence-axis translation contract)
    seq: str,
    coord_map: SupportsRefLookup,
    min_len: int,
    *,
    is_decoy: bool = False,
    axis_start: int = 0,
    axis_length: int | None = None,
    mapping_reversed: bool = False,
    mitochondrial: bool = False,
) -> Iterator[Orf]:
    """Yield stop-free ORFs from both strands and all three frames.

    Parameters
    ----------
    seq : str
        Sequence slice to translate.
    coord_map : SupportsRefLookup
        Map from positions in ``seq`` back to the reference.
    min_len : int
        Minimum ORF length in amino acids.
    is_decoy : bool, optional
        Mark the produced loci as decoy.
    axis_start : int, optional
        Start of ``seq`` on its full source axis.
    axis_length : int, optional
        Length of the full source axis. Defaults to ``len(seq)``.
    mapping_reversed : bool, optional
        Whether increasing ``seq`` positions map to decreasing genomic positions.
    mitochondrial : bool, optional
        Use the vertebrate mitochondrial genetic code.

    Yields
    ------
    Orf
        ORFs with loci able to resolve amino-acid ranges to reference coordinates.
    """
    sequence_length = len(seq)
    full_length = sequence_length if axis_length is None else axis_length
    for strand, translated_seq in (("+", seq), ("-", revcomp(seq))):
        strand_start = axis_start if strand == "+" else full_length - axis_start - sequence_length
        for local_frame in (0, 1, 2):
            amino_acids = translate_frame(translated_seq, local_frame, mitochondrial=mitochondrial)
            global_frame = (strand_start + local_frame) % 3
            genomic_strand = ("-" if strand == "+" else "+") if mapping_reversed else strand
            locus = OrfLocus(
                "genome",
                strand,
                global_frame,
                sequence_length,
                coord_map,
                is_decoy,
                genomic_strand=genomic_strand,
                local_frame=local_frame,
            )
            for amino_acid_offset, orf_sequence in iter_orfs(amino_acids, min_len):
                yield Orf(orf_sequence, amino_acid_offset, locus)


def six_frame_orfs(  # noqa: PLR0913  (sequence-axis translation contract)
    seq: str,
    coord_map: SupportsRefLookup,
    min_len: int,
    *,
    is_decoy: bool = False,
    axis_start: int = 0,
    axis_length: int | None = None,
    mapping_reversed: bool = False,
    mitochondrial: bool = False,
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
        Mark the produced loci as decoy.
    axis_start : int, optional
        Start of ``seq`` on its full source axis.
    axis_length : int, optional
        Length of the full source axis. Defaults to ``len(seq)``.
    mapping_reversed : bool, optional
        Whether increasing ``seq`` positions map to decreasing genomic positions.
    mitochondrial : bool, optional
        Use the vertebrate mitochondrial genetic code.

    Returns
    -------
    list[Orf]
        ORFs with loci able to resolve amino-acid ranges to reference coordinates.
    """
    return list(
        iter_six_frame_orfs(
            seq,
            coord_map,
            min_len,
            is_decoy=is_decoy,
            axis_start=axis_start,
            axis_length=axis_length,
            mapping_reversed=mapping_reversed,
            mitochondrial=mitochondrial,
        )
    )
