from pathlib import Path

import pytest

from kaleidoscope.annotate import GtfIndex
from kaleidoscope.parallel import map_peptides
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.sv_junctions import (
    StructuralVariant,
    build_junction_paths,
    read_manta_svs,
)
from kaleidoscope.variants import SmallVariant


def _sv(
    svtype: str,
    *,
    pos: int = 3,
    ref: str = "A",
    alt: str | None = None,
    end: int | None = None,
    inserted: str | None = None,
    left_inserted: str | None = None,
    right_inserted: str | None = None,
    mate_chrom: str | None = None,
    mate_pos: int | None = None,
    mate_bracket: str | None = None,
    local_before_mate: bool | None = None,
) -> StructuralVariant:
    return StructuralVariant(
        chrom="1",
        pos=pos,
        sv_id=f"sv-{svtype.lower()}",
        svtype=svtype,
        ref=ref,
        alt=alt or f"<{svtype}>",
        end=end,
        inserted_sequence=inserted,
        left_inserted_sequence=left_inserted,
        right_inserted_sequence=right_inserted,
        mate_chrom=mate_chrom,
        mate_pos=mate_pos,
        mate_bracket=mate_bracket,
        local_before_mate=local_before_mate,
    )


def _write_vcf(path: Path, rows: list[str]) -> Path:
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n" + "\n".join(rows) + "\n")
    return path


def test_read_manta_svs_keeps_resolved_events_and_collapses_bnd_mates(tmp_path):
    vcf = _write_vcf(
        tmp_path / "manta.vcf",
        [
            "1\t4\tdel\tA\t<DEL>\t.\tPASS\tSVTYPE=DEL;END=12",
            "1\t4\tfiltered\tA\t<INS>\t.\tLowQual\tSVTYPE=INS;SVINSSEQ=CCC",
            "1\t4\tbnd-a\tA\tA[2:3[\t.\tPASS\tSVTYPE=BND;MATEID=bnd-b",
            "2\t3\tbnd-b\tG\t]1:4]G\t.\tPASS\tSVTYPE=BND;MATEID=bnd-a",
            "1\t4\t.\tA\t<INS>\t.\tPASS\tSVTYPE=INS;SVINSSEQ=TTT",
        ],
    )

    variants = read_manta_svs(str(vcf))

    assert [variant.sv_id for variant in variants[:2]] == ["del", "bnd-a"]
    assert variants[1].mate_chrom == "2"
    assert variants[1].mate_pos == 2
    assert variants[1].mate_bracket == "["
    assert variants[1].local_before_mate is True
    assert variants[2].sv_id == "1:4:INS:<INS>"
    assert variants[2].inserted_sequence == "TTT"


def test_read_manta_svs_rejects_unsupported_or_compressed_inputs(tmp_path):
    unsupported = _write_vcf(
        tmp_path / "unsupported.vcf",
        ["1\t4\tinv\tA\t<INV>\t.\tPASS\tSVTYPE=INV;END=8"],
    )
    with pytest.raises(ValueError, match="unsupported PASS structural variant"):
        read_manta_svs(str(unsupported))

    compressed = tmp_path / "compressed.vcf"
    compressed.write_bytes(b"\x1f\x8bnot really a VCF")
    with pytest.raises(ValueError, match="must be uncompressed"):
        read_manta_svs(str(compressed))


def test_symbolic_deletion_and_tandem_duplication_paths_use_vcf_breakpoints():
    reference = {"1": "AAAACCCCGGGGTTTT"}

    deletion = build_junction_paths([_sv("DEL", end=12)], reference, flank=4)[0]
    duplication = build_junction_paths([_sv("DUP", end=12)], reference, flank=4)[0]

    assert deletion.sequence == "AAAATTTT"
    assert deletion.breakpoints == (4,)
    assert deletion.coordinate_map.positions[4].variant_id == "sv-del"
    assert deletion.coordinate_map.positions[4].deletion_spans == (("sv-del", 4, 12),)
    assert duplication.sequence == "GGGGCCCC"
    assert duplication.breakpoints == (4,)
    assert duplication.coordinate_map.positions[3].pos == 11
    assert duplication.coordinate_map.positions[4].pos == 4
    assert duplication.coordinate_map.positions[4].variant_id == "sv-dup"


def test_literal_and_symbolic_insertions_preserve_sequence_and_coordinates():
    reference = {"1": "AAAACCCCGGGGTTTT"}
    literal = _sv("INS", pos=3, ref="AC", alt="ATTC")
    symbolic = _sv("INS", inserted="TGT")

    literal_path = build_junction_paths([literal], reference, flank=4)[0]
    symbolic_path = build_junction_paths([symbolic], reference, flank=4)[0]

    assert literal_path.sequence == "AAAATTCCCC"
    assert literal_path.inserted_indices == frozenset({4, 5})
    assert all(literal_path.coordinate_map.positions[index].is_inserted for index in (4, 5))
    assert {literal_path.coordinate_map.positions[index].pos for index in (4, 5)} == {4}
    assert symbolic_path.sequence == "AAAATGTCCCC"
    assert symbolic_path.breakpoints == (4, 7)
    assert symbolic_path.inserted_indices == frozenset({4, 5, 6})
    assert {symbolic_path.coordinate_map.positions[index].pos for index in (4, 5, 6)} == {4}


def test_partial_insertion_sequences_do_not_invent_unresolved_middle_adjacency():
    reference = {"1": "AAAACCCCGGGGTTTT"}
    variant = _sv("INS", left_inserted="GG", right_inserted="TT")

    paths = build_junction_paths([variant], reference, flank=4)

    assert [path.sequence for path in paths] == ["AAAAGG", "TTCCCC"]
    assert [path.inserted_indices for path in paths] == [frozenset({4, 5}), frozenset({0, 1})]
    assert {path.coordinate_map.positions[index].pos for path in paths for index in path.inserted_indices} == {4}


@pytest.mark.parametrize(
    ("local_before", "bracket", "expected"),
    [
        (True, "[", "ACGGGA"),
        (True, "]", "ACGCAA"),
        (False, "]", "TTGGTA"),
        (False, "[", "TCCGTA"),
    ],
)
def test_bnd_paths_cover_all_four_vcf_orientations(local_before, bracket, expected):
    reference = {"1": "AACGTAAC", "2": "TTGGAACC"}
    variant = _sv(
        "BND",
        pos=3,
        ref="G",
        alt="BND",
        mate_chrom="2",
        mate_pos=2,
        mate_bracket=bracket,
        local_before_mate=local_before,
    )

    path = build_junction_paths([variant], reference, flank=3)[0]

    assert path.sequence == expected
    assert path.breakpoints == (3,)
    assert path.coordinate_map.positions[3].variant_id == "sv-bnd"


def test_map_peptides_branches_nearby_small_variants_across_deletion_junction(tmp_path):
    reference = "ATGGCTNNNAAATAA"
    gtf_path = tmp_path / "coding.gtf"
    gtf_path.write_text('1\ttest\tCDS\t1\t15\t.\t+\t0\tgene_id "g"; transcript_id "tx";\n')
    expected = {
        normalize_il("MAK"): "sv-del",
        normalize_il("MTK"): "sv-del;v1",
        normalize_il("MAE"): "sv-del;v2",
        normalize_il("MTE"): "sv-del;v1;v2",
    }
    queries = {peptide: (peptide,) for peptide in expected}
    searcher = PeptideSearcher(queries)
    deletion = _sv("DEL", pos=5, ref="T", end=9)
    variants = {"1": [SmallVariant(3, "G", "A", "v1"), SmallVariant(9, "A", "G", "v2")]}

    provenance, realizations = map_peptides(
        {"1": reference},
        variants,
        {},
        GtfIndex.from_file(str(gtf_path)),
        searcher,
        {(peptide, peptide): 0.9 for peptide in expected},
        "sample-a",
        structural_variants=[deletion],
        min_len=3,
        max_len=3,
        window_size=100,
        n_workers=1,
    )

    junction_rows = provenance[provenance["locus_type"] == "junction"]
    observed = junction_rows.set_index("peptide")["variant_ids"].to_dict()
    assert observed == expected
    assert set(junction_rows["allele_path"]) == {"alternate"}
    assert (
        junction_rows.loc[junction_rows["peptide"] == normalize_il("MAK"), "segments"].item()
        == '[{"chrom":"1","start":0,"end":6},{"chrom":"1","start":9,"end":12}]'
    )
    realized = realizations[realizations["locus_type"] == "junction"]["resolved_seq"]
    assert set(expected) <= set(realized)
