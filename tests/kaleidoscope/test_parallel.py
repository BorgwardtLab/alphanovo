import json

import numpy as np
import pandas as pd
import pytest

import kaleidoscope.parallel as parallel_module
from kaleidoscope.annotate import GtfIndex
from kaleidoscope.coordinate_map import build_personalized_chromosome
from kaleidoscope.deliverables import add_mapping_ids
from kaleidoscope.orf import revcomp
from kaleidoscope.parallel import map_peptides
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import Exon, build_transcript_orfs
from kaleidoscope.translate import CODON_TABLE, translate_frame
from kaleidoscope.variants import SmallVariant

_INV = {v: k for k, v in CODON_TABLE.items()}


def _kmers(seq: str, k: int = 9) -> set[str]:
    """All I/L-normalized k-mers in the 6-frame (both-strand) translation of ``seq``."""
    out: set[str] = set()
    for s in (seq, revcomp(seq)):
        for fr in (0, 1, 2):
            for chunk in translate_frame(s, fr).split("*"):
                nc = normalize_il(chunk)
                out.update(nc[i : i + k] for i in range(len(nc) - k + 1))
    return out


def _ref_with_peptide_at_codon_50() -> str:
    # 50 Gly codons (no stop) then MACKDEFGHLK then a stop -> one ORF; peptide starts at nt 150
    return "GGG" * 50 + "".join(_INV[a] for a in "MACKDEFGHLK") + "TAA"


def _coding_gtf(tmp_path, n: int) -> GtfIndex:
    p = tmp_path / "g.gtf"
    p.write_text(
        f'1\ts\tgene\t1\t{n}\t.\t+\t.\tgene_biotype "protein_coding";\n'
        f'1\ts\texon\t1\t{n}\t.\t+\t.\ttranscript_id "tx"; gene_biotype "protein_coding";\n'
        f'1\ts\tCDS\t1\t{n}\t.\t+\t0\ttranscript_id "tx"; gene_biotype "protein_coding";\n'
    )
    return GtfIndex.from_file(str(p))


def _queries(*patterns):
    return {pattern: (normalize_il(pattern),) for pattern in patterns}


def _query_scores(scores):
    return {(pattern, normalize_il(pattern)): score for pattern, score in scores.items()}


def test_progress_results_report_periodically_and_at_completion(monkeypatch):
    times = iter([0.0, 30.0, 61.0, 62.0])
    messages = []
    units = [parallel_module._Unit("genome", "1", "reference", index, index + 1) for index in range(3)]
    results = [([], []), ([], []), ([], [])]
    monkeypatch.setattr(parallel_module, "monotonic", lambda: next(times))
    monkeypatch.setattr(
        parallel_module.logger,
        "info",
        lambda message, *args: messages.append((message, args)),
    )

    assert list(parallel_module._progress_results(iter(results), units, worker_count=2)) == results
    assert messages[0][1][:2] == (3, 2)
    assert [args[:2] for _message, args in messages[1:]] == [(2, 3), (3, 3)]


def test_variant_genome_units_are_count_bounded_without_splitting_one_position(monkeypatch):
    monkeypatch.setattr(parallel_module, "_VARIANT_GENOME_BATCH_SIZE", 3)
    variants = [SmallVariant(position, "A", "C", f"v{index}") for index, position in enumerate((1, 2, 3, 3, 4, 9, 10))]

    _paths, units = parallel_module._build_work_units({"1": "A" * 12}, {"1": variants}, {}, window_size=5)

    variant_units = [unit for unit in units if unit.kind == "variant_genome"]
    assert [(unit.start, unit.end) for unit in variant_units] == [(0, 4), (4, 12)]


def test_rejects_variant_contigs_absent_from_reference():
    searcher = PeptideSearcher(_queries("MACK"))

    with pytest.raises(ValueError, match="absent from the reference"):
        map_peptides(
            {"1": "ATGGCTTGTTAA"},
            {"chr1": [SmallVariant(3, "G", "A", "variant")]},
            {},
            GtfIndex(),
            searcher,
            _query_scores({"MACK": 0.9}),
            "sample",
            n_workers=1,
        )


def test_windowing_and_worker_count_are_equivalent(tmp_path):
    ref = {"1": _ref_with_peptide_at_codon_50()}
    gtf = _coding_gtf(tmp_path, len(ref["1"]))
    pep = normalize_il("MACKDEFGHLK")  # canonical I form, as the pipeline stores it
    searcher = PeptideSearcher(_queries(pep))
    scores = _query_scores({pep: 0.9})

    def prov(window_size, n_workers):
        table, _realizations = map_peptides(
            ref, {}, {}, gtf, searcher, scores, "d", window_size=window_size, n_workers=n_workers
        )
        return table

    one_window = prov(10_000, 1)  # whole contig in one window, serial
    many_windows = prov(100, 1)  # peptide (nt 150) owned by a non-zero window
    forked = prov(100, 2)  # multi-window across a fork pool

    assert (one_window["peptide"] == pep).any()
    for other in (many_windows, forked):
        assert (other["peptide"] == pep).any()
        row_other = other[other["peptide"] == pep].iloc[0]
        row_one = one_window[one_window["peptide"] == pep].iloc[0]
        assert row_other["category"] == row_one["category"] == "CDS"
        assert int(row_other["start"]) == int(row_one["start"]) == 150


def _biotype_gtf(tmp_path, spans) -> GtfIndex:
    lines = []
    for index, (s, e, bt) in enumerate(spans):  # spans: (start1, end, biotype)
        transcript_id = f"tx{index}"
        lines.append(f'1\ts\tgene\t{s}\t{e}\t.\t+\t.\tgene_biotype "{bt}";')
        lines.append(f'1\ts\tCDS\t{s}\t{e}\t.\t+\t0\ttranscript_id "{transcript_id}"; gene_biotype "{bt}";')
    p = tmp_path / "b.gtf"
    p.write_text("\n".join(lines) + "\n")
    return GtfIndex.from_file(str(p))


def test_gtf_ig_gene_remains_genomic_cds_without_airr(tmp_path):
    pep = normalize_il("ACDEFGHIK")
    ref = {"1": "GGG" * 5 + "".join(_INV[a] for a in "ACDEFGHIK") + "TAA"}
    gtf = _biotype_gtf(tmp_path, [(1, len(ref["1"]), "IG_C_gene")])
    prov, _realizations = map_peptides(
        ref, {}, {}, gtf, PeptideSearcher(_queries(pep)), _query_scores({pep: 0.9}), "sample-a", n_workers=1
    )
    row = prov[prov["peptide"] == pep].iloc[0]
    assert row["category"] == "CDS"


def test_pattern_fans_out_to_two_loci(tmp_path):
    block = "GGG" * 3 + "".join(_INV[a] for a in "ACDEFGHIK") + "TAA"
    ref = {"1": block + "GGG" + block}  # peptide present twice
    gtf = _coding_gtf(tmp_path, len(ref["1"]))
    pep = normalize_il("ACDEFGHIK")
    prov, realizations = map_peptides(
        ref,
        {},
        {},
        gtf,
        PeptideSearcher(_queries(pep)),
        _query_scores({pep: 0.9}),
        "d",
        window_size=10_000,
        n_workers=1,
    )
    assert (prov["peptide"] == pep).sum() == 2  # two loci -> two rows
    assert (realizations["resolved_seq"] == pep).any()


def test_decoy_realization_is_flagged(tmp_path):
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), size=900))
    decoy_only = sorted(_kmers(seq[::-1]) - _kmers(seq))
    pep = decoy_only[0]
    gtf = _coding_gtf(tmp_path, len(seq))
    prov, realizations = map_peptides(
        {"1": seq},
        {},
        {},
        gtf,
        PeptideSearcher(_queries(pep)),
        _query_scores({pep: 0.5}),
        "d",
        window_size=10_000,
        n_workers=1,
    )
    assert len(prov) == 0  # no target hit
    decoy_rows = realizations[realizations["resolved_seq"] == pep]
    assert len(decoy_rows) and bool(decoy_rows["is_decoy"].all())


def _sorted_frame(frame):
    return frame.sort_values(list(frame.columns)).reset_index(drop=True)


def test_all_records_are_window_size_independent(tmp_path):
    rng = np.random.default_rng(7)
    seq = "".join(rng.choice(list("ACGT"), size=900))
    target = sorted(_kmers(seq) - _kmers(seq[::-1]))[0]
    decoy = sorted(_kmers(seq[::-1]) - _kmers(seq))[0]
    gtf = _coding_gtf(tmp_path, len(seq))
    searcher = PeptideSearcher(_queries(target, decoy))
    common = (
        {"1": seq},
        {},
        {},
        gtf,
        searcher,
        _query_scores({target: 0.9, decoy: 0.8}),
        "d",
    )

    whole = map_peptides(*common, window_size=10_000, n_workers=1)
    windowed = map_peptides(*common, window_size=97, n_workers=1)

    pd.testing.assert_frame_equal(_sorted_frame(whole[0]), _sorted_frame(windowed[0]))
    pd.testing.assert_frame_equal(_sorted_frame(whole[1]), _sorted_frame(windowed[1]))


def test_reference_and_alternate_paths_are_both_reported(tmp_path):
    reference = "ATGGCTTGTAAATAA"  # MACK*
    gtf = _coding_gtf(tmp_path, len(reference))
    ref_peptide = normalize_il("MACK")
    alt_peptide = normalize_il("MTCK")
    searcher = PeptideSearcher(_queries(ref_peptide, alt_peptide))

    provenance, _ = map_peptides(
        {"1": reference},
        {"1": [SmallVariant(3, "G", "A", "v1")]},  # GCT (Ala) -> ACT (Thr)
        {},
        gtf,
        searcher,
        _query_scores({ref_peptide: 0.9, alt_peptide: 0.8}),
        "sample-a",
        min_len=4,
        n_workers=1,
    )

    ref_rows = provenance[provenance["peptide"] == ref_peptide]
    alt_rows = provenance[provenance["peptide"] == alt_peptide]
    assert set(ref_rows["allele_path"]) == {"reference"}
    assert set(alt_rows["allele_path"]) == {"alternate"}
    assert set(alt_rows["variant_ids"]) == {"v1"}


def test_two_variants_search_all_four_local_paths(tmp_path):
    reference = "ATGGCTTGTAAATAA"  # MACK*
    variants = {
        "1": [
            SmallVariant(3, "G", "A", "v1"),  # GCT (Ala) -> ACT (Thr)
            SmallVariant(6, "T", "G", "v2"),  # TGT (Cys) -> GGT (Gly)
        ]
    }
    expected = {
        normalize_il("MACK"): "",
        normalize_il("MTCK"): "v1",
        normalize_il("MAGK"): "v2",
        normalize_il("MTGK"): "v1;v2",
    }

    def run(window_size, n_workers):
        return map_peptides(
            {"1": reference},
            variants,
            {},
            _coding_gtf(tmp_path, len(reference)),
            PeptideSearcher(_queries(*expected)),
            _query_scores(dict.fromkeys(expected, 0.9)),
            "sample-a",
            min_len=4,
            window_size=window_size,
            n_workers=n_workers,
        )

    baseline_provenance, baseline_realizations = run(100, 1)
    windowed_provenance, windowed_realizations = run(6, 2)

    genome_rows = baseline_provenance[baseline_provenance["locus_type"] == "genome"]
    observed = genome_rows.set_index("peptide")["variant_ids"].to_dict()
    assert observed == expected
    pd.testing.assert_frame_equal(windowed_provenance, baseline_provenance)
    pd.testing.assert_frame_equal(windowed_realizations, baseline_realizations)


def test_two_variants_search_all_four_spliced_transcript_paths(tmp_path):
    coding = "ATGGCTTGTAAATAA"  # MACK*
    reference = coding[:6] + "TAA" + coding[6:]
    exons = {"tx": [Exon("1", 0, 6, "+"), Exon("1", 9, len(reference), "+")]}
    variants = {
        "1": [
            SmallVariant(3, "G", "A", "v1"),
            SmallVariant(9, "T", "G", "v2"),
        ]
    }
    expected = {
        normalize_il("MACK"): "",
        normalize_il("MTCK"): "v1",
        normalize_il("MAGK"): "v2",
        normalize_il("MTGK"): "v1;v2",
    }

    provenance, _ = map_peptides(
        {"1": reference},
        variants,
        exons,
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries(*expected)),
        _query_scores(dict.fromkeys(expected, 0.9)),
        "sample-a",
        min_len=4,
        window_size=6,
        n_workers=1,
    )

    transcript_rows = provenance[provenance["locus_type"] == "transcript"]
    observed = transcript_rows.set_index("peptide")["variant_ids"].to_dict()
    assert observed == expected
    assert set(transcript_rows["segments"]) == {'[{"chrom":"1","start":0,"end":6},{"chrom":"1","start":9,"end":15}]'}


def test_downstream_deletion_hit_stays_reference_and_deduplicated(tmp_path):
    peptide = normalize_il("MACK")
    reference = "A" + "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"
    provenance, _ = map_peptides(
        {"1": reference},
        {"1": [SmallVariant(0, "A", "", "upstream-deletion")]},
        {},
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries(peptide)),
        _query_scores({peptide: 0.9}),
        "sample-a",
        min_len=4,
        n_workers=1,
    )

    rows = provenance[provenance["peptide"] == peptide]
    assert len(rows) == 1
    assert rows.iloc[0]["allele_path"] == "reference"
    assert rows.iloc[0]["variant_ids"] == ""
    assert rows.iloc[0]["frame"] == 1


def test_unrelated_query_length_does_not_change_frame_or_mapping_id(tmp_path):
    peptide = normalize_il("MACK")
    longer_absent = normalize_il("WWWWWWWWWWWW")
    reference = "A" + "GGG" * 18 + "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"

    def mapped_row(*, include_longer: bool) -> pd.Series:
        patterns = _queries(peptide, longer_absent) if include_longer else _queries(peptide)
        scores = {peptide: 0.9}
        if include_longer:
            scores[longer_absent] = 0.8
        provenance, _ = map_peptides(
            {"1": reference},
            {},
            {},
            _coding_gtf(tmp_path, len(reference)),
            PeptideSearcher(patterns),
            _query_scores(scores),
            "sample-a",
            min_len=4,
            window_size=50,
            n_workers=1,
        )
        row = provenance.loc[provenance["peptide"].eq(peptide) & provenance["locus_type"].eq("genome")]
        assert len(row) == 1
        return add_mapping_ids(row).iloc[0]

    baseline = mapped_row(include_longer=False)
    with_longer_query = mapped_row(include_longer=True)

    assert baseline["frame"] == with_longer_query["frame"] == 1
    assert baseline["mapping_id"] == with_longer_query["mapping_id"]


def test_transcript_frames_have_distinct_mapping_ids_for_one_physical_locus(tmp_path):
    peptide = normalize_il("MACK")
    sequence = "GGG" * 10 + "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"
    exons = {
        "frame-zero": [Exon("1", 0, len(sequence), "+")],
        "frame-two": [Exon("1", 1, len(sequence), "+")],
    }
    provenance, _ = map_peptides(
        {"1": sequence},
        {},
        exons,
        _coding_gtf(tmp_path, len(sequence)),
        PeptideSearcher(_queries(peptide)),
        _query_scores({peptide: 0.9}),
        "sample-a",
        min_len=4,
        n_workers=1,
    )
    transcript_rows = provenance.loc[provenance["peptide"].eq(peptide) & provenance["locus_type"].eq("transcript")]

    identified = add_mapping_ids(transcript_rows)

    assert set(identified["frame"]) == {0, 2}
    assert len(set(identified["mapping_id"])) == 2
    assert len(set(identified["physical_locus_id"])) == 1


def test_transcript_batches_are_worker_equivalent(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel_module, "_TRANSCRIPT_BATCH_SIZE", 2)
    peptide = normalize_il("MACK")
    sequence = "GGG" * 10 + "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"
    exons = {f"tx-{index}": [Exon("1", index, len(sequence), "+")] for index in range(5)}
    variants = {"1": [SmallVariant(30, "A", "C", "variant")]}
    searcher = PeptideSearcher(_queries(peptide))
    scores = _query_scores({peptide: 0.9})
    gtf = _coding_gtf(tmp_path, len(sequence))

    serial = map_peptides(
        {"1": sequence},
        variants,
        exons,
        gtf,
        searcher,
        scores,
        "sample-a",
        min_len=4,
        n_workers=1,
    )

    def reverse_unit_results(pool, indexed_units, units, worker_count, *, initial_completed=0):
        del units, worker_count, initial_completed
        return iter(reversed(pool.map(parallel_module._run_indexed_unit, indexed_units)))

    monkeypatch.setattr(parallel_module, "_pool_results", reverse_unit_results)

    forked = map_peptides(
        {"1": sequence},
        variants,
        exons,
        gtf,
        searcher,
        scores,
        "sample-a",
        min_len=4,
        n_workers=2,
    )

    for serial_table, forked_table in zip(serial, forked, strict=True):
        pd.testing.assert_frame_equal(serial_table, forked_table)


def test_intronic_deletion_does_not_mark_splice_peptide_alternate(tmp_path):
    peptide = normalize_il("MACK")
    coding = "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"
    reference = coding[:6] + "AAA" + coding[6:]
    exons = {"tx": [Exon("1", 0, 6, "+"), Exon("1", 9, len(reference), "+")]}

    provenance, _ = map_peptides(
        {"1": reference},
        {"1": [SmallVariant(6, "AAA", "", "intronic-deletion")]},
        exons,
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries(peptide)),
        _query_scores({peptide: 0.9}),
        "sample-a",
        min_len=4,
        n_workers=1,
    )

    transcript_rows = provenance[(provenance["peptide"] == peptide) & (provenance["locus_type"] == "transcript")]
    assert len(transcript_rows) == 1
    assert transcript_rows.iloc[0]["allele_path"] == "reference"
    assert transcript_rows.iloc[0]["variant_ids"] == ""


def test_variant_spanning_window_boundary_is_searchable(tmp_path):
    protein = "ACDEFGHIKLMNPQRSTVWY" * 2
    reference = "".join(_INV[amino_acid] for amino_acid in protein)
    deletion_start = 48
    deletion_end = 54
    variant = SmallVariant(
        deletion_start,
        reference[deletion_start:deletion_end],
        "",
        "boundary-deletion",
    )
    alternate, _ = build_personalized_chromosome("1", reference, [variant])
    alternate_protein = translate_frame(alternate, 0)
    peptide = normalize_il(alternate_protein[12:21])
    assert peptide not in normalize_il(translate_frame(reference, 0))

    provenance, _ = map_peptides(
        {"1": reference},
        {"1": [variant]},
        {},
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries(peptide)),
        _query_scores({peptide: 0.9}),
        "sample-a",
        window_size=50,
        n_workers=1,
    )

    row = provenance[provenance["peptide"] == peptide].iloc[0]
    assert row["allele_path"] == "alternate"
    assert row["variant_ids"] == "boundary-deletion"


def test_realized_length_controls_overlap_and_orf_floor(tmp_path):
    long_realization = normalize_il("ADACDEFGH")
    long_pattern = normalize_il("WACDEFGH")
    short_realization = normalize_il("WACDEFGH")
    short_pattern = normalize_il("ADACDEFGH")
    prefix = "GGG" * 16  # 48 nt: a 9-aa realization crosses the 50-nt ownership boundary.
    reference = (
        prefix
        + "".join(_INV[amino_acid] for amino_acid in long_realization)
        + "TAA"
        + "".join(_INV[amino_acid] for amino_acid in short_realization)
        + "TAA"
    )
    searcher = PeptideSearcher(_queries(long_pattern, short_pattern))

    provenance, _ = map_peptides(
        {"1": reference},
        {},
        {},
        _coding_gtf(tmp_path, len(reference)),
        searcher,
        _query_scores({long_pattern: 0.9, short_pattern: 0.8}),
        "sample-a",
        min_len=9,
        max_len=9,
        window_size=50,
        n_workers=1,
    )

    assert long_realization in set(provenance["resolved_seq"])
    assert short_realization in set(provenance["resolved_seq"])


def test_transcript_decoys_enter_realization_records(tmp_path):
    rng = np.random.default_rng(11)
    reference = "".join(rng.choice(list("ACGT"), size=300))
    seq, coordinate_map = build_personalized_chromosome("1", reference, [])
    exons = {"tx": [Exon("1", 0, 90, "+"), Exon("1", 180, 270, "+")]}
    transcript_orfs = build_transcript_orfs(
        exons,
        {"1": (seq, coordinate_map)},
        min_len=9,
        include_decoys=True,
    )
    target_kmers = {
        normalize_il(orf.seq[i : i + 9])
        for orf in transcript_orfs
        if not orf.locus.is_decoy
        for i in range(len(orf.seq) - 8)
    }
    decoy_kmers = {
        normalize_il(orf.seq[i : i + 9])
        for orf in transcript_orfs
        if orf.locus.is_decoy
        for i in range(len(orf.seq) - 8)
    }
    peptide = sorted(decoy_kmers - target_kmers)[0]

    _, realizations = map_peptides(
        {"1": reference},
        {},
        exons,
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries(peptide)),
        _query_scores({peptide: 0.8}),
        "sample-a",
        n_workers=1,
    )

    transcript_rows = realizations[
        (realizations["resolved_seq"] == peptide) & (realizations["locus_type"] == "transcript")
    ]
    assert len(transcript_rows)
    assert transcript_rows["is_decoy"].all()


def test_duplicate_locus_retains_distinct_pattern_evidence(tmp_path):
    peptide = normalize_il("ACDEFGHIK")
    bag_pattern = "ACDEFGH[IK]"
    reference = "".join(_INV[amino_acid] for amino_acid in peptide) + "TAA"
    queries = {peptide: (peptide,), bag_pattern: (peptide,)}
    query_scores = {(peptide, peptide): 0.4, (bag_pattern, peptide): 0.95}

    provenance, _ = map_peptides(
        {"1": reference},
        {},
        {},
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(queries),
        query_scores,
        "sample-a",
        n_workers=1,
    )

    rows = provenance[provenance["peptide"] == peptide]
    assert set(rows["pattern"]) == {peptide, bag_pattern}
    assert rows.set_index("pattern")["max_source_score"].to_dict() == {peptide: 0.4, bag_pattern: 0.95}


def test_transcript_orfs_are_built_in_bounded_batches(tmp_path, monkeypatch):
    reference = "ATG" * 20
    exons = {f"tx{i}": [Exon("1", 0, len(reference), "+")] for i in range(5)}
    observed_batch_sizes = []
    build_batch = parallel_module.build_transcript_orfs

    def recording_build(transcript_exons, *args, **kwargs):
        observed_batch_sizes.append(len(transcript_exons))
        return build_batch(transcript_exons, *args, **kwargs)

    monkeypatch.setattr(parallel_module, "_TRANSCRIPT_BATCH_SIZE", 2)
    monkeypatch.setattr(parallel_module, "build_transcript_orfs", recording_build)
    map_peptides(
        {"1": reference},
        {},
        exons,
        _coding_gtf(tmp_path, len(reference)),
        PeptideSearcher(_queries("MMMM")),
        _query_scores({"MMMM": 0.9}),
        "sample-a",
        min_len=4,
        n_workers=1,
    )

    assert observed_batch_sizes == [2, 2, 1]


def _checkpoint_search(tmp_path, *, checkpoint_dir=None, checkpoint_key=None):
    reference = {"1": "ATG" * 80}
    gtf_path = tmp_path / "empty.gtf"
    gtf_path.touch(exist_ok=True)
    return map_peptides(
        reference,
        {},
        {},
        GtfIndex.from_file(str(gtf_path)),
        PeptideSearcher(_queries("MMMM")),
        _query_scores({"MMMM": 0.9}),
        "sample-a",
        min_len=4,
        window_size=30,
        n_workers=1,
        checkpoint_dir=checkpoint_dir,
        checkpoint_key=checkpoint_key,
    )


def test_checkpoint_resume_skips_durable_completed_units(tmp_path, monkeypatch):
    checkpoint_dir = tmp_path / "checkpoints"
    run_unit = parallel_module._run_indexed_unit
    first_attempt = []

    def interrupt_second_unit(indexed_unit):
        index, _unit = indexed_unit
        first_attempt.append(index)
        if index == 1:
            raise RuntimeError("simulated interruption")
        return run_unit(indexed_unit)

    monkeypatch.setattr(parallel_module, "_CHECKPOINT_BATCH_SIZE", 1)
    monkeypatch.setattr(parallel_module, "_run_indexed_unit", interrupt_second_unit)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        _checkpoint_search(
            tmp_path,
            checkpoint_dir=checkpoint_dir,
            checkpoint_key="request-a",
        )
    assert first_attempt[:2] == [0, 1]
    assert list(checkpoint_dir.glob("shard-*.json"))

    resumed_units = []

    def record_resumed_unit(indexed_unit):
        resumed_units.append(indexed_unit[0])
        return run_unit(indexed_unit)

    monkeypatch.setattr(parallel_module, "_run_indexed_unit", record_resumed_unit)
    resumed = _checkpoint_search(
        tmp_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_key="request-a",
    )
    assert 0 not in resumed_units
    baseline = _checkpoint_search(tmp_path)

    for resumed_table, baseline_table in zip(resumed, baseline, strict=True):
        pd.testing.assert_frame_equal(resumed_table, baseline_table)


def test_checkpoint_rejects_a_different_request(tmp_path, monkeypatch):
    monkeypatch.setattr(parallel_module, "_CHECKPOINT_BATCH_SIZE", 1)
    checkpoint_dir = tmp_path / "checkpoints"
    _checkpoint_search(
        tmp_path,
        checkpoint_dir=checkpoint_dir,
        checkpoint_key="request-a",
    )

    with pytest.raises(ValueError, match="plan does not match this run"):
        _checkpoint_search(
            tmp_path,
            checkpoint_dir=checkpoint_dir,
            checkpoint_key="request-b",
        )


def test_checkpoint_rejects_malformed_plan(tmp_path):
    checkpoint_dir = tmp_path / "checkpoints"
    _checkpoint_search(tmp_path, checkpoint_dir=checkpoint_dir, checkpoint_key="request-a")
    (checkpoint_dir / "plan.json").write_text("{")

    with pytest.raises(ValueError, match="checkpoint plan is invalid"):
        _checkpoint_search(tmp_path, checkpoint_dir=checkpoint_dir, checkpoint_key="request-a")


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("wrong-plan", "invalid contract"),
        ("out-of-range-unit", "invalid or duplicate result"),
    ],
)
def test_checkpoint_rejects_invalid_shards(tmp_path, mutation, message):
    checkpoint_dir = tmp_path / "checkpoints"
    _checkpoint_search(tmp_path, checkpoint_dir=checkpoint_dir, checkpoint_key="request-a")
    shard = next(checkpoint_dir.glob("shard-*.json"))
    payload = json.loads(shard.read_text())
    if mutation == "wrong-plan":
        payload["plan_sha256"] = "0" * 64
    else:
        payload["results"][0][0] = 10_000
    shard.write_text(json.dumps(payload))

    with pytest.raises(ValueError, match=message):
        _checkpoint_search(tmp_path, checkpoint_dir=checkpoint_dir, checkpoint_key="request-a")


def test_worker_pool_terminates_immediately_on_result_failure(tmp_path, monkeypatch):
    class FakePool:
        def __init__(self):
            self.closed = False
            self.terminated = False
            self.joined = False

        def close(self):
            self.closed = True

        def terminate(self):
            self.terminated = True

        def join(self):
            self.joined = True

    pool = FakePool()

    class FakeContext:
        @staticmethod
        def Pool(_workers):
            return pool

    def fail_results(*_args, **_kwargs):
        if False:
            yield None
        raise OSError("checkpoint disk full")

    monkeypatch.setattr(parallel_module.mp, "get_context", lambda _method: FakeContext())
    monkeypatch.setattr(parallel_module, "_pool_results", fail_results)
    reference = {"1": "ATG" * 80}
    gtf_path = tmp_path / "empty.gtf"
    gtf_path.touch()

    with pytest.raises(OSError, match="checkpoint disk full"):
        map_peptides(
            reference,
            {},
            {},
            GtfIndex.from_file(str(gtf_path)),
            PeptideSearcher(_queries("MMMM")),
            _query_scores({"MMMM": 0.9}),
            "sample-a",
            min_len=4,
            window_size=30,
            n_workers=2,
        )

    assert pool.terminated and pool.joined
    assert not pool.closed


def test_search_implementation_identity_binds_checkpoint_modules():
    identity = parallel_module.search_implementation_identity()

    assert identity["version"] == 1
    assert len(identity["sha256"]) == 64
    assert "kaleidoscope.parallel" in identity["modules"]
    assert "alphanovo.utils.mass_equivalent" in identity["modules"]
