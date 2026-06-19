import numpy as np

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.decoy import reverse_sequence
from alphanovo.proteogenomics.orf import revcomp
from alphanovo.proteogenomics.parallel import map_peptides
from alphanovo.proteogenomics.search import PeptideSearcher, normalize_il
from alphanovo.proteogenomics.translate import CODON_TABLE, translate_frame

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
        f'1\ts\texon\t1\t{n}\t.\t+\t.\tgene_biotype "protein_coding";\n'
        f'1\ts\tCDS\t1\t{n}\t.\t+\t0\tgene_biotype "protein_coding";\n'
    )
    return GtfIndex.from_file(str(p))


def _seqmap(*patterns):
    return {p: normalize_il(p) for p in patterns}


def test_windowing_and_worker_count_are_equivalent(tmp_path):
    ref = {"1": _ref_with_peptide_at_codon_50()}
    gtf = _coding_gtf(tmp_path, len(ref["1"]))
    pep = normalize_il("MACKDEFGHLK")  # canonical I form, as the pipeline stores it
    searcher = PeptideSearcher({pep})
    scores = {pep: 0.9}

    def prov(window_size, n_workers):
        table, _realizations = map_peptides(
            ref, {}, {}, [], gtf, searcher, scores, _seqmap(pep), "d", window_size=window_size, n_workers=n_workers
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
    for s, e, bt in spans:  # spans: (start1, end, biotype)
        lines.append(f'1\ts\tgene\t{s}\t{e}\t.\t+\t.\tgene_biotype "{bt}";')
        lines.append(f'1\ts\tCDS\t{s}\t{e}\t.\t+\t0\tgene_biotype "{bt}";')
    p = tmp_path / "b.gtf"
    p.write_text("\n".join(lines) + "\n")
    return GtfIndex.from_file(str(p))


def test_bcr_unique_when_peptide_maps_only_to_ig(tmp_path):
    pep = normalize_il("ACDEFGHIK")
    ref = {"1": "GGG" * 5 + "".join(_INV[a] for a in "ACDEFGHIK") + "TAA"}
    gtf = _biotype_gtf(tmp_path, [(1, len(ref["1"]), "IG_C_gene")])
    prov, _realizations = map_peptides(
        ref, {}, {}, [], gtf, PeptideSearcher({pep}), {pep: 0.9}, _seqmap(pep), "d", n_workers=1
    )
    row = prov[prov["peptide"] == pep].iloc[0]
    assert bool(row["maps_ig"]) and not bool(row["maps_nonig"]) and bool(row["bcr_unique"])


def test_not_bcr_unique_when_peptide_also_maps_outside_ig(tmp_path):
    block = "GGG" * 5 + "".join(_INV[a] for a in "ACDEFGHIK") + "TAA"
    ref = {"1": block + block}  # same peptide in both halves
    h = len(block)
    gtf = _biotype_gtf(tmp_path, [(1, h, "IG_C_gene"), (h + 1, 2 * h, "protein_coding")])
    pep = normalize_il("ACDEFGHIK")
    prov, _realizations = map_peptides(
        ref, {}, {}, [], gtf, PeptideSearcher({pep}), {pep: 0.9}, _seqmap(pep), "d", n_workers=1
    )
    row = prov[prov["peptide"] == pep].iloc[0]
    assert bool(row["maps_ig"]) and bool(row["maps_nonig"]) and not bool(row["bcr_unique"])


def test_pattern_fans_out_to_two_loci(tmp_path):
    block = "GGG" * 3 + "".join(_INV[a] for a in "ACDEFGHIK") + "TAA"
    ref = {"1": block + "GGG" + block}  # peptide present twice
    gtf = _coding_gtf(tmp_path, len(ref["1"]))
    pep = normalize_il("ACDEFGHIK")
    prov, realizations = map_peptides(
        ref, {}, {}, [], gtf, PeptideSearcher({pep}), {pep: 0.9}, _seqmap(pep), "d", window_size=10_000, n_workers=1
    )
    assert (prov["peptide"] == pep).sum() == 2  # two loci -> two rows
    assert (realizations["resolved_seq"] == pep).any()


def test_decoy_realization_is_flagged(tmp_path):
    rng = np.random.default_rng(0)
    seq = "".join(rng.choice(list("ACGT"), size=900))
    decoy_only = sorted(_kmers(reverse_sequence(seq)) - _kmers(seq))
    pep = decoy_only[0]
    gtf = _coding_gtf(tmp_path, len(seq))
    prov, realizations = map_peptides(
        {"1": seq},
        {},
        {},
        [],
        gtf,
        PeptideSearcher({pep}),
        {pep: 0.5},
        _seqmap(pep),
        "d",
        window_size=10_000,
        n_workers=1,
    )
    assert len(prov) == 0  # no target hit
    decoy_rows = realizations[realizations["resolved_seq"] == pep]
    assert len(decoy_rows) and bool(decoy_rows["is_decoy"].all())
