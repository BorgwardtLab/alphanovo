import base64
import json
import struct
import zlib

import pandas as pd
import pytest

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dda_reassignment.analyze import classify_run, summarize
from experiments.dda_reassignment.inputs import RunInputs, indexed_tic_ms2, iter_runs, raw_psms, streamed_ms2
from experiments.dda_reassignment.mpnst import write_matched_databases
from experiments.dda_reassignment.switch_categories import classify_pair

PSM_HEADER = ["Spectrum", "Peptide", "Probability", "Protein", "Mapped Proteins", "Assigned Modifications"]


def matches(rows):
    frame = pd.DataFrame(rows, columns=["scan", "sequence", "assigned_modifications", "an_only"])
    frame["normalized_sequence"] = frame.sequence.map(normalize_peptide_sequence)
    return frame


def acquisition(run="run.1", native=12):
    ref = matches(
        [
            (2, "ATAN", "", False),
            (3, "MAS", "", False),
            (4, "CIL", "1C(57.0214)", False),
            (6, "MASS", "", False),
            (7, "SAME", "", False),
        ]
    )
    ext = matches(
        [
            (1, "NEW", "", True),
            (2, "ATAD", "", True),
            (3, "MAA", "", False),
            (4, "CLI", "", False),
            (5, "GAIN", "", False),
            (7, "SAME", "", False),
        ]
    )
    return RunInputs(run=run, native_ms2=native, reference=ref, extended=ext)


def write_mzml(path, spectra):
    """Write spectra given as (scan, MS level) without binary arrays."""
    body = "".join(
        f'<spectrum id="controllerNumber=1 scan={scan}"><cvParam accession="MS:1000511" value="{level}"/></spectrum>'
        for scan, level in spectra
    )
    path.write_text(f'<mzML xmlns="http://psi.hupo.org/ms/mzml"><spectrumList>{body}</spectrumList></mzML>')


def test_mutually_exclusive_spectrum_transitions():
    assert classify_run(acquisition()) == {
        "runs": 1,
        "native_ms2": 12,
        "ref_accepted": 5,
        "ext_accepted": 6,
        "ext_an_only": 2,
        "union_accepted": 7,
        "claimed_unassigned_an_only": 1,
        "reassigned_to_an_only": 1,
        "reassigned_to_ref": 1,
        "retained_same_seq": 2,
        "gained_ref": 1,
        "lost_ref": 1,
        "unassigned_both": 5,
        "retained_same_seq_an_only": 0,
        "reassigned_total": 2,
        "reassigned_to_an_only_deamidation_only": 1,
        "reassigned_to_an_only_mass_equiv_or_ptm_isobaric": 0,
        "reassigned_to_an_only_distinct_sequence": 0,
    }


def test_retained_backbone_can_change_protein_credit():
    data = acquisition()
    data.extended.loc[data.extended.scan.eq(4), "an_only"] = True
    counts = classify_run(data)
    assert counts["ext_an_only"] == 3
    assert counts["retained_same_seq_an_only"] == counts["reassigned_to_an_only"] == 1


def test_native_count_must_cover_accepted_union():
    with pytest.raises(ValueError, match="native_ms2"):
        classify_run(acquisition(native=6))


def test_cohort_rates_use_pooled_counts():
    summary = summarize([acquisition(), acquisition(run="other", native=28)], "plasma")
    assert summary["native_ms2"] == 40
    assert summary["pct_all_ms2_reassigned_total"] == 10
    assert summary["pct_ref_reassigned_total"] == 40
    assert summary["pct_an_only_from_unassigned"] == 50
    assert summary["pct_ref_lost"] == 20


def test_report_target_credit_acceptance_and_stable_deduplication(tmp_path):
    # Charge duplicates of scan 7 include a probability tie, resolved by report order.
    rows = [
        ("a.b.7.7.2", "LOSS", 0.98, "ref", "", ""),
        ("a.b.7.7.3", "ILI", 0.99, "rev_ref", "a|one", ""),
        ("a.b.8.8.2", "GAIN", 1, "a|one", "rev_other, ref", ""),
        ("a.b.9.9.2", "DROP", 1, "rev_ref", "", ""),
        ("a.b.10.10.2", "LESS", 0.989, "ref", "", ""),
        ("a.b.7.7.4", "TIED", 0.99, "ref", "", ""),
        ("run.7.7.4", "ELSE", 1, "ref", "", ""),
    ]
    path = tmp_path / "psm.tsv"
    pd.DataFrame(rows, columns=PSM_HEADER).to_csv(path, sep="\t", index=False)
    primary = raw_psms(path, probability_cutoff=True).set_index(["run", "scan"])
    assert set(primary.index) == {("a.b", 7), ("a.b", 8), ("run", 7)}
    winner = primary.loc[("a.b", 7)]
    assert (winner.sequence, winner.normalized_sequence, winner.an_only) == ("ILI", "III", True)
    assert not primary.loc[("a.b", 8), "an_only"]
    loose = raw_psms(path, probability_cutoff=False)
    assert set(loose.sequence) == {"ILI", "GAIN", "LESS", "ELSE"}


@pytest.mark.parametrize(
    ("ref", "ext", "ref_mods", "ext_mods", "expected"),
    [
        ("NPKQ", "DPKE", "", "", "deamidation_only"),
        ("DE", "NQ", "", "", "deamidation_only"),
        ("NE", "DQ", "", "", "deamidation_only"),
        ("NNA", "GGGGA", "", "", "mass_equiv_or_ptm_isobaric"),
        ("MAN", "MSN", "1M(15.9949)", "", "mass_equiv_or_ptm_isobaric"),
        ("MF", "MY", "1M(15.9949)", "", "mass_equiv_or_ptm_isobaric"),
        ("MY", "MF", "", "", "distinct_sequence"),
        ("ACG", "AC", "", "2C(57.0215)", "mass_equiv_or_ptm_isobaric"),
        ("MG", "MT", "1M(15.9949)", "", "distinct_sequence"),
        ("MV", "MI", "1M(15.9949)", "", "distinct_sequence"),
        ("NAA", "GGAAAA", "", "", "distinct_sequence"),
    ],
)
def test_sequence_and_site_resolved_mass_explanations(ref, ext, ref_mods, ext_mods, expected):
    assert classify_pair(ref, ext, ref_mods, ext_mods) == expected


def test_mpnst_runs_pair_reports_with_native_counts(tmp_path):
    mzml_dir = tmp_path / "mzml"
    mzml_dir.mkdir()
    write_mzml(mzml_dir / "one.mzML", [(1, 2), (2, 1), (3, 2)])
    write_mzml(mzml_dir / "two.mzML", [(1, 2)])
    paths = {"mzml_dir": str(mzml_dir)}
    for search, sequence, protein in (("reference", "NAA", "ref"), ("extended", "DAA", "a|1")):
        rows = [("one.1.1.2", sequence, 1, protein, "", ""), ("two.1.1.2", "MASS", 0.98, "ref", "", "")]
        paths[search] = str(tmp_path / f"{search}.tsv")
        pd.DataFrame(rows, columns=PSM_HEADER).to_csv(paths[search], sep="\t", index=False)
    config = tmp_path / "config.yaml"
    config.write_text(json.dumps({"mpnst": paths}))

    primary = summarize(iter_runs("mpnst", config, probability_cutoff=True), "mpnst")
    assert primary["native_ms2"] == 3
    assert primary["reassigned_to_an_only_deamidation_only"] == 1
    assert primary["pct_ref_reassigned_total"] == 100
    loose = summarize(iter_runs("mpnst", config, probability_cutoff=False), "mpnst")
    assert loose["pct_ref_reassigned_total"] == 50


@pytest.mark.parametrize("declared_count", [4, 6])
def test_native_ms2_uses_ms_level_array_and_validates_coverage(tmp_path, declared_count):
    levels = base64.b64encode(zlib.compress(struct.pack("<4q", 1, 2, 3, 2))).decode()
    header = f'<indexedmzML><mzML><run><spectrumList count="{declared_count}"></spectrumList><chromatogramList>'
    chromatogram = (
        '<chromatogram id="TIC" defaultArrayLength="4"><binaryDataArrayList><binaryDataArray>'
        '<cvParam accession="MS:1000522"/><cvParam accession="MS:1000574"/>'
        f'<cvParam accession="MS:1000786" value="ms level"/><binary>{levels}</binary>'
        "</binaryDataArray></binaryDataArrayList></chromatogram></chromatogramList></run></mzML>"
    )
    offsets = (
        f'<indexList count="1"><index name="chromatogram"><offset idRef="TIC">{len(header)}</offset></index></indexList>'
        f"<indexListOffset>{len(header + chromatogram)}</indexListOffset></indexedmzML>"
    )
    path = tmp_path / "run.mzML"
    path.write_text(header + chromatogram + offsets)
    if declared_count == 4:
        assert indexed_tic_ms2(path) == 2
    else:
        with pytest.raises(ValueError, match="length"):
            indexed_tic_ms2(path)


def test_streamed_ms2_counts_only_ms2_spectra(tmp_path):
    path = tmp_path / "well.mzML"
    write_mzml(path, [(1, 1), (2, 2), (3, 3), (4, 2)])
    assert streamed_ms2(path) == 2


def test_matched_hla_databases_have_identical_reference_decoys(tmp_path):
    targets = tmp_path / "targets.fa"
    targets.write_text(">ref x\nAQVK\n>a|nontryptic\nPENR\n>a|collision\nILI\n")
    reference, extended = tmp_path / "ref.fa", tmp_path / "ext.fa"
    assert write_matched_databases(targets, reference, extended) == (1, 2, 1)
    assert reference.read_text() == ">ref x\nAQVK\n>rev_ref x\nKVQA\n"
    assert (
        extended.read_text()
        == reference.read_text() + ">a|nontryptic\nPENR\n>rev_a|nontryptic\nRNEP\n>a|collision\nILI\n"
    )


def test_preexisting_decoy_is_rejected_in_source_targets(tmp_path):
    targets = tmp_path / "targets.fa"
    targets.write_text(">rev_contaminant\nPEPTIDE\n")
    with pytest.raises(ValueError, match="Pre-existing decoy"):
        write_matched_databases(targets, tmp_path / "ref.fa", tmp_path / "ext.fa")
