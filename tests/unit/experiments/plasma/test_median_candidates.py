import json

import pandas as pd
import pytest

from experiments.plasma.figures.cdr_example import prepare_median_candidates as candidates
from experiments.plasma.provenance.airr_inputs import donor_from_run


@pytest.fixture
def airr_record():
    return {
        "name": "IGH_accession",
        "sequence": "ACDEFGHIK",
        "sequence_id": "original_read_1",
        "locus": "IGH",
        "v_call": "IGHV1",
        "sequence_alignment_aa": " ac.d-EFGHIK ",
        "fwr1_aa": " ac ",
        "cdr1_aa": "D",
        "fwr2_aa": None,
        "cdr2_aa": "E-F",
        "fwr3_aa": "G",
        "cdr3_aa": "H.I",
        "fwr4_aa": "K",
    }


@pytest.mark.parametrize("reconstructs", [True, False])
def test_region_spans_normalize_gaps_and_preserve_empty_regions(tmp_path, airr_record, reconstructs):
    if not reconstructs:
        airr_record["cdr2_aa"] = "EE"
    spans = candidates.region_spans(airr_record, tmp_path / "records.parquet")

    if not reconstructs:
        assert spans is None
    else:
        assert spans == [
            {"region": "fwr1", "start": 0, "end": 2},
            {"region": "cdr1", "start": 2, "end": 3},
            {"region": "fwr2", "start": 3, "end": 3},
            {"region": "cdr2", "start": 3, "end": 5},
            {"region": "fwr3", "start": 5, "end": 6},
            {"region": "cdr3", "start": 6, "end": 8},
            {"region": "fwr4", "start": 8, "end": 9},
        ]


@pytest.fixture
def selected_predictions(tmp_path):
    rows = []
    for index, (donor, original, score) in enumerate(
        [
            ("Ind1", "ACDEFGHLK", -0.15),
            ("Ind1", "ACDEFGHLK", 0.6),
            ("Ind2", "ACDEFGHLK", 0.99),
            ("Ind1", "TTACDEFGHLKTT", 0.99),
            ("Ind1", "RRRRRRRRR", 0.8),
        ]
    ):
        rows.append(
            {
                "raw_name": f"plasma.v2_DDA_{donor}_A1",
                "spec_idx": index,
                "beam_rank": index,
                "chosen_direction": "forward" if index % 2 == 0 else "reverse",
                "prec_charge": 2,
                "score": score,
                "peptide_prediction": original,
                "peptide_prediction_detokenized_unmodified": original,
                "peptide_prediction_detokenized": original,
                "sequence_with_bags": original,
            }
        )
    path = tmp_path / "selected_predictions.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_prediction_rows_require_same_donor_and_canonical_original_ownership(selected_predictions):
    peptide = "ACDEFGHIK"
    links = {peptide: {peptide: [peptide, "RRRRRRRRR"]}}
    owners = candidates.prediction_owners([selected_predictions], links, {("Ind1", peptide)}, substitutions=2)

    assert set(owners) == {("Ind1", peptide)}
    rows = owners["Ind1", peptide]
    assert [row["spec_idx"] for row in rows] == [0, 1, 4]
    assert [row["beam_rank"] for row in rows] == [0, 1, 4]
    assert [row["chosen_direction"] for row in rows] == ["forward", "reverse", "forward"]
    assert rows[0]["score"] == -0.15
    assert all(row["prediction_csv"] == str(selected_predictions) for row in rows)
    assert all(row["raw_name"] == "plasma.v2_DDA_Ind1_A1" for row in rows)
    assert all(row["linked_parent"] == peptide for row in rows)
    assert [row["linked_original"] for row in rows] == [peptide, peptide, "RRRRRRRRR"]
    assert all(row["projection_count"] > 0 for row in rows[:2])
    assert rows[2]["projection_count"] == 0


@pytest.fixture
def matching_contexts(tmp_path, airr_record):
    matching = tmp_path / "matching"
    (matching / "witnesses").mkdir(parents=True)
    for field in ("sequence_alignment_aa", "sequence_aa"):
        source = tmp_path / field / "Ind1.ig.fasta"
        source.parent.mkdir()
        records = [airr_record, {**airr_record, "sequence_id": "original_read_2"}]
        start, stop = 2, 7
        if field == "sequence_aa":
            records = [{**airr_record, "sequence": "TTACDEFGHIKRR", "sequence_id": "full_read"}]
            start, stop = 4, 9
        records.append({**airr_record, "name": "IGH_unrelated", "sequence_id": "unrelated_read"})
        pd.DataFrame(records).to_parquet(source.with_suffix(".records.parquet"), index=False)
        witness = {
            "workflow": "uniprot",
            "airr_donor": "Ind1",
            "peptide": "DEFGH",
            "sequence_field": field,
            "source_fasta": str(source),
            "accession": "IGH_accession",
            "sequence_id": "witness_hash",
            "start": start,
            "stop": stop,
            "matched_sequence": "DEFGH",
            "method": "exact",
            "pattern": "",
        }
        pd.DataFrame(
            [
                witness,
                {**witness, "airr_donor": "Ind2"},
                {**witness, "peptide": "UNREQUESTED"},
                {**witness, "workflow": "other"},
            ]
        ).to_csv(matching / f"witnesses/Ind1.{field}.tsv.gz", sep="\t", index=False)
    return matching


def test_airr_contexts_join_accession_to_each_original_read_in_its_own_donor(matching_contexts):
    contexts = list(candidates.airr_contexts(matching_contexts, {("Ind1", "DEFGH")}))

    assert len(contexts) == 3
    assert {(donor, peptide) for donor, peptide, _ in contexts} == {("Ind1", "DEFGH")}
    by_read = {context["sequence_id"]: context for _, _, context in contexts}
    assert set(by_read) == {"original_read_1", "original_read_2", "full_read"}
    assert all(context["airr_witness_sequence_id"] == "witness_hash" for context in by_read.values())
    assert all(context["match_pattern"] == "" for context in by_read.values())
    for read in ("original_read_1", "original_read_2"):
        context = by_read[read]
        assert context["matched_spelling"] == context["parent_sequence"][2:7] == "DEFGH"
        assert context["region_context_status"] == "complete"
        assert (context["cdr_overlap"], context["framework_overlap"]) == (4, 1)
        assert context["consensus_region"] == "cdr2"
        assert json.loads(context["region_spans"])[2] == {"region": "fwr2", "start": 3, "end": 3}
    full = by_read["full_read"]
    assert full["matched_spelling"] == full["parent_sequence"][4:9] == "DEFGH"
    assert full["region_context_status"] == "unavailable_aligned_region_context"
    assert json.loads(full["region_spans"]) == []


@pytest.mark.parametrize(("column", "value"), [("start", -1), ("stop", 10), ("matched_sequence", "FFFFF")])
def test_airr_contexts_reject_witness_coordinates_that_do_not_reconstruct_the_read(matching_contexts, column, value):
    path = matching_contexts / "witnesses/Ind1.sequence_alignment_aa.tsv.gz"
    witnesses = pd.read_csv(path, sep="\t")
    witnesses.loc[0, column] = value
    witnesses.to_csv(path, sep="\t", index=False)

    with pytest.raises(ValueError, match="does not reconstruct its own read span"):
        list(candidates.airr_contexts(matching_contexts, {("Ind1", "DEFGH")}))


@pytest.mark.parametrize(
    ("modified", "scores", "median", "tie_indices"),
    [
        (True, [0.001, 0.005, 0.009], 0.005, [1]),
        (False, [0.001, 0.001, 0.001, 0.008, 0.009], 0.001, [0, 1, 2]),
        (False, [0.001, 0.002, 0.008, 0.009], 0.005, []),
    ],
)
def test_discovery_retains_median_population_and_records_source_eligibility(
    tmp_path, selected_predictions, matching_contexts, modified, scores, median, tie_indices
):
    peptide = "ACDEFGHIK"
    modified_sequence = "AC(UniMod:4)DEFGHIK" if modified else peptide
    report = pd.DataFrame(
        {
            "Run": [f"plasma_DIA_Ind1_A1_rep{index}" for index in range(len(scores))],
            "Precursor.Id": modified_sequence + "2",
            "Stripped.Sequence": peptide,
            "Modified.Sequence": modified_sequence,
            "Precursor.Charge": 2,
            "Precursor.Mz": 500.0,
            "PEP": scores,
            "Q.Value": 0.001,
            "Global.Q.Value": 0.001,
            "RT": 5.0,
            "RT.Start": 4.5,
            "RT.Stop": 5.5,
        }
    )
    report_path = tmp_path / "report.parquet"
    report.to_parquet(report_path, index=False)
    population = tmp_path / "population"
    population.mkdir()
    other = report.assign(Run="reference_" + report.Run, provenance="canonical", PEP=0)
    pd.concat([report.assign(provenance="airr"), other]).to_csv(
        population / "accepted_hits.tsv.gz", sep="\t", index=False
    )
    (population / "manifest.json").write_text(json.dumps({"acceptance_policy": {"min_peptide_length": 9}}))
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    (canonical / "01_provenance_manifest.json").write_text(
        json.dumps(
            {
                "prediction_dir": str(selected_predictions.parent),
                "prediction_pattern": selected_predictions.name,
                "mass_equiv_max_substitutions": 2,
            }
        )
    )
    pd.DataFrame([{"peptide": peptide, "parent_prediction_links": json.dumps({peptide: [peptide]})}]).to_csv(
        canonical / "01_peptide_mapping_evidence.tsv", sep="\t", index=False
    )
    for field, start in (("sequence_alignment_aa", 0), ("sequence_aa", 2)):
        path = matching_contexts / f"witnesses/Ind1.{field}.tsv.gz"
        witnesses = pd.read_csv(path, sep="\t")
        witnesses.loc[0, ["peptide", "matched_sequence", "start", "stop"]] = [peptide, peptide, start, start + 9]
        witnesses.to_csv(path, sep="\t", index=False)
    config_path = tmp_path / "figure_analysis.yaml"
    config_path.write_text(
        json.dumps(
            {
                "figure4_layout": {"pep_distribution_dir": str(population)},
                "figure4": {
                    "extended_report": str(report_path),
                    "ig_input_dir": str(matching_contexts),
                },
                "projection": {"output_dir": str(canonical)},
                "mass_spectrometry": {"dda": {"hdf_directory": str(tmp_path / "dda_hdf")}},
            }
        )
    )
    output = tmp_path / "candidates"

    summary = candidates.discover(config_path, output)

    assert (summary["direct_hit_count"], summary["median_pep"], summary["equal_pep_hits"]) == (
        len(scores),
        median,
        len(tie_indices),
    )
    assert summary["lower_pep_hits"] == sum(score < median for score in scores)
    assert summary["source_associations"] == 6 * len(tie_indices)
    assert summary["eligible_associations"] == (0 if modified else 4 * len(tie_indices))
    hits = pd.read_csv(output / "median_hits.tsv", sep="\t")
    assert hits.Run.tolist() == report.Run.iloc[tie_indices].tolist()
    rows = pd.read_csv(output / "median_candidates.tsv", sep="\t", keep_default_na=False)
    assert len(rows) == 6 * len(tie_indices)
    if not tie_indices:
        assert summary["status"] == "no_exact_median_hit"
        return
    assert set(rows.sequence_id) == {"original_read_1", "original_read_2", "full_read"}
    assert rows.score.lt(0).sum() == 3 * len(tie_indices)
    assert set(rows.spectrum_hdf) == {str(tmp_path / "dda_hdf" / "plasma.v2_DDA_Ind1_A1.hdf")}
    assert set(zip(rows.spec_idx, rows.beam_rank, rows.chosen_direction, strict=True)) == {
        (0, 0, "forward"),
        (1, 1, "reverse"),
    }
    for row in rows.itertuples():
        reasons = json.loads(row.eligibility_reasons)
        assert ("modified_precursor_not_supported" in reasons) == modified
        assert ("unavailable_aligned_region_context" in reasons) == (row.sequence_id == "full_read")


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        ("plasma_DDA_Ind1_A1", "Ind1"),
        ("plasma_DIA_Ind18_H12_more", "Ind18"),
        ("plasma_DDA_Ind01_A1", None),
        ("plasma_DDA_Ind0_A1", None),
        ("plasma_DDA_Ind19_A1", None),
        ("plasma_DDA_Ind1_A1_Ind2_B2", None),
    ],
)
def test_donor_parser_preserves_literal_cohort_labels(run, expected):
    if expected is None:
        with pytest.raises(ValueError, match="exactly one"):
            donor_from_run(run)
    else:
        assert donor_from_run(run) == expected
