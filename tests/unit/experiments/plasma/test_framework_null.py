import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.plasma.provenance import framework_matching as matching
from experiments.plasma.provenance import framework_null as null
from experiments.plasma.provenance import framework_null_donors as donor_null
from experiments.plasma.provenance.framework_null_index import build_seed_index, seeded_candidates
from experiments.plasma.provenance.framework_null_queries import shuffle_query_indexes


@pytest.fixture
def null_case(tmp_path):
    peptide = "ACDEFACD"
    config = matching._OverlapConfig(
        tmp_path / "hits.tsv",
        tmp_path / "evidence.tsv",
        tmp_path / "pairs.tsv",
        tmp_path / "out",
        "peptide",
        5,
        2,
        1,
    )
    return config, peptide


def _prepared(config, peptide, patterns, masks, pairs):
    evidence = {
        peptide: matching.PeptideMappingEvidence(
            (normalize_peptide_sequence(peptide),),
            patterns,
            (peptide,),
            (peptide,),
            anchor_bag_representation="projected_complete",
        )
    }
    support = {peptide: dict.fromkeys((normalize_peptide_sequence(peptide), *patterns), masks)}
    sequences = tuple(sorted({normalize_peptide_sequence(sequence) for pair in pairs for sequence in pair}))
    positions = {sequence: index for index, sequence in enumerate(sequences)}
    codes = np.array([[positions[normalize_peptide_sequence(sequence)] for sequence in pair] for pair in pairs])
    prepared = {
        "peptides": (peptide,),
        "indexes": matching._build_query_indexes(config, evidence, (peptide,), support),
        "library": (sequences, codes),
        "donors": ["Ind1"],
        "pair_donors": tuple((0,) for _ in pairs),
        "membership": np.ones((1, 1), dtype=bool),
        "evidence": evidence,
        "support": support,
    }
    prepared["seeds"] = build_seed_index(prepared["indexes"][0], 5, 2)
    return prepared


def _expected_counts(maxima: np.ndarray, thresholds: Iterable[int]) -> pd.DataFrame:
    rows = []
    for threshold in thresholds:
        bridges = maxima[:, 0] >= threshold
        overall = np.max(maxima, axis=1) >= threshold
        rows.append((threshold, int(overall.sum()), int(bridges.sum()), int((overall & ~bridges).sum())))
    return pd.DataFrame(rows, columns=["threshold", "overall", "bridge", "single_flank_only"])


def _evaluate_single(prepared, config):
    maxima, metadata = null._evaluate(prepared, config)
    return maxima[:, 0], metadata


def _pair_frame(rows, donors=None):
    frame = pd.DataFrame(rows, columns=["left_sequence_aa", "right_sequence_aa"])
    frame["donors"] = donors if donors is not None else "Ind1"
    return frame.assign(
        donor_count=frame.donors.str.split(",").str.len(),
        locus="IGH",
        cdr="CDR1",
        left_framework_region="FWR1",
        right_framework_region="FWR2",
    )


@pytest.fixture(
    params=[
        ("ACDEFACD", (), (255,), (("ACDEFAC", "ACD"),), (5, 7)),
        ("ACDEFGH", (), (127,), (("ACDEFGH", "WW"),), (0, 0)),
        ("ACDEFMGHK", (), (511,), (("ACDEFWW", "WWGHK"),), (0, 0)),
        ("ACDEFMGHK", (), (511,), (("WWAC", "GHKWW"),), (5, 3)),
        ("ACDEFMGHK", (), (511,), (("ACDEFM", "WW"),), (0, 6)),
        ("ACDEFGHIK", ("AC[DE]FGHIK",), (499,), (("ACED", "HIK"),), (5, 3)),
        ("ACDEFGHIK", ("AC[DE]FGHIK",), (499,), (("ACE", "HIK"),), (0, 3)),
        ("ACDEMMMMFGHK", (), (831, 3891), (("ACDE", "FGHK"),), (6, 4)),
    ]
)
def scientific_case(request, null_case):
    config, _ = null_case
    peptide, patterns, masks, pairs, expected = request.param
    return config, _prepared(config, peptide, patterns, masks, pairs), expected


def test_sweep_matches_production_at_every_threshold(scientific_case):
    config, prepared, expected = scientific_case
    maxima, _ = _evaluate_single(prepared, config)
    # Below-threshold extensions may be absent from the prepared boundary index.
    assert maxima[0, 0] == expected[0]
    assert maxima[0, 1] == expected[1] or max(maxima[0, 1], expected[1]) < 5
    maximum = null._maximum_threshold(*prepared["indexes"], 2)
    counts = _expected_counts(maxima, range(5, maximum + 1))
    sequences, pairs = prepared["library"]
    for threshold in range(5, maximum + 1):
        independent_config = replace(config, min_total_framework_overlap=threshold)
        ordered, bags = matching._build_query_indexes(
            independent_config, prepared["evidence"], prepared["peptides"], prepared["support"]
        )
        candidates = []
        for left, right in pairs:
            candidates.extend(
                matching._ordered_row_candidates(independent_config, ordered, sequences[left], sequences[right][::-1])
            )
            bag_left = matching._bag_boundary_signature(sequences[left], bags, reverse=False)
            bag_right = matching._bag_boundary_signature(sequences[right][::-1], bags, reverse=True)
            candidates.extend(matching._bag_row_candidates(independent_config, bags, bag_left, bag_right))
        selected = matching._select_row_candidates(candidates)
        bridge = any(candidate.evidence_class == "cdr_bridge" for candidate in selected)
        expected_row = [threshold, int(bool(selected)), int(bridge), int(bool(selected) and not bridge)]
        assert counts.loc[counts["threshold"] == threshold].iloc[0].tolist() == expected_row


def test_hidden_extension_reappears_above_bridge_threshold(null_case):
    config, peptide = null_case
    prepared = _prepared(config, peptide, (), (255,), (("ACDEFAC", "ACD"),))
    ordered, _ = prepared["indexes"]
    winners = matching._ordered_row_candidates(config, ordered, "ACDEFAC", "DCA")
    assert {candidate.total_non_bagged_support for candidate in winners} == {5}
    maxima, _ = _evaluate_single(prepared, config)
    assert _expected_counts(maxima, (5, 6, 7, 8)).to_numpy().tolist() == [
        [5, 1, 1, 0],
        [6, 1, 0, 1],
        [7, 1, 0, 1],
        [8, 0, 0, 0],
    ]


def test_coherent_masks_cannot_be_unioned(null_case):
    config, _ = null_case
    peptide = "ACDEMMMMFGHK"
    masks = tuple(
        sum(1 << i for i in positions) for positions in ((0, 1, 2, 3, 4, 5, 8, 9), (0, 1, 4, 5, 8, 9, 10, 11))
    )
    prepared = _prepared(config, peptide, (), masks, (("ACDE", "FGHK"),))
    maxima, _ = _evaluate_single(prepared, config)
    assert maxima.tolist() == [[6, 4]]
    assert _expected_counts(maxima, (5, 6, 7, 8))["overall"].tolist() == [1, 1, 0, 0]


def test_maximum_threshold_obeys_nonempty_middle_and_bag_cuts(null_case):
    config, _ = null_case
    prepared = _prepared(config, "ACDEFGHIK", ("AC[DE]FGHIK",), (499,), (("ACED", "HIK"),))
    assert null._maximum_threshold(*prepared["indexes"], 2) == 7
    prepared = _prepared(config, "ACDEFACD", (), (255,), (("ACDEFAC", "ACD"),))
    assert null._maximum_threshold(*prepared["indexes"], 2) == 7


@pytest.mark.parametrize("replicate", [0, 3])
def test_query_null_serial_parallel_equality_and_fixed_frameworks(scientific_case, replicate):
    config, prepared, _ = scientific_case
    sequences, pairs = prepared["library"]
    original_pairs = pairs.copy()
    serial, _ = null._evaluate_replicate(prepared, config, 20261104, replicate)
    parallel, _ = null._evaluate_replicate(prepared, replace(config, workers=2), 20261104, replicate)
    np.testing.assert_array_equal(serial, parallel)
    assert prepared["library"][0] == sequences
    np.testing.assert_array_equal(prepared["library"][1], original_pairs)


def test_query_shuffle_preserves_variants_bags_and_coherent_masks(scientific_case):
    _, prepared, _ = scientific_case
    ordered, bags = prepared["indexes"]
    randomized_ordered, randomized_bags = shuffle_query_indexes(prepared["indexes"], 20261104, 0)
    assert len(randomized_ordered.variants) == len(ordered.variants)
    for original, randomized in zip(ordered.variants, randomized_ordered.variants, strict=True):
        assert randomized.peptide == original.peptide
        assert randomized.non_bagged_mask == original.non_bagged_mask
        assert Counter(randomized.sequence) == Counter(original.sequence)
    assert len(randomized_bags.variants) == len(bags.variants)
    for original, randomized in zip(bags.variants, randomized_bags.variants, strict=True):
        assert randomized.peptide == original.peptide
        assert randomized.non_bagged_mask == original.non_bagged_mask
        assert randomized.length == original.length
        assert randomized.expansion_type == original.expansion_type
        assert [type(element) for element in randomized.elements] == [type(element) for element in original.elements]
        assert list(map(matching._element_length, randomized.elements)) == list(
            map(matching._element_length, original.elements)
        )
        assert Counter(randomized.expansion) == Counter(original.expansion)
        assert randomized.reversed_elements == matching._reverse_elements(randomized.elements)
    repeated = shuffle_query_indexes(prepared["indexes"], 20261104, 0)
    assert repeated[0].variants == randomized_ordered.variants
    assert repeated[1].variants == randomized_bags.variants


@pytest.fixture
def query_variants():
    variants = (
        matching.OrderedVariant("ACDEFGHIK", "ACDEFGHIK", 511),
        matching.OrderedVariant("ACDEFGHLK", "ACDEFGHIK", 511),
        matching.OrderedVariant("ACDEFGHIK", "ACDEFGHIK", 499),
        matching.OrderedVariant("ACDEFGHIK", "ACDEFGGHIK", 1023),
    )
    return matching._build_ordered_index(variants, 3), matching._build_bag_index((), 3, ({}, {}, {}, {}))


def test_query_shuffle_is_order_independent_and_shares_masks_and_il_variants(query_variants):
    ordered, bags = query_variants
    randomized, _ = shuffle_query_indexes(query_variants, 20261104, 0)
    reverse = matching._build_ordered_index(reversed(ordered.variants), ordered.seed_length), bags
    reversed_randomized, _ = shuffle_query_indexes(reverse, 20261104, 0)
    assert randomized.variants == tuple(reversed(reversed_randomized.variants))
    assert len({variant.sequence for variant in randomized.variants[:3]}) == 1
    assert [variant.non_bagged_mask for variant in randomized.variants] == [511, 511, 499, 1023]
    for original, shuffled in zip(ordered.variants, randomized.variants, strict=True):
        assert Counter(original.sequence) == Counter(shuffled.sequence)
    other, _ = shuffle_query_indexes(query_variants, 20261104, 1)
    assert other.variants != randomized.variants


@pytest.mark.parametrize(
    ("peptide", "patterns", "mask", "left_framework", "expected_support"),
    [
        ("ACDEFACD", (), 255, "DAECCFA", 7),
        ("ACDEFGHIK", ("AC[DE]FGHIK",), 499, "CKHEGIA", 5),
    ],
)
def test_query_shuffle_changes_matches_without_shuffling_frameworks(
    null_case, peptide, patterns, mask, left_framework, expected_support
):
    config, _ = null_case
    prepared = _prepared(config, peptide, patterns, (mask,), ((left_framework, "WWW"),))
    observed, _ = null._evaluate(prepared, config)
    randomized, _ = null._evaluate_replicate(prepared, config, 20261104, 0)
    assert observed.tolist() == [[[0, 0]]]
    assert randomized.tolist() == [[[0, expected_support]]]


def test_query_shuffle_retains_identity_draws_and_accidental_matches(null_case):
    config, _ = null_case
    peptide = "AAAAAAAA"
    prepared = _prepared(config, peptide, (), (255,), (("AAAAAAA", "WWW"),))
    observed, _ = null._evaluate(prepared, config)
    randomized, _ = null._evaluate_replicate(prepared, config, 20261104, 0)
    assert randomized.tolist() == observed.tolist() == [[[0, 7]]]
    variants = (matching.OrderedVariant("AC", "AC", 3),)
    indexes = matching._build_ordered_index(variants, 1), matching._build_bag_index((), 1, ({}, {}, {}, {}))
    assert any(shuffle_query_indexes(indexes, 20261104, replicate)[0].variants == variants for replicate in range(20))


def test_full_pair_deduplication_retains_donors_and_literals(tmp_path):
    path = tmp_path / "airr.tsv"
    rows = [("ACDEFG", "ACD"), ("ACDEYG", "ICD"), ("ACDEFG", "ACD"), ("ACDEYG", "LCD")]
    frame = _pair_frame(rows, ["Ind1", "Ind1,Ind2", "Ind2", "Ind2"])
    frame.loc[2:, ["locus", "left_framework_region", "right_framework_region"]] = [
        ["IGL", "FWR2", "FWR3"],
        ["IGK", "FWR3", "FWR4"],
    ]
    frame.to_csv(path, sep="\t", index=False)
    sequences, pairs, memberships, annotations, metadata = donor_null.full_pair_library(path, ["Ind1", "Ind2"])
    assert metadata["unique_full_pairs"] == 2
    assert metadata["source_rows"] == 4
    assert memberships == ((0, 1), (0, 1))
    assert annotations.source.eq("airr").all()
    assert annotations.left_sequence_aa.tolist() == [row[0] for row in rows]
    assert {(sequences[a], sequences[b]) for a, b in pairs} == {("ACDEFG", "ACD"), ("ACDEYG", "ICD")}
    pair_table = pd.DataFrame(pairs, columns=["left_id", "right_id"]).assign(
        pair_id=range(len(pairs)), donors="Ind1,Ind2"
    )
    sizes = donor_null.donor_library_sizes(annotations, pair_table, ["Ind1", "Ind2", "Ind3"])
    assert sizes.to_numpy().tolist() == [
        ["Ind1", 2, 2, 0, 0, 4, 2],
        ["Ind2", 1, 2, 2, 1, 4, 2],
        ["Ind3", 0, 0, 0, 0, 0, 0],
    ]


def test_summary_uses_replicate_variation_and_reports_zero_resolution():
    observed = pd.DataFrame([[7, 4, 2, 2], [8, 1, 0, 1], [9, 0, 0, 0]], columns=["threshold", *null.CATEGORIES])
    frames = []
    for replicate, (seven, eight) in enumerate([(0, 0), (1, 1), (2, 0), (3, 1)]):
        frame = pd.DataFrame([[7, seven, 0, seven], [8, eight, 0, eight], [9, 0, 0, 0]], columns=observed.columns)
        frame.insert(0, "replicate", replicate)
        frames.append(frame)
    replicates = pd.concat(frames, ignore_index=True)
    summary = null._summarize_counts(observed, replicates, 10).set_index(["threshold", "category"])
    row = summary.loc[(7, "overall")]
    assert row["null_mean_count"] == 1.5
    assert row["null_count_mcse"] == pytest.approx(np.std([0, 1, 2, 3], ddof=1) / 2)
    assert row["null_count_lower_95"] == pytest.approx(0.075)
    assert row["null_count_upper_95"] == pytest.approx(2.925)
    assert row["null_mean_rate"] == 0.15
    assert row["null_observed_ratio"] == 0.375
    zero = summary.loc[(9, "overall")]
    assert np.isnan(zero["null_observed_ratio"])
    assert zero["null_total_matches"] == 0
    assert zero["mean_count_resolution"] == 0.25
    assert zero["mean_rate_resolution"] == 0.025
    bins = null._summarize_counts(
        null._maximum_support_bins(observed), null._maximum_support_bins(replicates), 10, ("overall",)
    )
    exact = bins.set_index("threshold").loc[7]
    assert exact.observed_count == 3
    assert (exact.null_mean_count, exact.null_count_lower_95, exact.null_count_upper_95) == (1, 0, 2)


def test_analysis_cli_prepares_runs_and_summarizes(tmp_path, null_case):
    config, peptide = null_case
    prepared = _prepared(config, peptide, (), (255,), (("ACDEFAC", "ACD"),))
    pd.DataFrame({"peptide": [peptide]}).to_csv(config.an_hits_path, sep="\t", index=False)
    pd.DataFrame(
        [
            {
                "peptide": peptide,
                **{
                    key: json.dumps(value) if isinstance(value, tuple) else value
                    for key, value in asdict(prepared["evidence"][peptide]).items()
                },
                "anchor_bag_representation": "raw",
            }
        ]
    ).to_csv(config.mass_and_bag_evidence_path, sep="\t", index=False)
    _pair_frame([("ACDEFAC", "ACD")]).to_csv(config.airr_framework_pairs_path, sep="\t", index=False)
    report = tmp_path / "report.parquet"
    pd.DataFrame(
        {"Stripped.Sequence": [peptide], "Run": ["sample_Ind1_A1"], "Q.Value": [0.001], "PEP": [0.001]}
    ).to_parquet(report)
    settings = {
        "peptides_path": str(config.an_hits_path),
        "evidence_path": str(config.mass_and_bag_evidence_path),
        "airr_framework_pairs_path": str(config.airr_framework_pairs_path),
        "population": {
            "reports": [{"workflow": "uniprot", "search": "extended", "path": str(report)}],
            "donors": ["Ind1", "Ind2"],
            "acceptance_policy": {
                "q_value_max": 0.01,
                "global_q_value_max": None,
                "pep_value_max": 0.01,
                "min_peptide_length": 8,
            },
        },
        "minimum_threshold": 5,
        "minimum_bridge_side": 2,
        "replicates": 3,
        "seed": 20261104,
        "output_dir": str(config.output_dir),
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"framework_null": settings}))
    runner = CliRunner()
    for command in (
        ["prepare"],
        ["run", "--start", "0", "--stop", "1", "--observed"],
        ["run", "--start", "1", "--stop", "3", "--workers", "2"],
        ["run", "--start", "0", "--stop", "3"],
        ["summarize"],
    ):
        result = runner.invoke(null.app, [*command, "--config-path", str(path)])
        assert result.exit_code == 0, (result.output, result.exception)
    observed = pd.read_csv(config.output_dir / "observed_counts.tsv", sep="\t")
    assert observed[observed.scope.eq("unique_peptides")][["threshold", *null.CATEGORIES]].to_numpy().tolist() == [
        [5, 1, 1, 0],
        [6, 1, 0, 1],
        [7, 1, 0, 1],
    ]
    summary = pd.read_csv(config.output_dir / "threshold_summary.tsv", sep="\t")
    assert summary["replicates"].eq(3).all()
    assert summary[summary.sample_donor.eq("Ind2")].population.eq(0).all()
    assert summary[summary.sample_donor.eq("Ind2")].null_mean_rate.isna().all()
    assert len(summary) == 36
    rates = pd.read_csv(config.output_dir / "framework_match_rates.tsv", sep="\t")
    bins = rates[rates.support_measure.eq("maximum")]
    assert bins[["support_min", "support_max", "observed_percent"]].to_numpy().tolist() == [
        [5, 5, 0],
        [6, 6, 0],
        [7, 7, 100],
    ]
    assert rates.peptide_donor_pairs.eq(1).all()
    metadata = json.loads((config.output_dir / "summary.json").read_text())
    assert metadata["complete"]
    assert metadata["randomization"] == "query_residue_order"
    for replicate in range(settings["replicates"]):
        expected_maxima, _ = null._evaluate_replicate(prepared, config, settings["seed"], replicate)
        expected_counts = _expected_counts(expected_maxima[:, 0], range(5, 8))
        actual = pd.read_csv(config.output_dir / "replicates" / f"{replicate:05d}.tsv", sep="\t")
        actual = actual[actual.scope.eq("unique_peptides")][expected_counts.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected_counts)
    (config.output_dir / "replicates" / "00001.json").unlink()
    result = runner.invoke(null.app, ["summarize", "--config-path", str(path)])
    assert result.exit_code != 0
    for command in (["run", "--start", "1", "--stop", "2"], ["summarize"]):
        assert runner.invoke(null.app, [*command, "--config-path", str(path)]).exit_code == 0


def test_mass_expansion_counts_target_residues_and_keeps_literal_peptides(null_case):
    config, _ = null_case
    peptides = ("ACDEFNHIK", "ACDEFNHLK")
    mass_query = "ACDEFGGHIK"
    evidence = {
        peptide: matching.PeptideMappingEvidence((mass_query,), (), (peptide,), (peptide,)) for peptide in peptides
    }
    support = {peptide: {normalize_peptide_sequence(peptide): (511,), mass_query: (1023,)} for peptide in peptides}
    prepared = {
        "peptides": peptides,
        "indexes": matching._build_query_indexes(config, evidence, peptides, support),
        "library": (("ACDEFGG", "WW"), np.array([[0, 1], [0, 1]])),
        "donors": ["Ind1"],
        "pair_donors": ((0,), (0,)),
        "membership": np.ones((2, 1), dtype=bool),
    }
    prepared["seeds"] = build_seed_index(prepared["indexes"][0], 5, 2)
    maxima, _ = _evaluate_single(prepared, config)
    assert maxima.tolist() == [[0, 7], [0, 7]]
    assert _expected_counts(maxima, (5, 7, 8))["overall"].tolist() == [2, 2, 0]


def test_paired_seeds_retain_all_production_boundary_alternatives(null_case):
    config, _ = null_case
    rng = np.random.default_rng(20261104)
    sequences = sorted({"".join(rng.choice(list("ACDEFG"), size=12)) for _ in range(200)})
    variants = tuple(matching.OrderedVariant(sequence, sequence, 4095) for sequence in sequences)
    ordered = matching._build_ordered_index(variants, 3)
    index = build_seed_index(ordered, 5, 2)
    identity = {variant: i for i, variant in enumerate(ordered.variants)}
    matched = 0
    for sequence in sequences:
        for left, right in ((sequence[:5], "WW"), (sequence[:3], sequence[-4:]), ("WW", sequence[-7:])):
            candidates = seeded_candidates(left, right[::-1], index)
            alternatives = list(matching._ordered_boundaries(config, ordered, left, right[::-1]))
            assert {identity[variant] for variant, _, _ in alternatives} <= candidates
            matched += len(alternatives)
    assert matched >= 3 * len(sequences)


@pytest.mark.parametrize("workers", [1, 2])
def test_null_excludes_other_donors_frameworks(null_case, workers):
    config, peptide = null_case
    prepared = _prepared(config, peptide, (), (255, 255), (("ACDEFAC", "ACD"), ("ACDEFAC", "WWW")))
    prepared.update(
        donors=["Ind1", "Ind2", "Ind3"], pair_donors=((1,), (1, 2)), membership=np.array([[True, False, False]])
    )
    config = replace(config, workers=workers)
    maxima, _ = null._evaluate(prepared, config)
    assert maxima[0, 1].max() == 7
    counts = donor_null.count_populations(maxima, prepared["membership"], prepared["donors"], range(5, 8))
    assert counts.overall.eq(0).all()
    randomized, _ = null._evaluate_replicate(prepared, config, 20261104, 2)
    assert (
        donor_null.count_populations(randomized, prepared["membership"], prepared["donors"], range(5, 8))
        .overall.eq(0)
        .all()
    )


def test_multiple_sample_donors_pool_workflows_and_retain_unmapped(null_case):
    config, peptide = null_case
    prepared = _prepared(config, peptide, (), (255,), (("ACDEFAC", "ACD"),))
    occurrences = pd.DataFrame(
        {"peptide": [peptide] * 4 + ["WWWWWWWWW"], "sample_donor": ["Ind1", "Ind1", "Ind2", "", ""]}
    )
    membership = donor_null.population_membership((peptide, "WWWWWWWWW"), occurrences, ["Ind1", "Ind2", "Ind3"])
    assert membership.tolist() == [[True, True, False], [False, False, False]]
    prepared.update(donors=["Ind1", "Ind2", "Ind3"], pair_donors=((0, 1),), membership=membership[:1])
    maxima, _ = null._evaluate(prepared, config)
    counts = donor_null.count_populations(maxima, membership[:1], prepared["donors"], range(5, 6)).set_index("scope")
    assert counts.loc["peptide_donor_occurrences", "overall"] == 2
    assert counts.loc["peptide_donor_occurrences", "population"] == 2
    assert counts.loc["unique_peptides", "overall"] == 1


@pytest.mark.parametrize("replicate", [None, 0])
def test_no_matches_retain_population_and_zero_counts(null_case, replicate):
    config, peptide = null_case
    prepared = _prepared(config, peptide, (), (255,), (("WWWWWWW", "QQQ"),))
    maxima, _ = (
        null._evaluate(prepared, config)
        if replicate is None
        else null._evaluate_replicate(prepared, config, 20261104, replicate)
    )
    counts = donor_null.count_populations(maxima, prepared["membership"], prepared["donors"], range(5, 8))
    assert counts.population.eq(1).all()
    assert counts[list(null.CATEGORIES)].eq(0).all().all()
