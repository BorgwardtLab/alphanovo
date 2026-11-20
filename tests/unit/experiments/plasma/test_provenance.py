import json
import os
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pytest

from alphanovo.utils.mass_equivalent import generate_modified_mass_equivalent_variants
from experiments.plasma.provenance import assign_canonical as canonical
from experiments.plasma.provenance import framework_support as module
from experiments.plasma.provenance.peptide_projection import project_peptide_evidence
from experiments.plasma.provenance.predicted_query_plan import prepare_predicted_query_plan
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence
from experiments.plasma.provenance.sequence_relation import scan_fastas


def _record_projection_worker(task, projection_task=canonical._projection_task):
    path = Path(canonical._worker_inputs["pid_dir"]) / str(os.getpid())
    if not path.exists():
        canonical._worker_inputs["barrier"].wait(timeout=10)
    with path.open("a") as handle:
        handle.write(json.dumps(task) + "\n")
    return projection_task(task)


def test_peptide_boundaries_preserve_bag_contents_without_cutting_atomic_substitutions():
    projected = project_peptide_evidence("CDG", "PEPACDGK", "PEPACDGK", ("PEP[ACD]GK",), ())
    assert {item.sequence_or_pattern for item in projected.projections if item.method == "anchor_bag"} == {"[CD]G"}
    rejected = project_peptide_evidence("G", "GG", "N", (), ("N", "GG"))
    assert rejected.projections == ()
    assert {item.peptide_start for item in rejected.rejected} == {0, 1}


def test_complete_bags_are_not_expanded_again_when_matching_sources(tmp_path):
    complete = "PEPGGQACDEFGK"
    raw = "PEPNQACDEFGK"
    fasta = tmp_path / "targets.fasta"
    fasta.write_text(">allowed\nPEPGGQGFEDCAK\n>second_substitution\nPEPGGAGGFEDCAK\n")
    complete_evidence = PeptideMappingEvidence(
        (complete, "PEPGGAGACDEFGK", "PEPNQACDEFGK", "PEPNAGACDEFGK"),
        ("PEP[GG]Q[ACDEFG]K",),
        (),
        "projected_complete",
    )
    raw_evidence = replace(complete_evidence, mass_equivalents=(), anchor_bag_representation="raw")
    output = tmp_path / "matches.tsv"
    scan_fastas({complete: complete_evidence, raw: raw_evidence}, [fasta], output, workers=1)
    hits = pd.read_csv(output, sep="\t")
    assert set(hits.loc[hits.peptide.eq(complete), "accession"]) == {"allowed"}
    assert set(hits.loc[hits.peptide.eq(raw), "accession"]) == {"allowed", "second_substitution"}


def test_complete_prediction_queries_preserve_each_owner_and_wholly_unordered_originals(tmp_path):
    evidence = {
        "ACDEFGHIK": PeptideMappingEvidence(
            ("GGGGGGGGG",),
            ("AC[DEFGHIK]",),
            ("MIACDEFGHIK", "TTACDEFGHIK"),
        ),
        "TACDEFGHIK": PeptideMappingEvidence((), (), ("TTACDEFGHIK",)),
        "MNPQRSTVW": PeptideMappingEvidence((), ("[MNPQRSTVW]",), ("MNPQRSTVW",)),
        "YYYYYYYYY": PeptideMappingEvidence((), (), ()),
    }
    directory = tmp_path / "queries"
    plan = prepare_predicted_query_plan(directory, evidence)
    sequences = {row["query_id"]: row["sequence"] for row in plan["queries"]}
    assert set(sequences.values()) == {"MIACDEFGHIK", "TTACDEFGHIK", "MNPQRSTVW"}
    mapping = pd.read_csv(directory / "query_map.tsv", sep="\t")
    assert set(zip(mapping.peptide, mapping.original_prediction, strict=True)) == {
        ("ACDEFGHIK", "MIACDEFGHIK"),
        ("ACDEFGHIK", "TTACDEFGHIK"),
        ("TACDEFGHIK", "TTACDEFGHIK"),
        ("MNPQRSTVW", "MNPQRSTVW"),
    }
    assert {sequences[key]: value["peptides"] for key, value in plan["query_map"].items()} == {
        "MIACDEFGHIK": ["ACDEFGHIK"],
        "TTACDEFGHIK": ["ACDEFGHIK", "TACDEFGHIK"],
        "MNPQRSTVW": ["MNPQRSTVW"],
    }
    missing = next(row for row in plan["peptides"] if row["peptide"] == "YYYYYYYYY")
    assert missing["query_count"] == 0
    assert missing["exclusion_reason"] == "no_original_prediction"


def test_parent_lineage_excludes_borrowed_evidence_but_preserves_own_projection(tmp_path):
    retained = "MADEAGSEADHEGTHSTGRK"
    own_bags = {"MADEAGSEADHEGTHS[GRT]K", "MADEAGSEADHEGTHST[GR]K"}
    reference_original = "MADEAGSEADHEGTHSTKRG"
    borrowed_bag = "MADEAGSEADHEGTHS[GKRT]"
    mass_original = "MEGEAGSEADHEGTHSTGRK"  # AD <-> EG, not a FASTA parent origin.
    substring_original = retained[:-1]
    context = canonical.PredictionContext(
        peptides={retained, reference_original, mass_original, substring_original},
        peptide_to_bags={retained: own_bags, reference_original: {borrowed_bag}},
        peptide_to_modified={},
        donors={retained: {"Ind1"}},
    )

    # A mass-compatible different prediction is not an ancestor, but the same
    # sequence remains legitimate ambiguity when projected from the true origin.
    counts = canonical._project_candidate_evidence(
        retained,
        (retained,),
        context,
        {retained: {retained, mass_original}},
        1,
    )
    bags = {query for method, query in counts.witnesses if method == "anchor_bag"}
    sequences = {query for method, query in counts.witnesses if method == "mass_equivalent"}
    assert own_bags <= bags
    assert borrowed_bag not in bags
    assert mass_original in sequences

    # The retained GRT bag may reorder its own residues, but cannot move the
    # terminal K as the reference-excluded fibrinogen prediction's GKRT bag can.
    fasta = tmp_path / "targets.fasta"
    fasta.write_text(f">own_bag\nMADEAGSEADHEGTHSGTRK\n>borrowed_bag\n{reference_original}\n")
    evidence = PeptideMappingEvidence(tuple(sorted(sequences)), tuple(sorted(bags)), (retained,), "projected_complete")
    output = tmp_path / "matches.tsv"
    scan_fastas({retained: evidence}, [fasta], output, workers=1)
    hits = pd.read_csv(output, sep="\t")
    assert set(hits.accession) == {"own_bag"}


@pytest.mark.parametrize("budget", [1, 2])
def test_cam_projection_does_not_move_preceding_modification_into_reported_suffix(budget):
    original = "PEPACCDKLMNPQR"
    modified = "PEPA[Carbamidomethyl@C]CDKLMNPQR"
    variants = generate_modified_mass_equivalent_variants(modified)
    suffix = project_peptide_evidence(
        "CDKLMNPQR", original, original, (), variants, budget, modified_predictions=(modified,)
    )
    assert {item.sequence_or_pattern for item in suffix.projections} == {"CDKIMNPQR"}

    overlapping = project_peptide_evidence(
        "CCDKLMNPQR", original, original, (), variants, budget, modified_predictions=(modified,)
    )
    assert {item.sequence_or_pattern for item in overlapping.projections} == {
        "CCDKIMNPQR",
        "CGCDKIMNPQR",
        "GCCDKIMNPQR",
    }


def test_cam_projection_preserves_alternative_site_profiles_without_union():
    original = "ACCK"
    modified = ("A[Carbamidomethyl@C]CK", "AC[Carbamidomethyl@C]K")
    variants = set().union(*(generate_modified_mass_equivalent_variants(value) for value in modified))
    result = project_peptide_evidence("CCK", original, original, (), variants, 1, modified_predictions=modified)
    assert {item.sequence_or_pattern for item in result.projections} == {"CCK", "CGCK", "GCCK", "CCGK"}
    with pytest.raises(ValueError, match="Cannot trace recorded mass variant"):
        project_peptide_evidence("CCK", original, original, (), variants | {"ACGCGK"}, 1, modified_predictions=modified)


@pytest.fixture
def framework_support_module(monkeypatch):

    module._cached_parent_masks.cache_clear()
    for name in ("evidence", "raw", "modified"):
        monkeypatch.setattr(module._SupportState, name, {})
    monkeypatch.setattr(module._SupportState, "budget", 1)
    yield module
    module._cached_parent_masks.cache_clear()


@pytest.mark.parametrize("pattern", ["PEPACCDKIMNPQR", "PEPACCDKIMN[PQ]R"])
def test_framework_masks_do_not_move_cam_sites_into_a_reported_suffix(pattern, framework_support_module):
    module = framework_support_module
    original, peptide, unsupported = "PEPACCDKIMNPQR", "CDKIMNPQR", "GCDKIMNPQR"
    module._SupportState.evidence = {
        peptide: PeptideMappingEvidence((peptide, unsupported), (), (original,), "projected_complete")
    }
    module._SupportState.raw = {original: {pattern}}
    module._SupportState.modified = {original: {frozenset({4})}}
    result = module._recover_peptide(peptide)
    assert result[unsupported] == ()
    expected = (1 << len(peptide)) - 1 if "[" not in pattern else sum(1 << site for site in (*range(6), 8))
    assert result[peptide] == (expected,)


def test_framework_masks_preserve_alternative_cam_profiles_without_union(framework_support_module):
    module = framework_support_module
    original, peptide = "PEPACCDKIMNPQR", "CCDKIMNPQR"
    allowed = {"CGCDKIMNPQR", "GCCDKIMNPQR", "CCGDKIMNPQR"}
    unsupported = "CGCGDKIMNPQR"
    module._SupportState.evidence = {
        peptide: PeptideMappingEvidence(
            tuple(sorted({peptide, unsupported, *allowed})), (), (original,), "projected_complete"
        )
    }
    module._SupportState.raw = {original: {original}}
    module._SupportState.modified = {original: {frozenset({4}), frozenset({5})}}
    result = module._recover_peptide(peptide)
    assert result[unsupported] == ()
    assert {query: masks for query, masks in result.items() if masks} == {
        query: ((1 << len(query)) - 1,) for query in {peptide, *allowed}
    }


def test_canonical_projection_counts_each_linked_placement_across_child_process_shards(tmp_path, monkeypatch):
    peptide = "NQK"
    originals = {"A" * width + peptide for width in range(1, 25)}
    context = canonical.PredictionContext(
        peptides=originals | {"TNQK"},
        peptide_to_bags={original: {original[:-3] + "[NQ]K"} for original in originals} | {"TNQK": {"T[KNQ]"}},
        peptide_to_modified={},
    )
    representatives = originals
    context.donors.update({parent: {"Ind1", "Ind2"} for parent in originals})
    mass = {original: {original, original[:-3] + "GGQK", original[:-3] + "NAGK"} for original in originals} | {
        "TNQK": {"TNQK"}
    }
    inputs = {
        "context": context,
        "representatives": {peptide: representatives},
        "mass": mass,
        "substitutions": 1,
    }
    serial = canonical._parallel_project_candidates((peptide,), inputs, workers=1)[peptide]

    pid_dir = tmp_path / "worker-pids"
    pid_dir.mkdir()
    monkeypatch.setattr(canonical, "_projection_task", _record_projection_worker)
    parallel = canonical._parallel_project_candidates(
        (peptide,), inputs | {"pid_dir": str(pid_dir), "barrier": get_context("fork").Barrier(2)}, workers=2
    )[peptide]
    assert parallel == serial
    processes = {int(path.name) for path in pid_dir.iterdir()}
    assert len(processes) == 2
    assert os.getpid() not in processes
    executed = [json.loads(line) for path in pid_dir.iterdir() for line in path.read_text().splitlines()]
    assert sorted(parent for _, shard in executed for parent in shard) == sorted(originals)
    assert parallel.donors == {"Ind1", "Ind2"}

    assert parallel.rejected == 0
    assert parallel.witnesses == {
        ("anchor_bag", "[NQ]K"): 24,
        ("mass_equivalent", "NQK"): 24,
        ("mass_equivalent", "GGQK"): 24,
        ("mass_equivalent", "NAGK"): 24,
    }


def test_direct_report_accumulation_does_not_make_controls_reference():
    frame = pd.DataFrame(
        {
            "Stripped.Sequence": ["AVLPYTFVK", "ALVPFTYVK", "ACDEFGHIK", "LMNPQRSTV"],
            "Protein.Ids": ["entrap_1", "entrap_1;alphanovo_1", "ENTRAP_2;P123", "entrap_3;CONT_1"],
        }
    )
    evidence, controls = canonical._expanded_report_evidence(frame, Path("report.parquet"))
    assert controls["Stripped.Sequence"].tolist() == ["AVLPYTFVK"]
    assert set(evidence) == {"ALVPFTYVK", "ACDEFGHIK", "LMNPQRSTV"}
    assert evidence["ALVPFTYVK"].alphanovo_ids == {"alphanovo_1"}
    assert not evidence["ALVPFTYVK"].expanded_source_ids
    assert evidence["ACDEFGHIK"].expanded_source_ids == {"P123"}
    assert evidence["LMNPQRSTV"].expanded_contaminant_ids == {"CONT_1"}
    assert not evidence["LMNPQRSTV"].expanded_source_ids
