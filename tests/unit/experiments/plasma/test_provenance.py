import json
import os
from multiprocessing import get_context
from pathlib import Path

import pandas as pd
import pytest
from Bio.SeqIO.FastaIO import SimpleFastaParser

from alphanovo.utils.mass_equivalent import MassEquivalentSearchOptions
from experiments.plasma.parallel import forked_map, shared_inputs
from experiments.plasma.provenance import assign_canonical as canonical
from experiments.plasma.provenance import framework_support as module
from experiments.plasma.provenance import mmseqs
from experiments.plasma.provenance.peptide_projection import project_peptide_evidence
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence, mass_equivalent_sequences
from experiments.plasma.provenance.sequence_relation import scan_fastas


def _record_projection_worker(task, projection_task=canonical._projection_task):
    path = Path(shared_inputs()["pid_dir"]) / str(os.getpid())
    if not path.exists():
        shared_inputs()["barrier"].wait(timeout=10)
    with path.open("a") as handle:
        handle.write(json.dumps(task) + "\n")
    return projection_task(task)


def test_peptide_boundaries_preserve_bag_contents():
    projected = project_peptide_evidence("CDG", "PEPACDGK", ("PEP[ACD]GK",))
    assert {item.sequence_or_pattern for item in projected.projections} == {"[CD]G"}


@pytest.mark.parametrize(
    ("carbamidomethyl_amines", "reached", "unreached"),
    [(True, {"PEPCKAK", "PEPCKAGK"}, {"PEPCGKAGK", "PEPGCKAGK"}), (False, {"PEPCGKAGK", "PEPGCKAGK"}, {"PEPCKAK"})],
)
def test_mass_equivalents_follow_the_alkylation_of_the_selection(carbamidomethyl_amines, reached, unreached):
    options = MassEquivalentSearchOptions(
        max_substitutions=2, include_exact=True, carbamidomethyl_amines=carbamidomethyl_amines
    )
    sequences = mass_equivalent_sequences(("PEPCKAGK",), {"PEPCKAGK": {"PEP[Carbamidomethyl@C]KAGK"}}, options)
    assert reached <= sequences["PEPCKAGK"]
    assert not unreached & sequences["PEPCKAGK"]


def test_mass_equivalents_read_pyroglutamate_of_the_normalized_prediction():
    options = MassEquivalentSearchOptions(max_substitutions=1, include_exact=True)
    sequences = mass_equivalent_sequences(("QLPEPK",), {"QIPEPK": {"[Gln->pyro-Glu@Q^Any_N-term]LPEPK"}}, options)
    assert "EIPEPK" in sequences["QLPEPK"]


def test_complete_bags_are_not_expanded_again_when_matching_sources(tmp_path):
    complete = "PEPGGQACDEFGK"
    fasta = tmp_path / "targets.fasta"
    fasta.write_text(">allowed\nPEPGGQGFEDCAK\n>second_substitution\nPEPGGAGGFEDCAK\n")
    complete_evidence = PeptideMappingEvidence(
        (complete, "PEPGGAGACDEFGK", "PEPNQACDEFGK", "PEPNAGACDEFGK"),
        ("PEP[GG]Q[ACDEFG]K",),
        (),
    )
    output = tmp_path / "matches.tsv"
    scan_fastas({complete: complete_evidence}, [fasta], output, workers=1)
    hits = pd.read_csv(output, sep="\t")
    # A second substitution inside the recorded bag would need another expansion.
    assert set(hits.accession) == {"allowed"}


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
    query_peptides = mmseqs.write_queries(directory, evidence)
    with (directory / "queries.fasta").open() as handle:
        sequences = dict(SimpleFastaParser(handle))
    assert set(sequences.values()) == {"MIACDEFGHIK", "TTACDEFGHIK", "MNPQRSTVW"}
    mapping = pd.read_csv(directory / "query_map.tsv", sep="\t")
    assert set(zip(mapping.peptide, mapping.original_prediction, strict=True)) == {
        ("ACDEFGHIK", "MIACDEFGHIK"),
        ("ACDEFGHIK", "TTACDEFGHIK"),
        ("TACDEFGHIK", "TTACDEFGHIK"),
        ("MNPQRSTVW", "MNPQRSTVW"),
    }
    # A peptide without an original prediction gets no query.
    assert {sequences[key]: peptides for key, peptides in query_peptides.items()} == {
        "MIACDEFGHIK": {"ACDEFGHIK"},
        "TTACDEFGHIK": {"ACDEFGHIK", "TACDEFGHIK"},
        "MNPQRSTVW": {"MNPQRSTVW"},
    }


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

    counts = canonical._project_candidate_evidence(retained, (retained,), context)
    bags = {query for method, query in counts.witnesses if method == "anchor_bag"}
    assert own_bags <= bags
    assert borrowed_bag not in bags
    options = MassEquivalentSearchOptions(max_substitutions=1, include_exact=True)
    sequences = mass_equivalent_sequences((retained,), {}, options)[retained]
    assert mass_original in sequences

    # The retained GRT bag may reorder its own residues, but cannot move the
    # terminal K as the reference-excluded fibrinogen prediction's GKRT bag can.
    fasta = tmp_path / "targets.fasta"
    fasta.write_text(f">own_bag\nMADEAGSEADHEGTHSGTRK\n>borrowed_bag\n{reference_original}\n")
    evidence = PeptideMappingEvidence(tuple(sorted(sequences)), tuple(sorted(bags)), (retained,))
    output = tmp_path / "matches.tsv"
    scan_fastas({retained: evidence}, [fasta], output, workers=1)
    hits = pd.read_csv(output, sep="\t")
    assert set(hits.accession) == {"own_bag"}


def _recover_peptide(peptide: str, evidence: dict, raw: dict, modified: dict) -> dict:
    module._cached_parent_masks.cache_clear()
    with forked_map({"evidence": evidence, "raw": raw, "modified": modified, "budget": 1}, workers=1):
        result = module._recover_peptide(peptide)
    module._cached_parent_masks.cache_clear()
    return result


@pytest.mark.parametrize("pattern", ["PEPACCDKIMNPQR", "PEPACCDKIMN[PQ]R"])
def test_framework_masks_do_not_move_cam_sites_into_a_reported_suffix(pattern):
    original, peptide, unsupported = "PEPACCDKIMNPQR", "CDKIMNPQR", "GCDKIMNPQR"
    result = _recover_peptide(
        peptide,
        {peptide: PeptideMappingEvidence((peptide, unsupported), (), (original,))},
        {original: {pattern}},
        {original: {frozenset({4})}},
    )
    assert result[unsupported] == ()
    expected = (1 << len(peptide)) - 1 if "[" not in pattern else sum(1 << site for site in (*range(6), 8))
    assert result[peptide] == (expected,)


def test_framework_masks_preserve_alternative_cam_profiles_without_union():
    original, peptide = "PEPACCDKIMNPQR", "CCDKIMNPQR"
    allowed = {"CGCDKIMNPQR", "GCCDKIMNPQR", "CCGDKIMNPQR"}
    unsupported = "CGCGDKIMNPQR"
    result = _recover_peptide(
        peptide,
        {peptide: PeptideMappingEvidence(tuple(sorted({peptide, unsupported, *allowed})), (), (original,))},
        {original: {original}},
        {original: {frozenset({4}), frozenset({5})}},
    )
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
    context.donors.update({parent: {"Ind1", "Ind2"} for parent in originals})
    inputs = {"context": context, "representatives": {peptide: originals}}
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
    assert parallel.witnesses == {("anchor_bag", "[NQ]K"): 24}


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
