import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from experiments.plasma.ig_annotation import match_and_number_airr as matching
from experiments.plasma.ig_annotation.number_ig_regions import place_representative, validate_numbering
from experiments.plasma.provenance.provenance_common import PeptideMappingEvidence


def _scan_with_pid(job):
    return os.getpid(), matching._search_source(job)


def test_process_workers_preserve_bag_spans_and_count_each_source_target_once(tmp_path):
    evidence = {
        "ACDEFGHIK": PeptideMappingEvidence((), ("ACD[EFG]HIK",), (), "projected_complete"),
        "LMNPQRSTV": PeptideMappingEvidence((), (), (), "raw"),
    }
    jobs = []
    for donor in ("Ind1", "Ind2"):
        path = tmp_path / f"{donor}.fasta"
        path.write_text(">IGH_one locus=IGH copies=3\nACDGEFHIKACDGEFHIK\n>IGH_two locus=IGH copies=2\nLMNPQRSTV\n")
        jobs.append((donor, "sequence_aa", path, tmp_path / f"{donor}.tsv.gz", 1))
    state = matching.sequence_relation._WorkerState
    state.automaton, state.patterns = matching.sequence_relation.prepare_relation_matchers(evidence)
    try:
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("fork")) as pool:
            results = list(pool.map(_scan_with_pid, jobs))
    finally:
        state.automaton, state.patterns = None, ()
    for pid, (support, representatives, path, count) in results:
        assert pid != os.getpid()
        reads = {row["peptide"]: row["supporting_reads"] for row in support}
        assert reads == {"ACDEFGHIK": 3, "LMNPQRSTV": 2}
        bag_spans = {
            (row["peptide_start"], row["peptide_end"]) for row in representatives if row["peptide"] == "ACDEFGHIK"
        }
        assert bag_spans == {(0, 9), (9, 18)}
        witnesses = pd.read_csv(path, sep="\t")
        assert count == len(witnesses) == 3
        assert set(witnesses.loc[witnesses.peptide.eq("ACDEFGHIK"), "matched_sequence"]) == {"ACDGEFHIK"}
        exact = next(row for row in representatives if row["method"] == "exact")
        assert set(exact) == set(matching.REPRESENTATIVE_COLUMNS)
        numbered = validate_numbering(
            exact["sequence"],
            {"query_start": 2, "scheme": "imgt", "numbering": [((1, ""), "N"), ((2, ""), "P")]},
        )
        placement = place_representative(exact, numbered, 0, {exact["airr_donor"]})
        assert set(placement) | {"plasma_donor", "view", "display_positions"} == set(matching.PLACEMENT_COLUMNS)
        assert (placement["peptide_start"], placement["peptide_end"]) == (0, 9)
        assert (placement["query_start"], placement["numbered_end_exclusive"]) == (2, 4)
        assert placement["imgt_positions"] == "1;2"
