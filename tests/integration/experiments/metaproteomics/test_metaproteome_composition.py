"""Within-series composition uses assigned PSM frequencies and explicit denominators."""

import pandas as pd
import pytest

from experiments.metaproteomics_explorations.metaproteome_composition import genus_psm_braycurtis


@pytest.mark.parametrize("unassigned_run", [False, True])
def test_genus_psm_composition_collapses_peptides_and_normalizes_assigned_counts(tmp_path, unassigned_run):
    frequencies = [
        ("a", "A", 2),
        ("a", "B", 1),
        ("a", "C", 1),
        ("a", "U", 8),
        ("b", "A", 1),
        ("b", "B", 1),
        ("b", "C", 2),
        ("b", "U", 4),
        ("c", "A", 2),
        ("c", "B", 4),
        ("c", "C", 2),
    ]
    if unassigned_run:
        frequencies.append(("d", "U", 2))
    rows = [
        {"search": "augmented", "run": run, "normalized_sequence": norm, "accepted": True, "target": True}
        for run, norm, count in frequencies
        for _ in range(count)
    ]
    frame = pd.DataFrame(rows)
    lca = pd.DataFrame({"norm": ["A", "B", "C", "U"], "genus": ["g1", "g1", "g2", None]})
    lca["genus_taxid"] = pd.Series([10, 10, 20, None], dtype="Int64")
    lca["status"] = ["complete_hit"] * 3 + ["complete_no_hit"]
    lca["owner_count"] = lca["norm"].map(frame["normalized_sequence"].value_counts())
    rows.append(
        {"search": "standard", "run": "ignored", "normalized_sequence": "ignored", "accepted": False, "target": False}
    )
    observations = tmp_path / "observations.parquet"
    pd.DataFrame(rows).to_parquet(observations, row_group_size=3)
    cohort = pd.DataFrame({"sample": ["a", "b", "c"] + (["d"] if unassigned_run else [])})
    cohort["group"] = "Technical"
    if unassigned_run:
        with pytest.raises(ValueError, match="zero assigned PSMs"):
            genus_psm_braycurtis(observations, lca, cohort)
        return
    pairs, qc = genus_psm_braycurtis(observations, lca, cohort)
    assert pairs["group"].eq("Technical replicates").all()
    assert pairs.set_index(["sample_a", "sample_b"])["braycurtis"].to_dict() == {
        ("a", "b"): 0.25,
        ("a", "c"): 0.0,
        ("b", "c"): 0.25,
    }
    assert qc["accepted_psms"].tolist() == [12, 8, 8]
    assert qc["genus_assigned_psms"].tolist() == [4, 4, 8]
    assert qc["genus_assigned_psm_fraction"].tolist() == [1 / 3, 1 / 2, 1]
