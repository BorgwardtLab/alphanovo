"""Tests for the metaproteomics exploration CLI's rescue folds."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import cli


def _match_table() -> pd.DataFrame:
    """Two peptides: one already exact-matched microbially, one matched by nothing."""
    return pd.DataFrame(
        {
            "sample": ["run_a", "run_a"],
            "peptide": ["PEPTIDEK", "ALALALALK"],
            "pattern": ["PEPTIDEK", "A[LA]ALALALK"],
            "norm": ["PEPTIDEK", "AIAIAIAIK"],
            "searchable": [True, True],
            "exact_microbial": [True, False],
            "exact_human": [False, False],
            "exact_contaminant": [False, False],
            "microbial": [True, False],
            "human": [False, False],
            "contaminant": [False, False],
            "rescue_microbial": [False, False],
            "rescue_human": [False, False],
            "rescue_contaminant": [False, False],
            "exact_any": [True, False],
            "rescue_any": [False, False],
            "matched_any": [True, False],
            "decoy_hit": [False, False],
            "matched_by": ["exact", "none"],
        }
    )


def _write_sweep(root: Path, source: str, arm: str, peptides: list[str]) -> None:
    out = cli._mass_sweep_dir(root, source, arm)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"query_sequence": peptides}).to_csv(out / "rescued_sample_0000.tsv", sep="\t", index=False)


def test_fold_mass_raises_when_a_sweep_never_ran(tmp_path: Path) -> None:
    """An absent sweep is not an empty one.

    Preparing the sweep without running it used to read as zero rescues, so the step looked
    like a measured null and was reported as one.
    """
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")

    with pytest.raises(FileNotFoundError, match="An absent sweep is not an empty one"):
        cli.fold_mass(output_root=tmp_path)


def test_fold_mass_rescues_every_source_and_never_double_counts(tmp_path: Path) -> None:
    """Each source is folded from its own sweep, and an exact hit is never also a rescue."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")

    # The unmatched peptide is rescued against human; the already-exact one appears in the
    # microbial sweep too, which must not turn it into a rescue.
    _write_sweep(tmp_path, "microbial", "target", ["PEPTIDEK"])
    _write_sweep(tmp_path, "microbial", "decoy", [])
    _write_sweep(tmp_path, "human", "target", ["AIAIAIAIK"])
    _write_sweep(tmp_path, "human", "decoy", [])
    _write_sweep(tmp_path, "contaminant", "target", [])
    _write_sweep(tmp_path, "contaminant", "decoy", [])

    cli.fold_mass(output_root=tmp_path)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert not folded.loc["PEPTIDEK", "rescue_microbial"], "an exact hit must not also count as rescued"
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"
    assert folded.loc["AIAIAIAIK", "rescue_human"], "human sweep must be folded, not only microbial"
    assert folded.loc["AIAIAIAIK", "human"]
    assert folded.loc["AIAIAIAIK", "matched_by"] == "mass"
    assert bool(folded["matched_any"].all())


def test_fold_mass_reports_entrapment_per_source(tmp_path: Path) -> None:
    """A decoy rescue is attributed to the source whose shuffled partition produced it."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")

    _write_sweep(tmp_path, "microbial", "target", [])
    _write_sweep(tmp_path, "microbial", "decoy", ["AIAIAIAIK"])
    for source in ("human", "contaminant"):
        _write_sweep(tmp_path, source, "target", [])
        _write_sweep(tmp_path, source, "decoy", [])

    cli.fold_mass(output_root=tmp_path)

    stats = json.loads((cli._mass_dir(tmp_path) / "rescue_fdr.json").read_text())
    assert stats["per_source"]["microbial"]["decoy_rows"] == 1
    assert stats["per_source"]["human"]["decoy_rows"] == 0
    assert stats["decoy_rescued_rows"] == 1

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "decoy_hit"]
    assert not folded.loc["PEPTIDEK", "decoy_hit"], "an exact hit is never a decoy rescue"


def _write_bag_shard(root: Path, tag: str, rows: list[tuple[str, str]]) -> None:
    """Write one shard hit table in the layout ``anchor_bag_map.py search`` emits.

    Also writes the shard manifests declaring a one-shard catalogue, because the fold
    cross-checks the hit-table count against them: a partial sweep array must fail loudly
    rather than fold as a smaller sweep.
    """
    hits = root / "matches" / "anchor_bag" / "hits"
    hits.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows, columns=["pattern", "genome"])
    frame.insert(1, "count", 1)
    frame.insert(2, "protein_id", frame["genome"] + "_001")
    frame.to_csv(hits / f"{tag}_shard_0000.tsv", sep="\t", index=False)
    shards = root / "reference" / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    (shards / "shards.json").write_text(json.dumps({"microbial": [{"shard_index": 0, "path": "microbial_0000.faa"}]}))
    (shards / "decoy_shards.json").write_text(
        json.dumps({"microbial_decoy": [{"shard_index": 0, "path": "microbial_decoy_0000.faa"}]})
    )


def test_fold_bags_refuses_a_partial_shard_set(tmp_path: Path) -> None:
    """A sweep arm with fewer hit tables than catalogue shards is a silent undercount."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG01")])
    _write_bag_shard(tmp_path, "bag_decoy", [])
    shards = tmp_path / "reference" / "shards"
    manifest = {"microbial": [{"shard_index": i, "path": f"microbial_{i:04d}.faa"} for i in range(2)]}
    (shards / "shards.json").write_text(json.dumps(manifest))

    with pytest.raises(FileNotFoundError, match="partial array"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


def test_fold_mass_composes_on_top_of_the_bag_fold(tmp_path: Path) -> None:
    """RESCUE=both: bag labels survive, and the mass report counts only its own decoys.

    The incoming table is what fold-bags leaves behind: an exact row, a bag-rescued row, a
    bag decoy row, and two untouched rows the mass sweeps will adjudicate. The bag-rescued
    peptide also appears in the mass target sweep, which must NOT relabel it.
    """
    table = pd.DataFrame(
        {
            "sample": ["run_a"] * 5,
            "peptide": ["PEPTIDEK", "ALALALALK", "BAGDECOYK", "MASSABLEK", "DECOYBAITK"],
            "pattern": ["PEPTIDEK", "A[LA]ALALALK", "BAG[DE]COYK", "MASSABLEK", "DECOYBAITK"],
            "norm": ["PEPTIDEK", "AIAIAIAIK", "BAGDECOYK", "MASSABIEK", "DECOYBAITK"],
            "searchable": [True] * 5,
            "exact_microbial": [True, False, False, False, False],
            "exact_human": [False] * 5,
            "exact_contaminant": [False] * 5,
            "microbial": [True, True, False, False, False],
            "human": [False] * 5,
            "contaminant": [False] * 5,
            "rescue_microbial": [False, True, False, False, False],
            "rescue_human": [False] * 5,
            "rescue_contaminant": [False] * 5,
            "exact_any": [True, False, False, False, False],
            "rescue_any": [False, True, False, False, False],
            "matched_any": [True, True, False, False, False],
            "decoy_hit": [False, False, True, False, False],
            "matched_by": ["exact", "bag", "none", "none", "none"],
        }
    )
    (tmp_path / "matches").mkdir()
    table.to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_sweep(tmp_path, "microbial", "target", ["MASSABLEK", "ALALALALK"])
    _write_sweep(tmp_path, "microbial", "decoy", ["DECOYBAITK"])
    for source in ("human", "contaminant"):
        _write_sweep(tmp_path, source, "target", [])
        _write_sweep(tmp_path, source, "decoy", [])

    cli.fold_mass(output_root=tmp_path)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "matched_by"] == "bag", "the earlier bag rescue must keep its label"
    assert folded.loc["MASSABIEK", "matched_by"] == "mass"
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"
    assert folded.loc["BAGDECOYK", "decoy_hit"], "the bag fold's decoy row survives in the parquet"
    assert folded.loc["DECOYBAITK", "decoy_hit"]

    stats = json.loads((cli._mass_dir(tmp_path) / "rescue_fdr.json").read_text())
    assert stats["rescued_rows"] == 1, "only the mass layer's own rescue is counted"
    assert stats["decoy_rescued_rows"] == 1, "the bag fold's decoy rows must not inflate the mass report"
    assert stats["per_source"]["microbial"]["entrapment"] == 1.0


def test_fold_mass_is_idempotent_on_an_already_folded_table(tmp_path: Path) -> None:
    """Re-running the fold must not relabel, re-add, or double-count anything."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_sweep(tmp_path, "microbial", "target", ["ALALALALK"])
    _write_sweep(tmp_path, "microbial", "decoy", [])
    for source in ("human", "contaminant"):
        _write_sweep(tmp_path, source, "target", [])
        _write_sweep(tmp_path, source, "decoy", [])

    cli.fold_mass(output_root=tmp_path)
    once = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    cli.fold_mass(output_root=tmp_path)
    twice = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet")

    pd.testing.assert_frame_equal(once, twice)


def test_fold_bags_raises_when_an_arm_never_ran(tmp_path: Path) -> None:
    """Without the decoy arm there is no entrapment bound, so the fold must not proceed."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])

    with pytest.raises(FileNotFoundError, match="An absent sweep is not an empty one"):
        cli.fold_bags(output_root=tmp_path, min_anchor=0)


def test_fold_bags_labels_its_own_layer_and_emits_every_rescued_genome(tmp_path: Path) -> None:
    """A bag rescue is microbial, is named apart from the mass layer, and carries its genomes."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    # The exact peptide's own pattern is in the sweep too, which must not turn it into a rescue.
    _write_bag_shard(
        tmp_path,
        "bag",
        [("A[LA]ALALALK", "MGYG001"), ("A[LA]ALALALK", "MGYG002"), ("PEPTIDEK", "MGYG003")],
    )
    _write_bag_shard(tmp_path, "bag_decoy", [])

    cli.fold_bags(output_root=tmp_path, min_anchor=0)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "matched_by"] == "bag"
    assert folded.loc["AIAIAIAIK", "microbial"]
    assert not folded.loc["PEPTIDEK", "rescue_microbial"], "an exact hit must not also count as rescued"
    assert folded.loc["PEPTIDEK", "matched_by"] == "exact"

    pairs = pd.read_csv(tmp_path / "matches" / "anchor_bag" / "microbial_bag_genome_hits.tsv", sep="\t")
    assert sorted(pairs.loc[pairs["peptide"] == "ALALALALK", "genome"]) == ["MGYG001", "MGYG002"]
    assert "PEPTIDEK" not in set(pairs["peptide"]), "an exact hit contributes no rescue genomes"


def test_fold_bags_reports_the_decoy_arm_as_entrapment(tmp_path: Path) -> None:
    """A pattern the shuffled catalogue also matches is coincidence, and must be counted."""
    (tmp_path / "matches").mkdir()
    _match_table().to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001")])
    _write_bag_shard(tmp_path, "bag_decoy", [("A[LA]ALALALK", "decoy_MGYG009"), ("PEPTIDEK", "decoy_MGYG008")])

    cli.fold_bags(output_root=tmp_path, min_anchor=0)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["AIAIAIAIK", "decoy_hit"]
    assert not folded.loc["PEPTIDEK", "decoy_hit"], "an exact hit is never a decoy rescue"

    report = json.loads((tmp_path / "matches" / "anchor_bag" / "rescue_fdr.json").read_text())
    assert report["rescued_rows"] == 1
    assert report["decoy_rescued_rows"] == 1
    assert report["rescue_entrapment"] == pytest.approx(1.0)


def test_fold_bags_admits_only_long_enough_anchors_and_reports_the_whole_curve(tmp_path: Path) -> None:
    """The threshold decides what counts as a rescue, so every rung it was chosen over is recorded.

    A short anchor recurs in a shuffled catalogue, so admitting one buys yield with
    coincidence. Reporting a single chosen rung hides that trade; the curve is the evidence.
    """
    (tmp_path / "matches").mkdir()
    pd.DataFrame(
        {
            "sample": ["run_a", "run_a"],
            "peptide": ["ALALALALK", "PEPTIDESEQAK"],
            # Longest contiguous anchor: 7 residues, then 10.
            "pattern": ["A[LA]ALALALK", "PEPTIDESEQ[LA]K"],
            "norm": ["AIAIAIAIK", "PEPTIDESEQAK"],
            "searchable": [True, True],
            "exact_microbial": [False, False],
            "exact_human": [False, False],
            "exact_contaminant": [False, False],
            "microbial": [False, False],
            "human": [False, False],
            "contaminant": [False, False],
            "rescue_microbial": [False, False],
            "rescue_human": [False, False],
            "rescue_contaminant": [False, False],
            "exact_any": [False, False],
            "rescue_any": [False, False],
            "matched_any": [False, False],
            "decoy_hit": [False, False],
            "matched_by": ["none", "none"],
        }
    ).to_parquet(tmp_path / "matches" / "peptide_matches.parquet")
    _write_bag_shard(tmp_path, "bag", [("A[LA]ALALALK", "MGYG001"), ("PEPTIDESEQ[LA]K", "MGYG002")])
    _write_bag_shard(tmp_path, "bag_decoy", [("A[LA]ALALALK", "decoy_MGYG009")])

    cli.fold_bags(output_root=tmp_path, min_anchor=8)

    folded = pd.read_parquet(tmp_path / "matches" / "peptide_matches.parquet").set_index("norm")
    assert folded.loc["PEPTIDESEQAK", "matched_by"] == "bag"
    assert folded.loc["AIAIAIAIK", "matched_by"] == "none", "a 7-residue anchor is below the cut"
    assert not folded.loc["AIAIAIAIK", "decoy_hit"], "a pattern below the cut is not a decoy rescue either"

    pairs = pd.read_csv(tmp_path / "matches" / "anchor_bag" / "microbial_bag_genome_hits.tsv", sep="\t")
    assert set(pairs["peptide"]) == {"PEPTIDESEQAK"}

    report = json.loads((tmp_path / "matches" / "anchor_bag" / "rescue_fdr.json").read_text())
    assert report["min_anchor"] == 8
    assert report["rescued_rows"] == 1
    assert report["decoy_rescued_rows"] == 0
    curve = {rung["min_anchor"]: rung for rung in report["entrapment_by_min_anchor"]}
    assert curve[0]["rescued_rows"] == 2, "the discarded pattern's yield stays visible"
    assert curve[0]["entrapment"] == pytest.approx(0.5)
    assert curve[8]["rescued_rows"] == 1
    assert curve[8]["decoy_rows"] == 0
