"""Native TaxID summaries preserve the scalar taxonomy oracle exactly."""

from itertools import combinations

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from experiments.metaproteomics_explorations.taxonomy_summary import TaxonomySummary
from outputs.anchor_mapping_runner import identity, taxonomy_resolver


@pytest.fixture
def taxonomy_preparation(tmp_path):
    wide = 2**80 + 11
    nodes = [
        (1, 1, "no rank"),
        (2, 1, "superkingdom"),
        (10, 2, "genus"),
        (11, 10, "species"),
        (12, 10, "species"),
        (20, 2, "genus"),
        (21, 20, "species"),
        (40, 4040, "species"),
        (50, 51, "species"),
        (51, 50, "no rank"),
        (60, 2, "genus"),
        (61, 60, "species"),
        (70, 70, "species"),
        (80, 2, "no rank"),
        (wide, 10, "species"),
    ]
    paths = {name: tmp_path / name for name in ("nodes.dmp", "names.dmp", "merged.dmp", "delnodes.dmp")}
    paths["nodes.dmp"].write_text("".join(f"{taxid} | {parent} | {rank} |\n" for taxid, parent, rank in nodes))
    paths["names.dmp"].write_text(
        "".join(f"{taxid} | name {taxid} | | scientific name |\n" for taxid, _, _ in nodes if taxid != 60)
    )
    paths["merged.dmp"].write_text(
        f"111 | 11 |\n112 | 111 |\n90 | 91 |\n91 | 90 |\n95 | 99 |\n130 | 40 |\n42 | {wide} |\n43 | 42 |\n"
    )
    paths["delnodes.dmp"].write_text("99 |\n")
    return {
        "references": {name: identity(paths[f"{name}.dmp"]) for name in ("nodes", "names")},
        "auxiliary_taxonomy": {name: identity(paths[name]) for name in ("merged.dmp", "delnodes.dmp")},
    }


@pytest.fixture
def taxonomy_evidence(tmp_path):
    raw = [1, 2, 10, 11, 12, 20, 21, 40, 42, 43, 50, 60, 61, 70, 80, 90, 91, 95, 99, 111, 112, 130, 999]
    raw.extend([-(2**63), 2**63 - 1])
    path = tmp_path / "taxa.parquet"
    pq.write_table(pa.table({"taxid": raw + list(reversed(raw))}, schema=pa.schema([("taxid", pa.int64())])), path)
    return path


def _assessment(summary, raw, batch_size):
    minima, maxima = [], []
    invalid = 0
    for offset in range(0, len(raw), batch_size):
        ranks = summary.ranks(pa.array(raw[offset : offset + batch_size], type=pa.int64()))
        invalid += ranks.null_count
        bounds = pc.min_max(ranks).as_py()
        if bounds["min"] is not None:
            minima.append(bounds["min"])
            maxima.append(bounds["max"])
    return summary.assessment(min(minima, default=None), max(maxima, default=None), invalid, len(raw))


def _assert_oracle(summary, oracle, raw, batch_size=2):
    expected = oracle(raw)
    assert _assessment(summary, raw, batch_size) == {
        **{name: expected[name] for name in ("known_hit_lca", "known_hit_name", "known_hit_rank", "taxonomy_complete")},
        "invalid_taxid_count": len(expected["invalid_taxids"]),
        "uniref_hit": bool(raw),
    }


def test_all_clade_alias_and_invalid_combinations_match_scalar_oracle(
    taxonomy_preparation, taxonomy_evidence, tmp_path
):
    oracle = taxonomy_resolver(taxonomy_preparation)
    selected = [1, 2, 10, 11, 12, 21, 42, 111, 40, 90, 99]
    with TaxonomySummary(taxonomy_preparation, [taxonomy_evidence], tmp_path, 1024**2) as summary:
        for count in range(5):
            for group in combinations(selected, count):
                _assert_oracle(summary, oracle, list(group))


@pytest.mark.parametrize(
    "raw",
    [[], [10, 11], [11, 12, 111, 112], [11, 21], [40, 50, 60, 61, 70, 90, 91, 95, 99, 130, 999], [42], [42, 43], [80]],
)
@pytest.mark.parametrize("batch_size", [1, 3, 64])
def test_summary_preserves_cross_batch_counts_and_wide_resolved_taxids(
    taxonomy_preparation, taxonomy_evidence, tmp_path, raw, batch_size
):
    with TaxonomySummary(taxonomy_preparation, [taxonomy_evidence], tmp_path, 1024**2) as summary:
        _assert_oracle(summary, taxonomy_resolver(taxonomy_preparation), raw, batch_size)


def test_empty_taxa_and_mapping_lifetime(taxonomy_preparation, tmp_path):
    path = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"taxid": pa.array([], type=pa.int64())}), path)
    with TaxonomySummary(taxonomy_preparation, [path], tmp_path, 1024**2) as summary:
        work = summary.work
        assert work.is_dir()
        _assert_oracle(summary, taxonomy_resolver(taxonomy_preparation), [])
        with pytest.raises(ValueError, match="outside the bound"):
            summary.ranks(pa.array([11], type=pa.int64()))
    assert not work.exists()
    with pytest.raises(ValueError, match="closed"):
        summary.ranks(pa.array([], type=pa.int64()))


@pytest.mark.parametrize("values", [pa.array([None], type=pa.int64()), pa.array([11.0], type=pa.float64())])
def test_malformed_evidence_rejects_and_cleans_private_state(taxonomy_preparation, tmp_path, values):
    path = tmp_path / "malformed.parquet"
    pq.write_table(pa.table({"taxid": values}), path)
    with pytest.raises(ValueError, match="non-null int64"):
        TaxonomySummary(taxonomy_preparation, [path], tmp_path, 1024**2)
    assert not list(tmp_path.glob("taxonomy-summary-*"))


def test_rank_lookup_requires_bound_ids_and_exact_counts(taxonomy_preparation, taxonomy_evidence, tmp_path):
    with TaxonomySummary(taxonomy_preparation, [taxonomy_evidence], tmp_path, 1024**2) as summary:
        with pytest.raises(ValueError, match="outside the bound"):
            summary.ranks(pa.array([123456], type=pa.int64()))
        for raw in ([-(2**63)], [2**63 - 1]):
            _assert_oracle(summary, taxonomy_resolver(taxonomy_preparation), raw)
        with pytest.raises(ValueError, match="counts"):
            summary.assessment(None, None, 2, 1)
        with pytest.raises(ValueError, match="rank bounds"):
            summary.assessment(None, None, 0, 1)
        with pytest.raises(MemoryError, match="lookup memory budget"):
            summary.ranks(pa.array([11] * 65536, type=pa.int64()))
