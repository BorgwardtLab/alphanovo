"""Catalogue presence requires an actual owner window, including its boundaries."""

import csv

from experiments.metaproteomics_explorations import file_relations as relations
from outputs import anchor_figure_catalogue as catalogue
from outputs import anchor_mapping_runner as runner


def test_union_window_gap_does_not_establish_owner_presence(tmp_path):
    mapping = tmp_path / "mapping"
    mapping.mkdir()
    owners = [
        {"owner_id": 1, "norm": "GAP", "evidence_complete": True},
        {"owner_id": 2, "norm": "EDGE", "evidence_complete": True},
        {"owner_id": 3, "norm": "INCOMPLETE", "evidence_complete": False},
    ]
    rows = {
        "patterns": [{"pattern_id": 1, "status": "ready"}],
        "owners": [
            {
                "sample": "run",
                "source": "catalogue",
                "spectrum": str(row["owner_id"]),
                "pattern_id": 1,
                "status": "ready",
                **row,
            }
            for row in owners
        ],
        "windows": [
            {"owner_id": owner, "pattern_id": 1, "low": low, "high": high}
            for owner, low, high in [(1, 10, 20), (1, 30, 40), (2, 25, 25), (3, 25, 25)]
        ],
        "population": [
            {"sample": "run", "source": "catalogue", "norm": norm} for norm in ("GAP", "EDGE", "INCOMPLETE", "MISSING")
        ],
        "evidence_scope": [{"sample": "run", "source": "catalogue", "complete": True, "sampled": 0}],
    }
    files = {}
    for name, values in rows.items():
        path = mapping / f"{name}.parquet"
        relations.write_rows(path, runner.NATIVE_SCHEMAS[name], values)
        files[path.name] = runner.identity(path)
    hit = tmp_path / "hits.tsv"
    with hit.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=runner.HIT_HEADER, delimiter="\t")
        writer.writeheader()
        writer.writerow(
            {
                name: "host-reference" if name == "protein" else 25 if name == "neutral_mass_units" else 1
                for name in runner.HIT_HEADER
            }
        )
    report = mapping / "peptide_maps.tsv"
    fields = ["norm", "owner_count", "population_coverage_complete", "search_complete", "uhgp_search_complete"]
    with report.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for norm, count, covered, complete in [
            ("EDGE", 1, True, True),
            ("GAP", 1, True, True),
            ("INCOMPLETE", 1, True, False),
            ("MISSING", 0, False, False),
        ]:
            writer.writerow(dict(zip(fields, (norm, count, covered, complete, complete), strict=True)))
    table, counts = catalogue._reduce_presence(
        mapping,
        {"owners": 3, "files": files},
        {"peptide_counts": {"complete": 4}},
        {"host": {"shard_files": [runner.identity(hit)]}},
        tmp_path / "scratch",
    )
    result = {row["norm"]: row for row in table.to_pylist()}
    assert not result["GAP"]["host_crap_present"]
    assert result["EDGE"]["host_crap_present"]
    assert result["EDGE"]["host_crap_search_complete"]
    assert result["INCOMPLETE"]["host_crap_present"]
    assert not result["INCOMPLETE"]["host_crap_search_complete"]
    assert not result["MISSING"]["host_crap_present"]
    assert not result["MISSING"]["host_crap_search_complete"]
    assert counts["owner_count"] == 3
    assert counts["present_search_incomplete"] == 1
