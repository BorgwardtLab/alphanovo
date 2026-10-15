"""Regressions for conservative ancestry and complete original-catalogue exclusion."""

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.metaproteomics_explorations import figure_sources as sources
from experiments.metaproteomics_explorations import species_contribution as mapping
from experiments.metaproteomics_explorations.cli import _file_identity, _frozen_file_identities
from experiments.metaproteomics_explorations.isobaric_taxonomy import ReferenceFiles, _load_taxonomy, scan_peptides


def _taxonomy(directory: Path) -> tuple[Path, Path]:
    taxa = [
        (1, 1, "no rank", "root"),
        (131567, 1, "no rank", "cellular organisms"),
        (2, 131567, "superkingdom", "Bacteria"),
        (2157, 131567, "superkingdom", "Archaea"),
        (2759, 131567, "superkingdom", "Eukaryota"),
        (9606, 2759, "species", "Homo sapiens"),
        (33090, 2759, "kingdom", "Viridiplantae"),
        (4751, 2759, "kingdom", "Fungi"),
        (10239, 1, "superkingdom", "Viruses"),
        (201, 2, "species", "Plant-sounding bacterium"),
        (202, 2157, "species", "Archaeon"),
        (203, 9606, "no rank", "Human descendant"),
        (204, 33090, "species", "Plant"),
        (205, 4751, "species", "Fungus"),
        (206, 10239, "species", "Virus"),
        (207, 2759, "species", "Animal"),
        (208, 999, "species", "Orphan plant"),
        (209, 210, "species", "Cyclic fungus"),
        (210, 209, "no rank", "Cycle"),
        (211, 33090, "species", "Missing scientific name"),
    ]
    nodes, names = directory / "nodes.dmp", directory / "names.dmp"
    nodes.write_text("".join(f"{taxid}\t|\t{parent}\t|\t{rank}\t|\n" for taxid, parent, rank, _ in taxa))
    names.write_text(
        "".join(f"{taxid}\t|\t{name}\t|\t\t|\tscientific name\t|\n" for taxid, _, _, name in taxa if taxid != 211)
    )
    return nodes, names


def test_lineage_groups_use_specific_ancestry_not_names_or_broad_lcas(tmp_path: Path) -> None:
    taxonomy = _load_taxonomy(*_taxonomy(tmp_path))
    expected = {
        201: "microbial",
        202: "microbial",
        203: "human",
        204: "plants",
        205: "fungi",
        206: "viral",
        207: "eukaryota",
        2759: "eukaryota",
        131567: "unresolved",
        1: "unresolved",
        0: "unresolved",
        999: "unresolved",
        208: "unresolved",
        209: "unresolved",
        211: "unresolved",
    }
    assert {taxid: sources._source_group(taxid, taxonomy) for taxid in expected} == expected


def _freeze(root: Path, table: pd.DataFrame, nodes: Path, names: Path) -> None:
    """Bind a tiny, actually mapped population to its original search catalogue."""
    directory = root / mapping.DIRECTORY
    directory.mkdir(parents=True, exist_ok=True)
    reference = root / "reference"
    catalogue = root / "verification/reference_uhgp90.faa"
    catalogue.parent.mkdir(exist_ok=True)
    catalogue.write_bytes(
        b"".join((reference / name).read_bytes() for name in ("microbial.faa", "human.faa", "contaminant.faa"))
    )
    background = _file_identity(catalogue)
    search = {"run1": {"source_identity": {"files": {"background_fasta": background}}}}
    inputs = {
        "schema": mapping.INPUT_SCHEMA,
        "acceptance": mapping.REPORTED_PSM_ACCEPTANCE,
        "psm_probability": _file_identity(Path(mapping.entrapment.__file__)),
        "run_memberships": {"run1": {source: int(table[source].sum()) for source in ("catalogue", "appended")}},
        "mapping": mapping.MAPPING_RULES,
        "population": {"kind": "anplus_identifications", "search_arm": "uhgp90", "peptide_count": len(table)},
        "producer": mapping._producer(),
        "searches": {"uhgp90_standard": search, "uhgp90": search},
        "references": {
            "uniref100": _file_identity(root / "uniref.faa"),
            "uhgp90": _file_identity(reference / "microbial.faa"),
            "nodes": _file_identity(nodes),
            "names": _file_identity(names),
        },
    }
    (directory / "INPUTS.json").write_text(json.dumps(inputs))
    plan = {
        "schema": mapping.PLAN_SCHEMA,
        "producer": mapping._producer(),
        "inputs": _file_identity(directory / "INPUTS.json"),
    }
    (directory / "PLAN.json").write_text(json.dumps(plan))
    table.to_parquet(directory / "peptide_lca.parquet", index=False)
    completion = {
        "schema": mapping.SCHEMA,
        "producer": plan["producer"],
        "inputs": plan["inputs"],
        "plan": _file_identity(directory / "PLAN.json"),
        "outputs": {"peptide_lca.parquet": _file_identity(directory / "peptide_lca.parquet")},
    }
    (directory / "MAPPING.json").write_text(json.dumps(completion))


@pytest.fixture
def population(tmp_path: Path) -> tuple[Path, pd.DataFrame, Path, Path]:
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "microbial.faa").write_text(">gut\nCCCC\n")
    (reference / "human.faa").write_text(">human\nWGGGGW\n")
    (reference / "contaminant.faa").write_text(">crap\nPLLW\n")
    uniref = tmp_path / "uniref.faa"
    uniref.write_text(">gut TaxID=201\nCCCC\n>host TaxID=9606\nWNNW\n>crap TaxID=205\nPIIW\n>outside TaxID=204\nWWWW\n")
    nodes, names = _taxonomy(tmp_path)
    table = scan_peptides(
        ["CCCC", "WNNW", "PIIW", "WWWW", "YYYY"], ReferenceFiles(uniref, reference / "microbial.faa", nodes, names)
    )
    table["catalogue"] = table["norm"].isin(["CCCC", "WNNW", "PIIW"])
    table["appended"] = ~table["catalogue"]
    table["catalogue_only"] = table["catalogue"] & ~table["appended"]
    table["shared_assignments"] = table["catalogue"] & table["appended"]
    table["beyond_uhgp90"] = table["uniref_hit"] & ~table["uhgp90_hit"]
    _freeze(tmp_path, table, nodes, names)
    return tmp_path, table, nodes, names


def test_full_catalogue_excludes_host_depth_two_and_crap_il_matches(population) -> None:
    root, table, _, _ = population
    # Preserve the consumer's order, index and extra non-scientific columns.
    supplied = table.iloc[::-1].copy()
    supplied.index = [20, 40, 60, 80, 100]
    supplied["display_note"] = "keep"
    result = sources.annotate_sources(root, supplied)
    pd.testing.assert_frame_equal(result[list(supplied)], supplied)
    rows = result.set_index("norm")
    assert rows["outside_catalogue"].to_dict() == {
        "CCCC": False,
        "WNNW": False,
        "PIIW": False,
        "WWWW": True,
        "YYYY": False,
    }
    assert rows.loc[["WNNW", "PIIW"], "beyond_uhgp90"].all()
    assert rows.loc["WWWW", "source_group"] == "plants"
    assert rows.loc["YYYY", "source_group"] == "unresolved"
    provenance = sources.load_source_provenance(root)
    paths = {identity["path"] for identity in _frozen_file_identities(provenance)}
    assert str((root / "reference/human.faa").resolve()) in paths
    assert str((root / "reference/contaminant.faa").resolve()) in paths
    assert str((root / mapping.DIRECTORY / "MAPPING.json").resolve()) in paths
    assert str(Path(mapping.entrapment.__file__).resolve()) in paths
    assert str(Path(mapping.load_manifest.__code__.co_filename).resolve()) in paths
    assert sources.annotate_sources(root, supplied).equals(result)


def test_coherent_catalogue_change_invalidates_cache_and_changes_exclusion(population) -> None:
    root, table, nodes, names = population
    first = sources.annotate_sources(root, table).set_index("norm")
    assert first.loc["WWWW", "outside_catalogue"]
    human = root / "reference/human.faa"
    human.write_text(human.read_text() + ">new_host\nWWWW\n")
    _freeze(root, table, nodes, names)
    with pytest.raises(ValueError, match="dependencies changed"):
        sources.load_source_provenance(root)
    updated = sources.annotate_sources(root, table).set_index("norm")
    assert not updated.loc["WWWW", "outside_catalogue"]
    assert updated.loc["WWWW", "source_group"] == "plants"


def test_committed_corruption_fails_but_uncommitted_table_is_not_adopted(population) -> None:
    root, table, _, _ = population
    expected = sources.annotate_sources(root, table)
    directory = root / mapping.DIRECTORY
    (directory / sources._TABLE).write_bytes(b"not parquet")
    with pytest.raises(ValueError, match="corrupt committed"):
        sources.annotate_sources(root, table)
    (directory / sources._COMPLETION).unlink()
    pd.testing.assert_frame_equal(sources.annotate_sources(root, table), expected)


def test_changed_component_without_matching_catalogue_is_rejected(population) -> None:
    root, table, _, _ = population
    (root / "reference/human.faa").write_text(">replacement\nWWWW\n")
    with pytest.raises(ValueError, match="concatenation differs"):
        sources.annotate_sources(root, table)
