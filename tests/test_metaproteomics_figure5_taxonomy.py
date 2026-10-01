"""Fresh intact-search taxonomy preserves population, cache and completeness semantics."""

import json
import os
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations import figure5_taxonomy as taxonomy
from experiments.metaproteomics_explorations import package_mapping_scan as scanner
from experiments.metaproteomics_explorations import package_mapping_shared as shared
from outputs import anchor_mapping_runner as runner


def _identity_bytes(path: Path) -> dict:
    identity = runner.identity(path)
    return {"path": identity["path"], "bytes": identity["size"], "sha256": identity["sha256"]}


def _observation(run: str, scan: int, sequence: str, *, appended: bool) -> dict:
    mass = (
        sum(
            taxonomy.evidence.AA_UNITS[aa] + (taxonomy.evidence.MOD_UNITS[taxonomy.evidence.CAM] if aa == "C" else 0)
            for aa in sequence
        )
        + taxonomy.evidence.WATER_UNITS
    ) / taxonomy.evidence.SCALE
    return {
        "search_name": "pooled_augmented",
        "spectrum": f"{run}.{scan}.{scan}.2",
        "run": run,
        "scan": scan,
        "charge": 2,
        "sequence": sequence,
        "normalized_sequence": normalize_peptide_sequence(sequence),
        "assigned_modifications": "",
        "calculated_mass": mass,
        "observed_mass": mass,
        "precursor_mz": mass / 2 + 1.007276,
        "retention": 90.0,
        "protein_start": "1",
        "primary_protein": "a|alphanovo|whole" if appended else "reference",
        "accepted": True,
        "target": True,
        "primary_appended_assignment": appended,
        "primary_reference_assignment": not appended,
        "primary_unresolved_assignment": False,
    }


def _write_reporting(root: Path, observations: list[dict]) -> None:
    summary = root / "reporting/pooled"
    summary.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(observations), summary / "pooled_observations.parquet")
    cohorts = {}
    for row in observations:
        if row["search_name"] != "pooled_augmented":
            continue
        norm = row["normalized_sequence"]
        cohort = cohorts.setdefault(
            norm,
            {
                "normalized_sequence": norm,
                "any_appended_primary": False,
                "any_reference_primary": False,
                "reference_only_primary": False,
                "unknown_primary": False,
                "runs": set(),
            },
        )
        cohort["any_appended_primary"] |= row["primary_appended_assignment"]
        cohort["any_reference_primary"] |= row["primary_reference_assignment"]
        cohort["runs"].add(row["run"])
    for cohort in cohorts.values():
        cohort["runs"] = json.dumps(sorted(cohort["runs"]))
        cohort["reference_only_primary"] = cohort["any_reference_primary"] and not cohort["any_appended_primary"]
    pq.write_table(pa.Table.from_pylist(list(cohorts.values())), summary / "pooled_cohort.parquet")
    report = root / "reporting/searches/pooled_augmented/COMPLETE.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    runner.write_json(report, {"status": "complete"})
    runner.write_json(
        summary / "COMPLETE.json",
        {
            "schema": "figure5_intact_results/v1",
            "status": "complete",
            "inputs": {
                "prepared": runner.identity(root / "PREPARED.json"),
                "search_reports": {"pooled_augmented": runner.identity(report)},
            },
            "outputs": {
                name: runner.identity(summary / f"{name}.parquet") for name in ("pooled_cohort", "pooled_observations")
            },
        },
    )


@pytest.fixture
def native_reporting(tmp_path: Path, monkeypatch) -> Iterator[tuple[Path, Path, list[dict]]]:
    root = tmp_path / "run"
    root.mkdir()
    historical = tmp_path / "historical"
    historical.mkdir()
    original_completion = historical / "search_COMPLETE.json"
    runner.write_json(original_completion, {"status": "complete", "historical": True})
    parameters = historical / "fragger.params"
    settings = {**taxonomy.evidence.EXPECTED_PARAMS, "database_name": "reference.fasta", "num_threads": "1"}
    parameters.write_text("".join(f"{key} = {value}\n" for key, value in settings.items()))
    workflow = root / "search.workflow"
    workflow.write_text("msfragger.calibrate_mass=0\n")
    config = root / "pooled_augmented.yaml"
    config.write_text("name: pooled_augmented\n")
    raws = {}
    for run in ("runA", "runB"):
        raw = historical / f"{run}.mzML"
        raw.write_text("original acquisition fixture\n")
        raws[run] = runner.identity(raw)
    search = {
        "name": "pooled_augmented",
        "run_stems": list(raws),
        "runs": len(raws),
        "config": runner.identity(config),
        "native_parameters": runner.identity(parameters),
        "originals": {"source_completion": runner.identity(original_completion)},
        "frozen_inputs": {
            "fragpipe_workflow": runner.identity(workflow),
            **{f"acquisition_{index}": record for index, record in enumerate(raws.values())},
        },
    }
    runner.write_json(root / "PREPARED.json", {"status": "complete", "searches": [search]})
    references = {}
    contents = {
        "uniref100": ">pep TaxID=11\nPEPTIDE\n>kr TaxID=12\nMACKRKR\n>invalid TaxID=999\nACDEFGK\n",
        "uhgp90": ">reference\nPEPTIDE\n",
        "human": ">human\nYYYYYYY\n",
        "crap": ">crap\nWWWWWWW\n",
        "nodes": "1 | 1 | no rank |\n2 | 1 | superkingdom |\n10 | 2 | genus |\n11 | 10 | species |\n12 | 10 | species |\n",
        "names": "1 | root | | scientific name |\n2 | Bacteria | | scientific name |\n10 | Genus | | scientific name |\n11 | species-11 | | scientific name |\n12 | species-12 | | scientific name |\n",
    }
    for name, content in contents.items():
        path = historical / f"{name}.faa"
        path.write_text(content)
        references[name] = runner.identity(path)
    auxiliary = {}
    for name in ("merged.dmp", "delnodes.dmp"):
        path = historical / name
        path.write_text("")
        auxiliary[name] = runner.identity(path)
    checker = historical / "component_checker.py"
    checker.write_text("frozen_component_checker = True\n")
    fragment_source = historical / "fragment_source.py"
    fragment_source.write_text("frozen_fragment_definition = True\n")
    fragment_configuration = historical / "annotation_config.json"
    runner.write_json(
        fragment_configuration,
        {
            "schema": "anchor_annotation_configuration/v1",
            "fragment_types": ["b_z1", "y_z1"],
            "source": runner.identity(fragment_source),
        },
    )
    monkeypatch.setattr(taxonomy.evidence, "FRAGMENT_CONFIGURATION", fragment_configuration)
    taxonomy.evidence.fragment_types.cache_clear()
    profile = taxonomy.evidence.make_profile(
        {key: value for key, value in settings.items() if key not in {"database_name", "num_threads"}}
    )
    sidecar = historical / "evidence.json"
    runner.write_json(sidecar, {"complete": True, "sampled": False, "profile": profile})
    inputs = historical / "INPUTS.json"
    runner.write_json(
        inputs,
        {
            "searches": {
                "uhgp90": {
                    "completion": runner.identity(original_completion),
                    "fragger_params": runner.identity(parameters),
                }
            },
            "run_evidence": {"runA": {"sidecar": runner.identity(sidecar)}},
        },
    )
    preparation = historical / "PREPARATION.json"
    runner.write_json(
        preparation,
        {
            "schema": "package_mapping_preparation/v1",
            "complete": True,
            "scientific_model": taxonomy.queries.MODEL,
            "policy": taxonomy.queries.POLICY,
            "references": references,
            "auxiliary_taxonomy": auxiliary,
            "cohort_input_manifest": runner.identity(inputs),
            "catalogue_binding": {
                "canonical_runs": list(raws),
                "component_checker": runner.identity(checker),
                "components": [references[name] for name in ("uhgp90", "human", "crap")],
            },
        },
    )
    observations = [
        _observation("runA", 1, "PEPTIDE", appended=True),
        _observation("runA", 2, "PEPTLDE", appended=False),
        _observation("runB", 1, "MACKRKR", appended=True),
        _observation("runB", 2, "ACDEFGK", appended=False),
    ]
    _write_reporting(root, observations)
    yield root, preparation, observations
    taxonomy.evidence.fragment_types.cache_clear()


def _fixture_annotations(
    output,
    runs,
    per_run,
    population,
    psm_directory,
    mzml,
    profile,
    search_bindings,
    workers,
    cpus,
    batch_size,
    progress_seconds,
):
    evidence_dir = output / "evidence"
    evidence_dir.mkdir()
    results = []
    for run in runs:
        source_counts = {source: {"accepted": 0} for source in taxonomy.queries.SOURCES}
        members = {source: set() for source in taxonomy.queries.SOURCES}
        psm = runner.identity(psm_directory / f"{run}.tsv")
        rows = []
        for row in taxonomy.pooled._accepted_rows(Path(psm["path"]), run, source_counts, members, psm["sha256"]):
            norm = row["norm"]
            sites = [index for index, aa in enumerate(row["sequence"], 1) if aa == "C"]
            residue_masses = [
                taxonomy.evidence.AA_UNITS[aa]
                + (taxonomy.evidence.MOD_UNITS[taxonomy.evidence.CAM] if aa == "C" else 0)
                for aa in row["sequence"]
            ]
            rows.append(
                {
                    **row,
                    "mods": ";".join(taxonomy.evidence.CAM for _ in sites),
                    "mod_sites": ";".join(map(str, sites)),
                    "pattern": norm[:4] + "[" + "".join(sorted(norm[4:])) + "]",
                    "bond_mask": [True] * 4 + [False] * (len(norm) - 5),
                    "interval_sequences": [*norm[:4], norm[4:]],
                    "interval_mass_units": [*residue_masses[:4], sum(residue_masses[4:])],
                }
            )
        path = evidence_dir / f"{run}.parquet"
        pq.write_table(pa.Table.from_pylist(rows, schema=taxonomy.evidence.SCHEMA), path)
        sidecar = evidence_dir / f"{run}.json"
        runner.write_json(sidecar, {"complete": True, "sampled": False, "output": runner.identity(path)})
        results.append({"sample": run, "evidence": runner.identity(path), "sidecar": runner.identity(sidecar)})
    return results


@pytest.fixture
def prepared_taxonomy(native_reporting, monkeypatch) -> Path:
    root, reference, _ = native_reporting
    monkeypatch.setattr(taxonomy.pooled, "_physical_cpus", lambda workers: sorted(os.sched_getaffinity(0))[:workers])
    monkeypatch.setattr(taxonomy.pooled, "_annotate_all", _fixture_annotations)
    taxonomy.prepare(root, reference_preparation=reference, workers=1, batch_size=2)
    return root


def test_fresh_primary_sources_and_composition_queries_are_conserved(prepared_taxonomy):
    root = prepared_taxonomy
    prepared = runner.read_json(root / "taxonomy/preparation/PREPARATION.json")
    assert prepared["population"] == {
        "owners": 4,
        "norms": 3,
        "sources": {"appended": {"owners": 2, "norms": 2}, "catalogue": {"owners": 2, "norms": 2}},
        "population_coverage_complete": True,
    }
    with closing(sqlite3.connect(prepared["database"]["path"])) as db:
        assert db.execute("SELECT count(*) FROM owners WHERE bag_query_id IS NOT NULL").fetchone()[0] == 4
        assert db.execute("SELECT count(*) FROM norm_queries WHERE mode='mass_swap'").fetchone()[0] > 0
        assert db.execute("SELECT count(*) FROM form_queries").fetchone()[0] > 0
        assert db.execute("SELECT count(*) FROM forms WHERE sequence='MACKRKR'").fetchone()[0] == 1
    memberships = pd.read_parquet(root / "taxonomy/queries.parquet").set_index("norm")
    assert memberships.loc[normalize_peptide_sequence("PEPTIDE"), ["catalogue", "appended"]].tolist() == [True, True]
    originals = runner.read_json(root / "PREPARED.json")["searches"][0]["frozen_inputs"]
    for name, identity in originals.items():
        if name.startswith("acquisition_"):
            assert runner.identity(identity["path"]) == identity


def test_standard_observations_do_not_join_augmented_taxonomy(native_reporting, monkeypatch):
    root, reference, observations = native_reporting
    standard = [
        {
            **row,
            "search_name": "pooled_standard",
            "primary_protein": "reference",
            "primary_reference_assignment": True,
            "primary_appended_assignment": False,
        }
        for row in observations
    ]
    standard.append({**_observation("runA", 900, "YYYYYYY", appended=False), "search_name": "pooled_standard"})
    _write_reporting(root, standard + observations)
    monkeypatch.setattr(taxonomy.pooled, "_physical_cpus", lambda workers: [min(os.sched_getaffinity(0))])
    monkeypatch.setattr(taxonomy.pooled, "_annotate_all", _fixture_annotations)
    taxonomy.prepare(root, reference_preparation=reference, workers=1, batch_size=2)
    prepared = runner.read_json(root / "taxonomy/preparation/PREPARATION.json")
    assert prepared["population"]["owners"] == len(observations)
    assert prepared["population"]["sources"] == {
        "appended": {"owners": 2, "norms": 2},
        "catalogue": {"owners": 2, "norms": 2},
    }
    memberships = pd.read_parquet(root / "taxonomy/queries.parquet")
    assert normalize_peptide_sequence("YYYYYYY") not in set(memberships.norm)


@pytest.mark.parametrize("kind", ["fragment", "component_checker"])
def test_matching_frozen_source_bytes_allow_metadata_change(native_reporting, monkeypatch, kind):
    root, reference, _ = native_reporting
    configuration = taxonomy.evidence.FRAGMENT_CONFIGURATION
    before = runner.identity(configuration)
    source_record = (
        runner.read_json(configuration)["source"]
        if kind == "fragment"
        else runner.read_json(reference)["catalogue_binding"]["component_checker"]
    )
    source = Path(source_record["path"])
    stat = source.stat()
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    monkeypatch.setattr(taxonomy.pooled, "_physical_cpus", lambda workers: [min(os.sched_getaffinity(0))])
    monkeypatch.setattr(taxonomy.pooled, "_annotate_all", _fixture_annotations)
    taxonomy.prepare(root, reference_preparation=reference, workers=1)
    inputs = runner.read_json(root / "taxonomy/INPUTS.json")
    prepared = runner.read_json(root / "taxonomy/preparation/PREPARATION.json")
    bound_source = (
        inputs["search_settings"]["annotation"]["fragment_configuration_source"]
        if kind == "fragment"
        else prepared["catalogue_binding"]["component_checker"]
    )
    assert bound_source == runner.identity(source)
    assert runner.identity(configuration) == before


@pytest.mark.parametrize("kind", ["fragment", "component_checker"])
def test_changed_frozen_source_bytes_reject_the_profile(native_reporting, monkeypatch, kind):
    root, reference, _ = native_reporting
    source_record = (
        runner.read_json(taxonomy.evidence.FRAGMENT_CONFIGURATION)["source"]
        if kind == "fragment"
        else runner.read_json(reference)["catalogue_binding"]["component_checker"]
    )
    source = Path(source_record["path"])
    source.write_text("changed_fragment_definition = True\n")
    monkeypatch.setattr(taxonomy.pooled, "_physical_cpus", lambda workers: [min(os.sched_getaffinity(0))])
    with pytest.raises(ValueError, match="source bytes changed"):
        taxonomy.prepare(root, reference_preparation=reference, workers=1)
    assert not (root / "taxonomy/preparation/PREPARATION.json").exists()


@pytest.mark.parametrize("damage", ["unresolved", "substring_attribution", "duplicate", "normalization"])
def test_invalid_primary_or_observation_identity_cannot_reach_preparation(native_reporting, monkeypatch, damage):
    root, reference, observations = native_reporting
    if damage == "unresolved":
        observations[0]["primary_unresolved_assignment"] = True
    elif damage == "substring_attribution":
        observations[0]["primary_appended_assignment"] = False
        observations[0]["primary_reference_assignment"] = True
    elif damage == "duplicate":
        observations.append(observations[0])
    else:
        observations[0]["normalized_sequence"] = "WRONG"
    _write_reporting(root, observations)
    monkeypatch.setattr(taxonomy.pooled, "_physical_cpus", lambda workers: [min(os.sched_getaffinity(0))])
    with pytest.raises(ValueError):
        taxonomy.prepare(root, reference_preparation=reference, workers=1)
    assert not (root / "taxonomy/preparation/PREPARATION.json").exists()
    assert not (root / "taxonomy/COMPLETE.json").exists()


def _cache(root: Path, tmp_path: Path) -> tuple[Path, Path]:
    current = runner.read_json(root / "taxonomy/preparation/PREPARATION.json")
    previous = tmp_path / "cached_preparation"
    previous.mkdir()
    database = previous / "mapping.sqlite"
    with closing(sqlite3.connect(database)) as db:
        db.execute(
            "CREATE TABLE queries(query_id INTEGER PRIMARY KEY,kind TEXT,value TEXT,searchable INTEGER,UNIQUE(kind,value))"
        )
        db.executemany(
            "INSERT INTO queries VALUES(?,?,?,?)", [(1, "sequence", "PEPTIDE", 1), (2, "bag", "PEPT[DEI]", 1)]
        )
        db.commit()
    counts = scanner.query_coverage(database)["counts"]
    runner.write_json(
        previous / "PREPARATION.json",
        {
            **current,
            "database": runner.identity(database),
            "query_counts": counts,
        },
    )
    cached_scan = tmp_path / "cached_scan"
    shared.scan(previous, cached_scan, workers=1, partitions=2, chunk_residues=64)
    return previous, cached_scan


def test_profile_is_partial_and_cached_delta_matches_full_native_scan(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    previous, cached_scan = _cache(root, tmp_path)
    profile = taxonomy.profile_queries(root, previous_preparation=previous, previous_scan=cached_scan, workers=1)
    assert profile["status"] == "profile_complete"
    assert profile["scientific_complete"] is False
    assert profile["coverage"]["cached_queries"] == 2
    assert profile["coverage"]["uncovered_queries"] > 0
    assert profile["resources"]["workers_observed"] == 1
    assert profile["resources"]["max_worker_private_kib"] > 0
    assert profile["timing"]["elapsed_seconds"] > 0
    assert profile["partitions"]["uniref100"]["measured_partitions"] > 0
    assert profile["reference_content"] == runner.identity(root / "taxonomy/REFERENCE_CONTENT.json")
    assert runner.read_json(root / "taxonomy/profile/PROFILE.json") == profile
    assert not (root / "taxonomy/scan/SCAN.json").exists()
    assert not (root / "taxonomy/COMPLETE.json").exists()
    result = taxonomy.map_queries(root, previous_preparation=previous, previous_scan=cached_scan, workers=1)
    direct = shared.scan(root / "taxonomy/preparation", tmp_path / "direct", workers=1, partitions=2, chunk_residues=64)
    for reference in scanner.REFERENCES:

        def hits(manifest):
            return sorted(
                (row["query_id"], row["record_id"], row["header"])
                for shard in manifest["shards"]
                if shard["reference"] == reference
                for row in pq.read_table(shard["output"]["path"]).to_pylist()
            )

        assert hits(result) == hits(direct)
    assert result["complete"]
    assert result["queries_consumed"]


def test_profile_recovers_in_a_new_directory_without_changing_failed_outputs(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    previous, cached_scan = _cache(root, tmp_path)
    scan_path = cached_scan / "SCAN.json"
    original_scan = scan_path.read_bytes()
    scan_state = scan_path.stat()
    damaged = runner.read_json(scan_path)
    damaged["preparation"]["sha256"] = "0" * 64
    runner.write_json(scan_path, damaged)
    with pytest.raises(ValueError, match="Historical preparation identity differs"):
        taxonomy.profile_queries(root, previous_preparation=previous, previous_scan=cached_scan, workers=1)
    assert (root / "taxonomy/profile/profile.log").exists()
    assert not (root / "taxonomy/profile/PROFILE.json").exists()
    scan_path.write_bytes(original_scan)
    os.utime(scan_path, ns=(scan_state.st_atime_ns, scan_state.st_mtime_ns))
    originals = {path: runner.identity(path) for path in (root / "taxonomy").rglob("*") if path.is_file()}
    destination = root / "taxonomy_recovery/profile"
    result = CliRunner().invoke(
        taxonomy.app,
        [
            "profile",
            "--run-root",
            str(root),
            "--output",
            str(root / "taxonomy"),
            "--profile-output",
            str(destination),
            "--previous-preparation",
            str(previous),
            "--previous-scan",
            str(cached_scan),
            "--workers",
            "1",
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    profile = runner.read_json(destination / "PROFILE.json")
    assert profile["status"] == "profile_complete"
    assert profile["scientific_complete"] is False
    assert profile["preparation"] == originals[root / "taxonomy/preparation/PREPARATION.json"]
    assert profile["reference_content"] == runner.identity(destination / "REFERENCE_CONTENT.json")
    assert profile["coverage"]["cached_queries"] == 2
    assert profile["coverage"]["uncovered_queries"] > 0
    assert profile["resources"]["workers_observed"] == 1
    assert all(record["measured_partitions"] > 0 for record in profile["partitions"].values())
    for record in (
        profile["delta"]["database"],
        profile["coverage"]["route"],
        profile["execution"]["index"],
        profile["execution"]["result"],
    ):
        assert Path(record["path"]).is_relative_to(destination)
    assert {path: runner.identity(path) for path in originals} == originals
    assert {path for path in (root / "taxonomy").rglob("*") if path.is_file()} == set(originals)
    assert not (root / "taxonomy/REFERENCE_CONTENT.json").exists()
    assert not (root / "taxonomy/COMPLETE.json").exists()
    before = runner.identity(destination / "PROFILE.json")
    with pytest.raises(FileExistsError):
        taxonomy.profile_queries(
            root,
            previous_preparation=previous,
            previous_scan=cached_scan,
            profile_output=destination,
            workers=1,
        )
    assert runner.identity(destination / "PROFILE.json") == before


@pytest.mark.parametrize("location", ["outside", "run_root", "symlink"])
def test_profile_output_cannot_leave_the_prepared_run(prepared_taxonomy, tmp_path, location):
    root = prepared_taxonomy
    if location == "run_root":
        destination = root
    elif location == "symlink":
        link = root / "outside_link"
        link.symlink_to(tmp_path / "outside", target_is_directory=True)
        destination = link / "profile"
    else:
        destination = tmp_path / "outside/profile"
    with pytest.raises(ValueError, match="must be below its prepared run root"):
        taxonomy.profile_queries(
            root,
            previous_preparation=tmp_path / "unused",
            previous_scan=tmp_path / "unused",
            profile_output=destination,
            workers=1,
        )
    assert not (tmp_path / "outside").exists()
    assert not (root / "taxonomy/profile").exists()


def test_mutated_reference_or_cached_witness_is_rejected(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    previous, cached_scan = _cache(root, tmp_path)
    manifest = runner.read_json(cached_scan / "SCAN.json")
    Path(manifest["shards"][0]["output"]["path"]).write_bytes(b"invalid cached witness")
    with pytest.raises(ValueError):
        taxonomy.map_queries(root, previous_preparation=previous, previous_scan=cached_scan, workers=1)
    assert not (root / "taxonomy/scan/SCAN.json").exists()


def test_reference_content_receipt_rejects_same_size_and_mtime_mutation(prepared_taxonomy):
    root = prepared_taxonomy
    prepared = runner.read_json(root / "taxonomy/preparation/PREPARATION.json")
    receipt = taxonomy._reference_content(prepared, root / "taxonomy")
    source = Path(prepared["references"]["uniref100"]["path"])
    state = source.stat()
    source.write_text(source.read_text().replace("PEPTIDE", "AAAAAAA"))
    os.utime(source, ns=(state.st_atime_ns, state.st_mtime_ns))
    with pytest.raises(ValueError, match="changed after content validation"):
        taxonomy._reference_content(prepared, root / "taxonomy")
    assert runner.identity(receipt["path"]) == receipt
    assert not (root / "taxonomy/COMPLETE.json").exists()


def _food_catalogue(tmp_path: Path) -> Path:
    food = tmp_path / "food"
    food.mkdir()
    selection = food / "selection.csv"
    selection.write_text(
        "species_taxid,food_name,food_group,evidence_term\n11,food-11,plant,FOODON_1\n12,food-12,animal,FOODON_2\n"
    )
    catalogue = food / "catalogue.csv"
    catalogue.write_text(
        "species_taxid,food_name,food_group,evidence_term,species\n11,food-11,plant,FOODON_1,species-11\n12,food-12,animal,FOODON_2,species-12\n"
    )
    ontology = food / "foodon.owl"
    ontology.write_text("frozen reviewed ontology\n")
    manifest = food / "FOOD_CATALOGUE.json"
    runner.write_json(
        manifest,
        {
            "schema": "figure5_food_catalogue/v1",
            "sources": [{"identity": _identity_bytes(ontology)}],
            "inputs": {"reviewed_selection": _identity_bytes(selection)},
            "outputs": {"food_catalogue.csv": _identity_bytes(catalogue)},
        },
    )
    return manifest


def test_complete_reduction_keeps_invalid_taxonomy_and_refreshes_frozen_food_counts(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    shared.scan(root / "taxonomy/preparation", root / "taxonomy/scan", workers=1, partitions=2, chunk_residues=64)
    food_catalogue = _food_catalogue(tmp_path)
    before = runner.identity(food_catalogue)
    completed = taxonomy.reduce(
        root, scratch_root=tmp_path / "scratch", threads=1, memory_gb=1, food_catalogue=food_catalogue
    )
    lca = pd.read_parquet(completed["outputs"]["peptide_lca"]["path"]).set_index("norm")
    shared_norm = normalize_peptide_sequence("PEPTIDE")
    assert lca.loc[shared_norm, "appended"]
    assert lca.loc[shared_norm, "catalogue"]
    assert not lca.loc[shared_norm, "catalogue_only"]
    invalid = lca.loc[normalize_peptide_sequence("ACDEFGK")]
    assert invalid["status"] == "incomplete_taxonomy"
    assert invalid["invalid_taxid_count"] > 0
    assert pd.isna(invalid["all_hit_lca"])
    assert pd.isna(invalid["species"])
    counts = pd.read_csv(completed["outputs"]["food_counts"]["path"]).set_index("species_taxid")
    assert counts.loc[11, ["catalogue_peptides", "appended_peptides", "total_peptides"]].tolist() == [0, 1, 1]
    assert runner.identity(food_catalogue) == before
    assert not list((tmp_path / "scratch").iterdir())
    assert completed["inputs"]["native_results"] == runner.identity(root / "reporting/pooled/COMPLETE.json")


def test_partial_scan_cannot_publish_scientific_complete(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    shared.scan(
        root / "taxonomy/preparation",
        root / "taxonomy/scan",
        workers=1,
        partitions=2,
        chunk_residues=8,
        selected_partitions=[0],
    )
    with pytest.raises(ValueError, match="probes cannot be reduced"):
        taxonomy.reduce(
            root, scratch_root=tmp_path / "scratch", threads=1, memory_gb=1, food_catalogue=_food_catalogue(tmp_path)
        )
    assert not (root / "taxonomy/COMPLETE.json").exists()


def test_source_result_mutation_is_rejected_before_mapping(prepared_taxonomy, tmp_path):
    root = prepared_taxonomy
    observations = root / "reporting/pooled/pooled_observations.parquet"
    shutil.copyfile(root / "reporting/pooled/pooled_cohort.parquet", observations)
    with pytest.raises(ValueError):
        taxonomy.map_queries(
            root, previous_preparation=tmp_path / "unused", previous_scan=tmp_path / "unused", workers=1
        )
    assert not (root / "taxonomy/scan").exists()
