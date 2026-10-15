"""Sharding must preserve the complete reference domain and occurrence ownership."""

import json
import os
import stat
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
from alphabase.constants.atom import MASS_PROTON

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import file_relations, reference_files
from experiments.metaproteomics_explorations import reinjection_fragment_index as fragment_index
from experiments.metaproteomics_explorations import reinjection_index as index
from experiments.metaproteomics_explorations import reinjection_screen as screen


@pytest.fixture(autouse=True)
def close_readers():
    yield
    index._close_indexes()


def fixture_index(tmp_path, shards, native_digest):
    reference = tmp_path / "reference.faa"
    reference.write_bytes(
        b">first description\nPEPTIDEK\n>second\nMPEPTIDEK\n>third\nPEPTLDEK\n>fourth\nPEPTIDEK\n>last\nPEPTIDEK\n"
    )
    root = tmp_path / "index"
    partition_dir = root / "partitioning"
    partition_dir.mkdir(parents=True)
    index.prepare_partitions(reference, partition_dir, shards)
    partition_manifest = partition_dir / "PARTITIONS.json"
    settings = screen.ScreenSettings()
    for shard in range(shards):
        destination = root / "partitions" / str(shard)
        destination.mkdir(parents=True)
        database = destination / "reference.json"
        coverage = index.build_partition(
            partition_manifest, shard, database, settings, native_digest=native_digest(settings)
        )
        value = {
            "binding": {
                "partitioning": dda._file_identity(partition_manifest),
                "settings": asdict(settings),
                "shard": shard,
            },
            "outputs": {"index": dda._file_identity(database)},
            "coverage": coverage,
        }
        (destination / "COMPLETE.json").write_text(json.dumps(value))
    path = index.merge_partitions(partition_manifest, root, settings)
    names, sites, mass = screen._chemistry("PEPTIDEK", "", "", settings, protein_nterm=True)
    fragments = screen._fragments("PEPTIDEK", names, sites)
    peaks = np.unique(np.concatenate(tuple(fragments.values())))
    observation = screen.ScreenObservation(
        "A:run:42",
        "A",
        "run",
        42,
        "PEPTIDEK",
        names,
        sites,
        mass / 2 + MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    return reference, path, observation, settings


@pytest.mark.parametrize("shards", [1, 2, 3, 7])
def test_all_occurrences_and_terminal_clipping_survive_partitioning(tmp_path, shards, native_digest):
    reference, path, observation, settings = fixture_index(tmp_path, shards, native_digest)
    serial = tmp_path / "serial.json"
    screen.build_reference_index([reference], serial, settings, native_digest=native_digest(settings))
    expected = screen.screen_index(observation, serial, settings)
    actual = index.screen_reference(observation, path, settings)
    assert actual["status"] == expected["status"] == "complete_hit"

    def normalize(witnesses):
        return sorted(json.dumps(witness, sort_keys=True) for witness in witnesses)

    assert normalize(actual["witnesses"]) == normalize(expected["witnesses"])
    assert {witness["reference_id"] for witness in actual["witnesses"]} == {
        "0:first",
        "0:second",
        "0:third",
        "0:fourth",
        "0:last",
    }
    assert actual["coverage"]["reference_occurrences"] == expected["coverage"]["reference_occurrences"]
    connections = tuple(index._opened(path).partitions)
    index.finalize_reference(path)
    for connection in connections:
        with pytest.raises(ValueError, match="closed"):
            list(connection.mass_rows(0, 10000))
    assert index.merge_partitions(path.parent / "partitioning" / "PARTITIONS.json", path.parent, settings) == path


def test_self_consistent_partial_manifest_cannot_report_reference_absence(tmp_path, native_digest):
    _, path, observation, settings = fixture_index(tmp_path, 2, native_digest)
    manifest = json.loads(path.read_text())
    manifest["partitions"] = manifest["partitions"][:1]
    for field in ("proteins", "occurrences"):
        manifest[field] = manifest["partitions"][0]["metadata"][field]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="do not cover"):
        index.screen_reference(observation, path, settings)


def test_modified_physical_partition_is_not_a_completed_negative(tmp_path, native_digest):
    _, path, observation, settings = fixture_index(tmp_path, 2, native_digest)
    index.screen_reference(observation, path, settings)
    database = path.parent / "partitions" / "1" / "reference.json"
    with database.open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError):
        index.finalize_reference(path)


def test_same_size_lookup_mutation_with_restored_mtime_cannot_open_complete_reader(tmp_path, native_digest):
    _, path, observation, settings = fixture_index(tmp_path, 1, native_digest)
    partition = json.loads(path.read_text())["partitions"][0]
    keys = Path(partition["metadata"]["files"]["mass_keys"]["path"])
    before = keys.stat()
    data = bytearray(keys.read_bytes())
    data[-1] ^= 1
    keys.write_bytes(data)
    os.utime(keys, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert keys.stat().st_size == before.st_size
    assert keys.stat().st_mtime_ns == before.st_mtime_ns
    with pytest.raises(ValueError, match="changed"):
        index.screen_reference(observation, path, settings)


def test_numeric_lookup_rejects_offsets_that_do_not_cover_actual_row_groups(tmp_path, native_digest):
    _, path, _, _ = fixture_index(tmp_path, 1, native_digest)
    lookup = json.loads(path.read_text())["partitions"][0]["metadata"]["lookups"]["mass"]
    lookup["row_group_offsets"][0] = 1
    with pytest.raises(ValueError, match="offsets"):
        reference_files.NumericFile(lookup)


def test_public_screen_cannot_return_complete_after_open_file_mutation(tmp_path, native_digest, monkeypatch):
    _, path, observation, settings = fixture_index(tmp_path, 1, native_digest)
    keys = Path(json.loads(path.read_text())["partitions"][0]["metadata"]["files"]["mass_keys"]["path"])
    actual_screen = screen.ReferenceIndex.screen

    def screen_then_mutate(reader, *args, **kwargs):
        result = actual_screen(reader, *args, **kwargs)
        assert result["status"] == "complete_hit"
        with keys.open("ab") as handle:
            handle.write(b"changed")
        return result

    monkeypatch.setattr(screen.ReferenceIndex, "screen", screen_then_mutate)
    result = screen.screen_index(observation, path, settings)
    assert result["status"] == "incomplete"
    assert result["witnesses"] == []
    assert not result["coverage"]["domain_exhausted"]


@pytest.fixture
def publication_reference(tmp_path):
    reference = tmp_path / "publication_reference.faa"
    reference.write_text(">reference\nMPEPTIDEK\n")
    return reference


def test_reference_source_change_during_key_publication_prevents_completion(
    publication_reference, tmp_path, monkeypatch, native_digest
):
    destination = tmp_path / "changed.json"
    actual_build = file_relations.build_lookup

    def build_then_mutate(*args, **kwargs):
        descriptor = actual_build(*args, **kwargs)
        with publication_reference.open("ab") as handle:
            handle.write(b"\n")
        return descriptor

    monkeypatch.setattr(file_relations, "build_lookup", build_then_mutate)
    with pytest.raises(ValueError, match="input changed during construction"):
        screen.build_reference_index([publication_reference], destination, native_digest=native_digest())
    assert not destination.exists()


def test_failed_durability_barrier_never_publishes_completed_index(
    publication_reference, tmp_path, monkeypatch, native_digest
):
    destination = tmp_path / "failed.json"

    def fail_sync(_descriptor):
        raise OSError("durability barrier unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(file_relations.os, "fsync", fail_sync)
        with pytest.raises(OSError):
            screen.build_reference_index([publication_reference], destination, native_digest=native_digest())
    assert not destination.exists()


def test_concurrent_publication_never_overwrites_another_index(
    publication_reference, tmp_path, monkeypatch, native_digest
):
    competitor = tmp_path / "competitor.json"
    screen.build_reference_index([publication_reference], competitor, native_digest=native_digest())
    expected = competitor.read_bytes()
    destination = tmp_path / "destination.json"
    real_sync = file_relations.os.fsync

    def publish_competitor(descriptor):
        real_sync(descriptor)
        destination.hardlink_to(competitor)

    with monkeypatch.context() as patch:
        patch.setattr(file_relations.os, "fsync", publish_competitor)
        with pytest.raises(FileExistsError):
            screen.build_reference_index([publication_reference], destination, native_digest=native_digest())
    assert destination.read_bytes() == expected


def test_index_byte_budget_failure_cannot_publish_reference_absence(publication_reference, tmp_path, native_digest):
    complete = screen.build_reference_index(
        [publication_reference], tmp_path / "complete.json", native_digest=native_digest()
    )
    destination = tmp_path / "over_budget.json"
    with pytest.raises(MemoryError):
        screen.build_reference_index(
            [publication_reference],
            destination,
            native_digest=native_digest(),
            max_index_bytes=min(record["size"] for record in complete["files"].values()),
        )
    assert not destination.exists()


@pytest.mark.parametrize("mutation", ["append", "replace"])
def test_immutable_reader_rejects_changes_before_result_publication(tmp_path, mutation, native_digest):
    _, path, observation, settings = fixture_index(tmp_path, 1, native_digest)
    database = path.parent / "partitions" / "0" / "reference.json"

    def mutate_open_index():
        with screen.ReferenceIndex(path) as reader:
            assert reader.screen(observation, settings)["status"] == "complete_hit"
            if mutation == "append":
                with database.open("ab") as handle:
                    handle.write(b"changed")
            else:
                replacement = database.with_name("replacement.json")
                replacement.write_bytes(database.read_bytes())
                replacement.replace(database)

    with pytest.raises(ValueError):
        mutate_open_index()


def test_reused_immutable_reader_keeps_precursors_and_fragments_owner_local(tmp_path, native_digest):
    _, path, first, settings = fixture_index(tmp_path, 1, native_digest)
    sequence = "GGGGGGGK"
    names, sites, mass = screen._chemistry(sequence, "", "", settings, protein_nterm=True)
    fragments = screen._fragments(sequence, names, sites)
    peaks = np.unique(np.concatenate(tuple(fragments.values())))
    second = replace(
        first,
        observation_id="A:run:43",
        scan=43,
        sequence=sequence,
        mods=names,
        mod_sites=sites,
        precursor_mz=mass / 2 + MASS_PROTON,
        peak_mz=peaks,
        peak_intensity=np.ones(len(peaks)),
    )
    with screen.ReferenceIndex(path) as reader:
        matched = reader.screen(first, settings)
        absent = reader.screen(second, settings)
    assert matched["status"] == "complete_hit"
    assert absent["status"] == "complete_no_hit"
    assert absent["witnesses"] == []
    assert absent["observation_id"] == second.observation_id


@pytest.fixture
def occurrence_prefilter_index(tmp_path, native_digest):
    reference = tmp_path / "occurrences.faa"
    reference.write_text(">terminal\nPEPCIDEK\n>clipped\nMPEPCIDEK\n>internal\nAAAAAKPEPCIDEK\n>duplicate\nPEPCIDEK\n")
    destination = tmp_path / "occurrences.json"
    settings = screen.ScreenSettings()
    screen.build_reference_index([reference], destination, settings, native_digest=native_digest(settings))
    return destination, settings


@pytest.mark.parametrize("acetyl", [False, True])
@pytest.mark.parametrize("cached", [False, True])
def test_fragment_prefilter_preserves_fixed_chemistry_and_all_allowed_occurrences(
    occurrence_prefilter_index,
    acetyl,
    cached,
):
    path, settings = occurrence_prefilter_index
    sequence = "PEPCIDEK"
    mods, sites, mass = screen._chemistry(
        sequence,
        screen.ACETYL if acetyl else "",
        "0" if acetyl else "",
        settings,
        protein_nterm=True,
    )
    peaks = np.unique(np.concatenate(tuple(screen._fragments(sequence, mods, sites).values())))
    observation = screen.ScreenObservation(
        "owned:1",
        "A",
        "run",
        1,
        sequence,
        mods,
        sites,
        mass / 2 + MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    constraints = screen._constraints(observation, mods, sites, settings)
    fragment_indexes = None
    if cached:
        fragment_path = path.with_name("fragments.json")
        fragment_index.build_fragment_index(path, fragment_path, settings)
        fragment_indexes = {
            str(path.resolve()): dda._file_identity(fragment_path)
            | {
                "physical_state": index._physical_state(fragment_path),
            }
        }
    with screen.ReferenceIndex(path, fragment_indexes=fragment_indexes) as reader:
        all_forms = list(reader.forms(observation, settings))
        actual = list(reader.forms(observation, settings, fragment_constraints=constraints))
    expected = []
    for form in all_forms:
        canonical_mods, canonical_sites, _ = screen._chemistry(
            form.sequence,
            form.mods,
            form.mod_sites,
            settings,
            protein_nterm=form.protein_nterm,
        )
        if (
            screen._fragment_differences(
                constraints,
                form.sequence,
                canonical_mods,
                canonical_sites,
                observation.charge,
                settings.fragment_ppm,
            )
            is not None
        ):
            expected.append(form)
    assert actual == expected
    positions = {("0:terminal", 0), ("0:clipped", 1), ("0:duplicate", 0)}
    if not acetyl:
        positions.add(("0:internal", 6))
    assert {(form.reference_id, form.start0) for form in actual} == positions


def test_fragment_prefilter_does_not_borrow_equal_mass_owners(occurrence_prefilter_index):
    path, settings = occurrence_prefilter_index
    sequence = "PEPCIEDK"
    mods, sites, mass = screen._chemistry(sequence, "", "", settings, protein_nterm=True)
    peaks = np.unique(np.concatenate(tuple(screen._fragments(sequence, mods, sites).values())))
    observation = screen.ScreenObservation(
        "owned:2",
        "A",
        "run",
        2,
        sequence,
        mods,
        sites,
        mass / 2 + MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    constraints = screen._constraints(observation, mods, sites, settings)
    with screen.ReferenceIndex(path) as reader:
        precursor_forms = list(reader.forms(observation, settings))
        actual = list(reader.forms(observation, settings, fragment_constraints=constraints))
    assert {form.sequence for form in precursor_forms} == {"PEPCIDEK"}
    assert actual == []


def test_expired_index_prefilter_cannot_certify_absence(tmp_path, native_digest):
    _, path, observation, settings = fixture_index(tmp_path, 1, native_digest)
    with screen.ReferenceIndex(path) as reader:
        result = reader.screen(observation, settings, deadline=float("-inf"))
    assert result["status"] == "incomplete"
    assert result["coverage"]["domain_exhausted"] is False


@pytest.fixture(
    params=[
        ("SAAAAAAK", screen.ACETYL, "0", True, "EAAAAAAK", "", ""),
        ("M" + "A" * 24 + "K", screen.OXIDATION, "1", False, "F" + "A" * 24 + "K", "", ""),
        ("F" + "A" * 24 + "K", "", "", False, "M" + "A" * 24 + "K", screen.OXIDATION, "1"),
    ],
    ids=["acetyl_source", "oxidized_source", "oxidized_reference"],
)
def chemical_bridge(request):
    sequence, mods, sites, terminal, target, target_mods, target_sites = request.param
    settings = screen.ScreenSettings()
    source = screen.ReferenceForm("source", sequence, mods, sites, protein_nterm=terminal)
    fragments = screen._fragments(sequence, mods, sites)
    peaks = np.unique(np.concatenate(tuple(fragments.values()))) if terminal else np.asarray([min(fragments["y_z1"])])
    observation = screen.ScreenObservation(
        "bridge:1",
        "A",
        "run",
        1,
        sequence,
        mods,
        sites,
        screen.form_neutral_mass(source) / 2 + MASS_PROTON,
        2,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=terminal,
    )
    forms = list(screen.enumerate_reference_forms("target", target, protein_nterm=True))
    return observation, forms, settings, (target, target_mods, target_sites)


def test_full_chemistry_preserves_bridges_outside_backbone_rewrites(chemical_bridge):
    observation, forms, settings, expected = chemical_bridge
    result = screen.screen_complete_pairwise(observation, forms, settings)
    assert result["status"] == "complete_hit"
    assert result["package_status"] == "complete_no_hit"
    assert result["package_witnesses"] == []
    assert result["coverage"]["domain_exhausted"] is True
    assert [(hit["literal_sequence"], hit["mods"], hit["mod_sites"]) for hit in result["witnesses"]] == [expected]
    assert all(hit["package_reachable"] is False for hit in result["witnesses"])


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("charge", [2, 5])
def test_index_full_chemistry_matches_direct_occurrence_witnesses(
    chemical_bridge, tmp_path, cached, charge, native_digest
):
    observation, forms, settings, expected = chemical_bridge
    mass = screen._chemistry(
        observation.sequence, observation.mods, observation.mod_sites, settings, protein_nterm=observation.protein_nterm
    )[2]
    observation = replace(observation, charge=charge, precursor_mz=mass / charge + MASS_PROTON)
    reference = tmp_path / "chemical.faa"
    reference.write_text(f">target\n{expected[0]}\n")
    database = tmp_path / "chemical.json"
    screen.build_reference_index([reference], database, settings, native_digest=native_digest(settings))
    direct = screen.screen_complete_pairwise(
        observation,
        [replace(form, reference_id="0:target") for form in forms],
        settings,
    )
    fragments = None
    if cached:
        fragment_path = tmp_path / "fragments.json"
        fragment_index.build_fragment_index(database, fragment_path, settings)
        fragments = {
            str(database.resolve()): dda._file_identity(fragment_path)
            | {
                "physical_state": index._physical_state(fragment_path),
            }
        }
    with screen.ReferenceIndex(database, fragment_indexes=fragments) as reader:
        actual = reader.screen(observation, settings, full_chemistry=True)
    assert actual["status"] == direct["status"] == "complete_hit"
    assert actual["witnesses"] == direct["witnesses"]
    assert actual["package_status"] == direct["package_status"] == "complete_no_hit"


@pytest.mark.parametrize("barrier", ["directory_sync", "private_cleanup"])
def test_post_link_failure_removes_only_owned_publication(
    publication_reference, tmp_path, monkeypatch, barrier, native_digest
):
    destination = tmp_path / "uncommitted.json"
    real_sync = file_relations.os.fsync

    def sync(descriptor):
        if stat.S_ISDIR(file_relations.os.fstat(descriptor).st_mode):
            raise OSError("directory durability unavailable")
        real_sync(descriptor)

    real_cleanup = reference_files.tempfile.TemporaryDirectory.cleanup

    def fail_cleanup(temporary):
        real_cleanup(temporary)
        if Path(temporary.name).name.startswith("metaproteomics-reference-"):
            raise OSError("private cleanup unavailable")

    with monkeypatch.context() as patch:
        if barrier == "directory_sync":
            patch.setattr(file_relations.os, "fsync", sync)
        else:
            patch.setattr(reference_files.tempfile.TemporaryDirectory, "cleanup", fail_cleanup)
        with pytest.raises(OSError):
            screen.build_reference_index([publication_reference], destination, native_digest=native_digest())
    assert not destination.exists()


def test_partial_fragment_cache_cannot_cover_a_composite_reference(tmp_path, native_digest):
    _, path, _, settings = fixture_index(tmp_path, 2, native_digest)
    source = path.parent / "partitions/0/reference.json"
    fragment_path = tmp_path / "fragments.json"
    fragment_index.build_fragment_index(source, fragment_path, settings)
    descriptor = dda._file_identity(fragment_path) | {"physical_state": index._physical_state(fragment_path)}
    with (
        pytest.raises(ValueError),
        screen.ReferenceIndex(path, fragment_indexes={str(source.resolve()): descriptor}),
    ):
        pytest.fail("Partial fragment cache was accepted as complete reference coverage")
