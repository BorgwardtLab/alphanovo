"""Cache derivation preserves all chemical forms, native ions and source routes."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from alphabase.constants.atom import MASS_PROTON

from experiments.metaproteomics_explorations import reference_files
from experiments.metaproteomics_explorations import reinjection_fragment_index as cache
from experiments.metaproteomics_explorations import reinjection_screen as screen


@pytest.fixture
def reference_cache(tmp_path, native_digest):
    fasta = tmp_path / "reference.fasta"
    fasta.write_text(
        ">nterm\nMACMMPEPTIDEK\n>internal\nPEPTIDERACMMPEPTIDEK\n>duplicate\nMACMMPEPTIDEK\n>short\nMACK\n"
    )
    settings = replace(screen.ScreenSettings(), min_length=3, min_mass=200.0)
    source, destination = tmp_path / "source.json", tmp_path / "fragments.json"
    screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    before = screen._file_identity(source)
    metadata = cache.build_fragment_index(source, destination, settings, batch_size=7)
    assert screen._file_identity(source) == before
    return source, destination, settings, metadata


def test_every_form_placement_occurrence_and_native_charge_ion_survives(reference_cache):
    source, destination, settings, metadata = reference_cache
    expected, observed = set(), set()
    with closing(reference_files.ReferenceFile(source)) as reader:
        occurrences = [
            (peptide_id, sequence, reference_id, start, stop, terminal)
            for _, peptide_id, sequence, _ in reader.mass_rows(-float("inf"), float("inf"))
            for reference_id, start, stop, terminal in reader.occurrences(peptide_id)
        ]
    for peptide_id, sequence, reference_id, start, stop, nterm in occurrences:
        for form in screen.enumerate_reference_forms(
            reference_id, sequence, start0=start, protein_nterm=bool(nterm), settings=settings
        ):
            mods, sites, mass = screen._chemistry(
                sequence, form.mods, form.mod_sites, settings, protein_nterm=bool(nterm)
            )
            expected.add((peptide_id, mods, sites, mass, reference_id, start, stop, nterm))
    rows = [
        tuple(row[name] for name in cache.FORM_SCHEMA.names)
        for row in pq.read_table(metadata["files"]["rows"]["path"]).to_pylist()
    ]
    for mass, peptide_id, mods, sites, sequence, n_aa, acetyl, blob in rows:
        for pid, _seq, ref, start, stop, nterm in occurrences:
            if peptide_id == pid and (not acetyl or nterm):
                observed.add((pid, mods, sites, mass, ref, start, stop, nterm))
        assert mass == screen._chemistry(sequence, mods, sites, settings, protein_nterm=bool(acetyl))[2]
        cached = cache.decode_fragments(blob, n_aa, metadata)
        for charge in range(1, 7):
            frame = pd.DataFrame(
                [{"sequence": sequence, "mods": mods, "mod_sites": sites, "charge": charge, "n_aa": n_aa}]
            )
            direct = screen.create_fragment_mz_dataframe(frame, list(screen.FRAGMENT_TYPES)).to_numpy()
            assert np.array_equal(cached[direct != 0], direct[direct != 0])
            if charge >= 2:
                assert np.array_equal(cached, direct)
            else:
                assert np.all(direct[:, [1, 3]] == 0)
    assert observed == expected
    assert any(row[5] == 1 for row in observed)  # initiator-M clipping
    assert any(screen.ACETYL in row[1] for row in observed)
    assert any(row[1].count(screen.OXIDATION) == 3 for row in observed)
    assert any(screen.CAM_MODIFICATION in row[1] for row in observed)
    assert metadata["coverage"]["forms"] == len(rows)
    assert cache.fragment_index_metadata(destination) == metadata


@pytest.mark.parametrize("charge", [1, 2, 3, 4, 5, 6])
def test_mass_range_cannot_drop_inclusive_ppm_or_isotope_boundary(reference_cache, charge):
    _, _destination, settings, metadata = reference_cache
    with closing(reference_files.NumericFile(metadata["lookup"])) as reader:
        row = next(
            tuple(row[name] for name in cache.FORM_SCHEMA.names)
            for row in reader.rows_between(-float("inf"), float("inf"))
            if row["protein_nterm"]
        )
        mass, peptide_id, mods, sites, sequence, n_aa, _, blob = row
        cached = cache.decode_fragments(blob, n_aa, metadata)
        for isotope in range(settings.isotope_min, settings.isotope_max + 1):
            center = mass / charge + MASS_PROTON + isotope * screen.atom.MASS_ISOTOPE / charge
            for ppm_edge in [-settings.precursor_ppm, 0.0, settings.precursor_ppm]:
                mz = center / (1.0 + ppm_edge * 1e-6)
                for edge in [np.nextafter(mz, -np.inf), mz, np.nextafter(mz, np.inf)]:
                    owner = screen.ScreenObservation(
                        "owner",
                        "A",
                        "run",
                        1,
                        sequence,
                        mods,
                        sites,
                        float(edge),
                        charge,
                        np.array([]),
                        np.array([]),
                        protein_nterm=True,
                    )
                    physical = mass / charge + MASS_PROTON
                    if not any(low <= physical <= high for low, high in screen._precursor_bounds(owner, settings)):
                        continue
                    matches = [
                        record
                        for low, high in screen.precursor_neutral_windows(owner, settings)
                        for record in (
                            (row["peptide_id"], row["mods"], row["mod_sites"]) for row in reader.rows_between(low, high)
                        )
                    ]
                    assert (peptide_id, mods, sites) in matches
        # The inclusive scalar matcher and its native batch prefilter must agree at ppm edges.
        theoretical = float(cached[0, 0])
        for mz in [
            theoretical,
            theoretical * (1 - settings.fragment_ppm * 1e-6),
            theoretical * (1 + settings.fragment_ppm * 1e-6),
        ]:
            constraints = ((screen.FRAGMENT_TYPES[0], mz),)
            if (
                screen._fragment_differences(constraints, sequence, mods, sites, charge, settings.fragment_ppm)
                is not None
            ):
                obs, columns, offsets = screen._fragment_constraint_arrays(constraints)
                assert screen.compatible_fragment_rows(
                    cached, np.array([0]), np.array([n_aa - 1]), obs, columns, offsets, settings.fragment_ppm
                )[0]


def test_partial_or_over_budget_derivation_never_publishes(reference_cache, tmp_path):
    source, _, settings, _ = reference_cache
    destination = tmp_path / "failed.json"
    with pytest.raises(MemoryError):
        cache.build_fragment_index(source, destination, settings, max_index_bytes=1)
    assert not destination.exists()
    with pytest.raises(ValueError, match="settings mismatch"):
        cache.build_fragment_index(source, destination, replace(settings, max_variable_mods=0))
    assert not destination.exists()


def test_source_change_during_derivation_cannot_publish(reference_cache, tmp_path, monkeypatch):
    source, _, settings, _ = reference_cache
    destination = tmp_path / "changed.json"
    matrix = cache._package_matrix
    changed = False

    def mutate_after_first_batch(records, charge):
        nonlocal changed
        result = matrix(records, charge)
        if not changed:
            with source.open("ab") as handle:
                handle.write(b"changed")
            changed = True
        return result

    monkeypatch.setattr(cache, "_package_matrix", mutate_after_first_batch)
    with pytest.raises(ValueError, match="changed during derivation"):
        cache.build_fragment_index(source, destination, settings)
    assert not destination.exists()


def test_source_change_during_lookup_publication_cannot_publish(reference_cache, tmp_path, monkeypatch):
    source, _, settings, _ = reference_cache
    destination = tmp_path / "changed-at-publication.json"
    actual_lookup = reference_files.relations.build_lookup

    def build_then_mutate(*args, **kwargs):
        descriptor = actual_lookup(*args, **kwargs)
        with source.open("ab") as handle:
            handle.write(b"changed")
        return descriptor

    monkeypatch.setattr(reference_files.relations, "build_lookup", build_then_mutate)
    with pytest.raises(ValueError, match="changed during fragment publication"):
        cache.build_fragment_index(source, destination, settings)
    assert not destination.exists()


def test_fragment_lookup_cannot_redirect_to_unbound_keys(reference_cache, tmp_path):
    source, destination, _, metadata = reference_cache
    foreign = tmp_path / "foreign.npy"
    foreign.write_bytes(Path(metadata["files"]["keys"]["path"]).read_bytes())
    metadata["lookup"]["keys"] = str(foreign)
    destination.write_text(json.dumps(metadata))
    descriptor = reference_files.identity(destination)
    with (
        pytest.raises(ValueError, match="lookup does not belong"),
        screen.ReferenceIndex(source, fragment_indexes={str(source.resolve()): descriptor}),
    ):
        pytest.fail("Unbound fragment keys were accepted")


def test_concurrent_fragment_publication_preserves_winning_bundle(reference_cache, tmp_path, monkeypatch):
    source, _, settings, _ = reference_cache
    destination = tmp_path / "concurrent.json"
    actual_sort = cache.relations.external_sort
    winner = None

    def sort_then_publish(*args, **kwargs):
        nonlocal winner
        relation = actual_sort(*args, **kwargs)
        if winner is None:
            winner = {}
            winner.update(cache.build_fragment_index(source, destination, settings))
        return relation

    monkeypatch.setattr(cache.relations, "external_sort", sort_then_publish)
    with pytest.raises(FileExistsError):
        cache.build_fragment_index(source, destination, settings)
    assert json.loads(destination.read_text()) == winner
    assert all(reference_files.identity(Path(record["path"])) == record for record in winner["files"].values())


def test_cache_keeps_native_eligible_forms_above_modified_mass_ceiling(tmp_path, native_digest):
    sequence = "C" * 45
    settings = screen.ScreenSettings()
    fasta = tmp_path / "boundary.fasta"
    fasta.write_text(f">boundary\n{sequence}\n")
    source, destination = tmp_path / "source.json", tmp_path / "cache.json"
    screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    cache.build_fragment_index(source, destination, settings, batch_size=1)
    metadata = cache.fragment_index_metadata(destination)
    actual = {
        (row["neutral_mass"], row["sequence"], row["mods"], row["mod_sites"])
        for row in pq.read_table(metadata["files"]["rows"]["path"]).to_pylist()
    }
    expected = set()
    for form in screen.enumerate_reference_forms("boundary", sequence, protein_nterm=True, settings=settings):
        mods, sites, mass = screen._chemistry(sequence, form.mods, form.mod_sites, settings, protein_nterm=True)
        expected.add((mass, sequence, mods, sites))
    assert actual == expected
    assert all(row[0] > settings.max_mass for row in actual)


def test_native_charge_above_guessing_ceiling_keeps_doubly_charged_ions(tmp_path, native_digest):
    settings = replace(screen.ScreenSettings(), max_charge=1)
    fasta = tmp_path / "reference.fasta"
    fasta.write_text(">reference\nMACMMPEPTIDEK\n")
    source, destination = tmp_path / "source.json", tmp_path / "cache.json"
    screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    metadata = cache.build_fragment_index(source, destination, settings)
    state = screen._index_file_state(destination)
    descriptor = screen._file_identity(destination) | {
        "mtime_ns": state[3],
        "physical_state": dict(zip(("inode", "size", "mtime_ns", "ctime_ns"), state[1:], strict=True)),
    }
    sequence = "ACMMPEPTIDEK"
    mods, sites, mass = screen._chemistry(sequence, screen.ACETYL, "0", settings, protein_nterm=True)
    flat = screen._flat_fragments(sequence, mods, sites, 5)
    peaks = np.sort(flat.loc[flat["charge"] == 2, "mz"].to_numpy())
    observation = screen.ScreenObservation(
        "charge5",
        "A",
        "run",
        1,
        sequence,
        mods,
        sites,
        mass / 5 + MASS_PROTON,
        5,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=True,
    )
    with screen.ReferenceIndex(source) as direct:
        expected = direct.screen(observation, settings, full_chemistry=True)
    with screen.ReferenceIndex(source, fragment_indexes={str(source.resolve()): descriptor}) as cached:
        actual = cached.screen(observation, settings, full_chemistry=True)
    assert metadata["fragment_charge"] == 2
    assert actual["status"] == expected["status"] == "complete_hit"
    assert actual["witnesses"] == expected["witnesses"]
    assert actual["package_witnesses"] == expected["package_witnesses"]
