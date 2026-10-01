"""Cache derivation preserves all chemical forms, native ions and source routes."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from alphabase.constants.atom import MASS_PROTON

from experiments.metaproteomics_explorations import reinjection_fragment_index as cache
from experiments.metaproteomics_explorations import reinjection_screen as screen


@pytest.fixture
def reference_cache(tmp_path, native_digest):
    fasta = tmp_path / "reference.fasta"
    fasta.write_text(
        ">nterm\nMACMMPEPTIDEK\n>internal\nPEPTIDERACMMPEPTIDEK\n>duplicate\nMACMMPEPTIDEK\n>short\nMACK\n"
    )
    settings = replace(screen.ScreenSettings(), min_length=3, min_mass=200.0)
    source, destination = tmp_path / "source.sqlite", tmp_path / "fragments.sqlite"
    screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    before = screen._file_identity(source)
    metadata = cache.build_fragment_index(source, destination, settings, batch_size=7)
    assert screen._file_identity(source) == before
    return source, destination, settings, metadata


def test_every_form_placement_occurrence_and_native_charge_ion_survives(reference_cache):
    source, destination, settings, metadata = reference_cache
    expected, observed = set(), set()
    with closing(sqlite3.connect(source)) as db:
        occurrences = list(
            db.execute(
                "SELECT p.id,p.sequence,o.reference_id,o.start0,o.end0,o.protein_nterm "
                "FROM peptides p JOIN occurrences o ON p.id=o.peptide_id"
            )
        )
    for peptide_id, sequence, reference_id, start, stop, nterm in occurrences:
        for form in screen.enumerate_reference_forms(
            reference_id, sequence, start0=start, protein_nterm=bool(nterm), settings=settings
        ):
            mods, sites, mass = screen._chemistry(
                sequence, form.mods, form.mod_sites, settings, protein_nterm=bool(nterm)
            )
            expected.add((peptide_id, mods, sites, mass, reference_id, start, stop, nterm))
    with closing(sqlite3.connect(destination)) as db:
        rows = list(db.execute(f"SELECT {cache.FORM_COLUMNS} FROM forms"))  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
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
    _, destination, settings, metadata = reference_cache
    with closing(sqlite3.connect(destination)) as db:
        row = db.execute(f"SELECT {cache.FORM_COLUMNS} FROM forms WHERE protein_nterm=1 LIMIT 1").fetchone()  # noqa: S608 -- fixed SQL identifiers or escaped file paths; query values are bound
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
                        for record in db.execute(
                            "SELECT peptide_id,mods,mod_sites FROM forms WHERE neutral_mass BETWEEN ? AND ?",
                            (low, high),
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
    destination = tmp_path / "failed.sqlite"
    with pytest.raises(sqlite3.OperationalError):
        cache.build_fragment_index(source, destination, settings, max_index_bytes=32768)
    assert not destination.exists()
    with pytest.raises(ValueError, match="settings mismatch"):
        cache.build_fragment_index(source, destination, replace(settings, max_variable_mods=0))
    assert not destination.exists()


def test_source_change_during_derivation_cannot_publish(reference_cache, tmp_path, monkeypatch):
    source, _, settings, _ = reference_cache
    destination = tmp_path / "changed.sqlite"
    insert = cache._insert_batch

    def mutate_after_first_batch(db, records, frozen, prove):
        result = insert(db, records, frozen, prove=prove)
        with source.open("ab") as handle:
            handle.write(b"changed")
        return result

    monkeypatch.setattr(cache, "_insert_batch", mutate_after_first_batch)
    with pytest.raises(ValueError, match="changed during derivation"):
        cache.build_fragment_index(source, destination, settings)
    assert not destination.exists()


def test_cache_keeps_native_eligible_forms_above_modified_mass_ceiling(tmp_path, native_digest):
    sequence = "C" * 45
    settings = screen.ScreenSettings()
    fasta = tmp_path / "boundary.fasta"
    fasta.write_text(f">boundary\n{sequence}\n")
    source, destination = tmp_path / "source.sqlite", tmp_path / "cache.sqlite"
    screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
    cache.build_fragment_index(source, destination, settings, batch_size=1)
    with closing(sqlite3.connect(destination)) as db:
        actual = set(db.execute("SELECT neutral_mass,sequence,mods,mod_sites FROM forms"))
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
    source, destination = tmp_path / "source.sqlite", tmp_path / "cache.sqlite"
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
    with screen.ReferenceIndex(source, immutable=True) as direct:
        expected = direct.screen(observation, settings, full_chemistry=True)
    with screen.ReferenceIndex(source, immutable=True, fragment_indexes={str(source.resolve()): descriptor}) as cached:
        actual = cached.screen(observation, settings, full_chemistry=True)
    assert metadata["fragment_charge"] == 2
    assert actual["status"] == expected["status"] == "complete_hit"
    assert actual["witnesses"] == expected["witnesses"]
    assert actual["package_witnesses"] == expected["package_witnesses"]
