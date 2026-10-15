"""Owned cohort joins preserve chemical placements and physical witnesses."""

import json
from contextlib import closing
from dataclasses import asdict, replace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from alphabase.constants.atom import MASS_PROTON

from experiments.metaproteomics_explorations import file_relations, reference_files
from experiments.metaproteomics_explorations import reinjection_catalog as catalog
from experiments.metaproteomics_explorations import reinjection_cohort as cohort
from experiments.metaproteomics_explorations import reinjection_screen as screen


def _owner(sequence, mods, sites, settings, *, charge=5, isotope=0, ordinal=0, terminal=True):
    mods, sites, mass = screen._chemistry(sequence, mods, sites, settings, protein_nterm=terminal)
    flat = screen._flat_fragments(sequence, mods, sites, charge)
    peaks = np.unique(flat.loc[flat["charge"] == min(charge, 2), "mz"].to_numpy())
    return screen.ScreenObservation(
        str(ordinal),
        "A",
        "run",
        ordinal,
        sequence,
        mods,
        sites,
        mass / charge + MASS_PROTON + isotope * screen.atom.MASS_ISOTOPE / charge,
        charge,
        peaks,
        np.ones(len(peaks)),
        protein_nterm=terminal,
    )


def _scientific(result):
    result = dict(result)
    computational = {"forms_examined", "forms_compatible_precursor", "forms_compatible_nominal", "graph_states"}
    for key in ("coverage", "package_coverage"):
        result[key] = {name: value for name, value in result[key].items() if name not in computational}
    return result


@pytest.fixture
def reference(tmp_path, native_digest):
    settings = replace(screen.ScreenSettings(), min_length=3, min_mass=200.0, max_charge=1)
    parts = []
    for shard, text in enumerate(
        (
            ">terminal\nMACMMPEPTIDEK\n>internal\nPEPTIDERACMMPEPTIDEKACMMPEPTIDEK\n"
            ">selenocysteine\nNUPEPTIDEK\n>barrier\nPEPTDUEK\n",
            ">duplicate\nMACMMPEPTIDEK\n>other\nPEPTLDEK\n>pyrrolysine\nPOEPTIDEK\n",
        )
    ):
        fasta = tmp_path / f"{shard}.fasta"
        fasta.write_text(text)
        source = tmp_path / f"{shard}.json"
        metadata = screen.build_reference_index([fasta], source, settings, native_digest=native_digest(settings))
        destination = tmp_path / f"catalog-{shard}.index.json"
        report_path = tmp_path / f"catalog-{shard}.json"
        binding = {
            "shard": shard,
            "index": screen._file_identity(source),
            "metadata": metadata,
            "physical_state": dict(
                zip(("inode", "size", "mtime_ns", "ctime_ns"), screen._index_file_state(source)[1:], strict=True)
            ),
        }
        binding_path = tmp_path / f"binding-{shard}.json"
        binding_path.write_text(json.dumps(binding))
        catalog.build_catalog(binding_path, destination, report_path)
        parts.append(binding | catalog.validate_catalog(source, report_path))
    metadata = {
        "status": "complete",
        "settings": asdict(settings),
        "partitions": parts,
        "native_digest": parts[0]["metadata"]["native_digest"],
        **{field: sum(part["metadata"][field] for part in parts) for field in ("proteins", "occurrences")},
    }
    path = tmp_path / "composite.json"
    path.write_text(json.dumps(metadata))
    return path, settings


def test_global_join_matches_full_chemistry_all_owners_and_occurrences(reference):
    path, settings = reference
    owners = [
        _owner("ACMMPEPTIDEK", "", "", settings, ordinal=0),
        _owner("ACMMPEPTIDEK", screen.ACETYL + ";" + screen.OXIDATION, "0;3", settings, isotope=3, ordinal=1),
        _owner("ACMMPEPTIDEK", screen.OXIDATION, "4", settings, charge=1, ordinal=2),
    ]
    owners.insert(1, replace(owners[0], observation_id="invalid", peak_mz=np.array([-1.0]), peak_intensity=np.ones(1)))
    with screen.ReferenceIndex(path) as reader:
        expected = [reader.screen(owner, settings, full_chemistry=True) for owner in owners]
        actual, stats = cohort.screen_cohort(owners, reader, settings)
    assert [_scientific(result) for result in actual] == [_scientific(result) for result in expected]
    assert actual[1]["status"] == "invalid"
    assert all(actual[index]["status"] == "complete_hit" for index in (0, 2, 3))
    witnesses = actual[0]["witnesses"]
    assert {(row["reference_id"], row["start0"]) for row in witnesses} >= {
        ("0:terminal", 1),
        ("0:duplicate", 1),
        ("0:internal", 8),
        ("0:internal", 20),
    }
    assert {row["reference_id"] for row in actual[2]["witnesses"]} == {"0:terminal", "0:duplicate"}
    assert stats["partitions_exhausted"] == stats["reference_partitions"] == 2
    assert stats["domain_exhausted"] is True


def test_missing_catalog_never_becomes_complete_negative(reference):
    path, settings = reference
    owner = _owner("ACMMPEPTIDEK", "", "", settings)
    with screen.ReferenceIndex(path) as reader:
        del reader.metadata["partitions"][1]["catalog"]
        with pytest.raises(ValueError, match="coverage is partial"):
            cohort.screen_cohort([owner], reader, settings)


def test_interrupted_partition_preserves_hits_but_not_absence(reference, monkeypatch):
    path, settings = reference
    owner = _owner("ACMMPEPTIDEK", "", "", settings)
    original = cohort._catalog_batches
    calls = 0

    def interrupted(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("unreadable next domain")
        yield from original(*args)

    monkeypatch.setattr(cohort, "_catalog_batches", interrupted)
    with screen.ReferenceIndex(path) as reader:
        results, stats = cohort.screen_cohort([owner], reader, settings)
    result = results[0]
    assert result["status"] == result["package_status"] == "incomplete"
    assert result["chemical_domain_exhausted"] is False
    assert result["coverage"]["domain_exhausted"] is False
    assert {(row["reference_id"], row["start0"]) for row in result["witnesses"]} == {
        ("0:terminal", 1),
        ("0:internal", 8),
        ("0:internal", 20),
    }
    assert stats["partitions_exhausted"] == 1


def test_shifted_windows_preserve_inclusive_rounding_and_all_modification_sites(reference):
    path, settings = reference
    with screen.ReferenceIndex(path) as reader:
        forms = []
        for db in reader.partitions:
            rows = [
                (sequence, reference_id, start, terminal)
                for _, peptide_id, sequence, _ in db.mass_rows(-float("inf"), float("inf"))
                for reference_id, start, _, terminal in db.occurrences(peptide_id)
            ]
            for sequence, reference_id, start, terminal in rows:
                forms.extend(
                    screen.enumerate_reference_forms(
                        reference_id, sequence, start0=start, protein_nterm=bool(terminal), settings=settings
                    )
                )
        owners = []
        for ordinal, form in enumerate(
            form for form in forms if form.sequence == "ACMMPEPTIDEK" and form.reference_id == "0:terminal"
        ):
            owner = _owner(form.sequence, form.mods, form.mod_sites, settings, ordinal=ordinal, isotope=3)
            center = owner.precursor_mz / (1 + settings.precursor_ppm * 1e-6)
            owners.extend(
                replace(owner, observation_id=f"{ordinal}:{edge}", precursor_mz=float(edge))
                for edge in (np.nextafter(center, -np.inf), center, np.nextafter(center, np.inf))
            )
        expected = [reader.screen(owner, settings, full_chemistry=True) for owner in owners]
        actual, _ = cohort.screen_cohort(owners, reader, settings)
    assert [_scientific(result) for result in actual] == [_scientific(result) for result in expected]


def test_native_base_eligible_catalog_keeps_modified_mass_above_digest_ceiling(native_digest, tmp_path):
    sequence = "ACMMPEPTIDEK"
    settings = screen.ScreenSettings()
    base_mass = screen._chemistry(sequence, "", "", settings, protein_nterm=True)[2]
    settings = replace(settings, max_mass=base_mass - 1)
    definition = json.loads(native_digest(settings).read_text())
    assert screen.native_digest_eligible(sequence, settings, definition)
    mods, sites, mass = screen._chemistry(
        sequence, screen.ACETYL + ";" + screen.OXIDATION, "0;3", settings, protein_nterm=True
    )
    stats = {"base_union_windows": 0, "catalog_rows": 0, "enumerated_forms": 0}
    path = tmp_path / "mass.parquet"
    schema = pa.schema(
        [
            ("base_mass", pa.float64()),
            ("peptide_id", pa.int64()),
            ("sequence", pa.string()),
            ("protein_nterm", pa.bool_()),
        ]
    )
    pq.write_table(
        pa.Table.from_pylist(
            [{"base_mass": base_mass, "peptide_id": 1, "sequence": sequence, "protein_nterm": True}], schema=schema
        ),
        path,
    )
    lookup = file_relations.build_lookup(path, "base_mass", tmp_path / "lookup")
    with closing(reference_files.NumericFile(lookup)) as reader:
        rows = [row for batch in cohort._catalog_batches(reader, [(mass, mass)], settings, stats) for row in batch]
    assert mass > settings.max_mass
    assert (mass, 1, mods, sites, sequence, len(sequence), True) in rows
    assert {row[3] for row in rows} == {"0;2;3", "0;2;4"}


def test_extended_native_alphabet_keeps_chemistry_and_package_barriers_separate(reference):
    path, settings = reference
    owners = [
        _owner(sequence, "", "", settings, ordinal=index)
        for index, sequence in enumerate(("GGUPEPTIDEK", "PEPTUDEK", "POEPTIDEK"))
    ]
    # An owned y1 lysine ion permits the intended physical alternatives without
    # importing another spectrum's ions or requiring cross-barrier rewrites.
    owners = [
        replace(
            owner,
            peak_mz=np.array([screen._fragments(owner.sequence, owner.mods, owner.mod_sites, owner.charge)["y_z1"][0]]),
            peak_intensity=np.ones(1),
        )
        for owner in owners
    ]
    with screen.ReferenceIndex(path) as reader:
        expected = [reader.screen(owner, settings, full_chemistry=True) for owner in owners]
        actual, stats = cohort.screen_cohort(owners, reader, settings)
    assert [_scientific(result) for result in actual] == [_scientific(result) for result in expected]
    assert [result["status"] for result in actual] == ["complete_hit"] * 3
    assert [result["package_status"] for result in actual] == ["complete_hit", "complete_no_hit", "complete_hit"]
    assert [
        (result["witnesses"][0]["literal_sequence"], result["witnesses"][0]["package_reachable"]) for result in actual
    ] == [("NUPEPTIDEK", True), ("PEPTDUEK", False), ("POEPTIDEK", True)]
    assert stats["partitions_exhausted"] == 2
