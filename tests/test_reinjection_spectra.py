"""Acquisition ownership failures must prevent complete negative screens."""

import os
from base64 import b64encode
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from pyteomics.auxiliary.utils import BinaryDataArrayTransformer

from experiments.metaproteomics_explorations import dda_verification as dda
from experiments.metaproteomics_explorations import reinjection_raw_cache as cache
from experiments.metaproteomics_explorations import reinjection_screen as screen
from experiments.metaproteomics_explorations import reinjection_spectra as spectra


def binary_record(values, dtype=np.float64):
    array = np.asarray(values, dtype=dtype)
    return BinaryDataArrayTransformer()._make_record(
        b64encode(array.tobytes()).decode("ascii"),
        "no compression",
        array.dtype,
    )


@pytest.fixture
def native_spectrum():
    return {
        "id": "controllerType=0 controllerNumber=1 scan=7",
        "ms level": 2,
        "scan start time": 1.0,
        "precursorList": {
            "precursor": [
                {
                    "selectedIonList": {"selectedIon": [{"selected ion m/z": 500.0, "charge state": 2}]},
                    "isolationWindow": {
                        "isolation window target m/z": 500.0,
                        "isolation window lower offset": 0.7,
                        "isolation window upper offset": 0.7,
                    },
                },
            ],
        },
        "m/z array": binary_record([100.0, 200.0]),
        "intensity array": binary_record([20.0, 0.0]),
    }


def test_duplicate_owner_after_last_requested_scan_prevents_completion(monkeypatch, native_spectrum):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum, native_spectrum]))
    stream = spectra.read_observations(Path("acquisition.mzML"), {7})
    next(stream)
    with pytest.raises(ValueError, match="Repeated native scan 7"):
        list(stream)


def test_absent_requested_scan_prevents_completion(monkeypatch, native_spectrum):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    with pytest.raises(ValueError, match=r"Missing 1 requested scans.*8"):
        list(spectra.read_observations(Path("acquisition.mzML"), {7, 8}))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ms level", 1, "not MS2"),
        ("m/z array", np.array([100.0, np.nan]), "Invalid raw spectrum"),
        ("intensity array", np.array([20.0, -1.0]), "Invalid raw spectrum"),
        ("intensity array", np.array([20.0]), "Invalid raw spectrum"),
    ],
)
def test_invalid_observation_cannot_become_no_hit(monkeypatch, native_spectrum, field, value, message):
    native_spectrum[field] = binary_record(value) if field.endswith(" array") else value
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    with pytest.raises(ValueError, match=message):
        list(spectra.read_observations(Path("acquisition.mzML"), {7}))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.dtype(">f4"), np.dtype(">f8")])
@pytest.mark.parametrize("global_binding", [False, True])
def test_cached_raw_evidence_preserves_order_dtype_zeros_and_reference_decision(
    monkeypatch, native_spectrum, tmp_path, dtype, global_binding
):
    settings = screen.ScreenSettings()
    names, sites, mass = screen._chemistry("PEPTIDEK", "", "", settings, protein_nterm=True)
    peaks = np.unique(np.concatenate(tuple(screen._fragments("PEPTIDEK", names, sites).values())))[::-1]
    intensity = np.ones(len(peaks), dtype=dtype)
    intensity[::3] = 0
    native_spectrum["m/z array"] = binary_record(peaks, dtype)
    native_spectrum["intensity array"] = binary_record(intensity, dtype)
    precursor = native_spectrum["precursorList"]["precursor"][0]
    precursor["selectedIonList"]["selectedIon"][0]["selected ion m/z"] = mass / 2 + screen.MASS_PROTON
    precursor["isolationWindow"]["isolation window target m/z"] = mass / 2 + screen.MASS_PROTON
    first = deepcopy(native_spectrum)
    first["id"] = "controllerType=0 controllerNumber=1 scan=9"
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([first, native_spectrum]))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    path = tmp_path / "raw.json"
    cache.build_cache(source, {7, 9}, path)
    original = list(spectra.read_observations(source, {7, 9}))
    identity = dda._file_identity(path)
    binding = cache.validate_cache_binding(path, identity) if global_binding else None
    cached = list(cache.read_cached(path, {7, 9}, expected=identity, validated_binding=binding))
    assert [row["scan"] for row in cached] == [9, 7]
    for old, new in zip(original, cached, strict=True):
        assert {key: old[key] for key in ("scan", "native_id", "ordinal", "precursor_mz", "charge")} == {
            key: new[key] for key in ("scan", "native_id", "ordinal", "precursor_mz", "charge")
        }
        for key in ("peak_mz", "peak_intensity"):
            assert old[key].dtype == new[key].dtype == np.dtype(dtype)
            assert old[key].tobytes() == new[key].tobytes()
        results = []
        for raw in (old, new):
            observation = screen.ScreenObservation(
                "A:run:7",
                "A",
                "run",
                raw["scan"],
                "PEPTIDEK",
                names,
                sites,
                raw["precursor_mz"],
                raw["charge"],
                raw["peak_mz"],
                raw["peak_intensity"],
                protein_nterm=True,
            )
            results.append(screen.screen_pairwise(observation, [screen.ReferenceForm("reference", "PEPTIDEK")]))
        assert results[0] == results[1]
        assert results[0]["status"] == "complete_hit"
    assert [row["scan"] for row in cache.read_cached(path, {7}, expected=dda._file_identity(path))] == [7]
    with pytest.raises(ValueError, match="scan 8 is absent"):
        list(cache.read_cached(path, {7, 8}, expected=dda._file_identity(path)))
    cache.validate_cache_unchanged(path)


@pytest.mark.parametrize("failure", ["late_duplicate", "missing_scan"])
def test_incomplete_raw_traversal_never_produces_a_reusable_cache(monkeypatch, native_spectrum, tmp_path, failure):
    rows = [native_spectrum, native_spectrum] if failure == "late_duplicate" else [native_spectrum]
    scans = {7} if failure == "late_duplicate" else {7, 8}
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext(rows))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    path = tmp_path / "raw.json"
    with pytest.raises(ValueError, match=r"Repeated|Missing"):
        cache.build_cache(source, scans, path)
    assert not path.exists()
    assert not list(tmp_path.glob("*.partial"))


@pytest.mark.parametrize("changed", ["cache", "source"])
def test_mutated_acquisition_or_cache_blocks_consumer_completion(monkeypatch, native_spectrum, tmp_path, changed):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    path = tmp_path / "raw.json"
    cache.build_cache(source, {7}, path)
    list(cache.read_cached(path, {7}, expected=dda._file_identity(path)))
    with (path if changed == "cache" else source).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="identity changed"):
        cache.validate_cache_unchanged(path)


@pytest.mark.parametrize("changed", ["cache", "source"])
def test_global_cache_binding_rejects_changes_before_worker_start(monkeypatch, native_spectrum, tmp_path, changed):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    path = tmp_path / "raw.json"
    cache.build_cache(source, {7}, path)
    identity = dda._file_identity(path)
    binding = cache.validate_cache_binding(path, identity)
    with (path if changed == "cache" else source).open("ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="identity changed"):
        list(cache.read_cached(path, {7}, expected=identity, validated_binding=binding))


def test_global_cache_binding_cannot_omit_acquisition_provenance(monkeypatch, native_spectrum, tmp_path):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    path = tmp_path / "raw.json"
    cache.build_cache(source, {7}, path)
    identity = dda._file_identity(path)
    binding = cache.validate_cache_binding(path, identity)
    binding["physical_states"] = [
        item for item in binding["physical_states"] if item["identity"] != binding["metadata"]["source"]
    ]
    with pytest.raises(ValueError, match="omits an acquisition"):
        list(cache.read_cached(path, {7}, expected=identity, validated_binding=binding))


@pytest.mark.parametrize("changed", ["source", "producer"])
@pytest.mark.parametrize("restored", [False, True])
def test_mutation_during_sidecar_publication_prevents_complete_cache(
    monkeypatch, native_spectrum, tmp_path, changed, restored
):
    monkeypatch.setattr(spectra.mzml, "MzML", lambda *args, **kwargs: nullcontext([native_spectrum]))
    source = tmp_path / "acquisition.mzML"
    source.write_bytes(b"provenance-bound parser fixture")
    producer = tmp_path / "producer.py"
    producer.write_text("original producer")
    monkeypatch.setattr(cache, "scientific_producer_paths", lambda: [str(producer)])
    path = tmp_path / "raw.json"
    target = source if changed == "source" else producer
    original_bytes = target.read_bytes()
    original_stat = target.stat()
    original_publish = cache.files._publish

    def mutate_after_publication(staged, destination, *, exclusive=False):
        original_publish(staged, destination, exclusive=exclusive)
        if destination.suffix == ".parquet":
            target.write_bytes(b"changed after traversal")
            if restored:
                target.write_bytes(original_bytes)
                os.utime(target, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

    monkeypatch.setattr(cache.files, "_publish", mutate_after_publication)
    with pytest.raises(ValueError, match="identity changed"):
        cache.build_cache(source, {7}, path)
    assert not path.exists()
    assert not list(tmp_path.glob("raw.*"))
