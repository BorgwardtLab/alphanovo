"""Offline tests for the Koina rescoring features.

Every Koina call is served by a fake client, so nothing here touches the
network. The spectral-angle cases are hand-computable, the retention-time case
plants a known linear mapping and checks it comes back, and the failure case
pins the contract that matters most operationally: an unreachable service
raises instead of quietly producing a column of nulls.
"""

import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event

import h5py
import numpy as np
import pandas as pd
import pytest

from kaleidoscope import koina_client
from kaleidoscope.koina_client import (
    DEFAULT_REQUEST_TIMEOUT_S,
    FragmentCache,
    KoinaClients,
    KoinaUnreachableError,
    _build_client,
    _predict_with_retry,
    _RetryPolicy,
    predict_indexed_rt,
)
from kaleidoscope.koina_features import (
    FEATURE_COLUMNS,
    IDENTITY_COLUMNS,
    KoinaSettings,
    ObservedRun,
    PsmSpectra,
    RetentionTimeCalibration,
    build_koina_features,
    calibrate_collision_energy,
    calibrate_retention_time,
    is_prosit_compatible,
    match_intensities,
    spectral_angle,
)


class FakeClient:
    """Records every request and replays canned answers."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.requests = []

    def predict(self, inputs):
        self.requests.append(inputs)
        return self.answers.pop(0)


class BrokenClient:
    """Every call fails, the way an unreachable Koina behaves."""

    def __init__(self):
        self.calls = 0

    def predict(self, inputs):
        self.calls += 1
        raise ConnectionError("connection refused")


def test_identical_spectra_give_angle_one():
    mz = np.array([100.0, 200.0, 300.0])
    intensity = np.array([1.0, 0.5, 0.25])
    assert spectral_angle(mz, intensity, mz, intensity) == pytest.approx(1.0)


def test_scaled_observed_spectrum_still_gives_angle_one():
    # Only the shape of the fragmentation pattern is compared, so multiplying
    # every observed peak by the same factor must not change the score.
    mz = np.array([100.0, 200.0, 300.0])
    predicted = np.array([1.0, 0.5, 0.25])
    assert spectral_angle(mz, predicted, mz, predicted * 1e6) == pytest.approx(1.0)


def test_disjoint_spectra_give_angle_zero():
    predicted_mz = np.array([100.0, 200.0])
    observed_mz = np.array([500.0, 600.0])
    angle = spectral_angle(
        predicted_mz,
        np.array([1.0, 1.0]),
        observed_mz,
        np.array([1.0, 1.0]),
    )
    assert angle == 0.0


def test_hand_computed_partial_match():
    # Predicted (1, 0) against observed (1, 1) restricted to the predicted ions
    # gives cosine 1/sqrt(2), so SA = 1 - 2 * (pi/4) / pi = 0.5.
    predicted_mz = np.array([100.0, 200.0])
    predicted_intensity = np.array([1.0, 1.0])
    observed_mz = np.array([100.0, 999.0])
    observed_intensity = np.array([7.0, 7.0])
    angle = spectral_angle(predicted_mz, predicted_intensity, observed_mz, observed_intensity)
    assert angle == pytest.approx(0.5)


def test_empty_prediction_is_missing_not_zero():
    angle = spectral_angle(np.array([]), np.array([]), np.array([100.0]), np.array([1.0]))
    assert np.isnan(angle)


def test_matching_honours_the_ppm_window_and_takes_the_tallest_peak():
    predicted_mz = np.array([1000.0])
    # +8 ppm and +15 ppm from 1000.0; only the first is inside a 10 ppm window.
    observed_mz = np.array([1000.008, 1000.015])
    observed_intensity = np.array([3.0, 99.0])
    inside = match_intensities(observed_mz, observed_intensity, predicted_mz, 10.0)
    assert inside == pytest.approx([3.0])
    both = match_intensities(observed_mz, observed_intensity, predicted_mz, 20.0)
    assert both == pytest.approx([99.0])


def test_retention_calibration_recovers_a_known_linear_map():
    indexed = np.linspace(-10.0, 90.0, 200)
    observed = 0.17 * indexed + 3.4
    calibration = calibrate_retention_time(indexed, observed)
    assert calibration.slope == pytest.approx(0.17)
    assert calibration.intercept == pytest.approx(3.4)
    assert calibration.apply(np.array([50.0])) == pytest.approx([0.17 * 50.0 + 3.4])
    assert calibration.residual_mad == pytest.approx(0.0, abs=1e-9)


def test_retention_calibration_rejects_planted_outliers():
    indexed = np.linspace(0.0, 100.0, 200)
    observed = 0.2 * indexed + 1.0
    observed[::20] += 40.0
    calibration = calibrate_retention_time(indexed, observed)
    assert calibration.slope == pytest.approx(0.2, abs=1e-6)
    assert calibration.intercept == pytest.approx(1.0, abs=1e-6)
    assert calibration.n_anchors == 190


def test_retention_calibration_refuses_too_few_anchors():
    with pytest.raises(ValueError, match="anchors"):
        calibrate_retention_time(np.arange(5.0), np.arange(5.0))


def test_unreachable_service_raises_instead_of_returning_nulls():
    client = BrokenClient()
    slept = []
    with pytest.raises(KoinaUnreachableError, match="connection refused"):
        _predict_with_retry(
            client,
            pd.DataFrame({"peptide_sequences": ["PEPTIDEK"]}),
            "unit test",
            retry=_RetryPolicy(attempts=3, base_delay=1.0, sleep=slept.append),
        )
    assert client.calls == 3
    assert slept == [1.0, 2.0]


def test_retry_succeeds_after_a_transient_failure():
    answer = pd.DataFrame({"irt": [1.0]})

    class FlakyClient:
        def __init__(self):
            self.calls = 0

        def predict(self, inputs):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("gateway timeout")
            return answer

    client = FlakyClient()
    got = _predict_with_retry(
        client,
        pd.DataFrame({"peptide_sequences": ["PEPTIDEK"]}),
        "unit test",
        retry=_RetryPolicy(sleep=lambda _: None),
    )
    assert got is answer
    assert client.calls == 2


def test_blocking_prediction_does_not_retry_an_abandoned_client():
    release = Event()

    class BlockingClient:
        def __init__(self):
            self.calls = 0

        def predict(self, _inputs):
            self.calls += 1
            release.wait()
            return pd.DataFrame({"irt": [1.0]})

    client = BlockingClient()
    started = time.monotonic()
    try:
        with pytest.raises(KoinaUnreachableError, match="deadline"):
            _predict_with_retry(
                client,
                pd.DataFrame({"peptide_sequences": ["PEPTIDEK"]}),
                "blocking request",
                retry=_RetryPolicy(
                    attempts=2,
                    base_delay=0.0,
                    request_timeout_s=0.02,
                    sleep=lambda _: None,
                ),
            )
    finally:
        release.set()
    assert time.monotonic() - started < 0.2
    assert client.calls == 1


def test_real_client_transport_receives_a_finite_deadline(monkeypatch):
    transports = []

    class FakeTransport:
        def __init__(self):
            self.timeouts = []

        def async_infer(self, *_args, **kwargs):
            self.timeouts.append(kwargs["client_timeout"])

    class FakeKoina:
        def __init__(self, *_args, **_kwargs):
            self.client = FakeTransport()
            transports.append(self.client)

        def predict(self, _inputs):
            self.client.async_infer(client_timeout=60_000.0)
            self.client.async_infer(client_timeout=30.0)
            return pd.DataFrame({"irt": [1.0]})

    monkeypatch.setattr(koina_client, "Koina", FakeKoina)
    client = _build_client("test-model")
    client.predict(pd.DataFrame({"peptide_sequences": ["PEPTIDEK"]}))

    assert transports[0].timeouts == [DEFAULT_REQUEST_TIMEOUT_S, 30.0]


def test_client_constructor_readiness_is_bounded(monkeypatch):
    release = Event()
    constructors = []

    class BlockingKoina:
        def __init__(self, *_args, **_kwargs):
            constructors.append(object())
            release.wait()

    monkeypatch.setattr(koina_client, "Koina", BlockingKoina)
    started = time.monotonic()
    try:
        with pytest.raises(KoinaUnreachableError, match=r"client setup.*deadline"):
            _build_client(
                "blocking-model",
                retry=_RetryPolicy(
                    attempts=2,
                    base_delay=0.0,
                    request_timeout_s=0.02,
                    sleep=lambda _: None,
                ),
            )
    finally:
        release.set()

    assert time.monotonic() - started < 0.2
    assert len(constructors) == 2


def test_a_dict_answer_is_refused_instead_of_being_reshaped():
    # koinapy hands back its raw {output: array} dict when df_output is off.
    # The long frame it builds instead has already dropped ions below
    # min_intensity, and the reported spectral angles were measured with them
    # dropped, so the dict form must fail loudly rather than be flattened here.
    client = FakeClient([{"irt": np.array([[1.0]])}])
    with pytest.raises(TypeError, match="long frame"):
        _predict_with_retry(client, pd.DataFrame({"peptide_sequences": ["PEPTIDEK"]}), "unit test")


def test_fragment_cache_splits_the_long_answer_and_reuses_it(tmp_path):
    # Koina stacks every ion of every peptide into one frame indexed by input
    # row, and marks impossible ions with a non-positive intensity.
    answer = pd.DataFrame(
        {
            "mz": [200.0, 100.0, 300.0, 400.0],
            "intensities": [0.5, 1.0, -1.0, 0.8],
        },
        index=[0, 0, 0, 1],
    )
    client = FakeClient([answer])
    cache = FragmentCache(tmp_path)
    keys = [("PEPTIDEK", 2), ("SAMPLERK", 3)]

    fragments, n_cached = cache.fetch(keys=keys, collision_energy=30.0, client=client)
    assert n_cached == 0
    assert fragments[("PEPTIDEK", 2)][0] == pytest.approx([100.0, 200.0])
    assert fragments[("PEPTIDEK", 2)][1] == pytest.approx([1.0, 0.5])
    assert fragments[("SAMPLERK", 3)][0] == pytest.approx([400.0])

    sent = client.requests[0]
    assert sent["peptide_sequences"].tolist() == ["PEPTIDEK", "SAMPLERK"]
    assert sent["collision_energies"].tolist() == [30.0, 30.0]

    # Flush commits only this instance's new keys. Reopening must read the
    # persisted rows without contacting Koina.
    cache.flush()
    reopened = FragmentCache(tmp_path)
    again, n_cached = reopened.fetch(keys=keys, collision_energy=30.0, client=FakeClient([]))
    assert n_cached == 2
    assert again[("PEPTIDEK", 2)][1] == pytest.approx([1.0, 0.5])


def test_concurrent_fragment_cache_writers_preserve_both_updates(tmp_path):
    first = FragmentCache(tmp_path)
    second = FragmentCache(tmp_path)
    first.fetch(
        keys=[("PEPTIDEK", 2)],
        collision_energy=30.0,
        client=FakeClient([pd.DataFrame({"mz": [100.0], "intensities": [1.0]}, index=[0])]),
    )
    second.fetch(
        keys=[("SAMPLERK", 3)],
        collision_energy=30.0,
        client=FakeClient([pd.DataFrame({"mz": [200.0], "intensities": [0.5]}, index=[0])]),
    )

    with ThreadPoolExecutor(max_workers=2) as executor:
        writes = [executor.submit(first.flush), executor.submit(second.flush)]
        for write in writes:
            write.result()

    reopened = FragmentCache(tmp_path)
    fragments, n_cached = reopened.fetch(
        keys=[("PEPTIDEK", 2), ("SAMPLERK", 3)],
        collision_energy=30.0,
        client=FakeClient([]),
    )
    assert n_cached == 2
    assert fragments[("PEPTIDEK", 2)][0] == pytest.approx([100.0])
    assert fragments[("SAMPLERK", 3)][0] == pytest.approx([200.0])


def test_fragment_cache_separates_fractional_collision_energies(tmp_path):
    low = pd.DataFrame({"mz": [100.0], "intensities": [0.25]}, index=[0])
    high = pd.DataFrame({"mz": [200.0], "intensities": [0.75]}, index=[0])
    client = FakeClient([low, high])
    cache = FragmentCache(tmp_path)
    cache.fetch(keys=zip(["PEPTIDEK"], [2], strict=True), collision_energy=30.1, client=client)
    cache.fetch(keys=zip(["PEPTIDEK"], [2], strict=True), collision_energy=30.4, client=client)
    cache.flush()

    reopened = FragmentCache(tmp_path)
    low_cached, low_hits = reopened.fetch(
        keys=zip(["PEPTIDEK"], [2], strict=True),
        collision_energy=30.1,
        client=FakeClient([]),
    )
    high_cached, high_hits = reopened.fetch(
        keys=zip(["PEPTIDEK"], [2], strict=True),
        collision_energy=30.4,
        client=FakeClient([]),
    )

    assert client.requests[0]["collision_energies"].tolist() == [30.1]
    assert client.requests[1]["collision_energies"].tolist() == [30.4]
    assert (low_hits, high_hits) == (1, 1)
    assert low_cached[("PEPTIDEK", 2)][0] == pytest.approx([100.0])
    assert high_cached[("PEPTIDEK", 2)][0] == pytest.approx([200.0])


def test_indexed_rt_caches_across_calls(tmp_path):
    client = FakeClient([pd.DataFrame({"irt": [4.0, 9.0]})])
    first = predict_indexed_rt(["SAMPLERK", "PEPTIDEK", "PEPTIDEK"], client=client, cache_dir=tmp_path)
    assert first == {"PEPTIDEK": 4.0, "SAMPLERK": 9.0}
    assert client.requests[0]["peptide_sequences"].tolist() == ["PEPTIDEK", "SAMPLERK"]

    second = predict_indexed_rt(["PEPTIDEK"], client=FakeClient([]), cache_dir=tmp_path)
    assert second == {"PEPTIDEK": 4.0}


def test_concurrent_indexed_rt_writers_preserve_both_updates(tmp_path):
    barrier = Barrier(2)

    class ConcurrentClient:
        def __init__(self, irt):
            self.irt = irt

        def predict(self, _inputs):
            barrier.wait(timeout=1.0)
            return pd.DataFrame({"irt": [self.irt]})

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            predict_indexed_rt,
            ["PEPTIDEK"],
            client=ConcurrentClient(4.0),
            cache_dir=tmp_path,
        )
        second = executor.submit(
            predict_indexed_rt,
            ["SAMPLERK"],
            client=ConcurrentClient(9.0),
            cache_dir=tmp_path,
        )
        assert first.result() == {"PEPTIDEK": 4.0}
        assert second.result() == {"SAMPLERK": 9.0}

    cache = predict_indexed_rt(
        ["PEPTIDEK", "SAMPLERK"],
        client=FakeClient([]),
        cache_dir=tmp_path,
    )
    assert cache == {"PEPTIDEK": 4.0, "SAMPLERK": 9.0}


def test_indexed_rt_rejects_a_truncated_answer(tmp_path):
    client = FakeClient([pd.DataFrame({"irt": [4.0]})])
    with pytest.raises(KoinaUnreachableError, match="1 values for 2 peptides"):
        predict_indexed_rt(["PEPTIDEK", "SAMPLERK"], client=client, cache_dir=tmp_path)


def _write_run_hdf(path, spectra, retention_times, charges):
    """Write a minimal AlphaBase-style spectrum HDF with the fields we read."""
    flat_mz, flat_intensity, start, stop = [], [], [], []
    for mz, intensity in spectra:
        start.append(len(flat_mz))
        flat_mz.extend(mz)
        flat_intensity.extend(intensity)
        stop.append(len(flat_mz))
    with h5py.File(path, "w") as handle:
        precursors = handle.create_group("library/precursor_df")
        precursors["spec_idx"] = np.arange(len(spectra), dtype=np.int64)
        precursors["charge"] = np.asarray(charges, dtype=np.int64)
        precursors["rt"] = np.asarray(retention_times, dtype=float)
        precursors["flat_frag_start_idx"] = np.asarray(start, dtype=np.int64)
        precursors["flat_frag_stop_idx"] = np.asarray(stop, dtype=np.int64)
        fragments = handle.create_group("library/fragment_df")
        fragments["mz"] = np.asarray(flat_mz, dtype=float)
        fragments["intensity"] = np.asarray(flat_intensity, dtype=float)


def test_build_koina_features_end_to_end(tmp_path):
    # Thirty CDS targets anchor both calibrations, one decoy whose spectrum
    # shares no peaks with its prediction, and one peptide Prosit cannot take.
    n_anchors = 30
    alphabet = "ACDEFG"
    peptides = [f"PEPT{alphabet[i // 6]}{alphabet[i % 6]}IDEK" for i in range(n_anchors)]
    spectra = [(np.array([100.0, 200.0]), np.array([1.0, 0.5])) for _ in peptides]
    spectra.append((np.array([700.0, 800.0]), np.array([1.0, 1.0])))
    spectra.append((np.array([100.0]), np.array([1.0])))
    sequences = [*peptides, "MISMATCHEDPEPTIDEK", "A" * 40]
    indexed = np.arange(len(sequences), dtype=float)
    retention_times = (0.25 * indexed + 2.0).tolist()
    charges = [2] * len(sequences)
    hdf_path = tmp_path / "run.hdf"
    _write_run_hdf(hdf_path, spectra, retention_times, charges)

    psm = pd.DataFrame(
        {
            "sample": "run",
            "spec_idx": np.arange(len(sequences), dtype=np.int64),
            "Sequence": sequences,
            "Decoy": [*["T"] * n_anchors, "D", pd.NA],
            "Annotation": [*["CDS"] * n_anchors, "intronic", pd.NA],
            "competition_state": [*["target"] * n_anchors, "decoy", "unmapped"],
        }
    )

    # Prosit answers with the same two ions for every in-domain peptide, so the
    # anchors match perfectly and the decoy does not match at all.
    in_domain = [s for s in sorted(set(sequences)) if is_prosit_compatible(s)]
    prosit_answer = pd.DataFrame(
        {
            "mz": [100.0, 200.0] * len(in_domain),
            "intensities": [1.0, 0.5] * len(in_domain),
        },
        index=np.repeat(np.arange(len(in_domain)), 2),
    )
    deeplc_answer = pd.DataFrame({"irt": [float(sequences.index(s)) for s in sorted(set(sequences))]})

    features, report = build_koina_features(
        psm,
        hdf_path,
        settings=KoinaSettings(collision_energy=30.0, cache_dir=tmp_path / "cache"),
        clients=KoinaClients(fragment=FakeClient([prosit_answer]), retention=FakeClient([deeplc_answer])),
    )

    assert list(features.columns) == [*IDENTITY_COLUMNS, *FEATURE_COLUMNS]
    assert len(features) == len(psm)
    assert report.collision_energy_source == "supplied by caller"
    assert report.n_out_of_domain == 1

    angles = features["feat_spectral_angle"]
    assert angles[:n_anchors].to_numpy() == pytest.approx(1.0)
    assert angles[n_anchors] == 0.0
    assert np.isnan(angles[n_anchors + 1])

    # The planted mapping is rt = 0.25 * irt + 2, so every row lands on it.
    assert report.retention_calibration.slope == pytest.approx(0.25)
    assert features["feat_neg_abs_delta_rt"].to_numpy() == pytest.approx(0.0, abs=1e-9)


def test_build_koina_features_rejects_a_psm_row_with_no_spectrum(tmp_path):
    hdf_path = tmp_path / "run.hdf"
    _write_run_hdf(hdf_path, [(np.array([100.0]), np.array([1.0]))], [1.0], [2])
    psm = pd.DataFrame(
        {
            "sample": ["run"],
            "spec_idx": [7],
            "Sequence": ["PEPTIDEK"],
            "Decoy": ["T"],
            "Annotation": ["CDS"],
            "competition_state": ["target"],
        }
    )
    with pytest.raises(ValueError, match="absent from"):
        build_koina_features(psm, hdf_path, settings=KoinaSettings(collision_energy=30.0))


def test_prosit_domain_excludes_long_and_non_standard_peptides():
    assert is_prosit_compatible("PEPTIDEK")
    assert not is_prosit_compatible("PEPTID")
    assert not is_prosit_compatible("A" * 31)
    assert not is_prosit_compatible("PEPTIDEU")


def test_calibration_apply_is_the_affine_map():
    calibration = RetentionTimeCalibration(slope=2.0, intercept=-1.0, n_anchors=100, residual_mad=0.1)
    assert calibration.apply(np.array([0.0, 1.0])) == pytest.approx([-1.0, 1.0])


def test_collision_energy_grid_picks_the_best_matching_energy(tmp_path):
    # Two anchor spectra with peaks at 100/200. A fake Prosit reproduces them
    # only at NCE 28; every other energy predicts an ion at 900 that is absent.
    class EnergyDependentClient:
        def predict(self, inputs):
            energy = float(inputs["collision_energies"].iloc[0])
            n = len(inputs)
            mz = [100.0, 200.0] if energy == 28.0 else [100.0, 900.0]
            return pd.DataFrame(
                {"mz": mz * n, "intensities": [1.0, 1.0] * n},
                index=np.repeat(np.arange(n), 2),
            )

    run = ObservedRun(
        spec_idx=np.array([0, 1]),
        charge=np.array([2, 2]),
        retention_time=np.array([1.0, 2.0]),
        start=np.array([0, 2]),
        stop=np.array([2, 4]),
        mz=np.array([100.0, 200.0, 100.0, 200.0]),
        intensity=np.array([1.0, 1.0, 1.0, 1.0]),
    )
    energy, grid = calibrate_collision_energy(
        spectra=PsmSpectra(
            sequences=np.array(["PEPTIDEK", "SAMPLERK"]),
            charges=np.array([2, 2]),
            positions=np.array([0, 1]),
            anchors=np.array([True, True]),
        ),
        run=run,
        client=EnergyDependentClient(),
        cache=FragmentCache(tmp_path),
        settings=KoinaSettings(tolerance_ppm=20.0, ce_grid=(25.0, 28.0, 31.0)),
    )
    assert energy == 28.0
    assert dict(grid)[28.0] == pytest.approx(1.0)
    assert dict(grid)[25.0] == pytest.approx(0.5)


def test_collision_energy_calibration_refuses_without_anchors(tmp_path):
    run = ObservedRun(
        spec_idx=np.array([0]),
        charge=np.array([2]),
        retention_time=np.array([1.0]),
        start=np.array([0]),
        stop=np.array([1]),
        mz=np.array([100.0]),
        intensity=np.array([1.0]),
    )
    with pytest.raises(ValueError, match="no CDS target anchors"):
        calibrate_collision_energy(
            spectra=PsmSpectra(
                sequences=np.array(["PEPTIDEK"]),
                charges=np.array([2]),
                positions=np.array([0]),
                anchors=np.array([False]),
            ),
            run=run,
            client=FakeClient([]),
            cache=FragmentCache(tmp_path),
            settings=KoinaSettings(tolerance_ppm=20.0, ce_grid=(30.0,)),
        )
