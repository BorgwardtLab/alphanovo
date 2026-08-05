"""Tests for spectrum augmentation transforms and config wiring."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from pyprojroot import here

from alphanovo.dataset.augmentation import AugmentationConfig, build_augmentation
from alphanovo.dataset.dataset import BaseSpectraDataset, InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.transforms import (
    Compose,
    EmpiricalPeakMaskConfig,
    IntensityNoise,
    L2Normalize,
    MzJitter,
    PeakMask,
)
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.utils.io import _numpy_generators, get_worker_rng, seed_worker


@pytest.fixture(autouse=True)
def _init_worker_rng():
    """Seed the worker-local RNG so transforms are reproducible in tests."""
    seed_worker(0)


@pytest.fixture
def sample_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """Return a small synthetic spectrum (20 peaks, L2-normalized intensities)."""
    rng = np.random.default_rng(123)
    mzs = np.sort(rng.uniform(200, 2000, size=20)).astype(np.float32)
    raw_intensities = rng.exponential(1.0, size=20).astype(np.float32)
    intensities = raw_intensities / np.linalg.norm(raw_intensities)
    return mzs, intensities


@pytest.fixture
def small_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """Return a tiny spectrum with exactly 5 peaks."""
    mzs = np.array([200.0, 400.0, 600.0, 800.0, 1000.0], dtype=np.float32)
    intensities = np.array([0.1, 0.3, 0.5, 0.05, 0.05], dtype=np.float32)
    intensities /= np.linalg.norm(intensities)
    return mzs, intensities


class TestPeakMask:
    def test_output_has_fewer_or_equal_peaks(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = PeakMask(mode="uniform", prob=0.5, min_peaks=3)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        assert len(out_mzs) <= len(mzs)
        assert len(out_mzs) == len(out_int)

    def test_never_fewer_than_min_peaks(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = PeakMask(mode="uniform", prob=0.99, min_peaks=5)
        for _ in range(50):
            out_mzs, _, _ = transform(mzs, intensities, {})
            assert len(out_mzs) >= 5

    def test_surviving_values_from_original(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = PeakMask(mode="uniform", prob=0.3, min_peaks=3)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        for mz in out_mzs:
            assert mz in mzs
        for inten in out_int:
            assert inten in intensities

    def test_no_drop_when_at_min_peaks(self, small_spectrum):
        mzs, intensities = small_spectrum
        transform = PeakMask(mode="uniform", prob=0.9, min_peaks=5)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        assert len(out_mzs) == 5
        np.testing.assert_array_equal(out_mzs, mzs)
        np.testing.assert_array_equal(out_int, intensities)

    def test_prob_zero_keeps_all(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = PeakMask(mode="uniform", prob=0.0, min_peaks=3)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        np.testing.assert_array_equal(out_mzs, mzs)
        np.testing.assert_array_equal(out_int, intensities)

    def test_fallback_preserves_random_survivors(self):
        mzs = np.arange(10, dtype=np.float32) * 100 + 100
        intensities = np.zeros(10, dtype=np.float32)
        intensities[0] = 0.01
        intensities[9] = 0.99
        intensities /= np.linalg.norm(intensities)

        transform = PeakMask(mode="uniform", prob=0.99, min_peaks=5)
        found_non_top5 = False
        top5_idx = np.argpartition(intensities, -5)[-5:]
        top5_mzs = set(mzs[top5_idx].tolist())

        for _ in range(200):
            out_mzs, _, _ = transform(mzs, intensities, {})
            assert len(out_mzs) >= 5
            if not set(out_mzs.tolist()).issubset(top5_mzs):
                found_non_top5 = True
                break

        assert found_non_top5, "Fallback should preserve random survivors, not always return top-K"

    def test_peak_fields_sliced_consistently(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        frag_types = np.arange(len(mzs), dtype=np.int64)
        transform = PeakMask(mode="uniform", prob=0.5, min_peaks=3)
        out_mzs, _, out_fields = transform(mzs, intensities, {"fragment_types": frag_types})
        assert len(out_fields["fragment_types"]) == len(out_mzs)

    def test_intensity_aware_mask_recovers_raw_scale_and_uses_right_edges(self):
        mzs = np.array([100.0, 200.0, 300.0], dtype=np.float32)
        intensities = np.array([0.49, 0.5, 1.0], dtype=np.float32)
        transform = PeakMask(
            mode="intensity_aware",
            min_peaks=1,
            empirical_config=EmpiricalPeakMaskConfig(
                bin_edges=(0.25,),
                keep_probs=(0.0, 1.0),
                target_keep_rate=2 / 3,
            ),
        )

        out_mzs, _, _ = transform(mzs, intensities, {})
        np.testing.assert_array_equal(out_mzs, np.array([200.0, 300.0], dtype=np.float32))

    def test_intensity_aware_mask_selects_every_empirical_bin(self):
        edges = (1e-6, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
        keep_probs = (0.581, 0.581, 0.663, 0.738, 0.832, 0.905, 0.949, 0.978, 0.991)
        raw_relative = np.array(
            [0.0, 2e-6, 0.007, 0.015, 0.03, 0.075, 0.15, 0.3, 0.75, 1.0],
            dtype=np.float32,
        )
        transform = PeakMask(
            mode="intensity_aware",
            min_peaks=1,
            empirical_config=EmpiricalPeakMaskConfig(
                bin_edges=edges,
                keep_probs=keep_probs,
                target_keep_rate=0.8,
            ),
        )
        drop_probs = transform._drop_probabilities(np.sqrt(raw_relative))
        drop_weights = 1.0 - np.array([*keep_probs, keep_probs[-1]])
        expected = drop_weights * (0.2 * len(drop_weights) / drop_weights.sum())
        np.testing.assert_allclose(drop_probs, expected)

    def test_intensity_aware_mask_normalizes_to_target_keep_rate(self):
        transform = PeakMask(
            mode="intensity_aware",
            min_peaks=1,
            empirical_config=EmpiricalPeakMaskConfig(
                bin_edges=(0.25,),
                keep_probs=(0.99, 0.0),
                target_keep_rate=0.25,
            ),
        )

        drop_probs = transform._drop_probabilities(np.array([0.1, 1.0], dtype=np.float32))

        np.testing.assert_allclose(drop_probs, np.array([0.5, 1.0]))
        assert 1.0 - drop_probs.mean() == pytest.approx(0.25)

    def test_annotation_aware_mask_selects_curve_by_fragment_type(self):
        transform = PeakMask(
            mode="annotation_aware",
            min_peaks=1,
            empirical_config=EmpiricalPeakMaskConfig(
                bin_edges=(),
                keep_probs=(0.9,),
                noise_keep_probs=(0.1,),
                target_keep_rate=0.5,
            ),
        )
        intensities = np.ones(4, dtype=np.float32)
        fragment_types = np.array([98, 255, 121, 255], dtype=np.uint8)

        drop_probs = transform._drop_probabilities(
            intensities,
            {"fragment_types": fragment_types},
        )

        np.testing.assert_allclose(drop_probs, np.array([0.1, 0.9, 0.1, 0.9]))

    def test_annotation_aware_mask_requires_fragment_types(self):
        transform = PeakMask(
            mode="annotation_aware",
            min_peaks=1,
            empirical_config=EmpiricalPeakMaskConfig(
                bin_edges=(),
                keep_probs=(0.9,),
                noise_keep_probs=(0.1,),
                target_keep_rate=0.5,
            ),
        )

        with pytest.raises(ValueError, match=r"requires peak_fields\['fragment_types'\]"):
            transform._drop_probabilities(np.ones(4, dtype=np.float32), {})


class TestIntensityNoise:
    def test_same_peak_count(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = IntensityNoise(sigma=0.1)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        assert len(out_int) == len(intensities)
        np.testing.assert_array_equal(out_mzs, mzs)

    def test_intensities_differ(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = IntensityNoise(sigma=0.1)
        _, out_int, _ = transform(mzs, intensities, {})
        assert not np.allclose(out_int, intensities)

    def test_does_not_renormalize(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = IntensityNoise(sigma=0.3)
        _, out_int, _ = transform(mzs, intensities, {})
        assert np.linalg.norm(out_int) != pytest.approx(1.0, abs=1e-6)

    def test_sigma_zero_preserves_intensities(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = IntensityNoise(sigma=0.0)
        _, out_int, _ = transform(mzs, intensities, {})
        np.testing.assert_allclose(out_int, intensities, atol=1e-6)


class TestMzJitter:
    def test_same_peak_count(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = MzJitter(sigma_ppm=10.0)
        out_mzs, out_int, _ = transform(mzs, intensities, {})
        assert len(out_mzs) == len(mzs)
        np.testing.assert_array_equal(out_int, intensities)

    def test_mz_values_differ(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = MzJitter(sigma_ppm=10.0)
        out_mzs, _, _ = transform(mzs, intensities, {})
        assert not np.allclose(out_mzs, mzs)

    def test_all_positive_float32(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        transform = MzJitter(sigma_ppm=10.0)
        out_mzs, _, _ = transform(mzs, intensities, {})
        assert out_mzs.dtype == np.float32
        assert (out_mzs > 0).all()

    def test_jitter_within_expected_range(self, sample_spectrum):
        """Jitter should be roughly within 5 sigma of the expected ppm range."""
        mzs, intensities = sample_spectrum
        sigma_ppm = 10.0
        transform = MzJitter(sigma_ppm=sigma_ppm)

        max_delta_ppm = 0.0
        for _ in range(100):
            out_mzs, _, _ = transform(mzs, intensities, {})
            delta_ppm = np.abs(out_mzs - mzs) / mzs * 1e6
            max_delta_ppm = max(max_delta_ppm, delta_ppm.max())

        assert max_delta_ppm < sigma_ppm * 5


class TestPrecursorMzNoise:
    def test_noise_applied(self):
        """Precursor noise should alter the model precursor m/z within ppm range."""
        ds = BaseSpectraDataset()
        ds._columns = ["precursor_mz", "charge"]
        ds._precursor_mz_noise_ppm = 5.0

        original_pmz = np.float32(500.0)
        row = {"precursor_mz": original_pmz, "charge": 2}
        mzs = np.array([200.0, 400.0], dtype=np.float32)
        intensities = np.array([0.6, 0.8], dtype=np.float32)
        intensities /= np.linalg.norm(intensities)

        item = ds._build_item(row, mzs, intensities)
        noisy_pmz = float(item["model_precursor_mz"])

        assert noisy_pmz > 0
        delta_ppm = abs(noisy_pmz - float(original_pmz)) / float(original_pmz) * 1e6
        assert delta_ppm < 50

    def test_noise_disabled_when_zero(self):
        ds = BaseSpectraDataset()
        ds._columns = ["precursor_mz", "charge"]
        ds._precursor_mz_noise_ppm = 0.0

        original_pmz = np.float32(500.0)
        row = {"precursor_mz": original_pmz, "charge": 2}
        mzs = np.array([200.0, 400.0], dtype=np.float32)
        intensities = np.array([0.6, 0.8], dtype=np.float32)
        intensities /= np.linalg.norm(intensities)

        item = ds._build_item(row, mzs, intensities)
        assert item["model_precursor_mz"] == original_pmz


class TestObservedPrecursorMz:
    def test_dataset_item_keeps_raw_precursor_fields_when_observed_is_canonical(self):
        ds = BaseSpectraDataset()
        ds._columns = ["precursor_mz", "precursor_mz_observed", "charge"]
        ds._precursor_mz_column = "precursor_mz_observed"
        ds._precursor_mz_noise_ppm = 2.5

        row = {
            "precursor_mz": np.float32(500.0),
            "precursor_mz_observed": np.float32(501.0),
            "charge": 2,
        }
        mzs = np.array([200.0, 400.0], dtype=np.float32)
        intensities = np.array([0.6, 0.8], dtype=np.float32)
        intensities /= np.linalg.norm(intensities)

        item = ds._build_item(row, mzs, intensities)

        assert float(item["precursor_mz"]) == pytest.approx(500.0)
        assert float(item["precursor_mz_observed"]) == pytest.approx(501.0)
        assert float(item["model_precursor_mz"]) != float(item["precursor_mz"])
        assert float(item["model_precursor_mz"]) != float(item["precursor_mz_observed"])

    def test_dataset_item_uses_observed_precursor_without_noise(self):
        ds = BaseSpectraDataset()
        ds._columns = ["precursor_mz", "precursor_mz_observed", "charge"]
        ds._precursor_mz_column = "precursor_mz_observed"
        ds._precursor_mz_noise_ppm = 0.0

        row = {
            "precursor_mz": np.float32(500.0),
            "precursor_mz_observed": np.float32(501.0),
            "charge": 2,
        }
        mzs = np.array([200.0, 400.0], dtype=np.float32)
        intensities = np.array([0.6, 0.8], dtype=np.float32)
        intensities /= np.linalg.norm(intensities)

        item = ds._build_item(row, mzs, intensities)

        assert float(item["precursor_mz"]) == pytest.approx(500.0)
        assert float(item["precursor_mz_observed"]) == pytest.approx(501.0)
        assert float(item["model_precursor_mz"]) == pytest.approx(501.0)


class TestL2Normalize:
    def test_restores_unit_norm(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        intensities_scaled = intensities * 2.0
        _, out_int, _ = L2Normalize()(mzs, intensities_scaled, {})
        np.testing.assert_allclose(np.linalg.norm(out_int), 1.0, atol=1e-6)

    def test_noop_on_already_normalized(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        _, out_int, _ = L2Normalize()(mzs, intensities, {})
        np.testing.assert_allclose(out_int, intensities, atol=1e-6)


class TestComposePipeline:
    def test_chain_all_transforms_with_renorm(self, sample_spectrum):
        mzs, intensities = sample_spectrum
        pipeline = Compose(
            [
                PeakMask(mode="uniform", prob=0.1, min_peaks=5),
                IntensityNoise(sigma=0.1),
                MzJitter(sigma_ppm=10.0),
                L2Normalize(),
            ]
        )
        out_mzs, out_int, _ = pipeline(mzs, intensities, {})
        assert len(out_mzs) == len(out_int)
        assert len(out_mzs) >= 5
        assert (out_mzs > 0).all()
        np.testing.assert_allclose(np.linalg.norm(out_int), 1.0, atol=1e-6)


class TestAugmentationConfig:
    def test_disabled_returns_none(self):
        cfg = AugmentationConfig(enabled=False)
        assert build_augmentation(cfg) is None

    def test_enabled_but_all_zeros_returns_none(self):
        cfg = AugmentationConfig(enabled=True)
        assert build_augmentation(cfg) is None

    def test_enabled_with_peak_mask(self):
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.1,
            peak_mask_min_peaks=5,
        )
        result = build_augmentation(cfg)
        assert isinstance(result, Compose)
        assert isinstance(result.transforms[0], PeakMask)
        assert isinstance(result.transforms[-1], L2Normalize)

    def test_enabled_with_intensity_aware_peak_mask(self):
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_mode="intensity_aware",
            peak_mask_prob=None,
            peak_mask_min_peaks=5,
            peak_mask_intensity_bin_edges=(0.1,),
            peak_mask_intensity_keep_probs=(0.5, 0.9),
            peak_mask_target_keep_rate=0.8,
        )
        result = build_augmentation(cfg)
        assert isinstance(result, Compose)
        mask = result.transforms[0]
        assert isinstance(mask, PeakMask)
        assert mask.mode == "intensity_aware"

    def test_enabled_with_annotation_aware_peak_mask(self):
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_mode="annotation_aware",
            peak_mask_prob=None,
            peak_mask_min_peaks=5,
            peak_mask_intensity_bin_edges=(0.1,),
            peak_mask_intensity_keep_probs=(0.5, 0.9),
            peak_mask_noise_keep_probs=(0.2, 0.7),
            peak_mask_target_keep_rate=0.8,
        )

        result = build_augmentation(cfg)

        assert isinstance(result, Compose)
        mask = result.transforms[0]
        assert isinstance(mask, PeakMask)
        assert mask.mode == "annotation_aware"

    def test_noise_config(self):
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.1,
            peak_mask_min_peaks=5,
            intensity_noise_sigma=0.1,
            mz_jitter_sigma_ppm=10.0,
            precursor_mz_noise_sigma_ppm=5.0,
        )
        result = build_augmentation(cfg)
        assert isinstance(result, Compose)
        assert len(result.transforms) == 4
        assert isinstance(result.transforms[-1], L2Normalize)

    def test_mz_jitter_only_still_renorms(self):
        cfg = AugmentationConfig(
            enabled=True,
            mz_jitter_sigma_ppm=10.0,
        )
        result = build_augmentation(cfg)
        assert isinstance(result, Compose)
        assert len(result.transforms) == 2
        assert isinstance(result.transforms[0], MzJitter)
        assert isinstance(result.transforms[-1], L2Normalize)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            (
                {"peak_mask_mode": "unknown"},
                "Unsupported peak mask mode",
            ),
            (
                {"peak_mask_mode": "intensity_aware", "peak_mask_prob": None},
                "requires an empirical configuration",
            ),
            (
                {
                    "peak_mask_mode": "intensity_aware",
                    "peak_mask_prob": None,
                    "peak_mask_intensity_bin_edges": (0.2, 0.1),
                    "peak_mask_intensity_keep_probs": (0.5, 0.6, 0.7),
                    "peak_mask_target_keep_rate": 0.8,
                },
                "strictly increasing",
            ),
            (
                {
                    "peak_mask_mode": "intensity_aware",
                    "peak_mask_prob": None,
                    "peak_mask_intensity_bin_edges": (0.1,),
                    "peak_mask_intensity_keep_probs": (0.5,),
                    "peak_mask_target_keep_rate": 0.8,
                },
                "one more value",
            ),
            (
                {
                    "peak_mask_mode": "intensity_aware",
                    "peak_mask_prob": None,
                    "peak_mask_intensity_bin_edges": (0.1,),
                    "peak_mask_intensity_keep_probs": (0.5, 1.1),
                    "peak_mask_target_keep_rate": 0.8,
                },
                "must be in",
            ),
            (
                {
                    "peak_mask_mode": "intensity_aware",
                    "peak_mask_prob": None,
                    "peak_mask_intensity_bin_edges": (0.1,),
                    "peak_mask_intensity_keep_probs": (0.5, 0.9),
                },
                "requires an empirical configuration",
            ),
            (
                {
                    "peak_mask_mode": "annotation_aware",
                    "peak_mask_prob": None,
                    "peak_mask_intensity_bin_edges": (0.1,),
                    "peak_mask_intensity_keep_probs": (0.5, 0.9),
                    "peak_mask_target_keep_rate": 0.8,
                },
                "requires noise keep probabilities",
            ),
        ],
    )
    def test_invalid_peak_mask_config_raises(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            AugmentationConfig(**kwargs)

    def test_from_mapping_freezes_empirical_curves(self):
        cfg = AugmentationConfig.from_mapping(
            {
                "enabled": True,
                "peak_mask_mode": "intensity_aware",
                "peak_mask_prob": None,
                "peak_mask_min_peaks": 5,
                "peak_mask_intensity_bin_edges": [0.1],
                "peak_mask_intensity_keep_probs": [0.5, 0.9],
                "peak_mask_noise_keep_probs": None,
                "peak_mask_target_keep_rate": 0.8,
                "intensity_noise_sigma": 0.0,
                "mz_jitter_sigma_ppm": 0.0,
                "precursor_mz_noise_sigma_ppm": 0.0,
            }
        )

        assert cfg.peak_mask_intensity_bin_edges == (0.1,)
        assert cfg.peak_mask_intensity_keep_probs == (0.5, 0.9)
        assert build_augmentation(cfg).transforms[0] is cfg._peak_mask

    def test_invalid_prob_raises(self):
        with pytest.raises(ValueError, match="prob must be in"):
            AugmentationConfig(peak_mask_prob=1.5)

    def test_invalid_sigma_raises(self):
        with pytest.raises(ValueError, match="intensity_noise_sigma must be >= 0"):
            AugmentationConfig(intensity_noise_sigma=-0.1)

    def test_invalid_sigma_ppm_raises(self):
        with pytest.raises(ValueError, match="mz_jitter_sigma_ppm must be >= 0"):
            AugmentationConfig(mz_jitter_sigma_ppm=-1.0)


class TestTrainingOnlyGating:
    @pytest.mark.parametrize(("match_mode", "load_eval_windows"), [("ppm", False), ("window", True)])
    def test_augmentation_only_on_train(self, match_mode, load_eval_windows):
        """Augmentation should be passed to train dataset, not val/test."""
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.1,
            precursor_mz_noise_sigma_ppm=2.5,
        )

        dm = DeNovoDataModule(
            train_paths="/fake/train",
            valid_paths="/fake/val",
            test_paths="/fake/test",
            alphabet=MagicMock(),
            augmentation_config=cfg,
            hf_shuffle_buffer_size=100,
            precursor_match_mode=match_mode,
        )

        captured_calls = []

        def fake_dataset(*args, **kwargs):
            captured_calls.append(kwargs)
            mock_ds = MagicMock()
            mock_ds.__len__ = MagicMock(return_value=100)
            return mock_ds

        with patch.dict("alphanovo.model.datamodule.DATASET_CLASSES", {"in_memory": fake_dataset}):
            dm.setup(stage=None)

        train_call = captured_calls[0]
        assert train_call.get("augmentation") is not None
        assert train_call["load_isolation_windows"] is False
        assert train_call.get("precursor_mz_noise_ppm") == pytest.approx(2.5)

        for call in captured_calls[1:]:
            assert call.get("augmentation") is None or "augmentation" not in call
            assert "precursor_mz_noise_ppm" not in call
            assert call["load_isolation_windows"] is load_eval_windows

    def test_peak_fields_are_loaded_only_for_training(self):
        dm = DeNovoDataModule(
            train_paths="/fake/train",
            valid_paths="/fake/val",
            test_paths="/fake/test",
            dataset_type="streaming",
            alphabet=MagicMock(),
            hf_shuffle_buffer_size=100,
            precursor_match_mode="ppm",
            train_peak_field_columns=("fragment_types",),
        )
        captured_calls = []

        def fake_dataset(*args, **kwargs):
            captured_calls.append(kwargs)
            return MagicMock(global_num_examples=100)

        with patch.dict("alphanovo.model.datamodule.DATASET_CLASSES", {"streaming": fake_dataset}):
            dm.setup(stage=None)

        assert captured_calls[0]["peak_field_columns"] == ("fragment_types",)
        assert "peak_field_columns" not in captured_calls[1]
        assert "peak_field_columns" not in captured_calls[2]


class TestRealDataPipeline:
    @pytest.fixture
    def noise_pipeline(self):
        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.1,
            peak_mask_min_peaks=5,
            intensity_noise_sigma=0.1,
            mz_jitter_sigma_ppm=5.0,
            precursor_mz_noise_sigma_ppm=2.5,
        )
        return build_augmentation(cfg), cfg.precursor_mz_noise_sigma_ppm

    @pytest.fixture
    def real_dataset_no_aug(self):
        return InMemoryDataset(
            str(here() / "tests/test_data/"),
            preprocessing=PreprocessingConfig(n_peaks=150),
        )

    @pytest.fixture
    def real_dataset_with_aug(self, noise_pipeline):
        pipeline, precursor_ppm = noise_pipeline
        return InMemoryDataset(
            str(here() / "tests/test_data/"),
            preprocessing=PreprocessingConfig(n_peaks=150),
            augmentation=pipeline,
            precursor_mz_noise_ppm=precursor_ppm,
        )

    def test_augmented_items_are_l2_normalized(self, real_dataset_with_aug):
        for i in range(len(real_dataset_with_aug)):
            item = real_dataset_with_aug[i]
            norm = np.linalg.norm(item["intensities"])
            np.testing.assert_allclose(norm, 1.0, atol=1e-6)

    def test_augmented_items_have_positive_mzs(self, real_dataset_with_aug):
        for i in range(len(real_dataset_with_aug)):
            item = real_dataset_with_aug[i]
            assert (item["mzs"] > 0).all()
            assert item["mzs"].dtype == np.float32

    def test_augmented_spectra_differ_from_clean(self, real_dataset_no_aug, real_dataset_with_aug):
        any_mz_diff = False
        any_int_diff = False
        any_pmz_diff = False
        for i in range(len(real_dataset_no_aug)):
            clean = real_dataset_no_aug[i]
            aug = real_dataset_with_aug[i]
            if len(aug["mzs"]) != len(clean["mzs"]) or not np.allclose(aug["mzs"], clean["mzs"]):
                any_mz_diff = True
            if len(aug["intensities"]) != len(clean["intensities"]) or not np.allclose(
                aug["intensities"], clean["intensities"]
            ):
                any_int_diff = True
            if float(aug["model_precursor_mz"]) != float(clean["model_precursor_mz"]):
                any_pmz_diff = True
        assert any_mz_diff
        assert any_int_diff
        assert any_pmz_diff

    def test_augmented_peak_count_respects_min_peaks(self, real_dataset_with_aug):
        for i in range(len(real_dataset_with_aug)):
            item = real_dataset_with_aug[i]
            assert len(item["mzs"]) >= 5

    def test_no_augmentation_matches_baseline(self, real_dataset_no_aug):
        baseline = InMemoryDataset(
            str(here() / "tests/test_data/"),
            preprocessing=PreprocessingConfig(n_peaks=150),
            augmentation=None,
            precursor_mz_noise_ppm=0.0,
        )
        for i in range(len(real_dataset_no_aug)):
            orig = real_dataset_no_aug[i]
            base = baseline[i]
            np.testing.assert_array_equal(orig["mzs"], base["mzs"])
            np.testing.assert_array_equal(orig["intensities"], base["intensities"])
            assert orig["precursor_mz"] == base["precursor_mz"]


class TestMainProcessRNG:
    def test_get_worker_rng_without_seed_worker(self):
        _numpy_generators.pop(0, None)
        rng = get_worker_rng()
        assert isinstance(rng, np.random.Generator)

    def test_augmentation_works_with_num_workers_zero(self):
        _numpy_generators.pop(0, None)

        cfg = AugmentationConfig(
            enabled=True,
            peak_mask_prob=0.1,
            peak_mask_min_peaks=5,
            intensity_noise_sigma=0.1,
            mz_jitter_sigma_ppm=5.0,
            precursor_mz_noise_sigma_ppm=2.5,
        )
        pipeline = build_augmentation(cfg)
        ds = InMemoryDataset(
            str(here() / "tests/test_data/"),
            preprocessing=PreprocessingConfig(n_peaks=150),
            augmentation=pipeline,
            precursor_mz_noise_ppm=cfg.precursor_mz_noise_sigma_ppm,
        )
        item = ds[0]
        assert len(item["mzs"]) >= 5
        np.testing.assert_allclose(np.linalg.norm(item["intensities"]), 1.0, atol=1e-6)
        assert item["mzs"].dtype == np.float32
