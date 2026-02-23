"""Validation tests for code review findings on PR #218.

Each test validates a specific review finding by reproducing the exact
scenario described. Tests use realistic configurations matching the
production training/inference setup.

These tests are READ-ONLY probes — they demonstrate the issues exist but
do not fix them.
"""

from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import datasets as hf_datasets
import numpy as np
import pyarrow as pa
import pytest
from pyarrow import ipc

from alphanovo.dataset.arrow_dataset import StreamingDataset, read_hf_split_num_examples
from alphanovo.dataset.dataset import BaseSpectraDataset
from alphanovo.model.datamodule import DeNovoDataModule
from alphanovo.runtime.controller import (
    ModelController,
    _validate_hf_schedule_inputs,
    resolve_hf_training_schedule,
)
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.callbacks import SetEpoch

# ── Helpers ──────────────────────────────────────────────────────────


def _write_stream(path: Path, data: dict[str, list]) -> None:
    table = pa.Table.from_pydict(data)
    with path.open("wb") as handle, ipc.new_stream(handle, table.schema) as writer:
        writer.write_table(table)


def _sample_shard_data() -> dict[str, list]:
    return {
        "charge": [2, 3],
        "precursor_mz": [500.0, 600.0],
        "rt": [10.0, 20.0],
        "rt_norm": [0.1, 0.2],
        "mods": ["", "Oxidation"],
        "mod_sites": ["", "3"],
        "sequence": ["PEPTIDE", "MPEPTIDE"],
        "nAA": [7, 8],
        "spec_idx": [0, 1],
        "mzs": [[100.0, 200.0], [300.0, 400.0, 500.0]],
        "intensities": [[10.0, 20.0], [30.0, 40.0, 50.0]],
        "sequence_coverage": [0.5, 0.9],
    }


@pytest.fixture
def hf_split_with_metadata(tmp_path: Path) -> Path:
    root = tmp_path / "hf_dataset"
    split_dir = root / "train"
    split_dir.mkdir(parents=True)
    _write_stream(split_dir / "data-00000-of-00001.arrow", _sample_shard_data())
    dataset_info = hf_datasets.DatasetInfo(splits={"train": {"name": "train", "num_examples": 2, "num_bytes": 0}})
    dataset_info.write_to_directory(str(root))
    return split_dir


PRODUCTION_SCHEDULE_KWARGS = {
    "train_examples": 47_828_470,
    "max_epochs": 10,
    "val_check_interval": 0.25,
    "train_batch_size": 128,
    "accumulate_grad_batches": 8,
    "world_size": 4,
}


# ═══════════════════════════════════════════════════════════════════════
# P1 — Critical
# ═══════════════════════════════════════════════════════════════════════


class TestP1x1NonIdempotentConfigMutation:
    """P1-1: initialize_trainer() mutates config, second call crashes."""

    def test_second_call_crashes(self, test_config, monkeypatch: pytest.MonkeyPatch) -> None:
        """Calling initialize_trainer() twice with HF config crashes on
        the second call because val_check_interval was mutated to int."""
        config = test_config(overrides=["data=mpib_metaptcm_v08_hf", "training=hf_streaming"])
        config.compute.accelerator = "cpu"
        config.compute.devices = 1
        config.compute.num_nodes = 1
        config.loaders.train.batch_size = 128
        config.training.accumulate_grad_batches = 8
        config.training.max_epochs = 10
        config.training.val_check_interval = 0.25
        config.logs.wandb.enable = False
        config.logs.comet.enable = False

        monkeypatch.delenv("SLURM_JOB_ID", raising=False)
        monkeypatch.setattr(
            "alphanovo.runtime.controller.read_hf_split_num_examples",
            lambda _path: 47_828_470,
        )

        def _trainer_stub(**kwargs):
            return SimpleNamespace(
                num_devices=kwargs["devices"],
                num_nodes=1,
                world_size=kwargs["devices"],
            )

        monkeypatch.setattr("alphanovo.runtime.controller.pl.Trainer", _trainer_stub)

        controller = ModelController(config)

        # First call: succeeds, mutates config.training.val_check_interval to int
        controller.initialize_trainer()
        assert isinstance(config.training.val_check_interval, int), (
            "After first call, val_check_interval should be int (mutated)"
        )

        # Second call: crashes because val_check_interval is now int
        with pytest.raises(ValueError, match="must be a float"):
            controller.initialize_trainer()


class TestP1x2SmokeConfigIntegerValCheckInterval:
    """P1-2: hf_streaming_smoke_1k.yaml sets val_check_interval: 500 (integer)."""

    def test_smoke_config_integer_val_check_interval_crashes(self) -> None:
        """The smoke config's integer val_check_interval=500 is rejected
        by the HF schedule resolver."""
        with pytest.raises(ValueError, match="must be a float"):
            resolve_hf_training_schedule(
                train_examples=1000,
                max_epochs=1,
                val_check_interval=500,  # type: ignore[arg-type] # exactly what the YAML produces
                train_batch_size=2,
                accumulate_grad_batches=1,
                world_size=1,
            )

    def test_smoke_config_yaml_value_is_integer(self) -> None:
        """Verify the YAML literally parses as int, not float."""
        import yaml

        smoke_path = Path(__file__).parents[1] / "config" / "training" / "hf_streaming_smoke_1k.yaml"
        if not smoke_path.exists():
            pytest.skip("hf_streaming_smoke_1k.yaml not found (untracked file)")
        with smoke_path.open() as f:
            data = yaml.safe_load(f)
        assert isinstance(data["val_check_interval"], int), (
            f"Expected int from YAML, got {type(data['val_check_interval'])}"
        )
        assert data["val_check_interval"] == 500


class TestP1x3RawKeyErrorInReadHfSplit:
    """P1-3: read_hf_split_num_examples raises raw KeyError."""

    def test_missing_split_raises_bare_keyerror(self, tmp_path: Path) -> None:
        """When the split name doesn't match, a bare KeyError is raised
        with no context about which splits are available."""
        root = tmp_path / "hf_dataset"
        split_dir = root / "nonexistent_split"
        split_dir.mkdir(parents=True)

        dataset_info = hf_datasets.DatasetInfo(splits={"train": {"name": "train", "num_examples": 100, "num_bytes": 0}})
        dataset_info.write_to_directory(str(root))

        with pytest.raises(KeyError) as exc_info:
            read_hf_split_num_examples(split_dir)

        # The error is a bare KeyError — no helpful message about available splits
        assert "nonexistent_split" in str(exc_info.value)
        # Verify no helpful context is provided
        assert "available" not in str(exc_info.value).lower()
        assert "train" not in str(exc_info.value)


# ═══════════════════════════════════════════════════════════════════════
# P2 — Important
# ═══════════════════════════════════════════════════════════════════════


class TestP2x5BaseSpectraDatasetImplicitContract:
    """P2-5: BaseSpectraDataset doesn't declare _columns, _preprocessing, etc."""

    def test_subclass_without_columns_raises_attribute_error(self) -> None:
        """A subclass that doesn't set _columns gets a cryptic AttributeError
        instead of a clear contract violation message."""

        class BadSubclass(BaseSpectraDataset):
            def __init__(self) -> None:
                super().__init__()
                # Deliberately NOT setting self._columns, self._preprocessing, etc.

            def __len__(self) -> int:
                return 1

            def __getitem__(self, idx: int) -> dict:
                # Try to use _build_item which accesses self._columns
                return self._build_item({"a": 1}, np.array([1.0]), np.array([1.0]))

        ds = BadSubclass()
        with pytest.raises(AttributeError, match="_columns"):
            ds[0]

    def test_base_class_does_not_declare_required_attrs(self) -> None:
        """Verify that BaseSpectraDataset.__init__ does NOT set
        _columns, _preprocessing, or _is_preprocessed."""
        ds = BaseSpectraDataset()
        assert not hasattr(ds, "_columns"), "_columns should not be declared in base"
        assert not hasattr(ds, "_preprocessing"), "_preprocessing should not be declared in base"
        assert not hasattr(ds, "_is_preprocessed"), "_is_preprocessed should not be declared in base"


class TestP2x6HasattrViolation:
    """P2-6: SetEpoch callback uses hasattr, violating CLAUDE.md."""

    def test_set_epoch_silently_skips_without_set_epoch_method(self) -> None:
        """The callback silently does nothing if dataset lacks set_epoch,
        instead of failing as CLAUDE.md prescribes."""

        class DatasetWithoutSetEpoch:
            pass

        mock_trainer = MagicMock()
        mock_trainer.current_epoch = 5
        mock_trainer.train_dataloader.dataset = DatasetWithoutSetEpoch()

        callback = SetEpoch()
        # This silently succeeds — no error, no warning, just nothing happens
        callback.on_train_epoch_start(mock_trainer, MagicMock())

    def test_callback_source_uses_hasattr(self) -> None:
        """Verify the callback literally uses hasattr in its source."""
        source = inspect.getsource(SetEpoch.on_train_epoch_start)
        assert "hasattr" in source, "Expected hasattr in SetEpoch callback"


class TestP2x7GlobalWarningsSuppression:
    """P2-7: dataset.py suppresses ALL warnings globally."""

    def test_source_contains_blanket_warning_suppression(self) -> None:
        """dataset.py contains a module-level warnings.filterwarnings('ignore')
        with no category or module filter — suppresses everything."""
        import alphanovo.dataset.dataset as m

        source = Path(m.__file__).read_text()
        # The blanket suppression is on line 19
        assert 'warnings.filterwarnings("ignore")' in source, (
            "Expected blanket warnings.filterwarnings('ignore') in dataset.py"
        )
        # Verify it's module-level (not inside a function)
        lines = source.splitlines()
        for i, line in enumerate(lines):
            if 'filterwarnings("ignore")' in line:
                stripped = line.lstrip()
                # Module-level means no indentation (or very little)
                indent = len(line) - len(stripped)
                assert indent == 0, f"Expected module-level (indent=0), got indent={indent} at line {i + 1}"
                break


class TestP2x8HfShuffleBufferSizeRequired:
    """P2-8: hf_shuffle_buffer_size is a required kwarg with no default."""

    def test_datamodule_requires_hf_shuffle_buffer_size(self) -> None:
        """DeNovoDataModule.__init__ requires hf_shuffle_buffer_size even
        for non-HF dataset types."""
        with pytest.raises(TypeError, match="hf_shuffle_buffer_size"):
            DeNovoDataModule(
                dataset_type="in_memory",
                alphabet=Alphabet(),
                # Deliberately omitting hf_shuffle_buffer_size
            )

    def test_signature_has_no_default(self) -> None:
        """Verify the parameter has no default value in the signature."""
        sig = inspect.signature(DeNovoDataModule.__init__)
        param = sig.parameters["hf_shuffle_buffer_size"]
        assert param.default is inspect.Parameter.empty, (
            f"hf_shuffle_buffer_size has default={param.default}, expected no default"
        )


class TestP2x9FragileTypeCheck:
    """P2-9: type(val_check_interval) is not float rejects valid float subtypes."""

    def test_numpy_float64_rejected(self) -> None:
        """np.float64(0.25) — a perfectly valid float — is rejected."""
        with pytest.raises(ValueError, match="must be a float"):
            _validate_hf_schedule_inputs(
                train_examples=1000,
                max_epochs=1,
                val_check_interval=np.float64(0.25),
                train_batch_size=10,
                accumulate_grad_batches=1,
                world_size=1,
            )

    def test_python_float_accepted(self) -> None:
        """Python native float(0.25) is accepted."""
        # Should NOT raise
        _validate_hf_schedule_inputs(
            train_examples=1000,
            max_epochs=1,
            val_check_interval=0.25,
            train_batch_size=10,
            accumulate_grad_batches=1,
            world_size=1,
        )

    def test_type_check_is_identity_not_isinstance(self) -> None:
        """Verify the code uses `type() is` (identity) not isinstance."""
        source = inspect.getsource(_validate_hf_schedule_inputs)
        assert "type(val_check_interval) is not float" in source
        assert "isinstance" not in source.split("val_check_interval")[0]  # before the check


# ═══════════════════════════════════════════════════════════════════════
# P3 — Nice-to-Have
# ═══════════════════════════════════════════════════════════════════════


class TestP3x11StaleDocstring:
    """P3-11: ModelController.__init__ docstring mentions removed model_filename."""

    def test_docstring_references_nonexistent_parameter(self) -> None:
        """The docstring references model_filename which is not in the signature."""
        doc = ModelController.__init__.__doc__
        sig = inspect.signature(ModelController.__init__)

        assert "model_filename" in doc, "Expected stale model_filename in docstring"
        assert "model_filename" not in sig.parameters, "model_filename should NOT be in the actual signature"


class TestP3x12EvalBatchSizeTypo:
    """P3-12: eval_batch_size default is 1028 (likely typo for 1024)."""

    def test_default_eval_batch_size_is_1028(self) -> None:
        """Verify the suspicious default value."""
        sig = inspect.signature(DeNovoDataModule.__init__)
        default = sig.parameters["eval_batch_size"].default
        assert default == 1028, f"Expected 1028, got {default}"
        # 1028 is NOT a power of 2
        assert default & (default - 1) != 0, "1028 is not a power of 2"
        # 1024 IS a power of 2
        assert 1024 & (1024 - 1) == 0, "1024 is a power of 2"


class TestP3HasattrDeviceProperties:
    """P3: controller.py uses hasattr(device_properties, 'major')."""

    def test_cuda_device_properties_always_has_major(self) -> None:
        """torch.cuda._CudaDeviceProperties always has 'major' — the check is unnecessary."""
        source = inspect.getsource(ModelController.__init__)
        assert 'hasattr(device_properties, "major")' in source


class TestP3InconsistentFutureAnnotations:
    """P3-14: Inconsistent from __future__ import annotations."""

    def test_arrow_dataset_has_future_annotations(self) -> None:
        import alphanovo.dataset.arrow_dataset as m

        source_path = Path(m.__file__)
        source = source_path.read_text()
        assert "from __future__ import annotations" in source

    def test_dataset_does_not_have_future_annotations(self) -> None:
        import alphanovo.dataset.dataset as m

        source_path = Path(m.__file__)
        source = source_path.read_text()
        assert "from __future__ import annotations" not in source

    def test_datamodule_does_not_have_future_annotations(self) -> None:
        import alphanovo.model.datamodule as m

        source_path = Path(m.__file__)
        source = source_path.read_text()
        assert "from __future__ import annotations" not in source


class TestP2x4ExcessiveDatasetTypeBranching:
    """P2-4: 9 separate dataset_type == 'streaming' checks in datamodule.py."""

    def test_count_dataset_type_checks_in_setup(self) -> None:
        """Count the number of 'streaming' string comparisons in setup()."""
        source = inspect.getsource(DeNovoDataModule.setup)
        count = source.count('"streaming"')
        assert count >= 6, f"Expected >=6 streaming checks in setup(), found {count}"

    def test_count_dataset_type_checks_in_full_module(self) -> None:
        """Count across the entire datamodule."""
        import alphanovo.model.datamodule as m

        source = Path(m.__file__).read_text()
        count = source.count('"streaming"')
        assert count >= 7, f"Expected >=7 streaming checks in datamodule.py, found {count}"


class TestP2x10MissingDocstrings:
    """P2-10: Several new functions lack numpy-style docstrings."""

    @pytest.mark.parametrize(
        "func_name",
        [
            "_validate_hf_schedule_inputs",
            "_resolve_hf_train_batches_per_epoch",
            "_resolve_effective_hf_train_batches",
        ],
    )
    def test_module_level_schedule_functions_lack_docstrings(self, func_name: str) -> None:
        import alphanovo.runtime.controller as m

        func = getattr(m, func_name)
        assert func.__doc__ is None, f"{func_name} unexpectedly has a docstring"

    def test_build_epoch_iterable_lacks_docstring(self) -> None:
        assert StreamingDataset._build_epoch_iterable.__doc__ is None

    def test_validate_schema_lacks_docstring(self) -> None:
        assert StreamingDataset._validate_schema.__doc__ is None
