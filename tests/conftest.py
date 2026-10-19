import json
import os
import random
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from _pytest.logging import LogCaptureFixture

# Set OpenMP environment variable to avoid conflicts on macOS
# This is needed when multiple libraries link against OpenMP
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

# xdist workers are separate processes and BLAS/OMP each default to the full core count,
# so N workers would contend for N x cores threads. Must precede `import torch`.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# alphabase.constants.atom JIT-compiles numba kernels at import with no `cache=True`, so every
# worker recompiles them for more than they save back. Cost: its isotope helpers stay plain Python.
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

import h5py
import lightning
import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize, initialize_config_dir
from loguru import logger
from omegaconf import OmegaConf
from pyprojroot import here
from submitit.core import utils as submitit_utils
from submitit.slurm.slurm import SlurmExecutor

# Register custom resolvers for experiment IDs (same as scripts/train.py)
# These ensure tests can load configs that use ${wandb_id:} and ${comet_key:}
if not OmegaConf.has_resolver("wandb_id"):
    OmegaConf.register_new_resolver(
        "wandb_id",
        lambda: os.environ.get("SLURM_JOB_ID") or str(uuid.uuid4()),
    )

if not OmegaConf.has_resolver("comet_key"):
    OmegaConf.register_new_resolver(
        "comet_key",
        lambda: (
            os.environ.get("SLURM_JOB_ID", "").zfill(32)[:50] if os.environ.get("SLURM_JOB_ID") else uuid.uuid4().hex
        ),
    )

from alphanovo.dataset.collate import Collator
from alphanovo.dataset.dataset import InMemoryDataset
from alphanovo.dataset.preprocessing import PreprocessingConfig
from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.context import ContextConfig
from alphanovo.tokenizers import Alphabet, BatchConverter

NO_SKIP_OPTION = "--no-skip"
LOG_LEVEL_OPTION = "--test-log-level"
SEED = 42


def pytest_addoption(parser) -> None:
    parser.addoption(
        NO_SKIP_OPTION,
        action="store_true",
        default=False,
        help="also run skipped tests",
    )
    parser.addoption(
        LOG_LEVEL_OPTION,
        action="store",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="set the logging level",
    )


def pytest_collection_modifyitems(config, items) -> None:
    if config.getoption(NO_SKIP_OPTION):
        for test in items:
            test.own_markers = [marker for marker in test.own_markers if marker.name not in ("skip", "skipif")]


@pytest.fixture(autouse=True)
def close_matplotlib_figures():
    """Drop every pyplot-registered figure a test leaves behind.

    ``pyplot`` keeps a process-global registry, so a figure that is created but never closed lives
    for the whole session. The per-test ``plt.close(fig)`` calls stay: they keep the working set
    small inside tests that build several figures, and they sit next to the assertions that own
    them. This fixture is the net underneath them, covering figures created by tests that raise
    before their explicit close and by tests that never had one.

    ``pyplot`` is only touched when a test has already imported it, so the suites that never draw
    pay nothing.
    """
    yield
    pyplot = sys.modules.get("matplotlib.pyplot")
    if pyplot is not None:
        pyplot.close("all")


@pytest.fixture(scope="session", autouse=True)
def set_random_seeds():
    """
    Set random seeds for reproducibility across all tests.

    This fixture sets seeds for:
    - Python's random module
    - NumPy
    - PyTorch (CPU and CUDA)

    Notes
    -----
    This is a session-scoped fixture that runs once before all tests,
    ensuring consistent behavior across test runs.

    For full multi-GPU reproducibility, also set these environment variables
    before running tests (done in tests/run_cluster.py):
    - CUBLAS_WORKSPACE_CONFIG=:4096:8
    - PYTHONHASHSEED=42
    """
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Use deterministic algorithms where available; warn (don't crash) if unavailable
    torch.use_deterministic_algorithms(mode=True, warn_only=True)
    lightning.seed_everything(SEED, workers=True)
    logger.info(f"Random seeds set to {SEED}")


@pytest.fixture(scope="session", autouse=True)
def setup_logging(request):
    logger.remove()
    log_level = request.config.getoption(LOG_LEVEL_OPTION)
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
        enqueue=False,  # Disable async logging to ensure immediate writes
    )

    # Every xdist worker opens this sink, and loguru's rotation/retention rename and
    # delete the file underneath them, so the path has to be per worker.
    worker_id = os.environ.get("PYTEST_XDIST_WORKER", "master")
    logger.add(
        f"./logs/tests/test_session_{worker_id}.log",
        rotation="1 day",
        retention="1 week",
        level=log_level,
        encoding="utf-8",
        enqueue=False,  # Disable async logging to ensure immediate writes
        backtrace=False,  # Disable backtrace to reduce overhead
    )
    logger.info(f"Logging level set to {log_level}")
    logger.info(f"Skipping tests operator set to {request.config.getoption(NO_SKIP_OPTION)}")
    return logger


@pytest.fixture
def caplog(caplog: LogCaptureFixture):
    """Override caplog to capture loguru logs.

    This fixture propagates loguru logs to pytest's caplog fixture,
    allowing tests to use caplog.text, caplog.records, etc. with loguru.

    See: https://loguru.readthedocs.io/en/stable/resources/migration.html
    """
    handler_id = logger.add(
        caplog.handler,
        format="{message}",
        level=0,
        filter=lambda record: record["level"].no >= caplog.handler.level,
        enqueue=False,
    )
    yield caplog
    logger.remove(handler_id)


@pytest.fixture(scope="session")
def alphabet():
    return Alphabet()


# Common test peptide sequences - reusable across tests
@pytest.fixture
def test_peptide_base():
    """Base test peptide sequence used extensively across tests."""
    return "PEPTIDE"


@pytest.fixture
def test_peptide_with_k():
    """Test peptide sequence with K at the end."""
    return "PEPTIDEK"


@pytest.fixture
def test_peptide_acde():
    """Test peptide sequence ACDE, used in fasta mapping tests."""
    return "ACDE"


@pytest.fixture
def test_peptide_acdil():
    """Test peptide sequence ACDIL, used in fasta mapping tests."""
    return "ACDIL"


@pytest.fixture
def test_peptide_acd():
    """Test peptide sequence ACD, used in fasta mapping tests."""
    return "ACD"


@pytest.fixture
def test_peptide_different():
    """Test peptide sequence that is completely different from base, used for negative tests."""
    return "QWERTYV"


@pytest.fixture(scope="session")
def exact_match_peptides():
    """Peptide pairs that are exact matches."""
    return [
        ("PEPTIDE", "PEPTIDE"),
        ("AAAA", "AAAA"),
    ]


@pytest.fixture(scope="session")
def exact_match_peptides_single_sequence():
    """Peptide pairs that are exact matches."""
    return [
        ("PEPTIDE", "PEPTIDE"),
    ]


@pytest.fixture(scope="session")
def different_order_peptides():
    """Peptide pairs with same AAs but different order."""
    return [
        ("PEPTIDE", "TIDEPEP"),
        ("AAAAGC", "GCAAAA"),
    ]


@pytest.fixture(scope="session")
def different_order_peptides_single_sequence():
    """Peptide pairs with same AAs but different order."""
    return [
        ("PEPTIDE", "TIDEPEP"),
    ]


@pytest.fixture(scope="session")
def substring_peptides():
    """Peptide pairs where one is substring of other."""
    return [
        ("PEPTIDE", "PEPT"),
        ("AAAAAA", "AAA"),
        ("PEPT", "PEPTIDE"),
        ("AAA", "AAAAAA"),
    ]


@pytest.fixture(scope="session")
def substring_peptides_single_sequence():
    """Peptide pairs where one is substring of other."""
    return [
        ("PEPTIDE", "PEPT"),
    ]


@pytest.fixture(scope="session")
def similar_peptides():
    """Peptide pairs that are similar but not identical."""
    return [
        ("PEPTIDE", "PEPTINE"),
        ("PEPTIDE", "PEPIDE"),
        ("PEPTIDE", "PEPTAIDE"),
    ]


@pytest.fixture(scope="session")
def similar_peptides_single_sequence():
    """Peptide pairs that are similar but not identical."""
    return [
        ("PEPTIDE", "PEPTINE"),
    ]


@pytest.fixture(scope="session")
def different_counts_peptides():
    """Peptide pairs with different AA counts."""
    return [
        ("PEPTIDE", "PEPPTIDE"),
        ("AAAAGC", "AAAAGCC"),
    ]


@pytest.fixture(scope="session")
def different_counts_peptides_single_sequence():
    """Peptide pairs with different AA counts."""
    return [
        ("PEPTIDE", "PEPPTIDE"),
    ]


@pytest.fixture(scope="session")
def completely_different_peptides():
    """Peptide pairs that are completely different."""
    return [
        ("PEPTIDE", "QRSVVWY"),
        ("AAAAAA", "GGGGGG"),
    ]


@pytest.fixture(scope="session")
def completely_different_peptides_single_sequence():
    """Peptide pairs that are completely different."""
    return [
        ("PEPTIDE", "QRSVVWY"),
    ]


@pytest.fixture(scope="session")
def corrupted_predicted_peptides(alphabet):
    """Peptide pairs that are completely different."""
    return [
        (
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
        ),
        (
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                    alphabet.padding_idx,
                    alphabet.padding_idx,
                ]
            ),
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                    11,
                    alphabet.padding_idx,
                ]
            ),
        ),
        (
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.padding_idx,
                    alphabet.padding_idx,
                    alphabet.padding_idx,
                ]
            ),
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                    11,
                    alphabet.padding_idx,
                ]
            ),
        ),
        (
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
            torch.tensor(
                [
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
        ),
    ]


@pytest.fixture(scope="session")
def corrupted_predicted_peptides_single_sequence(alphabet):
    """Peptide pairs that are completely different."""
    return [
        (
            torch.tensor(
                [
                    alphabet.cls_idx,
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
            torch.tensor(
                [
                    10,
                    10,
                    11,
                    11,
                    alphabet.eos_idx,
                ]
            ),
        ),
    ]


@pytest.fixture(scope="session")
def addition_of_repeating_substrings():
    """Peptide pairs with different AA counts."""
    return [
        ("PEPTIDE", "PEPTIDEPEP"),
        ("PEPTIDE", "PEPTIDEAPEP"),
    ]


@pytest.fixture(scope="session")
def mismatching_peptide_from_model():
    """Peptide pairs with different AA counts."""
    return [
        ("VVTSTLWDENEK", "VVTTTLWGEDADK"),
    ]


@pytest.fixture(scope="session")
def equivalent_peptides_masses(batch_converter):
    """Mass-equivalent peptides with I/L substitutions and deamidated N/Q."""
    _, truth = batch_converter(
        {
            "sequence": ["PEPTIDE", "PEPTINE", "PEPTIDQ", "PEPTINQ", "PEPTLDE"],
            "mods": ["", "Deamidated@N", "Deamidated@Q", "Deamidated@N;Deamidated@Q", ""],
            "mod_sites": ["", "6", "7", "6;7", ""],
        }
    )
    _, pred = batch_converter(
        {"sequence": ["PEPTLDE", "PEPTIDE", "PEPTIDE", "PEPTIDE", "PEPTIDE"], "mods": [""] * 5, "mod_sites": [""] * 5}
    )
    return list(zip(truth.split(1), pred.split(1), strict=True))


@pytest.fixture(scope="session")
def empty_peptides():
    """Empty peptide to check if this breaks the metrics logic."""
    return [
        ("", ""),
        ("", "PEPTIDE"),
        ("PEPTIDE", ""),
    ]


@pytest.fixture
def load_test_predictions():
    predictions_path = here() / "tests/test_data/peptide_predictions.csv"
    return pd.read_csv(predictions_path)


@pytest.fixture
def load_test_predictions_torch():
    preds = torch.load(here() / "tests/test_data/raw_predictions.pt", weights_only=True)
    target = torch.load(here() / "tests/test_data/raw_targets.pt", weights_only=True)
    return preds, target


@pytest.fixture(scope="session")
def test_data(alphabet):
    """Set up test environment with paths to test data.

    Session-scoped: the encoded tokens and loaded spectra are reference values that
    no consumer mutates, and rebuilding them per test re-ran four ``np.load`` calls
    and a redundant ``Alphabet()`` construction across ~35 invocations.
    """
    dataset_path = here() / "tests/test_data/"
    batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

    # Setup VHKPHK example
    test_vhkphk_sequence = "VHKPHK"
    test_vhkphk_mod_sites = ""
    test_vhkphk_mods = ""

    vhkphk_encoded = alphabet.encode(test_vhkphk_sequence, test_vhkphk_mods, test_vhkphk_mod_sites)
    expected_vhkphk_tokens = torch.tensor([alphabet.cls_idx, *vhkphk_encoded, alphabet.eos_idx])

    vhkphk_mzs = np.load(os.path.join(dataset_path, "vhkphk_mzs.npy"))
    vhkphk_intensities = np.load(os.path.join(dataset_path, "vhkphk_intensities.npy"))
    expected_vhkphk_spectrum = np.column_stack((vhkphk_mzs, vhkphk_intensities))

    test_rpisadsaimnpask_sequence = "RPISADSAIMNPASK"
    test_rpisadsaimnpask_mod_sites = "10"
    test_rpisadsaimnpask_mods = "Oxidation@M"

    rpisadsaimnpask_encoded = alphabet.encode(
        test_rpisadsaimnpask_sequence,
        test_rpisadsaimnpask_mods,
        test_rpisadsaimnpask_mod_sites,
    )
    expected_rpisadsaimnpask_tokens = torch.tensor([alphabet.cls_idx, *rpisadsaimnpask_encoded, alphabet.eos_idx])

    rpisadsaimnpask_mzs = np.load(os.path.join(dataset_path, "rpisadsaimnpask_mzs.npy"))
    rpisadsaimnpask_intensities = np.load(os.path.join(dataset_path, "rpisadsaimnpask_intensities.npy"))
    expected_rpisadsaimnpask_spectrum = np.column_stack((rpisadsaimnpask_mzs, rpisadsaimnpask_intensities))

    return {
        "dataset_path": dataset_path,
        "alphabet": alphabet,
        "batch_converter": batch_converter,
        "vhkphk": {
            "sequence": test_vhkphk_sequence,
            "mod_sites": test_vhkphk_mod_sites,
            "mods": test_vhkphk_mods,
            "expected_tokens": expected_vhkphk_tokens,
            "expected_spectrum": expected_vhkphk_spectrum,
        },
        "rpisadsaimnpask": {
            "sequence": test_rpisadsaimnpask_sequence,
            "mod_sites": test_rpisadsaimnpask_mod_sites,
            "mods": test_rpisadsaimnpask_mods,
            "expected_tokens": expected_rpisadsaimnpask_tokens,
            "expected_spectrum": expected_rpisadsaimnpask_spectrum,
        },
    }


@pytest.fixture(scope="session")
def peptides_with_confidence():
    """Peptide pairs with confidence scores for mass-based metrics."""
    return [
        (("PEPTIDE", "PEPTIDE"), 0.9),  # exact match, high confidence
        (("PEPTIDE", "PEPIDE"), 0.7),  # similar, medium confidence
        (("PEPTIDE", "QRSVVWY"), 0.3),  # completely different, low confidence
        (("AAAA", "AAAA"), 0.95),  # exact match, very high confidence
        (("AAAA", "GGGG"), 0.1),  # completely different, very low confidence
    ]


@pytest.fixture(scope="session")
def peptides_with_confidence_single():
    """Single peptide pair with confidence for mass-based metrics."""
    return [
        (("PEPTIDE", "PEPTIDE"), 0.9),
    ]


@pytest.fixture(scope="session")
def peptides_with_confidence_masses(batch_converter, equivalent_peptides_masses):
    """Peptide pairs with confidence and mass equivalences."""
    _, different = batch_converter({"sequence": ["QRSVVWY"], "mods": [""], "mod_sites": [""]})
    return [
        (equivalent_peptides_masses[0], 0.8),
        (equivalent_peptides_masses[1], 0.7),
        ((equivalent_peptides_masses[0][0], different), 0.2),
    ]


@pytest.fixture(scope="session")
def peptides_with_precursor_info():
    """Peptide pairs with precursor m/z and charge information."""

    peptides = [
        ("PEPTIDE", "PEPTIDE"),
        ("PEPTIDE", "PEPIDE"),
        ("AAAA", "AAAA"),
        ("AAAA", "GGGG"),
    ]

    precursor_info = []
    for i, (truth, pred) in enumerate(peptides):
        charge = 2
        base_mz = 400.0 + i * 50.0
        measured_mz = base_mz + np.random.normal(0, 0.001)  # noqa: NPY002

        precursor_info.append(
            {
                "truth": truth,
                "pred": pred,
                "precursor_mz": measured_mz,
                "precursor_charge": charge,
            }
        )

    return precursor_info


@pytest.fixture(scope="session")
def peptides_with_precursor_info_single():
    """Single peptide pair with precursor information."""
    return [
        {
            "truth": "PEPTIDE",
            "pred": "PEPTIDE",
            "precursor_mz": 400.123,
            "precursor_charge": 2,
        }
    ]


@pytest.fixture(scope="session")
def empty_peptides_with_mass_data():
    """Empty peptide cases with mock mass data."""
    return [
        {
            "truth": "",
            "pred": "",
            "confidence": 0.0,
            "precursor_mz": 500.0,
            "precursor_charge": 2,
        },
        {
            "truth": "",
            "pred": "PEPTIDE",
            "confidence": 0.2,
            "precursor_mz": 400.0,
            "precursor_charge": 2,
        },
        {
            "truth": "PEPTIDE",
            "pred": "",
            "confidence": 0.1,
            "precursor_mz": 600.0,
            "precursor_charge": 2,
        },
    ]


@pytest.fixture
def hydra_config():
    """Fixture to provide Hydra config with customizable overrides."""

    def _get_config(config_name="train", overrides=None):
        with initialize(version_base="1.3", config_path="../config"):
            return compose(config_name=config_name, overrides=overrides or [])

    return _get_config


@pytest.fixture
def test_config(hydra_config):
    """Fixture providing common test config settings with override capability."""

    def _get_test_config(config_name="train", overrides=None):
        config = hydra_config(config_name=config_name, overrides=overrides)

        config.training.warmup_iters = 0.05
        config.training.max_epochs = 2
        config.loaders.train_batch_size = 32
        config.training.accumulate_grad_batches = 4
        config.debug.enable = False
        config.compute.devices = "auto"
        config.compute.num_nodes = 1

        config.logs.wandb.enable = False
        config.logs.comet.enable = False
        config.logs.system_resource_logger = False
        config.logs.model_summary.enable = False
        config.logs.memory_usage.enable = False
        config.training.checkpoint.save_top_k = None

        return config

    return _get_test_config


@pytest.fixture
def minimal_config(tmp_path):
    """Load test config from YAML files using Hydra.

    This fixture uses the test.yaml config and its dependencies from the config/ folder.
    """
    config_dir = str(here() / "config")

    with initialize_config_dir(version_base="1.3", config_dir=config_dir):
        cfg = compose(config_name="test")

        cfg.logs.path = str(tmp_path / "logs")
        cfg.logs.csv.save_dir = str(tmp_path / "csv")
        cfg.logs.tb.save_dir = str(tmp_path / "tensorboard")
        cfg.logs.wandb.save_dir = str(tmp_path / "wandb")
        cfg.training.checkpoint.model_save_folder_path = str(tmp_path / "checkpoints")
        cfg.inference.model.checkpoint = str(tmp_path / "model.ckpt")

        return cfg


@pytest.fixture(scope="session")
def batch_converter(alphabet):
    """Provide the production batch encoder."""
    return BatchConverter(alphabet)


@pytest.fixture(scope="session")
def _spectra_dataset_cache() -> dict[tuple[int, bool], InMemoryDataset]:
    """Session cache of the HDF-backed datasets used to build test batches.

    Constructing an ``InMemoryDataset`` re-reads ``Homo_sapiens.hdf`` and opens it
    twice more for column discovery; ``create_test_batch`` has enough callers that
    the read, not the model forward, dominated their setup cost on GPFS. Only
    ``n_peaks`` and ``enable_peak_features`` change the resulting spectra, so the
    dataset is keyed on those two values.

    Sharing one instance is safe because the dataset is read-only: ``__getitem__``
    slices the frame and ``_build_item`` allocates a fresh item dict per call, so no
    test can observe another test's mutations through it.
    """
    return {}


@pytest.fixture
def create_test_batch(alphabet, _spectra_dataset_cache):
    """Create a test batch for AlphaNovo models using real data from HDF files.

    Loads actual spectra and sequences from tests/test_data/Homo_sapiens.hdf
    instead of generating random data.

    Parameters
    ----------
    alphabet : Alphabet
        The alphabet instance for tokenization.
    _spectra_dataset_cache : dict
        Session-scoped dataset cache keyed by ``(n_peaks, enable_peak_features)``.

    Returns
    -------
    callable
        A function that creates a BatchDict with real data.

    Notes
    -----
    This fixture uses a closure pattern: the outer fixture receives `alphabet` via
    pytest's dependency injection, and the inner function captures it in its closure.
    This allows:
    1. The fixture to receive dependencies (alphabet) from pytest's fixture system
    2. Tests to call the returned function with parameters (batch_size, n_peaks)
    3. The inner function to access `alphabet` without it being passed as a parameter
    Without this nesting, we couldn't both inject dependencies AND allow test
    parameterization, since pytest fixtures can't accept parameters from test functions.

    The dataset is cached across the session but the returned batch is rebuilt on
    every call, because consumers mutate it (for example assigning ``gt_tokens``).
    """

    def _create_test_batch(batch_size=2, n_peaks=100, *, enable_peak_features=False) -> BatchDict:
        """Create a test batch using real data from HDF files.

        Parameters
        ----------
        batch_size : int, optional
            Number of samples in the batch (default: 2).
        n_peaks : int, optional
            Maximum number of peaks per spectrum (default: 100).
        enable_peak_features : bool, optional
            Whether the dataset should compute engineered peak features
            (default: False, matching the production default).

        Returns
        -------
        BatchDict
            A dictionary containing spectra, precursors, gt_tokens, and spec_idx.
        """
        key = (n_peaks, enable_peak_features)
        dataset = _spectra_dataset_cache.get(key)
        if dataset is None:
            dataset = InMemoryDataset(
                str(here() / "tests/test_data/Homo_sapiens.hdf"),
                preprocessing=PreprocessingConfig(n_peaks=n_peaks),
                is_preprocessed=False,
                enable_peak_features=enable_peak_features,
                load_isolation_windows=True,
            )
            _spectra_dataset_cache[key] = dataset

        batch = [dataset[i] for i in range(min(batch_size, len(dataset)))]

        return Collator(alphabet)(batch)

    return _create_test_batch


@pytest.fixture
def mock_trainer() -> MagicMock:
    """Create a mock Lightning Trainer for unit tests."""
    trainer = MagicMock()
    trainer.precision = "32-true"
    trainer.world_size = 1
    return trainer


@pytest.fixture
def tiny_model_kwargs(alphabet: Alphabet) -> dict:
    """Base keyword arguments for creating a tiny AlphaNovo model.

    Tests can override specific keys via ``{**tiny_model_kwargs, "key": value}``.
    """
    return {
        "alphabet": alphabet,
        "dim_model": 16,
        "n_head": 4,
        "n_layers": 1,
        "dim_feedforward": 32,
        "num_return_sequences": 1,
        "n_beams": 1,
        "max_length": 20,
        "context_config": ContextConfig(enabled=False),
    }


@pytest.fixture(name="alphanovo_model")
def tiny_alphanovo_model(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> AlphaNovo:
    """Create a tiny AlphaNovo model for testing."""
    model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16, "num_return_sequences": 2, "n_beams": 2})
    model._trainer = mock_trainer
    return model


@pytest.fixture(name="greedy_alphanovo_model")
def greedy_alphanovo_model(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> AlphaNovo:
    """Create a tiny AlphaNovo model configured for greedy (single-beam) decoding.

    With ``beam_indices`` absent, ``compute_transition_scores`` traces each row
    independently, exercising ``_compute_sequence_scores_from_token_scores``
    without beam reshuffling.
    """
    model = AlphaNovo(**{**tiny_model_kwargs, "dim_feedforward": 16, "num_return_sequences": 1, "n_beams": 1})
    model._trainer = mock_trainer
    return model


@pytest.fixture
def converter_label_cases():
    return {
        "absent": (None, None, False),
        "empty": ("", ("", "", ""), False),
        "whitespace": (" \t ", (" \t ", " ", ""), False),
        "invalid-residue": ("PEPXIDE", ("PEPXIDE", "", ""), True),
        "unknown-mod": ("M[Unknown]PEP", ("MPEP", "Unknown@M", "1"), True),
        "invalid-site": ("PEP-[Acetyl]", ("PEP", "Acetyl@Any_N-term", "-1"), True),
        "valid": ("M[Oxidation]PEPTIDE", ("MPEPTIDE", "Oxidation@M", "1"), False),
    }


@pytest.fixture(params=["absent", "empty", "whitespace", "invalid-residue", "unknown-mod", "invalid-site", "valid"])
def converter_label_case(request, converter_label_cases):
    return converter_label_cases[request.param]


@pytest.fixture(params=["absent", "unknown-mod", "valid"])
def converter_integration_label_case(request, converter_label_cases):
    return converter_label_cases[request.param]


@pytest.fixture
def repaired_reference_pair(tmp_path):
    """Keep obsolete labels, certified full-precision targets, and one strict row."""
    mgf_dir = tmp_path / "mgf"
    hdf_dir = tmp_path / "hdf"
    source_dir = tmp_path / "source"
    for directory in (mgf_dir, hdf_dir, source_dir):
        directory.mkdir()
    mgf = mgf_dir / "repaired.mgf"
    mgf.write_text(
        "BEGIN IONS\nTITLE=first\nPEPMASS=500\nCHARGE=2+\nSEQ=E-17.027PEPTIDE\nEND IONS\n"
        "BEGIN IONS\nTITLE=second\nPEPMASS=600\nCHARGE=3+\nSEQ=AM-29.993PEPTIDE\nEND IONS\n"
        "BEGIN IONS\nTITLE=third\nPEPMASS=700\nCHARGE=2+\nSEQ=PEPTIDE\nEND IONS\n"
    )
    sequences = ["EPEPTIDE", "AMPEPTIDE", "PEPTIDE"]
    mods = ["Glu->pyro-Glu@E^Any_N-term", "MassShift:-29.992806@M", ""]
    old_mods = ["Gln->pyro-Glu@Q^Any_N-term", "Met->Hse@M^Any_C-term"]
    sites = ["1", "2", ""]
    hdf = hdf_dir / "repaired.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for field, values in {
            "sequence": np.asarray(sequences, dtype="S"),
            "mods": np.asarray(mods, dtype="S"),
            "mod_sites": np.asarray(sites, dtype="S"),
            "charge": [2, 3, 2],
            "precursor_mz": [500.0, 600.0, 700.0],
            "spec_idx": [0, 1, 2],
            "mod_seq_hash": [11, 12, 13],
            "mod_seq_charge_hash": [13, 15, 15],
        }.items():
            group.create_dataset(field, data=values)
    producer = tmp_path / "producer.py"
    producer.write_text("# Immutable historical producer fixture.\n")
    shard = source_dir / "data-00000.arrow"
    shard.write_bytes(b"immutable source shard fixture")

    report = {
        "schema_version": 2,
        "cell_root": str(tmp_path),
        "source_root": str(source_dir),
        "producer": {"path": str(producer)},
        "inputs": ["mgf/repaired.mgf", "hdf/repaired.hdf"],
        "outputs": ["hdf/repaired.hdf"],
        "source_shards": [shard.name],
        "unchanged": {"mgf": {"repaired": "mgf/repaired.mgf"}},
        "counts": {"approved_annotation_repair": 2},
        "expected_counts": {"approved_annotation_repair": 2},
        "patches": [
            {
                "stratum": "repaired",
                "row": row,
                "sequence": sequences[row],
                "charge": [2, 3][row],
                "old_mods": old_mods[row],
                "new_mods": mods[row],
                "mod_sites": sites[row],
                "old_mod_seq_hash": 11 + row,
                "new_mod_seq_hash": 11 + row,
                "old_mod_seq_charge_hash": [13, 15][row],
                "new_mod_seq_charge_hash": [13, 15][row],
                "reason": "approved_annotation_repair",
                "source": {
                    "shard": shard.name,
                    "row": row,
                    "mods": old_mods[row],
                    "mod_sites": sites[row],
                    "mod_seq_hash": 11 + row,
                    "mod_seq_charge_hash": [13, 15][row],
                },
            }
            for row in range(2)
        ],
    }
    manifest = tmp_path / "reference_repair.json"
    manifest.write_text(json.dumps(report))
    return {"mgf": mgf, "hdf": hdf, "manifest": manifest, "producer": producer, "shard": shard, "report": report}


@pytest.fixture
def submitit_scheduler(monkeypatch):
    """Capture actual Submitit batch scripts without invoking a scheduler."""
    state = SimpleNamespace(scripts=[], preflights=[], preflight_results=[], error=None, before_submit=None)
    original_run = subprocess.run

    def submit(command):
        assert command.command[0] == "sbatch"
        if state.before_submit is not None:
            state.before_submit()
        state.scripts.append(Path(command.command[1]).read_text())
        if state.error is not None:
            raise state.error
        return "Submitted batch job 123"

    def run(command, *args, **kwargs):
        if command == ["sbatch", "--test-only"]:
            assert kwargs["timeout"] <= 30
            state.preflights.append(kwargs["input"])
            result = state.preflight_results.pop(0) if state.preflight_results else (0, "", "")
            if isinstance(result, BaseException):
                raise result
            return subprocess.CompletedProcess(command, *result)
        return original_run(command, *args, **kwargs)

    monkeypatch.setattr(SlurmExecutor, "affinity", classmethod(lambda cls: 2))
    monkeypatch.setattr(submitit_utils.CommandFunction, "__call__", submit)
    monkeypatch.setattr(subprocess, "run", run)
    return state
