import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from loguru import logger
from pyprojroot import here
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphapeptseq.constants import TOKENS
from alphapeptseq.tokenizers import (
    Alphabet,
    BatchConverter,
)
from alphapeptseq.utils.metrics import (
    AminoAcidMetric,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
)

NO_SKIP_OPTION = "--no-skip"
LOG_LEVEL_OPTION = "--test-log-level"


def pytest_addoption(parser):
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


def pytest_collection_modifyitems(config, items):
    if config.getoption(NO_SKIP_OPTION):
        for test in items:
            test.own_markers = [
                marker
                for marker in test.own_markers
                if marker.name not in ("skip", "skipif")
            ]


@pytest.fixture(scope="session", autouse=True)
def setup_logging(request):
    logger.remove()  # Remove existing handlers
    log_level = request.config.getoption(LOG_LEVEL_OPTION)
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=log_level,
    )

    logger.add(
        "./logs/tests/test_session.log",
        rotation="1 day",
        retention="1 week",
        level=log_level,
        encoding="utf-8",
    )
    logger.info(f"Logging level set to {log_level}")
    logger.info(
        f"Skipping tests operator set to {request.config.getoption(NO_SKIP_OPTION)}"
    )
    return logger


@pytest.fixture(scope="session")
def alphabet():
    return Alphabet(TOKENS)


@pytest.fixture(scope="session")
def exact_match_peptides(alphabet):
    """Peptide pairs that are exact matches"""
    return [
        ("PEPTIDE", "PEPTIDE"),
        ("AAAA", "AAAA"),
    ]


@pytest.fixture(scope="session")
def exact_match_peptides_single_sequence(alphabet):
    """Peptide pairs that are exact matches"""
    return [
        ("PEPTIDE", "PEPTIDE"),
    ]


@pytest.fixture(scope="session")
def different_order_peptides():
    """Peptide pairs with same AAs but different order"""
    return [
        ("PEPTIDE", "TIDEPEP"),
        ("AAAABC", "BCAAAA"),
    ]


@pytest.fixture(scope="session")
def different_order_peptides_single_sequence(alphabet):
    """Peptide pairs with same AAs but different order"""
    return [
        ("PEPTIDE", "TIDEPEP"),
    ]


@pytest.fixture(scope="session")
def substring_peptides():
    """Peptide pairs where one is substring of other"""
    return [
        ("PEPTIDE", "PEPT"),
        ("AAAAAA", "AAA"),
        ("PEPT", "PEPTIDE"),
        ("AAA", "AAAAAA"),
    ]


@pytest.fixture(scope="session")
def substring_peptides_single_sequence(alphabet):
    """Peptide pairs where one is substring of other"""
    return [
        ("PEPTIDE", "PEPT"),
    ]


@pytest.fixture(scope="session")
def similar_peptides():
    """Peptide pairs that are similar but not identical"""
    return [
        ("PEPTIDE", "PEPTINE"),
        ("PEPTIDE", "PEPIDE"),
        ("PEPTIDE", "PEPTAIDE"),
    ]


@pytest.fixture(scope="session")
def similar_peptides_single_sequence(alphabet):
    """Peptide pairs that are similar but not identical"""
    return [
        ("PEPTIDE", "PEPTINE"),
    ]


@pytest.fixture(scope="session")
def different_counts_peptides():
    """Peptide pairs with different AA counts"""
    return [
        ("PEPTIDE", "PEPPTIDE"),
        ("AAAABC", "AAAABCC"),
    ]


@pytest.fixture(scope="session")
def different_counts_peptides_single_sequence(alphabet):
    """Peptide pairs with different AA counts"""
    return [
        ("PEPTIDE", "PEPPTIDE"),
    ]


@pytest.fixture(scope="session")
def completely_different_peptides():
    """Peptide pairs that are completely different"""
    return [
        ("PEPTIDE", "QRSVVWX"),
        ("AAAAAA", "BBBBBB"),
    ]


@pytest.fixture(scope="session")
def completely_different_peptides_single_sequence(alphabet):
    """Peptide pairs that are completely different"""
    return [
        ("PEPTIDE", "QRSVVWX"),
    ]


@pytest.fixture(scope="session")
def corrupted_predicted_peptides(alphabet):
    """Peptide pairs that are completely different"""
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
    """Peptide pairs that are completely different"""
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
    """Peptide pairs with different AA counts"""
    return [
        ("PEPTIDE", "PEPTIDEPEP"),
        ("PEPTIDE", "PEPTIDEAPEP"),
    ]


@pytest.fixture(scope="session")
def addition_of_repeating_substrings_single_sequence(alphabet):
    """Peptide pairs with different AA counts"""
    return [
        ("PEPTIDE", "PEPTIDEPEP"),
    ]


@pytest.fixture(scope="session")
def mismatching_peptide_from_model():
    """Peptide pairs with different AA counts"""
    return [
        ("VVTSTLWDENEK", "VVTTTLWGEDADK"),
    ]


@pytest.fixture(scope="session")
def equivalent_peptides_masses():
    """Peptide pairs with different AA counts"""
    return [
        ("PEPTIDE", "PEPTLDE"),
        ("PEPTI[Deamidated@N]E", "PEPTIDE"),
        ("PEPTID[Deamidated@Q]", "PEPTIDE"),
        ("PEPTI[Deamidated@N][Deamidated@Q]", "PEPTIDE"),
        ("PEPTLDE", "PEPTIDE"),
    ]


@pytest.fixture(scope="session")
def empty_peptides():
    """Empty peptide to check if this breaks the metrics logic"""
    return [
        ("", ""),
        ("", "PEPTIDE"),
        ("PEPTIDE", ""),
    ]


@pytest.fixture
def load_test_predictions():
    predictions_path = here() / "tests/test_data/peptide_predictions.csv"
    df = pd.read_csv(predictions_path)
    return df


@pytest.fixture
def load_test_predictions_torch():
    preds = torch.load(
        here() / "tests/test_data/raw_predictions.pt", weights_only=True
    )
    target = torch.load(
        here() / "tests/test_data/raw_targets.pt", weights_only=True
    )
    return preds, target


@pytest.fixture
def test_data():
    """Set up test environment with paths to test data."""
    dataset_path = here() / "tests/test_data/"
    alphabet = Alphabet(TOKENS)
    batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

    # Setup VHKPHK example
    test_vhkphk_sequence = "VHKPHK"
    test_vhkphk_mod_sites = ""
    test_vhkphk_mods = ""

    expected_vhkphk_tokens = torch.tensor([2, 25, 12, 14, 19, 12, 14, 4])
    expected_vhkphk_precursor = np.array(
        [744.4404296875, 2.0, 373.2275085449219]
    )

    vhkphk_mzs = np.load(os.path.join(dataset_path, "vhkphk_mzs.npy"))
    vhkphk_intensities = np.load(
        os.path.join(dataset_path, "vhkphk_intensities.npy")
    )
    expected_vhkphk_spectrum = np.column_stack((vhkphk_mzs, vhkphk_intensities))

    test_rpisadsaimnpask_sequence = "RPISADSAIMNPASK"
    test_rpisadsaimnpask_mod_sites = "10"
    test_rpisadsaimnpask_mods = "Oxidation@M"

    expected_rpisadsaimnpask_tokens = torch.tensor(
        [2, 21, 19, 13, 22, 6, 8, 22, 6, 13, 39, 17, 19, 6, 22, 14, 4]
    )
    expected_rpisadsaimnpask_precursor = np.array(
        [1573.7925640898432, 3.0, 525.604797363281]
    )

    rpisadsaimnpask_mzs = np.load(
        os.path.join(dataset_path, "rpisadsaimnpask_mzs.npy")
    )
    rpisadsaimnpask_intensities = np.load(
        os.path.join(dataset_path, "rpisadsaimnpask_intensities.npy")
    )
    expected_rpisadsaimnpask_spectrum = np.column_stack(
        (rpisadsaimnpask_mzs, rpisadsaimnpask_intensities)
    )

    return {
        "dataset_path": dataset_path,
        "alphabet": alphabet,
        "batch_converter": batch_converter,
        "vhkphk": {
            "sequence": test_vhkphk_sequence,
            "mod_sites": test_vhkphk_mod_sites,
            "mods": test_vhkphk_mods,
            "expected_tokens": expected_vhkphk_tokens,
            "expected_precursor": expected_vhkphk_precursor,
            "expected_spectrum": expected_vhkphk_spectrum,
        },
        "rpisadsaimnpask": {
            "sequence": test_rpisadsaimnpask_sequence,
            "mod_sites": test_rpisadsaimnpask_mod_sites,
            "mods": test_rpisadsaimnpask_mods,
            "expected_tokens": expected_rpisadsaimnpask_tokens,
            "expected_precursor": expected_rpisadsaimnpask_precursor,
            "expected_spectrum": expected_rpisadsaimnpask_spectrum,
        },
    }


@pytest.fixture
def metrics():
    return {
        "recovery": PeptideRecovery(alphabet=alphabet),
        "levenshtein": PeptideLevenshtein(alphabet=alphabet),
        "jaccard": PeptideJaccard(alphabet=alphabet),
        "jaccard_count": PeptideJaccardCount(alphabet=alphabet),
        "f1_score": AminoAcidMetric(
            MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        "accuracy": AminoAcidMetric(
            MulticlassAccuracy,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        "precision": AminoAcidMetric(
            MulticlassPrecision,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        "recall": AminoAcidMetric(
            MulticlassRecall,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
    }
