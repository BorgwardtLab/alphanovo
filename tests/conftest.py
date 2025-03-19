import sys

import pytest
import torch
from loguru import logger

from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens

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
    logger.success(f"Logging level set to {log_level}")
    logger.success(
        f"Skipping tests operator set to {request.config.getoption(NO_SKIP_OPTION)}"
    )
    return logger


@pytest.fixture(scope="session")
def alphabet():
    return Alphabet(tokens)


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
                    11,  # Suppose there is an EOS happening here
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
                    11,  # Suppose there is an EOS happening here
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
