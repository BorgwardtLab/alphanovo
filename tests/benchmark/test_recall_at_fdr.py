"""Regression tests for C1, C4/H2, and H8 scoring correctness fixes."""

import textwrap

import numpy as np
import pytest
import torch

from alphanovo.tokenizers import Alphabet, BatchConverter
from alphanovo.utils.metrics import MassRecallAtFDR, recall_at_fdr
from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    _load_ground_truth,
    process_file_pair,
    process_prediction_folder,
)


def _tokenize(seqs: list[str]) -> torch.Tensor:
    alphabet = Alphabet()
    batch_converter = BatchConverter(alphabet)
    batch = {"sequence": seqs, "mods": [""] * len(seqs), "mod_sites": [""] * len(seqs)}
    _, tokens = batch_converter(batch)
    return tokens


class TestC1NaNConfidenceFiltering:
    """Regression test for C1: empty/dropped predictions must not depress recall@FDR."""

    def test_nan_confidence_excluded_from_recall_ranking(self) -> None:
        """NaN confidence rows are excluded from the recall@FDR ranking.

        Before the fix, a failed prediction with high confidence was ranked first,
        which reduced precision so it never crossed (1 - FDR), and recall was
        reported as 0.0 for all valid predictions.  After the fix, the NaN entry
        is filtered and the three correct matches are ranked alone, giving a
        recall of 1.0 at FDR=0.05.
        """
        targets = _tokenize(["ACDE", "ACDE", "ACDE"])
        preds = _tokenize(["ACDE", "ACDE", "ACDE"])

        # One extra "empty" prediction represented as NaN confidence (the failed row).
        # We extend targets and preds with an all-pad row so shapes match the
        # three-valid + one-invalid structure without touching tokenization.
        pad_row = torch.zeros(1, preds.shape[1], dtype=preds.dtype)
        targets_ext = torch.cat([targets, pad_row], dim=0)
        preds_ext = torch.cat([preds, pad_row], dim=0)

        # The failed prediction carries NaN confidence; the three correct ones have high scores.
        confidences = [0.9, 0.8, 0.7, float("nan")]

        metric = MassRecallAtFDR(alphabet=Alphabet(), fdr=0.05)
        recall, _threshold = metric.find_recall_at_fdr(targets_ext, preds_ext, confidences, fdr=0.05)

        assert recall > 0.0, (
            "recall@FDR should be > 0 when correct predictions exist; NaN confidence row must not depress precision"
        )


class TestDenominatorConsistency:
    """Regression test: NaN-confidence predictions count as misses in the recall denominator."""

    def test_nan_prediction_counted_as_miss_in_denominator(self) -> None:
        """Empty/NaN-confidence predictions must lower recall relative to a correct prediction.

        Batch A: 3 correct predictions + 1 NaN-confidence (empty) prediction.
        Expected recall = 3/4 = 0.75: the empty slot counts as a miss in the
        denominator (N_total=4), not as an invisible entry.

        Batch B: 4 correct predictions (all high confidence).
        Expected recall = 4/4 = 1.0.

        Batch A recall must be strictly lower than Batch B recall.
        """
        targets_3 = _tokenize(["ACDE", "ACDE", "ACDE"])
        preds_3 = _tokenize(["ACDE", "ACDE", "ACDE"])
        pad_row = torch.zeros(1, preds_3.shape[1], dtype=preds_3.dtype)

        # Batch A: 3 correct + 1 empty (NaN confidence)
        targets_a = torch.cat([targets_3, pad_row], dim=0)
        preds_a = torch.cat([preds_3, pad_row], dim=0)
        conf_a = [0.9, 0.8, 0.7, float("nan")]

        # Batch B: 4 correct
        targets_b = torch.cat([targets_3, _tokenize(["ACDE"])], dim=0)
        preds_b = torch.cat([preds_3, _tokenize(["ACDE"])], dim=0)
        conf_b = [0.9, 0.8, 0.7, 0.6]

        metric = MassRecallAtFDR(alphabet=Alphabet(), fdr=0.05)

        recall_a, _ = metric.find_recall_at_fdr(targets_a, preds_a, conf_a, fdr=0.05)
        recall_b, _ = metric.find_recall_at_fdr(targets_b, preds_b, conf_b, fdr=0.05)

        assert recall_a == pytest.approx(0.75), f"Expected 3/4=0.75, got {recall_a}"
        assert recall_b == pytest.approx(1.0), f"Expected 4/4=1.0, got {recall_b}"
        assert recall_a < recall_b, "NaN-confidence prediction must lower recall vs all-correct batch"


class TestRecallAtFDRSelection:
    """Regression tests for attainable confidence-threshold selection."""

    def test_recovers_after_nonmonotonic_prefix_precision(self) -> None:
        """A later eligible prefix must be found after precision temporarily fails."""
        matches = [True, False, False, True, True, True, True]
        confidence = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]

        recall, threshold = recall_at_fdr(matches, confidence, fdr=0.4)

        assert recall == pytest.approx(5 / 7)
        assert threshold == pytest.approx(0.3)

    def test_precision_equal_to_target_is_eligible(self) -> None:
        """The FDR boundary is inclusive."""
        recall, threshold = recall_at_fdr(
            [True, True, False, False],
            [0.9, 0.8, 0.7, 0.6],
            fdr=0.5,
        )

        assert recall == pytest.approx(0.5)
        assert threshold == pytest.approx(0.6)

    def test_confidence_ties_are_evaluated_as_complete_groups(self) -> None:
        """Rows at one threshold cannot be partially accepted."""
        recall, threshold = recall_at_fdr(
            [True, False, True, True],
            [0.9, 0.9, 0.8, 0.8],
            fdr=0.25,
        )

        assert recall == pytest.approx(0.75)
        assert threshold == pytest.approx(0.8)

    def test_nan_confidence_keeps_full_denominator(self) -> None:
        """Dropping a NaN score from ranking must not drop its target from recall."""
        recall, threshold = recall_at_fdr(
            [True, True],
            [0.9, np.nan],
        )

        assert recall == pytest.approx(0.5)
        assert threshold == pytest.approx(0.9)

    @pytest.mark.parametrize(
        ("matches", "confidence"),
        [
            ([False, True], [0.9, 0.8]),
            ([], []),
            ([True, True], [np.nan, np.nan]),
        ],
    )
    def test_no_qualifying_group_returns_sentinel(self, matches, confidence) -> None:
        """Failed, empty, and all-NaN rankings share the documented sentinel."""
        assert recall_at_fdr(matches, confidence, fdr=0.05) == (0.0, 1.0)

    def test_weighted_rows_use_weights_for_precision_and_recall(self) -> None:
        """Bootstrap multiplicities define both selected precision and recall."""
        recall, threshold = recall_at_fdr(
            [True, False],
            [0.9, 0.8],
            fdr=0.25,
            weights=[3, 1],
            denominator=4,
        )

        assert recall == pytest.approx(0.75)
        assert threshold == pytest.approx(0.8)

    def test_precomputed_order_matches_internal_ranking(self) -> None:
        """A validated precomputed ranking preserves tie and NaN behavior."""
        matches = np.array([True, False, True, True])
        confidence = np.array([0.8, np.nan, 0.9, 0.8])
        order = np.argsort(-confidence, kind="stable")

        expected = recall_at_fdr(matches, confidence, fdr=0.25)

        assert recall_at_fdr(matches, confidence, fdr=0.25, order=order) == expected

    def test_precomputed_order_must_be_a_permutation(self) -> None:
        """Repeated ranking indices fail loudly instead of changing weights."""
        with pytest.raises(ValueError, match="permutation"):
            recall_at_fdr([True, False], [0.9, 0.8], order=[0, 0])


class TestC4H2GTParseFailureFailsSoft:
    """Regression test for C4/H2: unparseable ground-truth is flagged and excluded uniformly.

    The consistent-denominator concern is met by dropping the failed ground-truth
    rows (and their paired prediction rows) at identical positions for every
    model, since the ground truth is shared per cell. Aborting the whole cell
    (the previous behavior) instead lost all metrics for otherwise-scoreable
    spectra, e.g. the malformed ``-147.053E...`` / ``-145.085Q...`` N-terminal
    encodings present in the leaked/balanced cells.
    """

    def test_load_ground_truth_flags_invalid_sequence_without_raising(self, tmp_path) -> None:
        """_load_ground_truth returns the parse-failed mask instead of raising."""
        mgf_content = textwrap.dedent("""\
            BEGIN IONS
            SEQ=[+invalid_mod]ACDE
            PEPMASS=500.0
            CHARGE=2+
            END IONS
        """)
        mgf_path = tmp_path / "bad_gt.mgf"
        mgf_path.write_text(mgf_content)

        _sequences, _mods, _sites, _prec_mz, _prec_charge, parse_failed = _load_ground_truth(str(mgf_path))
        assert parse_failed == [True]


class TestH8CountMismatchRaises:
    """Regression test for H8: prediction/GT count mismatch must raise, not silently skip."""

    def test_process_file_pair_raises_on_count_mismatch(self, tmp_path) -> None:
        """process_file_pair raises ValueError when prediction count != GT count.

        Before the fix the mismatch was only logged and None was returned,
        allowing partial (incomplete) results to appear as if they were correct.
        """
        mgf_content = textwrap.dedent("""\
            BEGIN IONS
            SEQ=ACDE
            PEPMASS=500.0
            CHARGE=2+
            END IONS

            BEGIN IONS
            SEQ=PEPTIDE
            PEPMASS=700.0
            CHARGE=2+
            END IONS
        """)
        mgf_path = tmp_path / "gt.mgf"
        mgf_path.write_text(mgf_content)

        pred_path = tmp_path / "preds.csv"
        pred_path.write_text("")

        def mock_loader(_path: str):
            """Return 3 predictions for a 2-entry GT file."""
            return LoadedPredictions(
                sequences=["ACDE", "PEPTIDE", "EXTRA"],
                mods=["", "", ""],
                mod_sites=["", "", ""],
                confidence=None,
                index_addressed=True,
            )

        with pytest.raises(ValueError, match="Sequence count mismatch"):
            process_file_pair(str(pred_path), str(mgf_path), mock_loader)


class TestH8MissingMgfRaises:
    """Regression test for H8: missing MGF file must raise FileNotFoundError."""

    def test_process_prediction_folder_raises_on_missing_mgf(self, tmp_path) -> None:
        """process_prediction_folder raises FileNotFoundError when the MGF for a prediction file is absent.

        Before the fix, a missing MGF would cause a cryptic downstream error or
        silent data loss; after the fix it raises immediately with an informative message.
        """
        pred_dir = tmp_path / "preds"
        pred_dir.mkdir()
        mgf_dir = tmp_path / "mgf"
        mgf_dir.mkdir()

        (pred_dir / "myspecies.csv").write_text("")

        def mock_loader(_path: str):
            return LoadedPredictions(
                sequences=["ACDE"],
                mods=[""],
                mod_sites=[""],
                confidence=None,
                index_addressed=False,
            )

        with pytest.raises(FileNotFoundError, match="MGF file not found"):
            process_prediction_folder(
                str(pred_dir),
                str(mgf_dir),
                str(tmp_path / "out.csv"),
                ".csv",
                mock_loader,
            )
