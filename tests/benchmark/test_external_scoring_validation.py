"""External prediction scoring rejects invalid or incomplete inputs."""

import textwrap

import pytest

from external_model_evals.external_model_helpers import (
    LoadedPredictions,
    prepare_ground_truth,
    process_file_pair,
    process_prediction_folder,
)


class TestInvalidReferencesFailScoring:
    """Invalid reference chemistry requires repair before metric calculation."""

    def test_unparseable_ground_truth_requires_regeneration(self, tmp_path) -> None:
        mgf_content = textwrap.dedent("""\
            BEGIN IONS
            SEQ=[+invalid_mod]ACDE
            PEPMASS=500.0
            CHARGE=2+
            END IONS
        """)
        mgf_path = tmp_path / "bad_gt.mgf"
        mgf_path.write_text(mgf_content)

        with pytest.raises(ValueError, match="Unparseable MGF reference rows.*regenerate the MGF"):
            prepare_ground_truth(str(mgf_path))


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
