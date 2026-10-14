"""Exercise terminal confidence alignment through the pinned native DDA scorer."""

import gzip

import pandas as pd
import pytest

pytest.importorskip("proteobench")

import proteobench.io.parsing.parse_settings as parsing
import proteobench.score.denovoscores as scoring
from proteobench.datapoint.denovo_datapoint import DenovoDatapoint
from proteobench.modules.constants import MODULE_SETTINGS_DIRS
from psm_utils import Peptidoform

from experiments.proteobench.dda import adapt_predictions


@pytest.fixture
def terminal_predictions():
    amidated = "[Amidated@Any_C-term]"
    cases = [
        (["A", "R", amidated], [0.82, 0.73, 0.52], -0.3, "AR-[UNIMOD:2]", [0.82, 0.73]),
        (
            ["[Acetyl@Any_N-term]", "A", "R", amidated],
            [0.91, 0.82, 0.73, 0.52],
            0.4,
            "[UNIMOD:1]-AR-[UNIMOD:2]",
            [0.91, 0.82, 0.73],
        ),
        (
            ["A", "[Met->Hse@M^Any_C-term]", amidated],
            [0.85, 0.74, 0.52],
            0.2,
            "AM[UNIMOD:10]-[UNIMOD:2]",
            [0.85, 0.74],
        ),
        (
            ["[Gln->pyro-Glu@Q^Any_N-term]", "A", "R", amidated],
            [0.93, 0.82, 0.73, 0.52],
            0.7,
            "[UNIMOD:385]-QAR-[UNIMOD:2]",
            [0.93, 0.93, 0.82, 0.73],
        ),
    ]
    tokens = list(dict.fromkeys(["<cls>", "<eos>", *(token for case in cases for token in case[0])]))
    mapping = dict(enumerate(tokens))
    reverse = {token: index for index, token in mapping.items()}
    frame = pd.DataFrame(
        {
            "spec_idx": index,
            "beam_rank": 0,
            "score": score,
            "peptide_prediction": repr([reverse["<cls>"], *(reverse[token] for token in tokens), reverse["<eos>"]]),
            "aa_scores": repr([0.0, *scores, 0.0]),
            "peptide_prediction_detokenized": "".join(tokens),
        }
        for index, (tokens, scores, score, _, _) in enumerate(cases)
    )
    return frame, mapping, [(sequence, scores) for _, _, _, sequence, scores in cases]


@pytest.fixture
def native_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(parsing, "GROUND_TRUTH_DIR_SERVER", str(tmp_path))
    monkeypatch.setattr(scoring, "PEPTIDE_SETS_DIR_SERVER", str(tmp_path))
    with gzip.open(tmp_path / "human.txt.gz", "wt") as handle:
        handle.write("AR\nAM\nQAR\n")
    ground_truth = pd.DataFrame(
        {"spectrum_id": index, "peptidoform": sequence + "/2", "collection": "human", "title": f"scan={index}"}
        for index, sequence in enumerate(
            [
                "AR-[UNIMOD:2]",
                "[UNIMOD:1]-AR-[UNIMOD:2]",
                "AM[UNIMOD:10]-[UNIMOD:2]",
                "[UNIMOD:385]-QAR-[UNIMOD:2]",
            ]
        )
    )
    for column in (
        "precursor_mz",
        "retention_time",
        "missing_frag_sites",
        "missing_frag_pct",
        "explained_y_pct",
        "explained_b_pct",
        "explained_by_pct",
        "explained_all_pct",
        "cos",
        "cos_ionb",
        "cos_iony",
        "spec_pearson",
        "dotprod",
    ):
        ground_truth[column] = 0.0
    ground_truth.to_csv(tmp_path / "De_Novo_module_ground_truth.csv.gz", index=False)
    return tmp_path


def test_terminal_exports_match_fixed_native_reference(terminal_predictions, native_inputs):
    frame, mapping, expected = terminal_predictions
    original = frame.copy(deep=True)
    exported = adapt_predictions(frame, mapping)
    source = native_inputs / "custom.csv"
    exported.to_csv(source, index=False)
    predictions = pd.read_csv(source, keep_default_na=False)
    parser = parsing.ParseSettingsBuilder(MODULE_SETTINGS_DIRS["denovo_DDA_HCD"], "denovo_DDA_HCD").build_parser(
        "Custom"
    )
    standard = parser.convert_to_standard_format(predictions)
    intermediate = scoring.DenovoScores().generate_intermediate(standard)
    assert intermediate["spectrum_id"].tolist() == frame["spec_idx"].tolist()
    assert intermediate["score"].tolist() == frame["score"].tolist()
    assert intermediate["proforma"].tolist() == [sequence for sequence, _ in expected]
    assert intermediate["aa_scores"].tolist() == [scores for _, scores in expected]
    assert all(
        len(scores) == len(matches)
        for scores, matches in zip(
            intermediate["aa_scores"],
            intermediate["aa_matches_dn"],
            strict=True,
        )
    )
    raw_pyro = Peptidoform("Q[UNIMOD:28]AR-[UNIMOD:2]")
    canonical_pyro = intermediate.loc[3, "peptidoform"]
    assert canonical_pyro.sequence == raw_pyro.sequence
    assert canonical_pyro.theoretical_mass == pytest.approx(raw_pyro.theoretical_mass, rel=0.0, abs=1e-9)
    aggregator = DenovoDatapoint()
    for evaluation in ("mass", "exact"):
        for level in ("peptide", "aa"):
            metrics = aggregator.get_metrics(intermediate, level=level, evaluation=evaluation)
            assert metrics["precision"] == 1.0
            assert metrics["recall"] == 1.0
            assert metrics["coverage"] == 1.0
    incomplete = scoring.DenovoScores().generate_intermediate(parser.convert_to_standard_format(predictions.iloc[:-1]))
    assert len(incomplete) == 4
    metrics = aggregator.get_metrics(incomplete, level="peptide", evaluation="mass")
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 0.75
    assert metrics["coverage"] == 0.75
    pd.testing.assert_frame_equal(frame, original)
