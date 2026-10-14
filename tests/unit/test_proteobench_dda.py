"""Exercise faithful prediction export into ProteoBench's official format."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from alphanovo.tokenizers import Alphabet
from experiments.proteobench.dda import adapt_predictions, app, tokens_to_proforma


@pytest.fixture
def native_predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spec_idx": [19, 19],
            "beam_rank": [0, 1],
            "score": [-0.3, 0.9],
            "peptide_prediction": ["[0, 1, 2, 3, 4, 5]", "[0, 1, 2, 3, 4, 5]"],
            "aa_scores": ["[0.0, 0.91, 0.82, 0.73, 0.64, 0.0]"] * 2,
            "peptide_prediction_detokenized": ["[Acetyl@Any_N-term]A[Carbamidomethyl@C]D"] * 2,
        }
    )


@pytest.fixture
def decoded_prediction():
    def make_prediction(tokens, scores):
        mapping = dict(enumerate(["<cls>", *tokens, "<eos>"]))
        frame = pd.DataFrame(
            {
                "spec_idx": [19],
                "beam_rank": [0],
                "score": [-0.3],
                "peptide_prediction": [repr(list(mapping))],
                "aa_scores": [repr([0.0, *scores, 0.0])],
                "peptide_prediction_detokenized": ["".join(tokens)],
            }
        )
        return frame, mapping

    return make_prediction


def test_adapt_cli_uses_saved_alphabet_contract(tmp_path, decoded_prediction):
    parameters = {"amino_acids": ["R", "Q", "A"], "modifications": {}, "smiles_equivalences": {}}
    alphabet = Alphabet(**parameters)
    contract = tmp_path / "alphabet.json"
    contract.write_text(json.dumps({"schema_version": 1, **parameters, "tokens": alphabet.tokens}))
    frame, _ = decoded_prediction(["Q", "A", "R"], [0.91, 0.82, 0.73])
    frame["peptide_prediction"] = [
        repr([alphabet.cls_idx, *(alphabet.tok_to_idx[token] for token in "QAR"), alphabet.eos_idx])
    ]
    source, output = tmp_path / "predictions.csv", tmp_path / "custom.csv"
    frame.to_csv(source, index=False)

    result = CliRunner().invoke(
        app,
        ["adapt", "--predictions", str(source), "--alphabet-contract", str(contract), "--output", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert pd.read_csv(output).to_dict("records") == [
        {"spectrum_id": "scan=19", "sequence": "QAR", "score": -0.3, "aa_scores": "[0.91, 0.82, 0.73]"}
    ]


def test_adapter_preserves_native_score_and_modified_residues(native_predictions: pd.DataFrame) -> None:
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "A", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    exported = adapt_predictions(native_predictions, mapping)
    assert exported.to_dict("records") == [
        {
            "spectrum_id": "scan=19",
            "sequence": "[UNIMOD:1]-AC[UNIMOD:4]D",
            "score": -0.3,
            "aa_scores": [0.91, 0.82, 0.73, 0.64],
        }
    ]


def test_adapter_keeps_c_terminal_chemistry_and_only_native_scored_confidences(native_predictions):
    frame = native_predictions.iloc[:1].copy()
    frame.loc[frame.index[0], "peptide_prediction"] = "[0, 1, 2, 3, 4, 6, 5]"
    frame.loc[frame.index[0], "aa_scores"] = "[0.0, 0.91, 0.82, 0.73, 0.64, 0.52, 0.0]"
    frame.loc[frame.index[0], "peptide_prediction_detokenized"] += "[Amidated@Any_C-term]"
    original = frame.copy(deep=True)
    mapping = {
        0: "<cls>",
        1: "[Acetyl@Any_N-term]",
        2: "A",
        3: "[Carbamidomethyl@C]",
        4: "D",
        5: "<eos>",
        6: "[Amidated@Any_C-term]",
    }
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D-[UNIMOD:2]"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]
    assert exported["spectrum_id"].tolist() == ["scan=19"]
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("position", ["start", "end"])
def test_adapter_serializes_zero_mass_controls_without_dropping_predictions(native_predictions, position):
    frame = native_predictions.iloc[:1].copy()
    mapping = {
        0: "<cls>",
        1: "[Acetyl@Any_N-term]",
        2: "A",
        3: "[Carbamidomethyl@C]",
        4: "D",
        5: "<eos>",
        6: "<mask>",
    }
    ids = [0, 1, 2, 3, 4, 5]
    scores = [0.0, 0.91, 0.82, 0.73, 0.64, 0.0]
    index = 1 if position == "start" else 5
    ids.insert(index, 6)
    scores.insert(index, 0.5)
    frame.loc[frame.index[0], "peptide_prediction"] = str(ids)
    frame.loc[frame.index[0], "aa_scores"] = str(scores)
    decoded = frame.iloc[0]["peptide_prediction_detokenized"]
    frame.loc[frame.index[0], "peptide_prediction_detokenized"] = (
        "<mask>" + decoded if position == "start" else decoded + "<mask>"
    )
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]
    assert exported["spectrum_id"].tolist() == ["scan=19"]
    assert "<mask>" in frame.iloc[0]["peptide_prediction_detokenized"]


def test_adapter_uses_first_eos_for_native_display_and_serialization(native_predictions):
    frame = native_predictions.iloc[:1].copy()
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "A", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    frame.loc[frame.index[0], "peptide_prediction"] = "[0, 1, 2, 3, 4, 5, 2]"
    frame.loc[frame.index[0], "aa_scores"] = "[0.0, 0.91, 0.82, 0.73, 0.64, 0.0, 0.5]"
    exported = adapt_predictions(frame, mapping)
    assert exported["sequence"].tolist() == ["[UNIMOD:1]-AC[UNIMOD:4]D"]
    assert exported["aa_scores"].tolist() == [[0.91, 0.82, 0.73, 0.64]]
    assert exported["score"].tolist() == [-0.3]


def test_pyroglutamate_token_includes_its_residue() -> None:
    assert tokens_to_proforma(["[Gln->pyro-Glu@Q^Any_N-term]", "A", "R"]) == "Q[UNIMOD:28]AR"


@pytest.mark.parametrize(
    ("tokens", "scores", "sequence", "native_scores"),
    [
        (
            ["[Gln->pyro-Glu@Q^Any_N-term]", "A", "R"],
            [0.91, 0.82, 0.73],
            "[UNIMOD:385]-QAR",
            [0.91, 0.91, 0.82, 0.73],
        ),
        (
            ["[Gln->pyro-Glu@Q^Any_N-term]", "A", "R", "[Amidated@Any_C-term]"],
            [0.91, 0.82, 0.73, 0.64],
            "[UNIMOD:385]-QAR-[UNIMOD:2]",
            [0.91, 0.91, 0.82, 0.73],
        ),
        (
            ["A", "[Gln->pyro-Glu@Q^Any_N-term]", "R"],
            [0.91, 0.82, 0.73],
            "AQ[UNIMOD:28]R",
            [0.91, 0.82, 0.73],
        ),
        (
            ["[Glu->pyro-Glu@E^Any_N-term]", "A", "R"],
            [0.91, 0.82, 0.73],
            "E[UNIMOD:27]AR",
            [0.91, 0.82, 0.73],
        ),
        (
            ["A", "[Glu->pyro-Glu@E^Any_N-term]", "R"],
            [0.91, 0.82, 0.73],
            "AE[UNIMOD:27]R",
            [0.91, 0.82, 0.73],
        ),
        (
            ["[Acetyl@Any_N-term]", "[Gln->pyro-Glu@Q^Any_N-term]", "A", "R"],
            [0.91, 0.82, 0.73, 0.64],
            "[UNIMOD:1]-Q[UNIMOD:28]AR",
            [0.91, 0.82, 0.73, 0.64],
        ),
        ([], [], "", []),
    ],
    ids=["initial-q", "initial-q-amidated", "internal-q", "initial-e", "internal-e", "prefixed-q", "empty"],
)
def test_adapter_canonicalizes_only_initial_pyro_q(decoded_prediction, tokens, scores, sequence, native_scores):
    frame, mapping = decoded_prediction(tokens, scores)
    original = frame.copy(deep=True)

    exported = adapt_predictions(frame, mapping)

    assert exported.to_dict("records") == [
        {"spectrum_id": "scan=19", "sequence": sequence, "score": -0.3, "aa_scores": native_scores}
    ]
    pd.testing.assert_frame_equal(frame, original)


def test_glygly_alias_preserves_lysine() -> None:
    assert tokens_to_proforma(["A", "[GlyGly@K]"]) == "AK[UNIMOD:121]"


def test_custom_modification_preserves_numeric_mass() -> None:
    proforma = tokens_to_proforma(["[Pro->(2S,3aS,7aS)-Octahydro-1H-indole-2-carboxylic_acid@P]", "R"])
    assert proforma.startswith("P[+")
    assert proforma.endswith("]R")


def test_adapter_rejects_wrong_checkpoint_alphabet(native_predictions: pd.DataFrame) -> None:
    mapping = {0: "<cls>", 1: "[Acetyl@Any_N-term]", 2: "G", 3: "[Carbamidomethyl@C]", 4: "D", 5: "<eos>"}
    with pytest.raises(ValueError, match="Token map disagrees"):
        adapt_predictions(native_predictions, mapping)


def test_duplicate_beam_zero_predictions_fail(native_predictions: pd.DataFrame) -> None:
    duplicate = pd.concat([native_predictions.iloc[:1]] * 2, ignore_index=True)
    with pytest.raises(ValueError, match="Multiple beam-zero"):
        adapt_predictions(duplicate, {})
