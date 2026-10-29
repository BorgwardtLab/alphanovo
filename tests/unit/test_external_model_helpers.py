"""External evaluation shares chemistry parsing and rejects incomplete references."""

import pandas as pd
import pytest

from alphanovo.peptides import UnsupportedPeptideEncodingError
from external_model_evals.eval_instanovo_predictions import _load_instanovo_predictions_helper
from external_model_evals.eval_piprimenovo_predictions import _load_piprimenovo_predictions_helper
from external_model_evals.external_model_helpers import (
    _load_ground_truth,
    extract_aa_sequence_and_mod_details,
    tokenize_sequences,
)


@pytest.fixture
def reference_file(tmp_path):
    def write(labels):
        path = tmp_path / "references.mgf"
        blocks = []
        for index, label in enumerate(labels):
            sequence = "" if label is None else f"SEQ={label}\n"
            blocks.append(
                f"BEGIN IONS\nTITLE=source.{index}\nSCANS={14405 + index}\n"
                f"PEPMASS=500.25\nCHARGE=2+\n{sequence}100.0 1.0\nEND IONS\n"
            )
        path.write_text("".join(blocks))
        return str(path)

    return write


@pytest.mark.parametrize(
    ("label", "sequence", "mods", "sites"),
    [
        ("M[Oxidation]PEP", "MPEP", "Oxidation@M", "1"),
        ("M[UNIMOD:35]PEP", "MPEP", "Oxidation@M", "1"),
        ("M+15.995PEP", "MPEP", "MassShift:+15.995@M", "1"),
        ("M[+1.125][-2.5]PEP", "MPEP", "MassShift:+1.125@M;MassShift:-2.5@M", "1;1"),
        ("[Acetyl]-PEP-[Amidated]", "PEP", "Acetyl@Any_N-term;Amidated@Any_C-term", "0;-1"),
    ],
)
def test_reference_annotations_survive_parsing(reference_file, label, sequence, mods, sites):
    parsed = _load_ground_truth(reference_file([label]))
    assert parsed[:3] == ([sequence], [mods], [sites])
    assert parsed[3].tolist() == [500.25]
    assert parsed[4].tolist() == [2]


@pytest.mark.parametrize("label", [None, "", "   ", "M[not-a-modification]PEP", "M[Oxidation"])
def test_incomplete_reference_file_fails_with_source_context(reference_file, label):
    path = reference_file(["PEPTIDE", label])
    with pytest.raises(ValueError) as raised:
        _load_ground_truth(path)
    message = str(raised.value)
    assert path in message
    assert "source.1" in message
    assert "14406" in message
    assert "label=" in message
    if label and label.strip():
        assert repr(label) in message


@pytest.mark.parametrize("label", ["M[+1.125]PEP", "M[Oxidation][+1.125]PEP"])
def test_valid_unencodable_reference_is_not_an_empty_target(reference_file, label):
    sequences, mods, sites, _, _ = _load_ground_truth(reference_file([label]))
    assert sequences == ["MPEP"]
    assert mods[0]
    with pytest.raises(UnsupportedPeptideEncodingError):
        tokenize_sequences(sequences, mods, sites)


def test_missing_predictions_preserve_abstentions():
    parsed = extract_aa_sequence_and_mod_details(["PEP", "", None, float("nan")], source="predictions.csv")
    assert parsed == (["PEP", "", "", ""], [""] * 4, [""] * 4)
    tokens = tokenize_sequences(*parsed)
    assert tokens.shape[0] == 4


def test_malformed_prediction_fails_with_original_label():
    with pytest.raises(ValueError, match=r"predictions.csv: prediction_index=1, label='M\[broken'"):
        extract_aa_sequence_and_mod_details(["", "M[broken"], source="predictions.csv")


@pytest.mark.parametrize("model", ["instanovo", "piprimenovo"])
def test_native_labels_reach_shared_parser_without_lossy_rewriting(tmp_path, model):
    label = "[UNIMOD:1]-M[UNIMOD:35][+1.125]PEP-[Amidated]"
    match model:
        case "instanovo":
            path = tmp_path / "predictions.csv"
            pd.DataFrame({"predictions": [label, None]}).to_csv(path, index=False)
            result = _load_instanovo_predictions_helper(str(path), "predictions")
        case "piprimenovo":
            path = tmp_path / "predictions.tsv"
            pd.DataFrame(
                {
                    "label": ["Index=0,SourceFile=run", "Index=1,SourceFile=run"],
                    "prediction": [label, None],
                    "score": [0.9, 0.0],
                }
            ).to_csv(path, sep="\t", index=False)
            result = _load_piprimenovo_predictions_helper(str(path))
        case _:
            raise ValueError(model)
    assert result[:3] == (
        ["MPEP", ""],
        ["Acetyl@Any_N-term;Oxidation@M;MassShift:+1.125@M;Amidated@Any_C-term", ""],
        ["0;1;1;-1", ""],
    )
