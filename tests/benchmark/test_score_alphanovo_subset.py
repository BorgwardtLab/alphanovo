import json

import pandas as pd
import pytest

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.data import result_artifacts_complete
from experiments.benchmark.score_alphanovo_subset import (
    load_alphabet_contract,
    score_prediction_directory,
    score_prediction_species,
)


def test_score_prediction_directory_recomputes_metrics_from_best_beam(tmp_path):
    alphabet = Alphabet()
    sequence = [alphabet.cls_idx, alphabet.tok_to_idx["A"], alphabet.tok_to_idx["D"], alphabet.eos_idx]
    wrong = [alphabet.cls_idx, alphabet.tok_to_idx["A"], alphabet.tok_to_idx["E"], alphabet.eos_idx]
    species_dir = tmp_path / "predictions" / "species"
    species_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "truth": [sequence] * 6,
            "prec_charge": [2] * 6,
            "prec_mz": [alphabet.get_sequence_mass(sequence, 2)] * 6,
            "peptide_prediction": [sequence, wrong, sequence, wrong, sequence, wrong],
            "score": [0.9, 0.8, 0.85, 0.75, 0.8, 0.7],
            "spec_idx": [0, 0, 1, 1, 2, 2],
            "beam_rank": [0, 1, 0, 1, 0, 1],
        }
    ).to_csv(species_dir / "species_predictions.csv", index=False)

    summary = score_prediction_directory(tmp_path / "predictions")

    metrics_path = species_dir / "species_metrics.csv"
    metrics = pd.read_csv(metrics_path, index_col=0)["value"]
    assert summary == {"species": 3}
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)
    assert metrics["test/mass_precision_recall_batched_aa_recall"] == pytest.approx(1.0)
    assert "test/mass_auc" not in metrics.index


def test_score_prediction_species_scores_only_requested_directory(tmp_path):
    alphabet = Alphabet()
    sequence = [alphabet.cls_idx, alphabet.tok_to_idx["A"], alphabet.tok_to_idx["D"], alphabet.eos_idx]
    species_dir = tmp_path / "species"
    species_dir.mkdir()
    prediction_path = species_dir / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [sequence] * 3,
            "prec_charge": [2] * 3,
            "prec_mz": [alphabet.get_sequence_mass(sequence, 2)] * 3,
            "peptide_prediction": [sequence] * 3,
            "score": [0.9, 0.8, 0.7],
            "spec_idx": [0, 1, 2],
            "beam_rank": [0, 0, 0],
        }
    ).to_csv(prediction_path, index=False)
    prediction_inode = prediction_path.stat().st_ino

    count = score_prediction_species(species_dir)

    assert count == 3
    assert (species_dir / "species_metrics.csv").is_file()
    assert result_artifacts_complete(species_dir, "species", expected_predictions=3)
    assert prediction_path.stat().st_ino == prediction_inode


def test_score_prediction_species_uses_persisted_alphabet_contract(tmp_path):
    alphabet = Alphabet(
        amino_acids=["A"],
        modifications={"[Custom@Any_N-term]": 42.0},
        smiles_equivalences={},
    )
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": ["A"],
                "modifications": {"[Custom@Any_N-term]": 42.0},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    loaded = load_alphabet_contract(contract)
    sequence = [
        loaded.cls_idx,
        loaded.tok_to_idx["[Custom@Any_N-term]"],
        loaded.tok_to_idx["A"],
        loaded.eos_idx,
    ]
    species_dir = tmp_path / "species"
    species_dir.mkdir()
    pd.DataFrame(
        {
            "truth": [sequence] * 3,
            "prec_charge": [2] * 3,
            "prec_mz": [loaded.get_sequence_mass(sequence, 2)] * 3,
            "peptide_prediction": [sequence] * 3,
            "score": [0.9, 0.8, 0.7],
            "spec_idx": [0, 1, 2],
            "beam_rank": [0, 0, 0],
        }
    ).to_csv(species_dir / "species_predictions.csv", index=False)

    count = score_prediction_species(species_dir, loaded)

    metrics = pd.read_csv(species_dir / "species_metrics.csv", index_col=0)["value"]
    assert count == 3
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)


def test_alphabet_contract_rejects_inconsistent_tokens(tmp_path):
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": ["A"],
                "modifications": {},
                "smiles_equivalences": {},
                "tokens": ["wrong"],
            }
        )
    )

    with pytest.raises(ValueError, match="tokens"):
        load_alphabet_contract(contract)
