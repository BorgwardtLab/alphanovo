"""Saved-output contracts, not claims about training or universal PTM coverage.

The routing matrix uses model-native/staged schemas from models.yaml, the three
CSV converters, the CTC/ContraNovo environment notes and the RNoVA runner fixture.
Its oxidation examples are representative, not exhaustive model vocabularies.
The separate finite-alphabet checks exhaust the local AlphaNovo contract and
Casanovo sequence.yaml; the specialist check starts with PrimeNovo's native B.
"""

import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import yaml

from alphanovo.constants import AMINO_ACIDS, MODIFICATIONS, SMILES_EQUIVALENCES
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import MassPrecisionRecallBatched
from experiments.benchmark.helixnovo2_to_csv import convert_helixnovo2
from experiments.benchmark.helixnovo_to_csv import convert_helixnovo
from experiments.benchmark.refinenovo_to_csv import parse_laud
from experiments.benchmark.registry import load_models
from experiments.benchmark.score_alphanovo_subset import prepare_alphanovo_pair
from experiments.benchmark.score_cell import _loader, _prediction_path
from experiments.benchmark.specialist_baselines import _normalise_prime_output
from external_model_evals.alphanovo import load_alphabet_contract
from external_model_evals.external_model_helpers import (
    calculate_metrics,
    prepare_file_pair,
    prepare_hdf_ground_truth,
    psm_rows,
)

ROOT = Path(__file__).resolve().parents[2]
MODELS = load_models(ROOT / "experiments/benchmark/config/models.yaml")
# Explicit fixtures deliberately do not derive column names/formats from ModelSpec:
# a mistaken registry route or prediction_column must break observable scoring.
OXIDIZED_M = {
    "AlphaNovo": "[Oxidation@M]",
    "Casanovo": "M[Oxidation]",
    "InstaNovo": "M(+15.99)",
    "InstaNovo+": "M(+15.99)",
    "InstaNovo-P": "M(+15.99)",
    "PrimeNovo-PTM": "M[+15.995]",
    "PiPrimeNovo": "M[+15.995]",
    "AdaNovo": "M+15.995",
    "PiHelixNovo": "M+15.995",
    "PiHelixNovo2": "M+15.995",
    "RefineNovo": "M[+15.995]",
    "ContraNovo": "M+15.995",
    "ModaNovo": "M+15.995",
    "RNoVA": "M[15.995]",
}


def _references(tmp_path, rows):
    """Authoritative annotations are supplied independently of prediction parsing."""
    hdf = tmp_path / "species.hdf"
    with h5py.File(hdf, "w") as handle:
        group = handle.create_group("library/precursor_df")
        for column, values in zip(("sequence", "mods", "mod_sites"), zip(*rows, strict=True), strict=True):
            group.create_dataset(column, data=np.asarray([value.encode() for value in values]))
        group.create_dataset("precursor_mz", data=np.full(len(rows), 500.0))
        group.create_dataset("charge", data=np.full(len(rows), 2))
        group.create_dataset("spec_idx", data=np.arange(len(rows)))
    return hdf


def _external_pair(tmp_path, model_name, predictions, references):
    model = MODELS[model_name]
    path = tmp_path / "species.csv"
    titles = [f"Index={index},SourceFile=species" for index in range(len(predictions))]
    if model_name in {"Casanovo", "AdaNovo", "ModaNovo"}:
        path = tmp_path / "species.mztab"
        header = (
            "PSH\tsequence\tPSM_ID\taccession\tunique\tdatabase\tdatabase_version\tsearch_engine\t"
            "search_engine_score[1]\tspectra_ref"
        )
        proforma = model_name == "Casanovo"
        if proforma:
            header += "\topt_global_cv_MS:1003169_proforma_peptidoform_sequence"
        lines = [header]
        for index, prediction in enumerate(predictions):
            # Casanovo 5.2's bare sequence is a deliberately misleading fallback.
            sequence = references[index][0] if proforma else prediction
            line = f"PSM\t{sequence}\t{index}\tnull\tnull\tnull\tnull\t{model_name}\t0.9\tms_run[1]:index={index}"
            lines.append(line + (f"\t{prediction}" if proforma else ""))
        path.write_text("\n".join(lines) + "\n")
    elif model_name in {"PiPrimeNovo", "PrimeNovo-PTM"}:
        path = tmp_path / "species.tsv"
        pd.DataFrame({"label": titles, "prediction": predictions, "charge": 2, "score": 0.9}).to_csv(
            path, sep="\t", index=False
        )
    elif model_name in {"PiHelixNovo", "PiHelixNovo2"}:
        native = tmp_path / "species_denovo.txt"
        if model_name == "PiHelixNovo":
            native.write_text(
                "".join(f"{title}\t{prediction}\t0.9\n" for title, prediction in zip(titles, predictions, strict=True))
            )
            convert_helixnovo(native, path)
        else:
            native.write_text(
                "".join(
                    f"{title}\tWRONG\t0.1\tWRONG\t0.1\tWRONG\t0.1\tWRONG\t0.1\t{prediction}\t0.9\n"
                    for title, prediction in zip(titles, predictions, strict=True)
                )
            )
            convert_helixnovo2(native, path)
    elif model_name == "RefineNovo":
        parse_laud(
            "\n".join(
                f"label: {title} prediction: {prediction} charge: 2 score: 0.9"
                for title, prediction in zip(titles, predictions, strict=True)
            )
        ).to_csv(path, index=False)
    elif model_name == "RNoVA":
        # Native SeqFiller exports one semicolon-delimited Q-score per residue.
        counts = [
            len(reference[0]) if prediction else 0
            for prediction, reference in zip(predictions, references, strict=True)
        ]
        pd.DataFrame(
            {
                "title": range(len(predictions)),
                "sequence": predictions,
                "score": [";".join(["1"] * count) for count in counts],
            }
        ).to_csv(path, index=False)
    elif model_name in {"InstaNovo", "InstaNovo+", "InstaNovo-P"}:
        pd.DataFrame({"predictions": predictions, "transformer_predictions": "WRONG", "log_probs": -0.1}).to_csv(
            path, index=False
        )
    else:
        assert model_name == "ContraNovo"
        pd.DataFrame({"prediction": predictions, "score": 0.9}).to_csv(path, index=False)
    selected = _prediction_path(model, tmp_path, "species")
    assert selected is not None, f"{model_name}'s registered format did not select its saved output"
    return prepare_file_pair(
        str(selected), "unused.mgf", _loader(model), prepared=_prepared_references(tmp_path, references)
    )


def _prepared_references(tmp_path, references):
    # The cell scorer uses the same full HDF denominator; no synthetic loader payload.
    from_path = _references(tmp_path, references)
    return prepare_hdf_ground_truth(from_path)


def _native_pair(tmp_path, references, token_rows, *, reverse=False):
    amino_acids = list(reversed(AMINO_ACIDS)) if reverse else list(AMINO_ACIDS)
    modifications = dict(reversed(list(MODIFICATIONS.items()))) if reverse else dict(MODIFICATIONS)
    alphabet = Alphabet(amino_acids, modifications, SMILES_EQUIVALENCES)
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "amino_acids": amino_acids,
                "modifications": modifications,
                "smiles_equivalences": SMILES_EQUIVALENCES,
                "tokens": alphabet.tokens,
            }
        )
    )
    saved = load_alphabet_contract(contract)
    predictions = [[saved.cls_idx, *(saved.tok_to_idx[token] for token in row), saved.eos_idx] for row in token_rows]
    path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [saved.encode(*reference) for reference in references],
            "peptide_prediction": predictions,
            "peptide_prediction_detokenized": "WRONG",
            "score": 0.9,
            "spec_idx": range(len(references)),
            "beam_rank": 0,
        }
    ).to_csv(path, index=False)
    return prepare_alphanovo_pair(path, _references(tmp_path, references), saved), predictions


def _outcomes(pair):
    return psm_rows("species", pair.predictions, pair.targets, pair.confidence, pair.alphabet)


def test_matrix_covers_the_registered_models():
    assert set(MODELS) == set(OXIDIZED_M)


@pytest.mark.parametrize("model_name", OXIDIZED_M)
def test_registered_outputs_keep_chemistry_and_full_denominators(tmp_path, model_name):
    references = [
        ("MMPEPTIDE", "Oxidation@M", "1"),
        ("MMPEPTIDE", "", ""),
        ("MMPEPTIDE", "Oxidation@M", "1"),
        ("IPEPTIDE", "", ""),
        ("AK", "", ""),
        ("PEPTIDE", "", ""),
        ("PEPTIDE", "", ""),
    ]
    modified = OXIDIZED_M[model_name]
    if model_name == "AlphaNovo":
        token_rows = [
            [modified, *"MPEPTIDE"],
            [modified, *"MPEPTIDE"],
            ["M", modified, *"PEPTIDE"],
            list("LPEPTIDE"),
            list("AQ"),
            ["<unk>"],
            [],
        ]
        pair, _ = _native_pair(tmp_path, references, token_rows)
    else:
        predictions = [
            modified + "MPEPTIDE",
            modified + "MPEPTIDE",
            "M" + modified + "PEPTIDE",
            "LPEPTIDE",
            "AQ",
            "PEP[unclosed",
            "",
        ]
        pair = _external_pair(tmp_path, model_name, predictions, references)
    rows = _outcomes(pair)
    assert [row["is_correct"] for row in rows] == [True, False, False, True, True, False, False]
    assert [row["emitted"] for row in rows] == [True] * 6 + [False]
    predicted = [json.loads(row["pred_masses"]) for row in rows]
    target = [json.loads(row["target_masses"]) for row in rows]
    assert predicted[0] == pytest.approx(target[0], abs=1e-6)
    assert predicted[1][0] - target[1][0] == pytest.approx(15.994915, abs=1e-6)
    assert sum(predicted[2]) == pytest.approx(sum(target[2]))
    assert predicted[2] != pytest.approx(target[2], abs=1e-6)
    # I/L is mass-identical; K/Q is only tolerance-correct, not identical chemistry.
    assert predicted[3] == pytest.approx(target[3], abs=1e-6)
    assert abs(predicted[4][1] - target[4][1]) == pytest.approx(0.036385, abs=1e-6)
    assert predicted[5] == [None]
    metrics = calculate_metrics(
        pair.predictions, pair.targets, pair.alphabet, metric_names={"test/mass_precision_recall_batched"}
    )["test/mass_precision_recall_batched"]
    assert metrics["pep_precision"] == pytest.approx(3 / 6)
    assert metrics["pep_recall"] == pytest.approx(3 / 7)


def test_every_native_emittable_id_retains_mass_under_reordered_saved_contract(tmp_path):
    alphabet = Alphabet()
    references = []
    token_rows = []
    for token in alphabet.idx_to_tok.values():
        if token.startswith("<"):
            continue  # Framing/unknown behavior is covered in the mixed-denominator matrix.
        if token in AMINO_ACIDS:
            references.append((token + "A", "", ""))
            token_rows.append([token, "A"])
            continue
        annotation = token[1:-1]
        location = annotation.rsplit("@", 1)[1]
        if location in {"Any_N-term", "Protein_N-term"}:
            references.append(("AA", annotation, "0"))
            token_rows.append([token, "A", "A"])
        elif location in {"Any_C-term", "Protein_C-term"}:
            references.append(("AA", annotation, "-1"))
            token_rows.append(["A", "A", token])
        else:
            residue = location.split("^", 1)[0]
            if location.endswith("C-term"):
                references.append(("A" + residue, annotation, "2"))
                token_rows.append(["A", token])
            else:
                references.append((residue + "A", annotation, "1"))
                token_rows.append([token, "A"])
    original = tmp_path / "original"
    reordered = tmp_path / "reordered"
    original.mkdir()
    reordered.mkdir()
    pair, ids = _native_pair(original, references, token_rows)
    reordered_pair, reordered_ids = _native_pair(reordered, references, token_rows, reverse=True)
    assert ids != reordered_ids
    for result in (pair, reordered_pair):
        rows = _outcomes(result)
        assert all(row["is_correct"] for row in rows)
        for row in rows:
            assert json.loads(row["pred_masses"]) == pytest.approx(json.loads(row["target_masses"]), abs=1e-6)
        assert MassPrecisionRecallBatched(result.alphabet).aa_pep_matching(
            result.predictions, result.targets, None, None
        ) == (2 * len(rows), 2 * len(rows), 2 * len(rows), len(rows), len(rows))


def test_casanovo_complete_local_residue_table_through_proforma_column(tmp_path):
    config = yaml.safe_load((ROOT / "experiments/benchmark/envs/casanovo/sequence.yaml").read_text())
    annotations = {
        "C[Carbamidomethyl]": ("CA", "Carbamidomethyl@C", "1"),
        "M[Oxidation]": ("MA", "Oxidation@M", "1"),
        "N[Deamidated]": ("NA", "Deamidated@N", "1"),
        "Q[Deamidated]": ("QA", "Deamidated@Q", "1"),
        "[Acetyl]-": ("AA", "Acetyl@Any_N-term", "0"),
        "[Carbamyl]-": ("AA", "Carbamyl@Any_N-term", "0"),
        "[Ammonia-loss]-": ("AA", "MassShift:-17.026549@Any_N-term", "0"),
        "[+25.980265]-": ("AA", "MassShift:+25.980265@Any_N-term", "0"),
    }
    predictions, references, expected_masses = [], [], []
    for token, mass in config["residues"].items():
        terminal = token.endswith("-")
        predictions.append(token + ("AA" if terminal else "A"))
        references.append(annotations[token] if len(token) != 1 else (token + "A", "", ""))
        expected_masses.append([mass + config["residues"]["A"] if terminal else mass, config["residues"]["A"]])
    pair = _external_pair(tmp_path, "Casanovo", predictions, references)
    for row, expected in zip(_outcomes(pair), expected_masses, strict=True):
        assert row["is_correct"], row
        assert json.loads(row["pred_masses"]) == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("model_name", [name for name in OXIDIZED_M if name != "AlphaNovo"])
def test_native_missing_markers_do_not_erase_residue_sequences(tmp_path, model_name):
    references = [("NA", "", ""), ("NAN", "", ""), ("PEPTIDE", "", ""), ("PEPTIDE", "", "")]
    pair = _external_pair(tmp_path, model_name, ["NA", "NAN", "", "null"], references)
    rows = _outcomes(pair)
    # RNoVA defines only an empty field as abstention; literal null is an invalid emission.
    assert [row["emitted"] for row in rows] == [True, True, False, model_name == "RNoVA"]
    assert [row["is_correct"] for row in rows] == [True, True, False, False]


def test_specialist_mass_token_and_open_chemistry_do_not_claim_exact_identity(tmp_path):
    references = [("ASTY", "Phospho@S", "2")] * 4
    native = tmp_path / "native.tsv"
    native.write_text(
        "label\tprediction\tcharge\tscore\n"
        "Index=0,SourceFile=species\tASBTY\t2\t0.9\n"
        "Index=1,SourceFile=species\tASTBY\t2\t0.8\n"
        "Index=2,SourceFile=species\tASTY\t2\t0.7\n"
        "Index=3,SourceFile=species\tBASTY\t2\t0.6\n"
    )
    output = tmp_path / "species.tsv"
    _normalise_prime_output(native, output)
    model = MODELS["PrimeNovo-PTM"]
    pair = prepare_file_pair(
        str(output), "unused.mgf", _loader(model), prepared=_prepared_references(tmp_path, references)
    )
    assert [row["is_correct"] for row in _outcomes(pair)] == [True, False, False, False]
    # RNoVA's open numeric alphabet has no finite exhaustiveness claim. A nearby
    # unknown delta must not be snapped to phospho, even though this benchmark's
    # 0.1-Da residue tolerance counts it and a rounded phospho token as matches.
    open_pair = _external_pair(
        tmp_path,
        "RNoVA",
        ["AS[79.956815]TY", "AS[79.9663]TY", "AS[12.345678901]TY"],
        references[:3],
    )
    rows = _outcomes(open_pair)
    assert [row["is_correct"] for row in rows] == [True, True, False]
    first, second = [json.loads(row["pred_masses"])[1] for row in rows[:2]]
    phospho = json.loads(rows[0]["target_masses"])[1]
    assert phospho - first == pytest.approx(0.009516, abs=1e-6)
    assert second == pytest.approx(phospho, abs=1e-6)
    assert "[MassShift:+79.956815@S]" in open_pair.alphabet.tok_to_idx


def test_instanovo_phospho_specialist_preserves_all_three_residue_sites(tmp_path):
    # Author InstaNovo-P notebook names S/T/Y and illustrates S(+79.97):
    # https://github.com/instadeepai/InstaNovo/blob/main/notebooks/InstaNovo-P.ipynb
    references = [(residue + "A", f"Phospho@{residue}", "1") for residue in "STY"]
    pair = _external_pair(tmp_path, "InstaNovo-P", [f"{residue}(+79.97)A" for residue in "STY"], references)
    for row in _outcomes(pair):
        assert row["is_correct"]
        assert json.loads(row["pred_masses"]) == pytest.approx(json.loads(row["target_masses"]), abs=1e-6)
