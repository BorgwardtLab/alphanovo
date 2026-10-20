import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from alphanovo.constants import MODIFICATIONS
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import MassPrecisionRecallBatched
from experiments.benchmark import score_alphanovo_subset
from experiments.benchmark.score_alphanovo_subset import (
    score_prediction_directory,
    score_prediction_species,
)
from external_model_evals.alphanovo import load_alphabet_contract
from external_model_evals.external_model_helpers import psm_rows


def _write_hdf(
    path: Path,
    sequences: list[str],
    *,
    mods: list[str] | None = None,
    mod_sites: list[str] | None = None,
) -> None:
    mods = [""] * len(sequences) if mods is None else mods
    mod_sites = [""] * len(sequences) if mod_sites is None else mod_sites
    assert len(sequences) == len(mods)
    assert len(sequences) == len(mod_sites)
    with h5py.File(path, "w") as handle:
        precursor = handle.create_group("library/precursor_df")
        precursor.create_dataset("sequence", data=np.asarray([value.encode() for value in sequences]))
        precursor.create_dataset("mods", data=np.asarray([value.encode() for value in mods]))
        precursor.create_dataset("mod_sites", data=np.asarray([value.encode() for value in mod_sites]))
        precursor.create_dataset("precursor_mz", data=np.asarray([100.0] * len(sequences)))
        precursor.create_dataset("charge", data=np.asarray([1] * len(sequences)))
        precursor.create_dataset("spec_idx", data=np.zeros(len(sequences), dtype=np.int64))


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
    hdf_dir = tmp_path / "hdf"
    hdf_dir.mkdir()
    _write_hdf(hdf_dir / "species.hdf", ["AD"] * 3)

    summary = score_prediction_directory(tmp_path / "predictions", hdf_dir, alphabet)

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
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["AD"] * 3)

    count = score_prediction_species(species_dir, target_hdf, alphabet)

    assert count == 3
    metrics = pd.read_csv(species_dir / "species_metrics.csv", index_col=0)["value"]
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)
    assert prediction_path.stat().st_ino == prediction_inode
    provenance_path = species_dir / "species_metrics.csv.provenance.json"
    assert score_alphanovo_subset.species_metrics_artifact_status(species_dir, target_hdf, alphabet)[0]
    recorded = json.loads(provenance_path.read_text())
    assert "schema_version" not in recorded
    metric_names = recorded["scoring_metric_names"]
    del recorded["scoring_metric_names"]
    provenance_path.write_text(json.dumps(recorded))
    reusable, reason = score_alphanovo_subset.species_metrics_artifact_status(species_dir, target_hdf, alphabet)
    assert not reusable
    assert "metric selection" in reason
    recorded["scoring_metric_names"] = metric_names
    recorded["prediction_alphabet"] = {}
    provenance_path.write_text(json.dumps(recorded))
    reusable, reason = score_alphanovo_subset.species_metrics_artifact_status(species_dir, target_hdf, alphabet)
    assert not reusable
    assert "alphabet mismatch" in reason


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
                "amino_acids": ["A"],
                "modifications": {"[Custom@Any_N-term]": 42.0},
                "smiles_equivalences": {},
                "tokens": alphabet.tokens,
            }
        )
    )
    loaded = load_alphabet_contract(contract)
    prediction = [
        loaded.cls_idx,
        loaded.tok_to_idx["[Custom@Any_N-term]"],
        loaded.tok_to_idx["A"],
        loaded.eos_idx,
    ]
    saved_truth = loaded.encode("A", "MassShift:+42.000000@Any_N-term", "0")
    species_dir = tmp_path / "species"
    species_dir.mkdir()
    pd.DataFrame(
        {
            "truth": [saved_truth] * 3,
            "prec_charge": [2] * 3,
            "prec_mz": [loaded.get_sequence_mass(prediction, 2)] * 3,
            "peptide_prediction": [prediction] * 3,
            "score": [0.9, 0.8, 0.7],
            "spec_idx": [0, 1, 2],
            "beam_rank": [0, 0, 0],
        }
    ).to_csv(species_dir / "species_predictions.csv", index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(
        target_hdf,
        ["A"] * 3,
        mods=["MassShift:+42.000000@Any_N-term"] * 3,
        mod_sites=["0"] * 3,
    )

    count = score_prediction_species(species_dir, target_hdf, loaded)

    metrics = pd.read_csv(species_dir / "species_metrics.csv", index_col=0)["value"]
    assert count == 3
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)


def test_alphabet_contract_rejects_inconsistent_tokens(tmp_path):
    contract = tmp_path / "alphabet.json"
    contract.write_text(
        json.dumps(
            {
                "amino_acids": ["A"],
                "modifications": {},
                "smiles_equivalences": {},
                "tokens": ["wrong"],
            }
        )
    )

    with pytest.raises(ValueError, match="tokens"):
        load_alphabet_contract(contract)


def test_prepare_alphanovo_pair_rejects_contract_mass_change_for_named_token(tmp_path):
    modifications = dict(MODIFICATIONS)
    modifications["[Oxidation@M]"] = 99.0
    prediction_alphabet = Alphabet(modifications=modifications)
    oxidized = prediction_alphabet.encode("M", "Oxidation@M", "1")
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [prediction_alphabet.encode("M", "", "")],
            "peptide_prediction": [oxidized],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["M"])

    with pytest.raises(ValueError, match="mass differs from the evaluation ontology"):
        score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, prediction_alphabet)


@pytest.mark.parametrize(
    "saved_truth",
    [
        pytest.param(lambda alphabet: alphabet.encode("D", "", ""), id="wrong-reference"),
        pytest.param(lambda alphabet: [alphabet.cls_idx, 999, alphabet.eos_idx], id="out-of-range-token"),
    ],
)
def test_prepare_alphanovo_pair_rejects_inconsistent_saved_truth(tmp_path, saved_truth):
    alphabet = Alphabet()
    alanine = alphabet.encode("A", "", "")
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [saved_truth(alphabet)],
            "peptide_prediction": [alanine],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["A"])

    with pytest.raises(ValueError, match="saved truth"):
        score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)


@pytest.mark.parametrize("truth", [None, "", "[]", "framing"])
def test_label_free_inference_uses_independent_hdf_reference(tmp_path, truth):
    alphabet = Alphabet()
    prediction = alphabet.encode("A", "", "")
    data = {"peptide_prediction": [prediction], "score": [0.9], "spec_idx": [0], "beam_rank": [0]}
    if truth is not None:
        data["truth"] = [alphabet.encode("", "", "") if truth == "framing" else truth]
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(data).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["A"])
    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    assert len(pair.targets) == 1
    metric = MassPrecisionRecallBatched(pair.alphabet)
    metric.update(pair.predictions, pair.targets)
    assert metric.compute()["pep_recall"].item() == 1.0


@pytest.fixture
def alpha_unknown_charge_reference(tmp_path):
    path = tmp_path / "targets.hdf"
    _write_hdf(path, ["A", "R", "D"])
    with h5py.File(path, "r+") as handle:
        group = handle["library/precursor_df"]
        group["spec_idx"][:] = [10, 20, 30]
        group.create_dataset("charge_observed", data=np.asarray([2, 0, 3]))
    return path


def test_alphanovo_dense_native_ordinals_expand_to_full_reference(alpha_unknown_charge_reference, tmp_path):
    alphabet = Alphabet()
    path = tmp_path / "native.csv"
    pd.DataFrame(
        {
            "truth": [alphabet.encode("D", "", ""), alphabet.encode("A", "", "")],
            "peptide_prediction": [alphabet.encode("D", "", ""), alphabet.encode("A", "", "")],
            "score": [0.8, 0.9],
            "spec_idx": [1, 0],
            "beam_rank": [0, 0],
        }
    ).to_csv(path, index=False)

    pair = score_alphanovo_subset.prepare_alphanovo_pair(path, alpha_unknown_charge_reference, alphabet)
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair)

    assert pair.targets.shape[0] == pair.predictions.shape[0] == 3
    assert pair.charge.tolist() == [2, 0, 3]
    assert np.isnan(pair.confidence[1].item())
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(2 / 3)
    assert metrics["test/mass_precision_recall_batched_aa_recall"] == pytest.approx(2 / 3)


def test_alphanovo_cannot_credit_prediction_of_an_unavailable_reference(alpha_unknown_charge_reference, tmp_path):
    alphabet = Alphabet()
    path = tmp_path / "native.csv"
    pd.DataFrame(
        {
            "peptide_prediction": [alphabet.encode("A", "", ""), alphabet.encode("R", "", "")],
            "score": [0.9, 1.0],
            "spec_idx": [0, 1],
            "beam_rank": [0, 0],
        }
    ).to_csv(path, index=False)
    pair = score_alphanovo_subset.prepare_alphanovo_pair(path, alpha_unknown_charge_reference, alphabet)
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair)
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1 / 3)
    assert np.isnan(pair.confidence[1].item())


@pytest.mark.parametrize(
    ("reference_indices", "prediction_indices"),
    [
        pytest.param([10, 30], [30, 10], id="full-hdf-spectrum-ids"),
        pytest.param([0, 0], [1, 0], id="legacy-hdf-position-indices"),
    ],
)
def test_alphanovo_reorders_predictions_to_hdf_spectrum_order(tmp_path, reference_indices, prediction_indices):
    alphabet = Alphabet()
    target_hdf = tmp_path / "targets.hdf"
    _write_hdf(target_hdf, ["A", "D"])
    with h5py.File(target_hdf, "r+") as handle:
        handle["library/precursor_df/spec_idx"][:] = reference_indices
    path = tmp_path / "native.csv"
    pd.DataFrame(
        {
            "peptide_prediction": [alphabet.encode("D", "", ""), alphabet.encode("A", "", "")],
            "score": [0.8, 0.9],
            "spec_idx": prediction_indices,
            "beam_rank": [0, 0],
        }
    ).to_csv(path, index=False)
    pair = score_alphanovo_subset.prepare_alphanovo_pair(path, target_hdf, alphabet)
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair)
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == 1.0
    assert pair.confidence.tolist() == [0.9, 0.8]


@pytest.mark.parametrize(
    ("reference_indices", "prediction_indices", "error"),
    [
        pytest.param([10, 30], [10], "one best-beam prediction per HDF spectrum", id="missing-spectrum"),
        pytest.param([10, 30], [10, 20], "one best-beam prediction per HDF spectrum", id="unknown-spectrum"),
        pytest.param([10, 10], [10, 30], "duplicate spec_idx values", id="duplicate-reference-id"),
        pytest.param([0, 0], [0, 2], "legacy all-zero spec_idx values", id="gapped-legacy-positions"),
        pytest.param([10, 30], [10, 10], "one best-beam row per spectrum", id="duplicate-best-beam"),
        pytest.param([0, 0], [], "one best-beam prediction per HDF spectrum", id="empty-predictions"),
    ],
)
def test_alphanovo_rejects_invalid_spectrum_alignment(tmp_path, reference_indices, prediction_indices, error):
    alphabet = Alphabet()
    target_hdf = tmp_path / "targets.hdf"
    _write_hdf(target_hdf, ["A"] * len(reference_indices))
    with h5py.File(target_hdf, "r+") as handle:
        handle["library/precursor_df/spec_idx"][:] = reference_indices
    path = tmp_path / "native.csv"
    pd.DataFrame(
        {
            "peptide_prediction": [alphabet.encode("A", "", "")] * len(prediction_indices),
            "score": [0.9] * len(prediction_indices),
            "spec_idx": prediction_indices,
            "beam_rank": [0] * len(prediction_indices),
        }
    ).to_csv(path, index=False)

    with pytest.raises(ValueError, match=error):
        score_alphanovo_subset.prepare_alphanovo_pair(path, target_hdf, alphabet)


@pytest.mark.parametrize("missing_column", ["peptide_prediction", "score", "spec_idx", "beam_rank"])
def test_alphanovo_rejects_missing_prediction_columns(tmp_path, missing_column):
    alphabet = Alphabet()
    path = tmp_path / "native.csv"
    frame = pd.DataFrame(
        {"peptide_prediction": [alphabet.encode("A", "", "")], "score": [0.9], "spec_idx": [0], "beam_rank": [0]}
    )
    frame.drop(columns=missing_column).to_csv(path, index=False)
    target_hdf = tmp_path / "targets.hdf"
    _write_hdf(target_hdf, ["A"])

    with pytest.raises(ValueError, match=f"missing columns: \\['{missing_column}'\\]"):
        score_alphanovo_subset.prepare_alphanovo_pair(path, target_hdf, alphabet)


@pytest.mark.parametrize("native_indices", [[0, 1, 2], [0, 2], [10, 30]])
def test_alphanovo_rejects_indices_outside_dense_usable_view(alpha_unknown_charge_reference, tmp_path, native_indices):
    alphabet = Alphabet()
    path = tmp_path / "native.csv"
    pd.DataFrame(
        {
            "peptide_prediction": [alphabet.encode("A", "", "")] * len(native_indices),
            "score": [0.9] * len(native_indices),
            "spec_idx": native_indices,
            "beam_rank": [0] * len(native_indices),
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="dense best-beam row per usable"):
        score_alphanovo_subset.prepare_alphanovo_pair(path, alpha_unknown_charge_reference, alphabet)


def test_prepare_alphanovo_pair_accepts_mass_equivalent_saved_truth_alias(tmp_path):
    alphabet = Alphabet()
    saved_truth = alphabet.encode("A", "Acetyl@Any_N-term", "0")
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [saved_truth],
            "peptide_prediction": [alphabet.encode("A", "", "")],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(
        target_hdf,
        ["A"],
        mods=["Acetyl@Protein_N-term"],
        mod_sites=["0"],
    )

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)

    assert len(pair.targets) == 1


def test_saved_truth_diagnostic_preserves_legacy_pyroglu_encoding_only_as_a_check(tmp_path):
    alphabet = Alphabet()
    sequence = "QVHPDTGISSK"
    modification = "Gln->pyro-Glu@Q^Any_N-term"
    legacy_saved_truth = alphabet.encode(sequence, modification, "0")
    canonical_prediction = alphabet.encode(sequence, modification, "1")
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [legacy_saved_truth],
            "peptide_prediction": [canonical_prediction],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(
        target_hdf,
        [sequence],
        mods=[modification],
        mod_sites=["0"],
    )

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair)

    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)


def test_saved_truth_diagnostic_accepts_mass_preserving_unnamed_reference(tmp_path):
    alphabet = Alphabet()
    saved_truth = alphabet.encode("AAM", "Met->Hse@M^Any_C-term", "3")
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [saved_truth],
            "peptide_prediction": [saved_truth],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    original_predictions = prediction_path.read_bytes()
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["AAM"], mods=["MassShift:-29.992806@M"], mod_sites=["3"])

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)

    target_masses = [
        pair.alphabet.idx_to_mass[token]
        for token in pair.targets[0].tolist()
        if token not in pair.alphabet.special_indices
    ]
    expected_masses = [
        alphabet.idx_to_mass[alphabet.tok_to_idx["A"]],
        alphabet.idx_to_mass[alphabet.tok_to_idx["A"]],
        alphabet.idx_to_mass[alphabet.tok_to_idx["M"]] - 29.992806,
    ]
    assert target_masses == pytest.approx(expected_masses, rel=0, abs=1e-9)
    assert prediction_path.read_bytes() == original_predictions
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair)
    assert metrics["test/mass_precision_recall_batched_pep_recall"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("sequence", "shift", "saved_truth"),
    [
        pytest.param(
            "AMA",
            "-29.992606",
            lambda alphabet: alphabet.encode("AMA", "Met->Hse@M^Any_C-term", "2"),
            id="mass-difference-inside-peptide-matching-tolerance",
        ),
        pytest.param(
            "MMA",
            "-29.992806",
            lambda alphabet: alphabet.encode("MMA", "Met->Hse@M^Any_C-term", "1"),
            id="same-total-mass-at-different-sites",
        ),
        pytest.param(
            "AMA",
            "-29.992806",
            lambda alphabet: alphabet.encode("AM", "Met->Hse@M^Any_C-term", "2"),
            id="different-token-count",
        ),
        pytest.param(
            "AMA",
            "-29.992806",
            lambda alphabet: [alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"]],
            id="omitted-unknown-reference-residue",
        ),
        pytest.param(
            "AMA",
            "-29.992806",
            lambda alphabet: [alphabet.unk_idx, alphabet.tok_to_idx["A"], alphabet.tok_to_idx["A"]],
            id="misplaced-unknown-reference-residue",
        ),
        pytest.param(
            "AMA",
            "-29.992806",
            lambda alphabet: [
                alphabet.tok_to_idx["A"],
                alphabet.unk_idx,
                alphabet.tok_to_idx["T"],
                alphabet.tok_to_idx["A"],
            ],
            id="unknown-cannot-be-dropped-for-mass-comparison",
        ),
    ],
)
def test_saved_truth_diagnostic_rejects_inconsistent_unnamed_reference(tmp_path, sequence, shift, saved_truth):
    alphabet = Alphabet()
    prediction_path = tmp_path / "species_predictions.csv"
    pd.DataFrame(
        {
            "truth": [saved_truth(alphabet)],
            "peptide_prediction": [alphabet.encode(sequence, "", "")],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, [sequence], mods=[f"MassShift:{shift}@M"], mod_sites=["2"])

    with pytest.raises(ValueError, match="saved truth"):
        score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)


@pytest.mark.parametrize("unresolved", ["<unk>", "<mask>"])
def test_prepare_alphanovo_pair_retains_unresolved_emissions_as_nonmatches(tmp_path, unresolved):
    alphabet = Alphabet()
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [alphabet.encode("MY", "", "")],
            "peptide_prediction": [
                [alphabet.tok_to_idx["M"], alphabet.tok_to_idx[unresolved], alphabet.tok_to_idx["Y"]]
            ],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["MY"])

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    target, predicted, _matches, emitted, correct = MassPrecisionRecallBatched(pair.alphabet).aa_pep_matching(
        pair.predictions, pair.targets, None, None
    )

    assert (predicted, target, emitted, correct) == (3, 2, 1, 0)


@pytest.mark.parametrize(
    "tokens",
    [["<unk>", "A"], ["<mask>", "<unk>", "A"], ["<unk>", "<unk>"]],
)
def test_leading_unresolved_residues_remain_in_mixed_cohort_precision(tmp_path, tokens):
    alphabet = Alphabet()
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "peptide_prediction": [alphabet.encode("A", "", ""), [alphabet.tok_to_idx[token] for token in tokens]],
            "score": [0.9, 0.8],
            "spec_idx": [0, 1],
            "beam_rank": [0, 0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["A", "A"])

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)
    masses = pair.alphabet.get_residue_masses(pair.predictions[1].tolist())
    unknown_count = sum(token in {"<unk>", "<mask>"} for token in tokens)
    assert len(masses) == len(tokens)
    assert np.isnan(masses).sum() == unknown_count
    assert (pair.predictions[1] == pair.alphabet.unk_idx).sum().item() == unknown_count
    counts = MassPrecisionRecallBatched(pair.alphabet).aa_pep_matching(pair.predictions, pair.targets, None, None)
    assert counts == (2, 1 + len(tokens), 1, 2, 1)
    metrics = score_alphanovo_subset.compute_prediction_metrics(pair, {"test/mass_precision_recall_batched"})
    assert metrics["test/mass_precision_recall_batched_aa_prec"] == pytest.approx(1 / (1 + len(tokens)))
    assert metrics["test/mass_precision_recall_batched_pep_precision"] == 0.5
    rows = psm_rows("species", pair.predictions, pair.targets, pair.confidence, pair.alphabet, pair.backbone_ids)
    assert rows[0]["is_correct"]
    assert not rows[1]["is_correct"]
    assert json.loads(rows[1]["pred_masses"]).count(None) == unknown_count


def test_actual_terminal_annotation_remains_terminal_when_remapping():
    alphabet = Alphabet()
    terminal = "Acetyl@Any_N-term"
    prediction = score_alphanovo_subset._remap_prediction_rows([[("", terminal), ("A", None)]], alphabet)
    assert prediction.tolist() == [[alphabet.tok_to_idx[f"[{terminal}]"], alphabet.tok_to_idx["A"]]]
    assert alphabet.unk_idx not in prediction
    assert alphabet.get_residue_masses(prediction[0].tolist()) == pytest.approx(
        [alphabet.idx_to_mass[alphabet.tok_to_idx["A"]] + alphabet.idx_to_mass[alphabet.tok_to_idx[f"[{terminal}]"]]]
    )


def test_old_alphanovo_species_metrics_require_rescoring(tmp_path):
    alphabet = Alphabet()
    species_dir = tmp_path / "species"
    species_dir.mkdir()
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, ["A"])
    pd.DataFrame(
        {"peptide_prediction": [alphabet.encode("A", "", "")], "score": [0.9], "spec_idx": [0], "beam_rank": [0]}
    ).to_csv(species_dir / "species_predictions.csv", index=False)
    score_prediction_species(species_dir, target_hdf, alphabet)
    provenance = species_dir / "species_metrics.csv.provenance.json"
    payload = json.loads(provenance.read_text())
    payload.pop("scoring_schema_version")
    provenance.write_text(json.dumps(payload))
    valid, reason = score_alphanovo_subset.species_metrics_artifact_status(species_dir, target_hdf, alphabet)
    assert not valid
    assert "scoring schema" in reason


@pytest.mark.parametrize("trailing_tokens", [[], ["Y", "<unk>", "<mask>"]])
def test_prepare_alphanovo_pair_preserves_residue_replacing_native_modifications(tmp_path, trailing_tokens):
    alphabet = Alphabet()
    sequence = "FTDTSLMY"
    native = alphabet.encode(sequence, "Oxidation@M", "7")
    prediction_path = tmp_path / "predictions.csv"
    pd.DataFrame(
        {
            "truth": [native],
            "peptide_prediction": [
                [
                    alphabet.cls_idx,
                    *native,
                    alphabet.eos_idx,
                    *(alphabet.tok_to_idx[token] for token in trailing_tokens),
                ]
            ],
            "score": [0.9],
            "spec_idx": [0],
            "beam_rank": [0],
        }
    ).to_csv(prediction_path, index=False)
    target_hdf = tmp_path / "species.hdf"
    _write_hdf(target_hdf, [sequence], mods=["Oxidation@M"], mod_sites=["7"])

    pair = score_alphanovo_subset.prepare_alphanovo_pair(prediction_path, target_hdf, alphabet)

    assert MassPrecisionRecallBatched(pair.alphabet).aa_pep_matching(pair.predictions, pair.targets, None, None) == (
        8,
        8,
        8,
        1,
        1,
    )
