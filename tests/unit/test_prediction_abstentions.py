"""Unknown predictions remain recall misses without becoming partial peptides."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from alphabase.spectral_library.flat import SpecLibFlat
from torchmetrics.classification import MulticlassPrecision, MulticlassRecall

from alphanovo.model.mixins.bidirectional import BidirectionalDecodingMixin
from alphanovo.model.outputs import InferenceOutput
from alphanovo.runtime.mixins import InferenceMixin
from alphanovo.utils.data import Results
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    MassAUC,
    MassPrecisionRecall,
    MassPrecisionRecallBatched,
    MassRecallAtFDR,
    PeptideRecovery,
)
from alphanovo.utils.prediction_speclib_writer import annotate_predictions, attach_annotations


@pytest.fixture
def abstention_tokens(alphabet):
    peptide = alphabet.encode("PEP", "", "")
    references = torch.tensor([[alphabet.cls_idx, *peptide, alphabet.eos_idx]] * 3)
    predictions = references.clone()
    predictions[1, 2] = alphabet.unk_idx
    predictions[2, 1] = alphabet.unk_idx
    return references, predictions


@pytest.mark.parametrize("beams", [False, True])
def test_abstentions_preserve_references_and_candidate_slots(alphabet, abstention_tokens, beams, caplog):
    references, predictions = abstention_tokens
    original = predictions.clone()
    if beams:
        predictions = predictions.unsqueeze(0)
    confidence = torch.full(predictions.shape[:-1], 0.9)
    output = InferenceOutput(
        prediction=predictions,
        conf=confidence,
        token_scores=torch.ones_like(predictions, dtype=torch.float32),
        gt_tokens=references,
    ).discard_unknown_predictions(alphabet)

    assert output.prediction.shape == predictions.shape
    torch.testing.assert_close(output.gt_tokens, references)
    torch.testing.assert_close(predictions.reshape_as(original), original)
    torch.testing.assert_close(output.prediction.reshape_as(original)[0], references[0])
    assert (output.prediction.reshape_as(original)[1:] == alphabet.padding_idx).all()
    assert torch.isnan(output.conf.reshape(-1)[1:]).all()
    assert output.conf.reshape(-1)[0] == confidence.reshape(-1)[0]
    assert (output.token_scores.reshape_as(original)[1:] == 0).all()
    assert "Discarding 2 predictions containing <unk> as abstentions" in caplog.text


def test_unknown_after_eos_does_not_discard_prediction(alphabet):
    tokens = torch.tensor([[alphabet.tok_to_idx["A"], alphabet.eos_idx, alphabet.unk_idx]])
    output = InferenceOutput(prediction=tokens, conf=torch.tensor([0.8])).discard_unknown_predictions(alphabet)
    assert output.prediction.tolist() == [[alphabet.tok_to_idx["A"], alphabet.eos_idx, alphabet.padding_idx]]
    assert output.conf.item() == pytest.approx(0.8)


@pytest.mark.parametrize("as_list", [False, True])
def test_mass_precision_excludes_abstentions_but_recall_keeps_references(alphabet, abstention_tokens, as_list):
    references, predictions = abstention_tokens
    if as_list:
        references, predictions = list(references.unbind()), list(predictions.unbind())
    metric = MassPrecisionRecallBatched(alphabet)
    metric.update(predictions, references)
    assert int(metric.n_targ_pep) == 3
    assert int(metric.n_targ_aa) == 9
    assert int(metric.n_pred_pep) == 1
    assert int(metric.n_pred_aa) == 3
    expected = {"aa_prec": 1.0, "aa_recall": 1 / 3, "pep_recall": 1 / 3, "pep_precision": 1.0}
    assert {key: float(value) for key, value in metric.compute().items()} == pytest.approx(expected)
    unbatched = MassPrecisionRecall(alphabet).compute_unbatched(predictions, references, conf=torch.ones(3))
    assert unbatched == pytest.approx(expected)


def test_peptide_and_amino_acid_recall_keep_abstained_references(alphabet, abstention_tokens):
    references, predictions = abstention_tokens
    metrics = [
        PeptideRecovery(alphabet),
        AminoAcidMetric(
            MulticlassRecall,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
    ]
    for metric in metrics:
        metric.update(predictions, references)
        assert float(metric.compute()) == pytest.approx(1 / 3)


def test_amino_acid_precision_excludes_abstentions(alphabet, abstention_tokens):
    references, predictions = abstention_tokens
    metric = AminoAcidMetric(
        MulticlassPrecision,
        alphabet=alphabet,
        num_classes=len(alphabet.tokens),
        ignore_index=alphabet.padding_idx,
        average="micro",
    )
    metric.update(predictions, references)
    assert metric.metric_count == 1
    assert float(metric.compute()) == 1.0


@pytest.mark.parametrize("scores", [[0.9, float("nan"), float("nan")], [0.9, 1.0, 1.0]])
def test_retained_fdr_metric_excludes_abstentions_from_ranking(alphabet, abstention_tokens, scores):
    references, predictions = abstention_tokens
    result = MassRecallAtFDR(alphabet).compute_unbatched(
        predictions, references, prec_mz=None, prec_charge=None, conf=torch.tensor(scores)
    )
    assert result == pytest.approx({"recall": 1 / 3, "threshold": 0.9})


@pytest.mark.parametrize("abstention_score", [float("nan"), 1.0])
def test_mass_auc_excludes_abstentions_from_ranking(alphabet, abstention_tokens, abstention_score):
    references, predictions = abstention_tokens
    predictions[1] = references[1]
    confidence = torch.tensor([0.9, 0.8, abstention_score])

    auc = MassAUC(alphabet).compute_unbatched(predictions, references, conf=confidence)

    assert auc == pytest.approx(1 / 3)


def test_all_abstentions_have_zero_recall_and_auc(alphabet, abstention_tokens):
    references, predictions = abstention_tokens
    predictions[:, 1] = alphabet.unk_idx
    output = InferenceOutput(prediction=predictions, conf=torch.ones(3)).discard_unknown_predictions(alphabet)
    metric = MassPrecisionRecallBatched(alphabet)
    metric.update(output.prediction, references)
    assert metric.compute()["pep_recall"] == 0.0
    assert metric.compute()["pep_precision"] == 1.0
    assert MassAUC(alphabet).compute_unbatched(output.prediction, references, conf=output.conf) == 0.0


def test_fusion_does_not_promote_another_candidate_after_abstention(alphabet, abstention_tokens):
    references, predictions = abstention_tokens
    model = BidirectionalDecodingMixin()
    model.alphabet = alphabet
    model.num_return_sequences = 1
    fused = model._fuse_direction_outputs(
        {
            "n_to_c": InferenceOutput(prediction=predictions[1:2], conf=torch.tensor([0.9]), gt_tokens=references[1:2]),
            "c_to_n": InferenceOutput(prediction=references[1:2], conf=torch.tensor([0.8]), gt_tokens=references[1:2]),
        }
    )
    assert fused.chosen_direction.tolist() == [0]
    assert (fused.prediction == alphabet.padding_idx).all()
    assert fused.conf.isnan().all()
    torch.testing.assert_close(fused.gt_tokens, references[1:2])


def test_prediction_table_preserves_abstained_spectra_without_mass_or_score(alphabet, abstention_tokens):
    references, predictions = abstention_tokens
    controller = InferenceMixin()
    controller.alphabet = alphabet
    controller.model = SimpleNamespace(alphabet=alphabet)
    controller.config = SimpleNamespace(model=SimpleNamespace(name="alphanovo"))
    output = InferenceOutput(
        prediction=predictions,
        gt_tokens=references,
        conf=torch.ones(3),
        spec_idx=torch.tensor([10, 20, 30]),
        precursors=torch.tensor([[1000.0, 2.0, 501.0]] * 3),
    )
    table = controller._process_predictions([output])
    assert table["spec_idx"].tolist() == [10, 20, 30]
    assert table["truth"].tolist() == references.tolist()
    assert table.loc[1:, ["score", "predicted_mz"]].isna().all().all()
    assert table["peptide_prediction"].map(
        lambda tokens: alphabet.decode(tokens, remove_special_tokens=True)
    ).tolist() == ["PEP", "", ""]


def test_unknown_prediction_is_not_annotated_as_a_shorter_peptide(alphabet, abstention_tokens):
    _references, predictions = abstention_tokens
    results = Results(
        metrics=None,
        predictions=pd.DataFrame(
            {
                "source_file": ["input.mgf"],
                "spec_idx": [10],
                "beam_rank": [0],
                "peptide_prediction": [predictions[1].tolist()],
            }
        ),
        name="abstention",
    )
    annotations, library = annotate_predictions(
        results=results, alphabet=alphabet, speclib_flat=SpecLibFlat(), build_speclib=True
    )
    assert annotations.empty
    assert library is None
    joined = attach_annotations(results.predictions, annotations)
    assert len(joined) == 1
    assert joined["sequence_coverage"].isna().all()
