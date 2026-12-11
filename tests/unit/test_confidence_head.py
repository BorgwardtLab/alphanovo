import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from pyprojroot import here
from torch.nn import functional

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.confidence_head import (
    TOKEN_FEATURE_NAMES,
    CandidateEvidence,
    ConfidenceHead,
    ConfidenceHeadConfig,
    ConfidenceHeadFeatureConfig,
    candidate_features,
    candidate_labels,
    checkpoint_with_head,
    concatenated,
    cut_list_features,
    fit,
    fit_trainer,
    list_length_weights,
    padded_states,
    residue_tokens,
    stacked,
)
from alphanovo.model.outputs import InferenceOutput
from alphanovo.runtime.controller import ModelController
from alphanovo.tokenizers import Alphabet
from scripts import fit_confidence_head

DIM_MODEL = 8


def peptide_tokens(alphabet: Alphabet, peptide: str) -> list[int]:
    return [alphabet.cls_idx, *[alphabet.tok_to_idx[residue] for residue in peptide], alphabet.eos_idx, 0]


@pytest.fixture
def head_config(hydra_config: callable) -> ConfidenceHeadConfig:
    return ConfidenceHeadConfig.from_mapping(
        hydra_config(config_name="inference", overrides=["confidence_head=test"]).confidence_head
    )


def untrained_head(
    alphabet: Alphabet, dim_model: int, n_candidates: int, feature_config: ConfidenceHeadFeatureConfig
) -> ConfidenceHead:
    n_features = len(feature_config.feature_names)
    scale = (
        torch.zeros(n_features),
        torch.ones(n_features),
        torch.zeros(len(TOKEN_FEATURE_NAMES)),
        torch.ones(len(TOKEN_FEATURE_NAMES)),
    )
    return ConfidenceHead(
        dim_model,
        alphabet.vocab_size,
        scale,
        n_candidates,
        feature_config=feature_config,
    ).eval()


@pytest.fixture
def decode(alphabet: Alphabet) -> dict:
    """One spectrum, three candidates: a peptide, its leucine spelling, and one with another residue mass.

    The second candidate comes from the C-to-N decoder, which gives none of its tokens less than 0.99.
    """
    tokens = torch.tensor([[peptide_tokens(alphabet, peptide) for peptide in ("PEPTIDEK", "PEPTLDEK", "PEPSIDEK")]])
    scored = (tokens != 0) & (torch.arange(tokens.size(-1)) > 0)
    n_to_c = torch.full(tokens.shape, 0.995)
    n_to_c[..., 3] = 0.4
    c_to_n = torch.full(tokens.shape, 0.99)
    log_probability = torch.stack([n_to_c, c_to_n], dim=-1).log()
    token_features = torch.cat([log_probability, -log_probability], dim=-1) * scored.unsqueeze(-1)
    charge = torch.tensor([2.0])
    return {
        "tokens": tokens,
        "token_features": token_features,
        "conf": torch.tensor([[0.9, 0.8, 0.7 - 1.0]]),
        "generating_direction": torch.tensor([[0, 1, 0]]),
        "charge": charge,
        "precursor_mz": alphabet.calc_mass_batch_from_tokens(tokens[0, :1], charge),
    }


def evidence_of(decode: dict) -> CandidateEvidence:
    tokens = decode["tokens"]
    return CandidateEvidence(tokens, torch.randn(*tokens.shape, 2 * DIM_MODEL), decode["token_features"])


def feature(features: torch.Tensor, feature_config: ConfidenceHeadFeatureConfig, name: str) -> list[float]:
    return features[0, :, feature_config.feature_names.index(name)].tolist()


def test_candidate_features_read_both_decoders_and_the_list(
    alphabet: Alphabet, decode: dict, head_config: ConfidenceHeadConfig
) -> None:
    features = candidate_features(
        **decode, alphabet=alphabet, isotope_error_range=(0, 1), feature_config=head_config.features
    )

    assert feature(features, head_config.features, "matches_precursor") == [1.0, 1.0, 0.0]
    assert feature(features, head_config.features, "score_without_precursor_penalty") == pytest.approx([0.9, 0.8, 0.7])
    assert feature(features, head_config.features, "n_to_c_min_log_probability")[0] == pytest.approx(math.log(0.4))
    assert feature(features, head_config.features, "c_to_n_mean_log_probability")[0] == pytest.approx(math.log(0.99))
    # The probability features read the decoder that generated each candidate.
    assert feature(features, head_config.features, "tokens_below_0.5") == pytest.approx([1 / 9, 0.0, 1 / 9])
    assert feature(features, head_config.features, "candidate_rank") == pytest.approx([0.0, 1 / 3, 2 / 3])
    # The leucine spelling is the same answer, so the alternative to the first candidate is the third.
    assert feature(features, head_config.features, "has_lower_ranked_alternative") == [1.0, 1.0, 0.0]
    assert feature(features, head_config.features, "score_gap_to_alternative")[0] == pytest.approx(0.9 - (0.7 - 1.0))
    assert feature(features, head_config.features, "precursor_error")[0] == pytest.approx(0.0, abs=1e-3)


def test_cut_list_features_describe_every_shorter_list(
    alphabet: Alphabet, decode: dict, head_config: ConfidenceHeadConfig
) -> None:
    features, rank = cut_list_features(
        **decode, alphabet=alphabet, isotope_error_range=(0, 1), feature_config=head_config.features
    )

    assert rank.tolist() == [0, 0, 1, 0, 1, 2]
    assert list_length_weights(rank).tolist() == pytest.approx([1.0, 1 / 2, 1 / 2, 1 / 3, 1 / 3, 1 / 3])
    assert features.shape == (1, 6, len(head_config.features.feature_names))
    # Alone in its list, the first candidate has no alternative; the third candidate supplies one in the full list.
    assert feature(features, head_config.features, "has_lower_ranked_alternative") == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]


def test_rows_of_one_candidate_read_the_same_tokens_as_a_copy_per_row(
    alphabet: Alphabet, decode: dict, head_config: ConfidenceHeadConfig
) -> None:
    features, rank = cut_list_features(
        **decode, alphabet=alphabet, isotope_error_range=(0, 1), feature_config=head_config.features
    )
    evidence = evidence_of(decode)
    copies = CandidateEvidence(
        *(field[:, rank] for field in (evidence.tokens, evidence.states, evidence.token_features))
    )
    head = untrained_head(alphabet, DIM_MODEL, 3, head_config.features)

    shared = head(evidence, features, rank, alphabet.padding_idx, alphabet.eos_idx)
    copied = head(copies, features, torch.arange(len(rank)), alphabet.padding_idx, alphabet.eos_idx)

    for values, expected in zip(shared, copied, strict=True):
        torch.testing.assert_close(values, expected)


def test_candidate_labels_take_lysine_and_glutamine_apart(
    alphabet: Alphabet, head_config: ConfidenceHeadConfig
) -> None:
    candidates = torch.tensor([[peptide_tokens(alphabet, peptide) for peptide in ("PEPTLDEK", "PEPTIDEQ")]])

    residue_correct, correct = candidate_labels(
        alphabet, candidates, torch.tensor([peptide_tokens(alphabet, "PEPTIDEK")]), label_config=head_config.labels
    )

    assert correct.tolist() == [[True, False]]
    assert residue_correct[0, 1, 1:9].tolist() == [True] * 7 + [False]
    assert not residue_correct[..., [0, 9, 10]].any()


def test_fit_learns_what_the_score_misses(
    alphabet: Alphabet, head_config: ConfidenceHeadConfig, tmp_path: Path
) -> None:
    generator = torch.Generator().manual_seed(0)
    n_spectra = 1000
    tokens = torch.tensor(peptide_tokens(alphabet, "PEPTIDEK")).expand(n_spectra, 2, -1)
    evidence = CandidateEvidence(
        tokens,
        torch.randn(*tokens.shape, 2 * DIM_MODEL, generator=generator),
        torch.randn(*tokens.shape, len(TOKEN_FEATURE_NAMES), generator=generator),
    )
    names = head_config.features.feature_names
    features = torch.randn(n_spectra, 2, len(names), generator=generator)
    features[..., names.index("score_odds")] = 0.0
    correct = features[..., names.index("tokens_below_0.99")] < 0
    training_config = replace(head_config.training, batch_size=8, max_epochs=10)
    validation = torch.arange(n_spectra) % 5 == 0

    head, _ = fit(
        tokens,
        evidence.states[tokens != alphabet.padding_idx],
        evidence.token_features,
        features,
        torch.arange(2),
        torch.zeros(tokens.shape, dtype=torch.bool),
        correct,
        validation,
        alphabet,
        0,
        feature_config=head_config.features,
        training_config=training_config,
        trainer=fit_trainer(
            training_config, accelerator="cpu", loggers=False, callbacks=None, default_root_dir=tmp_path
        ),
    )
    loaded = ConfidenceHead.from_checkpoint(checkpoint_with_head({"state_dict": {}}, head))
    assert loaded is not None

    held_out = evidence.tokens[validation], evidence.states[validation], evidence.token_features[validation]
    with torch.no_grad():
        logits = loaded(
            CandidateEvidence(*held_out), features[validation], torch.arange(2), alphabet.padding_idx, alphabet.eos_idx
        )[1]
    assert ((logits > 0) == correct[validation]).float().mean() > 0.9


@pytest.fixture
def beam_model(tiny_model_kwargs: dict, mock_trainer: MagicMock) -> AlphaNovo:
    """A beam decode whose token probabilities are the decoders' own.

    Before ``min_peptide_len`` residues the decode blocks EOS and renormalises the probabilities of the other tokens.
    """
    model = AlphaNovo(
        **{
            **tiny_model_kwargs,
            "num_return_sequences": 4,
            "n_beams": 4,
            "use_constraints": False,
            "prediction_method": "constrained",
            "min_peptide_len": 0,
        }
    )
    model._trainer = mock_trainer
    return model.eval()


def test_second_pass_reproduces_the_decode_token_probabilities(
    beam_model: AlphaNovo, create_test_batch: callable, head_config: ConfidenceHeadConfig
) -> None:
    batch: BatchDict = {**create_test_batch(batch_size=3, n_peaks=20), "gt_tokens": None}

    output, evidence = beam_model.decode_with_evidence(
        batch, 3, log_probability_min=head_config.features.log_probability_min
    )

    generating = output.chosen_direction[:, :3, None, None].expand(-1, -1, evidence.tokens.size(-1), 1)
    probability = evidence.token_features[..., :2].gather(-1, generating).squeeze(-1).exp()
    token_scores = output.token_scores[:, :3, : evidence.tokens.size(-1)]
    scored = token_scores > 0
    assert evidence.states.shape == (*evidence.tokens.shape, 2 * beam_model.dim_model)
    torch.testing.assert_close(probability[scored], token_scores[scored])


def test_scoring_the_decoded_candidates_again_reproduces_their_evidence(
    beam_model: AlphaNovo, create_test_batch: callable, head_config: ConfidenceHeadConfig
) -> None:
    batch: BatchDict = {**create_test_batch(batch_size=3, n_peaks=20), "gt_tokens": None}
    log_probability_min = head_config.features.log_probability_min
    output, evidence = beam_model.decode_with_evidence(batch, 3, log_probability_min=log_probability_min)

    rescored = beam_model.score_candidates(batch, output.prediction[:, :3], log_probability_min=log_probability_min)

    torch.testing.assert_close(rescored.tokens, evidence.tokens)
    torch.testing.assert_close(rescored.states, evidence.states)
    torch.testing.assert_close(rescored.token_features, evidence.token_features)


def test_predict_step_states_the_calibrated_score_of_the_best_candidates(
    beam_model: AlphaNovo, create_test_batch: callable, head_config: ConfidenceHeadConfig
) -> None:
    batch = create_test_batch(batch_size=3, n_peaks=20)
    without_head = beam_model.predict_step(batch, 0)
    beam_model.confidence_head = untrained_head(beam_model.alphabet, beam_model.dim_model, 2, head_config.features)

    output = beam_model.predict_step(batch, 0)

    torch.testing.assert_close(output.conf, without_head.conf)
    torch.testing.assert_close(output.prediction, without_head.prediction)
    assert ((output.calibrated_score[:, :2] > 0) & (output.calibrated_score[:, :2] < 1)).all()
    assert output.calibrated_score[:, 2:].isnan().all()
    described = output.prediction[:, :2]
    residues = residue_tokens(described, beam_model.alphabet.padding_idx, beam_model.alphabet.eos_idx)
    assert output.token_scores.shape == output.prediction.shape
    assert ((output.token_scores[:, :2][residues] > 0) & (output.token_scores[:, :2][residues] < 1)).all()
    assert (output.token_scores[:, :2][~residues] == 0).all()
    assert output.token_scores[:, 2:].isnan().all()


def test_custom_feature_config_round_trips_through_checkpoint_and_predict(
    beam_model: AlphaNovo, create_test_batch: callable, head_config: ConfidenceHeadConfig
) -> None:
    custom_features = replace(head_config.features, weak_probabilities=(0.5, 0.9), log_probability_min=-8.0)
    head = untrained_head(beam_model.alphabet, beam_model.dim_model, 2, custom_features)
    checkpoint = checkpoint_with_head({"state_dict": {}}, head)

    loaded = ConfidenceHead.from_checkpoint(checkpoint)
    assert loaded is not None
    assert loaded.feature_config == custom_features

    beam_model.confidence_head = loaded
    output = beam_model.predict_step(create_test_batch(batch_size=2, n_peaks=20), 0)
    assert ((output.calibrated_score[:, :2] > 0) & (output.calibrated_score[:, :2] < 1)).all()
    assert output.calibrated_score[:, 2:].isnan().all()


def test_predictions_leave_the_residue_probabilities_of_undescribed_candidates_empty() -> None:
    output = InferenceOutput(
        prediction=torch.tensor([[5, 6, 7], [5, 7, 6]]),
        token_scores=torch.tensor([[0.0, 0.9, 0.8], [math.nan, math.nan, math.nan]]),
        calibrated_score=torch.tensor([0.7, math.nan]),
    )

    assert output.to_df()["aa_scores"].tolist() == [[0.0, pytest.approx(0.9), pytest.approx(0.8)], []]


def test_stacked_pads_every_batch_to_the_longest_candidate() -> None:
    batches = [torch.arange(n * 2 * length).reshape(n, 2, length) for n, length in ((3, 4), (2, 6), (1, 5))]
    expected = torch.cat([functional.pad(batch, (0, 6 - batch.size(2)), value=-1) for batch in batches])

    result = stacked(batches, padding_value=-1)

    assert torch.equal(result, expected)


def test_concatenated_releases_every_batch_it_copies() -> None:
    batches = [torch.randn(n, 4) for n in (3, 2, 5)]
    expected = torch.cat(batches)

    result = concatenated(batches)

    assert torch.equal(result, expected)
    assert batches == []


def test_padded_states_hold_the_states_of_any_spectra_as_padded_evidence(alphabet: Alphabet) -> None:
    generator = torch.Generator().manual_seed(0)
    lengths = torch.randint(1, 9, (6, 3), generator=generator)
    tokens = torch.where(torch.arange(9) < lengths.unsqueeze(-1), alphabet.eos_idx, alphabet.padding_idx)
    states = torch.randn(*tokens.shape, 4, generator=generator)
    present = tokens != alphabet.padding_idx
    counts = present.sum(dim=-1)
    starts = counts.flatten().cumsum(dim=0).view(counts.shape) - counts
    spectra = torch.tensor([4, 0, 2])
    length = int(counts[spectra].max())

    result = padded_states(states[present], starts[spectra], tokens[spectra, :, :length], alphabet.padding_idx)

    assert torch.equal(result, (states * present.unsqueeze(-1))[spectra, :, :length])


def test_fit_adds_or_replaces_the_head_inference_loads(tmp_path) -> None:
    checkpoint = here() / "tests/test_data/tiny_alphanovo.ckpt"
    overrides = [
        "data=test",
        "model=test",
        "preprocessing=test",
        "compute=test",
        "loaders=test",
        "logs=test",
        "model.n_beams=2",
        "model.num_return_sequences=2",
        f"logs.path={tmp_path / 'logs'}",
    ]
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        fit_config = compose(
            config_name="inference",
            overrides=[
                "confidence_head=test",
                f"confidence_head.spectra={here() / 'tests/test_data/Homo_sapiens.hdf'}",
                f"confidence_head.output={tmp_path / 'with_head.ckpt'}",
                "confidence_head.n_candidates=3",
                "confidence_head.features.weak_probabilities=[0.5,0.9]",
                f"inference.model.checkpoint={checkpoint}",
                *overrides,
            ],
        )
        inference_config = compose(
            config_name="inference",
            overrides=[f"inference.model.checkpoint={tmp_path / 'with_head.ckpt'}", *overrides],
        )
        refit_config = compose(
            config_name="inference",
            overrides=[
                "confidence_head=test",
                f"confidence_head.spectra={here() / 'tests/test_data/Homo_sapiens.hdf'}",
                f"confidence_head.output={tmp_path / 'refitted.ckpt'}",
                "confidence_head.n_candidates=3",
                "confidence_head.features.weak_probabilities=[0.5,0.9]",
                f"inference.model.checkpoint={tmp_path / 'with_head.ckpt'}",
                *overrides,
            ],
        )

    fit_confidence_head.main.__wrapped__(fit_config)
    fit_confidence_head.main.__wrapped__(refit_config)

    original = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    written = torch.load(tmp_path / "with_head.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    assert all(torch.equal(written[key], value) for key, value in original.items())
    refitted = torch.load(tmp_path / "refitted.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    assert refitted.keys() == written.keys()
    assert all(torch.equal(refitted[key], value) for key, value in written.items())
    controller = ModelController(inference_config)
    controller.initialize_model(load_weights=True)
    # The decode returns two candidates, fewer than asked for.
    assert controller.model.confidence_head is not None
    assert int(controller.model.confidence_head.n_candidates) == 2
    assert controller.model.confidence_head.feature_config.weak_probabilities == (0.5, 0.9)
