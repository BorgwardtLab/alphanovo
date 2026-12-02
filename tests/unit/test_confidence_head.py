import math
from unittest.mock import MagicMock

import lightning.pytorch as pl
import pytest
import torch
from hydra import compose, initialize_config_dir
from pyprojroot import here
from torch.nn import functional

from alphanovo.dataset.types import BatchDict
from alphanovo.model.alphanovo import AlphaNovo
from alphanovo.model.confidence_head import (
    FEATURE_NAMES,
    TOKEN_FEATURE_NAMES,
    CandidateEvidence,
    ConfidenceHead,
    ConfidenceHeadBatch,
    ConfidenceHeadConfig,
    ConfidenceHeadFeatureConfig,
    ConfidenceHeadLabelConfig,
    ConfidenceHeadTrainingConfig,
    candidate_features,
    candidate_labels,
    checkpoint_with_head,
    concatenated,
    cut_list_features,
    fit,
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


def untrained_head(
    alphabet: Alphabet,
    dim_model: int,
    n_candidates: int,
    *,
    feature_config: ConfidenceHeadFeatureConfig = ConfidenceHeadFeatureConfig(),
    training_config: ConfidenceHeadTrainingConfig = ConfidenceHeadTrainingConfig(),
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
        training_config=training_config,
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


def feature(features: torch.Tensor, name: str) -> list[float]:
    return features[0, :, FEATURE_NAMES.index(name)].tolist()


def test_candidate_features_read_both_decoders_and_the_list(alphabet: Alphabet, decode: dict) -> None:
    features = candidate_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))

    assert feature(features, "matches_precursor") == [1.0, 1.0, 0.0]
    assert feature(features, "score_without_precursor_penalty") == pytest.approx([0.9, 0.8, 0.7])
    assert feature(features, "n_to_c_min_log_probability")[0] == pytest.approx(math.log(0.4))
    assert feature(features, "c_to_n_mean_log_probability")[0] == pytest.approx(math.log(0.99))
    # The probability features read the decoder that generated each candidate.
    assert feature(features, "tokens_below_0.5") == pytest.approx([1 / 9, 0.0, 1 / 9])
    assert feature(features, "candidate_rank") == pytest.approx([0.0, 1 / 3, 2 / 3])
    # The leucine spelling is the same answer, so the alternative to the first candidate is the third.
    assert feature(features, "has_lower_ranked_alternative") == [1.0, 1.0, 0.0]
    assert feature(features, "score_gap_to_alternative")[0] == pytest.approx(0.9 - (0.7 - 1.0))
    assert feature(features, "precursor_error")[0] == pytest.approx(0.0, abs=1e-3)


def test_cut_list_features_describe_every_shorter_list(alphabet: Alphabet, decode: dict) -> None:
    features, rank = cut_list_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))

    assert rank.tolist() == [0, 0, 1, 0, 1, 2]
    assert list_length_weights(rank).tolist() == pytest.approx([1.0, 1 / 2, 1 / 2, 1 / 3, 1 / 3, 1 / 3])
    assert features.shape == (1, 6, len(FEATURE_NAMES))
    # Alone in its list, the first candidate has no alternative; the third candidate supplies one in the full list.
    assert feature(features, "has_lower_ranked_alternative") == [0.0, 0.0, 0.0, 1.0, 1.0, 0.0]


def test_rows_of_one_candidate_read_the_same_tokens_as_a_copy_per_row(alphabet: Alphabet, decode: dict) -> None:
    features, rank = cut_list_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))
    evidence = evidence_of(decode)
    copies = CandidateEvidence(
        *(field[:, rank] for field in (evidence.tokens, evidence.states, evidence.token_features))
    )
    head = untrained_head(alphabet, DIM_MODEL, 3)

    shared = head(evidence, features, rank, alphabet.padding_idx, alphabet.eos_idx)
    copied = head(copies, features, torch.arange(len(rank)), alphabet.padding_idx, alphabet.eos_idx)

    for values, expected in zip(shared, copied, strict=True):
        torch.testing.assert_close(values, expected)


def test_candidate_labels_take_lysine_and_glutamine_apart(alphabet: Alphabet) -> None:
    candidates = torch.tensor([[peptide_tokens(alphabet, peptide) for peptide in ("PEPTLDEK", "PEPTIDEQ")]])

    residue_correct, correct = candidate_labels(
        alphabet, candidates, torch.tensor([peptide_tokens(alphabet, "PEPTIDEK")])
    )

    assert correct.tolist() == [[True, False]]
    assert residue_correct[0, 1, 1:9].tolist() == [True] * 7 + [False]
    assert not residue_correct[..., [0, 9, 10]].any()


def test_fit_learns_what_the_score_misses(alphabet: Alphabet) -> None:
    generator = torch.Generator().manual_seed(0)
    n_spectra = 1000
    tokens = torch.tensor(peptide_tokens(alphabet, "PEPTIDEK")).expand(n_spectra, 2, -1)
    evidence = CandidateEvidence(
        tokens,
        torch.randn(*tokens.shape, 2 * DIM_MODEL, generator=generator),
        torch.randn(*tokens.shape, len(TOKEN_FEATURE_NAMES), generator=generator),
    )
    features = torch.randn(n_spectra, 2, len(FEATURE_NAMES), generator=generator)
    features[..., FEATURE_NAMES.index("score_odds")] = 0.0
    correct = features[..., FEATURE_NAMES.index("tokens_below_0.99")] < 0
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
        training_config=ConfidenceHeadTrainingConfig(batch_size=8, max_epochs=10),
    )
    loaded = ConfidenceHead.from_model_state(checkpoint_with_head({"state_dict": {}}, head)["state_dict"])
    assert loaded is not None

    held_out = evidence.tokens[validation], evidence.states[validation], evidence.token_features[validation]
    with torch.no_grad():
        logits = loaded(
            CandidateEvidence(*held_out), features[validation], torch.arange(2), alphabet.padding_idx, alphabet.eos_idx
        )[1]
    assert ((logits > 0) == correct[validation]).float().mean() > 0.9


def test_fit_raises_when_all_spectra_are_held_out_for_validation(alphabet: Alphabet, decode: dict) -> None:
    features, rank = cut_list_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))
    evidence = evidence_of(decode)

    with pytest.raises(ValueError, match="no training spectra"):
        fit(
            evidence.tokens,
            evidence.states[evidence.tokens != alphabet.padding_idx],
            evidence.token_features,
            features,
            rank,
            torch.zeros(evidence.tokens.shape, dtype=torch.bool),
            torch.tensor([[True, False, False]]),
            torch.tensor([True]),
            alphabet,
        )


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
    beam_model: AlphaNovo, create_test_batch: callable
) -> None:
    batch: BatchDict = {**create_test_batch(batch_size=3, n_peaks=20), "gt_tokens": None}

    output, evidence = beam_model.decode_with_evidence(batch, 3)

    generating = output.chosen_direction[:, :3, None, None].expand(-1, -1, evidence.tokens.size(-1), 1)
    probability = evidence.token_features[..., :2].gather(-1, generating).squeeze(-1).exp()
    token_scores = output.token_scores[:, :3, : evidence.tokens.size(-1)]
    scored = token_scores > 0
    assert evidence.states.shape == (*evidence.tokens.shape, 2 * beam_model.dim_model)
    torch.testing.assert_close(probability[scored], token_scores[scored])


def test_predict_step_states_the_head_confidence_of_the_best_candidates(
    beam_model: AlphaNovo, create_test_batch: callable
) -> None:
    batch = create_test_batch(batch_size=3, n_peaks=20)
    without_head = beam_model.predict_step(batch, 0)
    beam_model.confidence_head = untrained_head(beam_model.alphabet, beam_model.dim_model, 2)

    output = beam_model.predict_step(batch, 0)

    torch.testing.assert_close(output.conf, without_head.conf)
    torch.testing.assert_close(output.prediction, without_head.prediction)
    assert ((output.head_confidence[:, :2] > 0) & (output.head_confidence[:, :2] < 1)).all()
    assert output.head_confidence[:, 2:].isnan().all()
    described = output.prediction[:, :2]
    residues = residue_tokens(described, beam_model.alphabet.padding_idx, beam_model.alphabet.eos_idx)
    assert output.token_scores.shape == output.prediction.shape
    assert ((output.token_scores[:, :2][residues] > 0) & (output.token_scores[:, :2][residues] < 1)).all()
    assert (output.token_scores[:, :2][~residues] == 0).all()
    assert output.token_scores[:, 2:].isnan().all()


def test_custom_feature_config_round_trips_through_checkpoint_and_predict(
    beam_model: AlphaNovo, create_test_batch: callable
) -> None:
    custom_features = ConfidenceHeadFeatureConfig(weak_probabilities=(0.5, 0.9), log_probability_min=-8.0)
    head = untrained_head(beam_model.alphabet, beam_model.dim_model, 2, feature_config=custom_features)
    checkpoint = checkpoint_with_head({"state_dict": {}}, head)

    loaded = ConfidenceHead.from_checkpoint(checkpoint)
    assert loaded is not None
    assert loaded.feature_config == custom_features

    beam_model.confidence_head = loaded
    output = beam_model.predict_step(create_test_batch(batch_size=2, n_peaks=20), 0)
    assert ((output.head_confidence[:, :2] > 0) & (output.head_confidence[:, :2] < 1)).all()
    assert output.head_confidence[:, 2:].isnan().all()


def test_predictions_leave_the_residue_probabilities_of_undescribed_candidates_empty() -> None:
    output = InferenceOutput(
        prediction=torch.tensor([[5, 6, 7], [5, 7, 6]]),
        token_scores=torch.tensor([[0.0, 0.9, 0.8], [math.nan, math.nan, math.nan]]),
        head_confidence=torch.tensor([0.7, math.nan]),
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


def test_confidence_head_lightning_steps_and_optimizer(
    alphabet: Alphabet, decode: dict, mock_trainer: MagicMock
) -> None:
    features, rank = cut_list_features(**decode, alphabet=alphabet, isotope_error_range=(0, 1))
    evidence = evidence_of(decode)
    training_config = ConfidenceHeadTrainingConfig(lr=2e-3, weight_decay=0.05, warmup_steps=10)
    head = untrained_head(alphabet, DIM_MODEL, 3, training_config=training_config)
    mock_trainer.estimated_stepping_batches = 40
    mock_trainer.fit_loop.total_batch_idx = 1
    mock_trainer.global_step = 0
    head._trainer = mock_trainer
    head.log = MagicMock()
    head.log_dict = MagicMock()
    batch = ConfidenceHeadBatch(
        evidence=evidence,
        features=features,
        rank=rank,
        residue_correct=torch.zeros(evidence.tokens.shape, dtype=torch.bool),
        correct=torch.tensor([[True, True, False]]),
        padding_idx=alphabet.padding_idx,
        eos_idx=alphabet.eos_idx,
    )

    assert isinstance(head, pl.LightningModule)
    train_loss = head.training_step(batch, 0)
    head.validation_step(batch, 0)
    assert train_loss.ndim == 0
    assert torch.isfinite(train_loss)
    assert torch.isfinite(head.val_candidate_loss.compute())
    assert torch.isfinite(head.val_residue_loss.compute())
    logged_names = {call.args[0] for call in head.log.call_args_list}
    assert logged_names == {
        "train/candidate_loss",
        "train/residue_loss",
        "train/loss",
        "val/candidate_loss",
        "val/residue_loss",
    }
    head.log_dict.assert_called_once_with(
        {
            "train/forward_step": 1.0,
            "train/backward_step": 1.0,
            "train/optimizer_step": 0.0,
            "train/samples_seen": 1.0,
            "train/batch_size": 1.0,
            "train/world_size": 1.0,
        },
        on_step=True,
        on_epoch=False,
    )

    opt_cfg = head.configure_optimizers()
    param_groups = opt_cfg["optimizer"].param_groups
    assert [group["weight_decay"] for group in param_groups] == [0.05, 0.0]
    assert opt_cfg["lr_scheduler"]["interval"] == "step"


def test_validation_loss_matches_full_validation_set_across_uneven_batches(alphabet: Alphabet) -> None:
    generator = torch.Generator().manual_seed(3)
    peptides = ("PEK", "PEPTIDEK", "PEPTLDEKAA", "PEK", "PEPTIDEK")
    max_len = max(len(peptide_tokens(alphabet, peptide)) for peptide in peptides)
    tokens = torch.zeros((len(peptides), 2, max_len), dtype=torch.long)
    for idx, peptide in enumerate(peptides):
        row = torch.tensor(peptide_tokens(alphabet, peptide))
        tokens[idx, :, : len(row)] = row
    evidence = CandidateEvidence(
        tokens,
        torch.randn(*tokens.shape, 2 * DIM_MODEL, generator=generator),
        torch.randn(*tokens.shape, len(TOKEN_FEATURE_NAMES), generator=generator),
    )
    rank = torch.tensor([0, 0, 1])
    features = torch.randn(len(peptides), len(rank), len(FEATURE_NAMES), generator=generator)
    residue_correct = torch.randint(0, 2, tokens.shape, generator=generator, dtype=torch.bool)
    correct = torch.randint(0, 2, (len(peptides), 2), generator=generator, dtype=torch.bool)

    head = untrained_head(alphabet, DIM_MODEL, 2)
    full_batch = ConfidenceHeadBatch(
        evidence=evidence,
        features=features,
        rank=rank,
        residue_correct=residue_correct,
        correct=correct,
        padding_idx=alphabet.padding_idx,
        eos_idx=alphabet.eos_idx,
    )
    cand_bce, cand_w, res_bce, res_w = head._loss_terms(full_batch)
    expected_candidate_loss = (cand_bce * cand_w).sum() / cand_w.sum()
    expected_residue_loss = (res_bce * res_w).sum() / res_w.sum()

    head.log = MagicMock()
    # Split 5 variable-length spectra unevenly into batches of sizes 2, 2, and 1.
    for start, stop in ((0, 2), (2, 4), (4, 5)):
        sub_tokens = tokens[start:stop]
        sub_len = int((sub_tokens != alphabet.padding_idx).sum(dim=-1).max())
        head.validation_step(
            ConfidenceHeadBatch(
                evidence=CandidateEvidence(
                    sub_tokens[:, :, :sub_len],
                    evidence.states[start:stop, :, :sub_len],
                    evidence.token_features[start:stop, :, :sub_len],
                ),
                features=features[start:stop],
                rank=rank,
                residue_correct=residue_correct[start:stop, :, :sub_len],
                correct=correct[start:stop],
                padding_idx=alphabet.padding_idx,
                eos_idx=alphabet.eos_idx,
            ),
            batch_idx=start,
        )

    torch.testing.assert_close(head.val_candidate_loss.compute(), expected_candidate_loss)
    torch.testing.assert_close(head.val_residue_loss.compute(), expected_residue_loss)
    assert not any(key.startswith("val_") for key in head.state_dict())


def test_hydra_confidence_head_config_parses_to_defaults() -> None:
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        config = compose(config_name="confidence_head")

    parsed = ConfidenceHeadConfig.from_mapping(config.confidence_head)
    assert parsed == ConfidenceHeadConfig()


@pytest.mark.parametrize(
    ("config_cls", "kwargs", "expected_field"),
    [
        (ConfidenceHeadFeatureConfig, {"weak_probabilities": (0.5, 1.0)}, "weak_probabilities"),
        (ConfidenceHeadFeatureConfig, {"weak_probabilities": (math.nan,)}, "weak_probabilities"),
        (ConfidenceHeadFeatureConfig, {"same_residue_mass_da": 0.0}, "same_residue_mass_da"),
        (ConfidenceHeadFeatureConfig, {"same_residue_mass_da": math.nan}, "same_residue_mass_da"),
        (ConfidenceHeadFeatureConfig, {"log_probability_min": 0.0}, "log_probability_min"),
        (ConfidenceHeadFeatureConfig, {"total_log_probability_min": 1.0}, "total_log_probability_min"),
        (ConfidenceHeadFeatureConfig, {"precursor_error_unit_ppm": -1.0}, "precursor_error_unit_ppm"),
        (ConfidenceHeadFeatureConfig, {"precursor_error_units_max": 0.0}, "precursor_error_units_max"),
        (ConfidenceHeadFeatureConfig, {"residue_count_unit": 0.0}, "residue_count_unit"),
        (ConfidenceHeadLabelConfig, {"residue_mass_tolerance_da": 0.0}, "residue_mass_tolerance_da"),
        (ConfidenceHeadLabelConfig, {"cumulative_mass_tolerance_da": math.nan}, "cumulative_mass_tolerance_da"),
        (ConfidenceHeadLabelConfig, {"validation_peptide_folds": 0}, "validation_peptide_folds"),
        (ConfidenceHeadTrainingConfig, {"lr": 0.0}, "lr"),
        (ConfidenceHeadTrainingConfig, {"weight_decay": -0.01}, "weight_decay"),
        (ConfidenceHeadTrainingConfig, {"betas": (0.9,)}, "betas"),
        (ConfidenceHeadTrainingConfig, {"betas": (0.9, 1.0)}, "betas"),
        (ConfidenceHeadTrainingConfig, {"betas": (0.9, math.nan)}, "betas"),
        (ConfidenceHeadTrainingConfig, {"batch_size": 0}, "batch_size"),
        (ConfidenceHeadTrainingConfig, {"max_epochs": 0}, "max_epochs"),
        (ConfidenceHeadTrainingConfig, {"warmup_steps": 0}, "warmup_steps"),
        (ConfidenceHeadTrainingConfig, {"cosine_end_lr_factor": 1.1}, "cosine_end_lr_factor"),
        (ConfidenceHeadTrainingConfig, {"cosine_end_lr_factor": math.nan}, "cosine_end_lr_factor"),
        (ConfidenceHeadTrainingConfig, {"gradient_clip_val": -1.0}, "gradient_clip_val"),
        (ConfidenceHeadTrainingConfig, {"eval_rows": 0}, "eval_rows"),
    ],
)
def test_confidence_head_configs_reject_invalid_values(config_cls: type, kwargs: dict, expected_field: str) -> None:
    with pytest.raises(ValueError, match=expected_field):
        config_cls(**kwargs)


@pytest.mark.parametrize(
    ("overrides", "expected_field"),
    [
        (
            ["confidence_head.spectra=spectra.hdf", "confidence_head.output=with_head.ckpt"],
            "inference.model.checkpoint",
        ),
        (["inference.model.checkpoint=model.ckpt", "confidence_head.output=with_head.ckpt"], "confidence_head.spectra"),
        (["inference.model.checkpoint=model.ckpt", "confidence_head.spectra=spectra.hdf"], "confidence_head.output"),
        (
            [
                "inference.model.checkpoint=model.ckpt",
                "confidence_head.spectra=null",
                "confidence_head.output=with_head.ckpt",
            ],
            "confidence_head.spectra",
        ),
        (
            [
                "inference.model.checkpoint=model.ckpt",
                "confidence_head.spectra=spectra.hdf",
                "confidence_head.output=null",
            ],
            "confidence_head.output",
        ),
    ],
)
def test_fit_script_requires_post_training_inputs(overrides: list[str], expected_field: str) -> None:
    with initialize_config_dir(config_dir=str(here() / "config"), version_base="1.3"):
        config = compose(config_name="confidence_head", overrides=overrides)

    with pytest.raises(ValueError, match=expected_field):
        fit_confidence_head._validate_config(config)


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
            config_name="confidence_head",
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
            config_name="confidence_head",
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
