"""Probability that a decoded candidate is the peptide of its spectrum, read from both decoders.

The decode ranks candidates by score. :meth:`AlphaNovo.decode_with_evidence` passes the best of them once more
through both decoders with teacher forcing (:class:`CandidateEvidence`): every token gets the hidden state of each
decoder at the position that predicts it, and each decoder's probability for it and the entropy of its prediction.
:func:`candidate_features` adds a few numbers per candidate, and :class:`ConfidenceHead` maps both to a probability.
The order of the candidates stays the decode's.
"""

import math
import zlib
from dataclasses import dataclass

import numpy as np
import torch
from alphabase.constants.atom import MASS_ISOTOPE
from loguru import logger
from torch import nn
from torch.nn import functional

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import novor_matched_residues
from alphanovo.utils.peptides import normalize_peptide_sequence

CHECKPOINT_PREFIX = "confidence_head."
TOKEN_FEATURE_NAMES = ("n_to_c_log_probability", "c_to_n_log_probability", "n_to_c_entropy", "c_to_n_entropy")
FEATURE_NAMES = (
    "score_without_precursor_penalty",
    "matches_precursor",
    "n_to_c_mean_log_probability",
    "c_to_n_mean_log_probability",
    "n_to_c_min_log_probability",
    "c_to_n_min_log_probability",
    "is_best_candidate",
    "has_lower_ranked_alternative",
    "score_gap_to_alternative",
    "precursor_error",
    "absolute_precursor_error",
    "precursor_isotope",
    "n_residues",
    "candidate_rank",
    "score_odds",
    "weakest_token_odds",
    "total_odds",
    "share_among_candidates",
    "second_weakest_token_odds",
    "third_weakest_token_odds",
    "tokens_below_0.5",
    "tokens_below_0.9",
    "tokens_below_0.99",
    "log_mean_entropy",
    "log_max_entropy",
)
WEAK_PROBABILITIES = (0.5, 0.9, 0.99)
# Candidates whose aligned residues all lie within the residue tolerance of the Novor rule
# (``MassMetrics.ind_mass_threshold``) give the same answer, for example with leucine for isoleucine.
SAME_RESIDUE_MASS_DA = 0.1
# A candidate is right when every residue has the reference's mass within this tolerance, so lysine and
# glutamine, which differ by 0.036 Da, do not stand in for each other. Residues align as in ``MassMetrics``.
RESIDUE_MASS_TOLERANCE_DA = 0.001
CUMULATIVE_MASS_TOLERANCE_DA = 0.5
# Below this a token's log-probability carries no further information and would dominate the feature scale.
LOG_PROBABILITY_MIN = -10.0
TOTAL_LOG_PROBABILITY_MIN = -50.0
PRECURSOR_ERROR_UNIT_PPM = 10.0
PRECURSOR_ERROR_UNITS_MAX = 5.0
RESIDUE_COUNT_UNIT = 20.0
# Spectra whose peptide hashes to 0 modulo this are left out of the fit and report its loss.
VALIDATION_PEPTIDE_FOLDS = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
ADAM_BETAS = (0.9, 0.98)
BATCH_SPECTRA = 256
EPOCHS = 4
WARM_UP_STEPS = 50
FINAL_RATE_SHARE = 0.05
GRADIENT_NORM_MAX = 1.0
EVALUATION_ROWS = 20480


@dataclass
class CandidateEvidence:
    """What both decoders report about the best candidates of every spectrum.

    Attributes
    ----------
    tokens : torch.Tensor
        Candidate token ids in N-to-C order: the CLS token, the residues, the EOS token, then padding,
        shape ``(B, N, L)``.
    states : torch.Tensor
        Hidden states of the N-to-C decoder followed by those of the C-to-N decoder at the position that predicts
        each token, shape ``(B, N, L, 2 * D)``.
    token_features : torch.Tensor
        ``TOKEN_FEATURE_NAMES`` of every token, 0.0 at the leading CLS token and at padding, shape ``(B, N, L, 4)``.
    """

    tokens: torch.Tensor
    states: torch.Tensor
    token_features: torch.Tensor


def log_odds(log_probability: torch.Tensor) -> torch.Tensor:
    """Stretch a log-probability where it nears zero, ``-log(-log p)``, so 0.99 and 0.999 stay apart."""
    return -torch.log((-log_probability).clamp_min(1e-5))


def scored_tokens(tokens: torch.Tensor, padding_idx: int) -> torch.Tensor:
    """Positions the decode gives a probability: every token but the leading CLS token and padding."""
    scored = tokens != padding_idx
    scored[..., 0] = False
    return scored


def residue_tokens(tokens: torch.Tensor, padding_idx: int, eos_idx: int) -> torch.Tensor:
    """Positions of the residues: the scored tokens but the EOS token."""
    return scored_tokens(tokens, padding_idx) & (tokens != eos_idx)


def mean_over_residues(hidden: torch.Tensor, tokens: torch.Tensor, padding_idx: int, eos_idx: int) -> torch.Tensor:
    """Mean of ``hidden``, shape ``(..., L, D)``, over the residues of ``tokens``, shape ``(..., L)``."""
    residues = residue_tokens(tokens, padding_idx, eos_idx).unsqueeze(-1).float()
    return (hidden * residues).sum(dim=-2) / residues.sum(dim=-2).clamp_min(1.0)


def at_last_token(hidden: torch.Tensor, tokens: torch.Tensor, padding_idx: int) -> torch.Tensor:
    """``hidden``, shape ``(..., L, D)``, at the last token of ``tokens``, shape ``(..., L)``.

    The last token is the EOS token, the one position at which both decoders have read every residue.
    """
    last = ((tokens != padding_idx).sum(dim=-1) - 1).clamp_min(0)
    return hidden.gather(-2, last[..., None, None].expand(*hidden.shape[:-2], 1, hidden.size(-1))).squeeze(-2)


def _select_generating_decoder_features(
    token_features: torch.Tensor,
    generating_direction: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather token log-probabilities and entropies from the decoder that generated each candidate."""
    index = generating_direction.long()[..., None, None].expand(-1, -1, token_features.size(2), 1)
    own_log_prob = token_features[..., :2].gather(-1, index).squeeze(-1)
    own_entropy = token_features[..., 2:].gather(-1, index).squeeze(-1)
    return own_log_prob, own_entropy


def _log_share_among_candidates(total_log_probability: torch.Tensor) -> torch.Tensor:
    """Log of each candidate's share of the probability of all candidates of its spectrum, shape ``(B, N)``."""
    return total_log_probability - torch.logsumexp(total_log_probability, dim=1, keepdim=True)


def _weakest_first(log_probability: torch.Tensor, scored: torch.Tensor) -> torch.Tensor:
    """Log-probabilities of the scored tokens of every candidate from the weakest up, then 0.0, shape ``(B, N, L)``."""
    return log_probability.masked_fill(~scored, torch.inf).sort(dim=-1).values.clamp_max(0.0)


def _decoder_probability_features(
    token_features: torch.Tensor,
    generating_direction: torch.Tensor,
    scored: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Summarize per-token log-probabilities and entropies across both decoders."""
    token_features_f32 = token_features.float()
    n_to_c_log_prob, c_to_n_log_prob = token_features_f32[..., :2].unbind(-1)
    own_log_prob, own_entropy = _select_generating_decoder_features(token_features_f32, generating_direction)

    n_scored = scored.sum(dim=-1).clamp_min(1)
    n_to_c_min = n_to_c_log_prob.amin(dim=-1)
    c_to_n_min = c_to_n_log_prob.amin(dim=-1)

    total_log_prob = own_log_prob.sum(dim=-1).clamp_min(TOTAL_LOG_PROBABILITY_MIN)
    candidate_share = _log_share_among_candidates(total_log_prob)
    weakest_first = _weakest_first(own_log_prob, scored)

    return {
        "n_to_c_mean_log_probability": n_to_c_log_prob.sum(dim=-1) / n_scored,
        "c_to_n_mean_log_probability": c_to_n_log_prob.sum(dim=-1) / n_scored,
        "n_to_c_min_log_probability": n_to_c_min,
        "c_to_n_min_log_probability": c_to_n_min,
        "weakest_token_odds": log_odds(torch.minimum(n_to_c_min, c_to_n_min)),
        "total_odds": log_odds(total_log_prob),
        "share_among_candidates": -torch.log((-candidate_share).clamp_min(1e-6)),
        "second_weakest_token_odds": log_odds(weakest_first[..., 1]),
        "third_weakest_token_odds": log_odds(weakest_first[..., 2]),
        **{
            f"tokens_below_{prob:g}": (own_log_prob < math.log(prob)).sum(dim=-1) / n_scored
            for prob in WEAK_PROBABILITIES
        },
        "log_mean_entropy": torch.log(own_entropy.sum(dim=-1) / n_scored + 1e-6),
        "log_max_entropy": torch.log(own_entropy.amax(dim=-1) + 1e-6),
    }


def _distinct_lower_ranked_candidates(
    tokens: torch.Tensor, alphabet: Alphabet, same_residue_mass_da: float
) -> torch.Tensor:
    """Whether candidate ``j`` ranks below candidate ``i`` and is a different peptide, shape ``(B, N, N)``.

    Two candidates are different peptides when the masses at some position differ by more than
    ``same_residue_mass_da``, so a leucine for an isoleucine does not make one.
    """
    masses = alphabet.token_masses.to(tokens.device)[tokens]
    max_residue_mass_diff = (masses.unsqueeze(2) - masses.unsqueeze(1)).abs().amax(dim=-1)
    is_different_sequence = max_residue_mass_diff > same_residue_mass_da
    is_lower_ranked = torch.ones_like(is_different_sequence[0]).triu(1)
    return is_different_sequence & is_lower_ranked


def _lower_ranked_alternative_features(
    tokens: torch.Tensor,
    conf: torch.Tensor,
    alphabet: Alphabet,
    same_residue_mass_da: float,
) -> dict[str, torch.Tensor]:
    """Compare each candidate against the best lower-ranked candidate with a distinct residue-mass sequence."""
    alternatives = _distinct_lower_ranked_candidates(tokens, alphabet, same_residue_mass_da)
    has_alternative = alternatives.any(dim=2)
    first_alternative_idx = alternatives.float().argmax(dim=2)
    score_gap = (conf - conf.gather(1, first_alternative_idx)).float().masked_fill(~has_alternative, 0.0)
    return {
        "has_lower_ranked_alternative": has_alternative.float(),
        "score_gap_to_alternative": score_gap,
    }


def _candidate_mz(tokens: torch.Tensor, charge: torch.Tensor, alphabet: Alphabet) -> torch.Tensor:
    """Compute theoretical precursor m/z for every candidate, shape ``(B, N, 1)``."""
    n_spectra, n_candidates, _ = tokens.shape
    return alphabet.calc_mass_batch_from_tokens(
        tokens.flatten(0, 1), charge.float().repeat_interleave(n_candidates)
    ).view(n_spectra, n_candidates, 1)


def _precursor_error_ppm(
    precursor_mz: torch.Tensor,
    candidate_mz: torch.Tensor,
    charge: torch.Tensor,
    isotopes: torch.Tensor,
) -> torch.Tensor:
    """Compute signed precursor mass error in ppm across candidate isotope offsets in float64."""
    device = candidate_mz.device
    # MPS does not support float64; move to CPU before casting to float64 to preserve precision.
    compute_device = torch.device("cpu") if device.type == "mps" else device
    precursor_mz_f64 = precursor_mz.to(compute_device).double()[:, None, None]
    charge_f64 = charge.to(compute_device).double()[:, None, None]
    isotopes_f64 = isotopes.to(compute_device).double()
    candidate_mz_f64 = candidate_mz.to(compute_device).double()

    observed_mz = precursor_mz_f64 - isotopes_f64 * MASS_ISOTOPE / charge_f64
    error_ppm = (observed_mz - candidate_mz_f64) / candidate_mz_f64 * 1e6
    return error_ppm.float().to(device) if device.type == "mps" else error_ppm


def _precursor_mass_features(
    candidate_mz: torch.Tensor,
    charge: torch.Tensor,
    precursor_mz: torch.Tensor,
    isotope_error_range: tuple[int, int],
) -> dict[str, torch.Tensor]:
    """Compute scaled precursor mass error and best-matching isotope offset for each candidate."""
    isotopes = torch.arange(isotope_error_range[0], isotope_error_range[1] + 1, device=candidate_mz.device)
    error_ppm = _precursor_error_ppm(precursor_mz, candidate_mz, charge, isotopes)
    nearest_idx = error_ppm.abs().argmin(dim=-1, keepdim=True)
    nearest_error_ppm = error_ppm.gather(-1, nearest_idx).squeeze(-1)
    precursor_error = (
        (nearest_error_ppm / PRECURSOR_ERROR_UNIT_PPM)
        .float()
        .clamp(-PRECURSOR_ERROR_UNITS_MAX, PRECURSOR_ERROR_UNITS_MAX)
    )
    return {
        "precursor_error": precursor_error,
        "absolute_precursor_error": precursor_error.abs(),
        "precursor_isotope": isotopes[nearest_idx.squeeze(-1)].float(),
    }


def _candidate_score_and_rank_features(
    tokens: torch.Tensor,
    conf: torch.Tensor,
    alphabet: Alphabet,
) -> dict[str, torch.Tensor]:
    """Compute candidate score, rank, precursor-match flag, and normalized residue count."""
    n_spectra, n_candidates, _ = tokens.shape
    matches_precursor = conf > 0
    score = conf.float() + (~matches_precursor).float()
    rank = torch.arange(n_candidates, device=tokens.device).expand(n_spectra, -1)
    n_residues = residue_tokens(tokens, alphabet.padding_idx, alphabet.eos_idx).sum(dim=-1)
    return {
        "score_without_precursor_penalty": score,
        "matches_precursor": matches_precursor.float(),
        "is_best_candidate": (rank == 0).float(),
        "n_residues": n_residues / RESIDUE_COUNT_UNIT,
        "candidate_rank": rank / n_candidates,
        "score_odds": log_odds(score.clamp_min(1e-30).log()),
    }


def candidate_features(  # noqa: PLR0913 # the decode output and the precursor, one argument each
    tokens: torch.Tensor,
    token_features: torch.Tensor,
    conf: torch.Tensor,
    generating_direction: torch.Tensor,
    charge: torch.Tensor,
    precursor_mz: torch.Tensor,
    alphabet: Alphabet,
    isotope_error_range: tuple[int, int],
) -> torch.Tensor:
    """Describe every candidate of a spectrum by ``FEATURE_NAMES``.

    Rank, alternative, score gap and share are taken among the candidates passed. The total, the share and the
    weakest tokens read the decoder that generated the candidate, whose token probabilities make up its score.

    Parameters
    ----------
    tokens, token_features : torch.Tensor
        Tokens and token features of :class:`CandidateEvidence` for ``N`` candidates of ``B`` spectra, ranked by
        descending score.
    conf : torch.Tensor
        Scores of the candidates, lowered by 1.0 where a candidate misses the precursor, shape ``(B, N)``.
    generating_direction : torch.Tensor
        Index into ``DECODER_DIRECTIONS`` of the decoder that generated each candidate, shape ``(B, N)``.
    charge, precursor_mz : torch.Tensor
        Precursor charge and observed m/z of every spectrum, shape ``(B,)``.
    alphabet : Alphabet
        Vocabulary of the checkpoint that decoded the candidates.
    isotope_error_range : tuple[int, int]
        Lowest and highest isotope of the precursor a candidate may explain.

    Returns
    -------
    torch.Tensor
        One row of ``FEATURE_NAMES`` per candidate, shape ``(B, N, len(FEATURE_NAMES))``.
    """
    scored = scored_tokens(tokens, alphabet.padding_idx)
    candidate_mz = _candidate_mz(tokens, charge, alphabet)
    features = {
        **_candidate_score_and_rank_features(tokens, conf, alphabet),
        **_decoder_probability_features(token_features, generating_direction, scored),
        **_lower_ranked_alternative_features(tokens, conf, alphabet, SAME_RESIDUE_MASS_DA),
        **_precursor_mass_features(candidate_mz, charge, precursor_mz, isotope_error_range),
    }
    return torch.stack([features[name] for name in FEATURE_NAMES], dim=-1)


def cut_list_features(  # noqa: PLR0913 # as candidate_features
    tokens: torch.Tensor,
    token_features: torch.Tensor,
    conf: torch.Tensor,
    generating_direction: torch.Tensor,
    charge: torch.Tensor,
    precursor_mz: torch.Tensor,
    alphabet: Alphabet,
    isotope_error_range: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Describe the candidates of the lists cut to their first 1, 2, ..., N candidates.

    A decode with fewer beams returns fewer candidates, and the features of the candidate list change with their
    number. A head fitted on every cut list scores a decode with any number of candidates up to N.

    Parameters
    ----------
    tokens, token_features, conf, generating_direction, charge, precursor_mz, alphabet, isotope_error_range
        As for :func:`candidate_features`, with the ``N`` best candidates of every spectrum.

    Returns
    -------
    features : torch.Tensor
        ``FEATURE_NAMES`` of the candidates of every cut list, shape ``(B, N * (N + 1) / 2, len(FEATURE_NAMES))``.
    rank : torch.Tensor
        Rank of the candidate every row of ``features`` describes, shape ``(N * (N + 1) / 2,)``.
    """
    lengths = range(1, tokens.size(1) + 1)
    features = [
        candidate_features(
            tokens[:, :length],
            token_features[:, :length],
            conf[:, :length],
            generating_direction[:, :length],
            charge,
            precursor_mz,
            alphabet,
            isotope_error_range,
        )
        for length in lengths
    ]
    return torch.cat(features, dim=1), torch.cat([torch.arange(length) for length in lengths])


def list_length_weights(rank: torch.Tensor) -> torch.Tensor:
    """Weight of every row of the cut lists in the loss: 1 over the length of its list.

    A list of k candidates gives k rows, so without weights the long lists would hold most of the loss and the head
    would fit short lists, those of decodes with few beams, less well. With these weights every list weighs the same.

    Parameters
    ----------
    rank : torch.Tensor
        Rank of the candidate every row describes, the rows of each list together and starting at rank 0, as
        :func:`cut_list_features` orders them, shape ``(M,)``.

    Returns
    -------
    torch.Tensor
        Weight of every row, shape ``(M,)``.
    """
    lists = (rank == 0).cumsum(0) - 1
    return 1.0 / torch.bincount(lists)[lists].float()


def candidate_labels(
    alphabet: Alphabet, candidates: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Label candidates against the reference peptides of their spectra.

    Parameters
    ----------
    alphabet : Alphabet
        Vocabulary of the candidates and references.
    candidates : torch.Tensor
        Candidate token ids, shape ``(B, N, L)``.
    targets : torch.Tensor
        Reference token ids of every spectrum, shape ``(B, T)``.

    Returns
    -------
    residue_correct : torch.Tensor
        Whether each residue matches the reference within ``RESIDUE_MASS_TOLERANCE_DA``, False at control tokens
        and padding, shape ``(B, N, L)``.
    correct : torch.Tensor
        Whether every residue matches and both peptides have as many residues, shape ``(B, N)``.
    """
    residue_correct = torch.zeros(candidates.shape, dtype=torch.bool)
    correct = torch.zeros(candidates.shape[:2], dtype=torch.bool)
    for spectrum, (spectrum_candidates, target) in enumerate(zip(candidates.tolist(), targets.tolist(), strict=True)):
        target_masses = [alphabet.idx_to_mass[token] for token in target if token not in alphabet.special_indices]
        for rank, candidate in enumerate(spectrum_candidates):
            positions = [position for position, token in enumerate(candidate) if token not in alphabet.special_indices]
            matched = novor_matched_residues(
                target_masses,
                [alphabet.idx_to_mass[candidate[position]] for position in positions],
                CUMULATIVE_MASS_TOLERANCE_DA,
                RESIDUE_MASS_TOLERANCE_DA,
            )
            residue_correct[spectrum, rank, positions] = torch.from_numpy(matched)
            correct[spectrum, rank] = len(positions) == len(target_masses) > 0 and bool(matched.all())
    return residue_correct, correct


def validation_spectra(alphabet: Alphabet, targets: torch.Tensor) -> torch.Tensor:
    """Spectra left out of the fit: a fifth of the peptides, chosen by hash with isoleucine and leucine as one."""
    peptides = alphabet.decode(targets, remove_special_tokens=True, remove_modifications=True)
    return torch.tensor(
        [
            zlib.crc32(normalize_peptide_sequence(peptide).encode()) % VALIDATION_PEPTIDE_FOLDS == 0
            for peptide in peptides
        ]
    )


class ConfidenceHead(nn.Module):
    """Probability that a candidate is right, from its evidence and ``FEATURE_NAMES``.

    Every token is described by the projected decoder states, its token embedding, its ``TOKEN_FEATURE_NAMES`` and
    the candidate's features. The residues are averaged and read together with the position after the last residue,
    where both decoders have read the whole candidate. The logit is the candidate's score on the log-odds scale,
    weighted, plus the output of a small network on that summary. A second network states whether each residue is
    right; its loss shapes the token descriptions during the fit.

    Parameters
    ----------
    dim_model : int
        Width of the decoder hidden states.
    vocab_size : int
        Size of the vocabulary of the candidates.
    scale : tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
        Mean and standard deviation of ``FEATURE_NAMES`` over the fitted candidates and of ``TOKEN_FEATURE_NAMES``
        over their scored tokens.
    n_candidates : int
        Longest candidate list the head was fitted on, so the most best candidates of a spectrum it describes.
    """

    feature_mean: torch.Tensor
    feature_deviation: torch.Tensor
    token_feature_mean: torch.Tensor
    token_feature_deviation: torch.Tensor
    n_candidates: torch.Tensor

    def __init__(
        self,
        dim_model: int,
        vocab_size: int,
        scale: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        n_candidates: int,
    ) -> None:
        super().__init__()
        for name, values in zip(
            ("feature_mean", "feature_deviation", "token_feature_mean", "token_feature_deviation"), scale, strict=True
        ):
            self.register_buffer(name, values)
        self.register_buffer("n_candidates", torch.tensor(n_candidates))
        self.state_norm = nn.LayerNorm(2 * dim_model)
        self.state_projection = nn.Linear(2 * dim_model, dim_model)
        self.token_embedding = nn.Embedding(vocab_size, dim_model)
        self.token_feature_projection = nn.Linear(len(TOKEN_FEATURE_NAMES), dim_model)
        self.feature_projection = nn.Linear(len(FEATURE_NAMES), dim_model)
        self.pooled_norm = nn.LayerNorm(dim_model)
        self.final_norm = nn.LayerNorm(dim_model)
        self.residue_head = nn.Sequential(nn.Linear(dim_model, dim_model), nn.GELU(), nn.Linear(dim_model, 1))
        self.peptide_head = nn.Sequential(
            nn.Linear(2 * dim_model + len(FEATURE_NAMES), dim_model), nn.GELU(), nn.Linear(dim_model, 1)
        )
        self.score_weight = nn.Parameter(torch.ones(()))

    def forward(
        self, evidence: CandidateEvidence, features: torch.Tensor, rank: torch.Tensor, padding_idx: int, eos_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Residue and candidate logits of rows that each describe one candidate in one candidate list.

        The tokens of a candidate are described once and shared by every row of the candidate.

        Parameters
        ----------
        evidence : CandidateEvidence
            Evidence for ``N`` candidates of ``B`` spectra.
        features : torch.Tensor
            ``FEATURE_NAMES`` of the rows, shape ``(B, M, len(FEATURE_NAMES))``.
        rank : torch.Tensor
            Candidate every row describes, shape ``(M,)``.
        padding_idx, eos_idx : int
            Padding and EOS token ids of the vocabulary.

        Returns
        -------
        residue_logits : torch.Tensor
            Logit that each token is right, meaningful at residues only, shape ``(B, M, L)``.
        logits : torch.Tensor
            Logit that each row's candidate is right, shape ``(B, M)``.
        """
        tokens = evidence.tokens[:, rank]
        standardised = (features - self.feature_mean) / self.feature_deviation
        hidden = self.feature_projection(standardised).unsqueeze(-2) + self._describe_tokens(evidence)[:, rank]
        summary = torch.cat(
            [
                self.pooled_norm(mean_over_residues(hidden, tokens, padding_idx, eos_idx)),
                self.final_norm(at_last_token(hidden, tokens, padding_idx)),
                standardised,
            ],
            dim=-1,
        )
        score_odds = features[..., FEATURE_NAMES.index("score_odds")]
        logits = self.peptide_head(summary).squeeze(-1) + self.score_weight * score_odds
        return self.residue_head(hidden).squeeze(-1), logits

    def _describe_tokens(self, evidence: CandidateEvidence) -> torch.Tensor:
        """Description of every token of every candidate, shape ``(B, N, L, D)``.

        A token is described by its standardised ``TOKEN_FEATURE_NAMES``, the hidden states of both decoders and its
        embedding.
        """
        token_features = (evidence.token_features.float() - self.token_feature_mean) / self.token_feature_deviation
        return (
            self.token_feature_projection(token_features)
            + self.state_projection(self.state_norm(evidence.states.float()))
            + self.token_embedding(evidence.tokens)
        )

    @classmethod
    def from_model_state(cls, state_dict: dict[str, torch.Tensor]) -> "ConfidenceHead | None":
        """The head stored under ``CHECKPOINT_PREFIX`` in a model's state dict, or None if it holds none.

        The head belongs to the checkpoint whose decoder states it was fitted on, so it is stored in that checkpoint
        and shares its vocabulary.
        """
        state = {
            key.removeprefix(CHECKPOINT_PREFIX): value
            for key, value in state_dict.items()
            if key.startswith(CHECKPOINT_PREFIX)
        }
        if not state:
            return None
        scale = tuple(
            state[name]
            for name in ("feature_mean", "feature_deviation", "token_feature_mean", "token_feature_deviation")
        )
        head = cls(
            state["state_norm.weight"].numel() // 2,
            state["token_embedding.weight"].size(0),
            scale,
            int(state["n_candidates"]),
        )
        head.load_state_dict(state)
        return head.eval()

    @torch.no_grad()
    def confidence(  # noqa: PLR0913 # the decode output and the precursor, one argument each
        self,
        evidence: CandidateEvidence,
        prediction: torch.Tensor,
        conf: torch.Tensor,
        chosen_direction: torch.Tensor,
        precursors: torch.Tensor,
        alphabet: Alphabet,
        isotope_error_range: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Confidence of every returned candidate and of each of its residues.

        Parameters
        ----------
        evidence : CandidateEvidence
            Evidence for the best ``min(N, n_candidates)`` candidates of every spectrum.
        prediction : torch.Tensor
            Token ids of all returned candidates, shape ``(B, N, L)`` or ``(B, L)``.
        conf, chosen_direction : torch.Tensor
            Scores and generating decoders of all returned candidates, shape ``(B, N)`` or ``(B,)``.
        precursors : torch.Tensor
            Precursor columns ``[neutral_mass, charge, precursor_mz_observed]`` of every spectrum, shape ``(B, >=3)``.
        alphabet, isotope_error_range
            As for :func:`candidate_features`.

        Returns
        -------
        probability : torch.Tensor
            Probability that each candidate is right, NaN behind the described ones, shaped like ``conf``.
        residue_probability : torch.Tensor
            Probability that each residue is right, aligned with ``prediction`` and shaped like it, 0.0 at the CLS
            and EOS tokens and at padding, NaN for the candidates behind the described ones.
        """
        n_spectra, best, length = evidence.tokens.shape
        returned_conf = conf.reshape(n_spectra, -1)
        with torch.autocast(device_type=conf.device.type, enabled=False):
            features = candidate_features(
                evidence.tokens,
                evidence.token_features,
                returned_conf[:, :best],
                chosen_direction.reshape(n_spectra, -1)[:, :best],
                precursors[:, 1],
                precursors[:, 2],
                alphabet,
                isotope_error_range,
            )
            rank = torch.arange(best, device=features.device)
            residue_logits, logits = self(evidence, features, rank, alphabet.padding_idx, alphabet.eos_idx)
        residues = residue_tokens(evidence.tokens, alphabet.padding_idx, alphabet.eos_idx)
        residue_probability = torch.full(
            (n_spectra, returned_conf.size(1), prediction.size(-1)), math.nan, device=prediction.device
        )
        residue_probability[:, :best] = 0.0
        residue_probability[:, :best, :length] = residue_logits.sigmoid() * residues
        probability = functional.pad(logits.sigmoid(), (0, returned_conf.size(1) - best), value=math.nan)
        return probability.reshape(conf.shape), residue_probability.reshape(prediction.shape)


def checkpoint_with_head(checkpoint: dict, head: ConfidenceHead) -> dict:
    """A Lightning checkpoint of :class:`AlphaNovo` with ``head`` in place of the head it may hold.

    Parameters
    ----------
    checkpoint : dict
        The checkpoint whose decoder states the head was fitted on.
    head : ConfidenceHead
        The fitted head.

    Returns
    -------
    dict
        ``checkpoint`` with the head's weights under ``CHECKPOINT_PREFIX`` in its state dict.
    """
    state_dict = {
        key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(CHECKPOINT_PREFIX)
    }
    head_state = {CHECKPOINT_PREFIX + key: value.cpu() for key, value in head.state_dict().items()}
    return {**checkpoint, "state_dict": {**state_dict, **head_state}}


def padded_states(states: torch.Tensor, starts: torch.Tensor, tokens: torch.Tensor, padding_idx: int) -> torch.Tensor:
    """Decoder states kept without padding, padded as the tokens of some of the candidates are.

    Parameters
    ----------
    states : torch.Tensor
        Decoder states at every token but padding of all candidates, shape ``(T, 2 * D)``.
    starts : torch.Tensor
        Row of ``states`` that holds the first token of each of the candidates, shape ``(B, N)``.
    tokens : torch.Tensor
        Tokens of the same candidates, shape ``(B, N, L)``.
    padding_idx : int
        Padding token id.

    Returns
    -------
    torch.Tensor
        States of the candidates, 0.0 at padding, shape ``(B, N, L, 2 * D)``.
    """
    present = tokens != padding_idx
    rows = starts.unsqueeze(-1) + present.cumsum(dim=-1) - 1
    padded = states.new_zeros(*tokens.shape, states.size(-1))
    padded[present] = states[rows[present]]
    return padded


def fit(  # noqa: PLR0913 # the evidence, its features and its labels, one argument each
    tokens: torch.Tensor,
    states: torch.Tensor,
    token_features: torch.Tensor,
    features: torch.Tensor,
    rank: torch.Tensor,
    residue_correct: torch.Tensor,
    correct: torch.Tensor,
    validation: torch.Tensor,
    alphabet: Alphabet,
    seed: int = 0,
) -> tuple[ConfidenceHead, float]:
    """Fit a head on the cut candidate lists of labelled spectra.

    ``EPOCHS`` passes in batches of ``BATCH_SPECTRA`` spectra with all their cut lists, a linear warm-up and a cosine
    decay of the learning rate, weight decay on the weight matrices only and clipped gradients. The head after the
    last step is kept. The loss adds the residue loss to the candidate loss, both weighted by
    :func:`list_length_weights`.

    The decoder states are kept without padding and padded batch by batch, so the evidence of many spectra fits in
    memory.

    Parameters
    ----------
    tokens, token_features : torch.Tensor
        Tokens and token features of :class:`CandidateEvidence` for the ``N`` best candidates of ``B`` labelled
        spectra.
    states : torch.Tensor
        Decoder states of :class:`CandidateEvidence` at every token but padding, in the order of
        ``tokens != padding_idx``, shape ``(T, 2 * D)``. The evidence may stay on the CPU, and the batches go to the
        device of ``features``.
    features : torch.Tensor
        ``FEATURE_NAMES`` of the cut lists of :func:`cut_list_features`, shape ``(B, M, len(FEATURE_NAMES))``.
    rank : torch.Tensor
        Candidate every row of ``features`` describes, in the order of :func:`cut_list_features`, shape ``(M,)``.
    residue_correct, correct : torch.Tensor
        Labels of :func:`candidate_labels`, shapes ``(B, N, L)`` and ``(B, N)``.
    validation : torch.Tensor
        Spectra left out of the fit, on which the loss is reported, shape ``(B,)``. Their peptides should not occur
        among the other spectra.
    alphabet : Alphabet
        Vocabulary of the candidates.
    seed : int
        Seed of the initial weights and of the order of the spectra.

    Returns
    -------
    head : ConfidenceHead
        The fitted head in evaluation mode.
    validation_loss : float
        Weighted candidate loss on the ``validation`` spectra, NaN without any.
    """
    device = features.device
    rank = rank.to(device)
    row_weights = list_length_weights(rank)
    fitted = (~validation).nonzero().squeeze(1).cpu()
    scored = scored_tokens(tokens[fitted], alphabet.padding_idx)
    fitted_token_features = token_features[fitted][scored].float()
    fitted_features = features[fitted.to(device)].flatten(0, 1)
    scale = (
        fitted_features.mean(dim=0),
        fitted_features.std(dim=0).clamp_min(1e-3),
        fitted_token_features.mean(dim=0).to(device),
        fitted_token_features.std(dim=0).clamp_min(1e-3).to(device),
    )
    counts = (tokens != alphabet.padding_idx).sum(dim=-1)
    starts = counts.flatten().cumsum(dim=0).view(counts.shape) - counts
    torch.manual_seed(seed)
    head = ConfidenceHead(states.size(-1) // 2, alphabet.vocab_size, scale, tokens.size(1))
    head = head.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in head.parameters() if p.dim() >= 2], "weight_decay": WEIGHT_DECAY},
            {"params": [p for p in head.parameters() if p.dim() < 2], "weight_decay": 0.0},
        ],
        lr=LEARNING_RATE,
        betas=ADAM_BETAS,
    )

    def losses(spectra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = int(counts[spectra].max())
        batch_tokens = tokens[spectra, :, :length]
        batch = CandidateEvidence(
            batch_tokens.to(device),
            padded_states(states, starts[spectra], batch_tokens, alphabet.padding_idx).to(device),
            token_features[spectra, :, :length].to(device),
        )
        residue_logits, logits = head(batch, features[spectra.to(device)], rank, alphabet.padding_idx, alphabet.eos_idx)
        residues = residue_tokens(batch.tokens[:, rank], alphabet.padding_idx, alphabet.eos_idx)
        residue_weights = row_weights[None, :, None].expand_as(residues)[residues]
        residue_loss = (
            functional.binary_cross_entropy_with_logits(
                residue_logits[residues],
                residue_correct[spectra, :, :length].to(device)[:, rank][residues].float(),
                weight=residue_weights,
                reduction="sum",
            )
            / residue_weights.sum()
        )
        candidate_weights = row_weights.expand_as(logits)
        candidate_loss = (
            functional.binary_cross_entropy_with_logits(
                logits, correct[spectra].to(device)[:, rank].float(), weight=candidate_weights, reduction="sum"
            )
            / candidate_weights.sum()
        )
        return candidate_loss, residue_loss

    generator = np.random.default_rng(seed)
    steps_per_epoch = len(fitted) // BATCH_SPECTRA
    n_steps = EPOCHS * steps_per_epoch
    head.train()
    for step in range(n_steps):
        if step % steps_per_epoch == 0:
            order = torch.from_numpy(generator.permutation(fitted.numpy()))
        cosine = 0.5 * (1 + math.cos(math.pi * step / n_steps))
        for group in optimizer.param_groups:
            group["lr"] = (
                LEARNING_RATE
                * min(1.0, (step + 1) / WARM_UP_STEPS)
                * (FINAL_RATE_SHARE + (1 - FINAL_RATE_SHARE) * cosine)
            )
        start = step % steps_per_epoch * BATCH_SPECTRA
        candidate_loss, residue_loss = losses(order[start : start + BATCH_SPECTRA])
        optimizer.zero_grad()
        (candidate_loss + residue_loss).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), GRADIENT_NORM_MAX)
        optimizer.step()
    head.eval()
    held_out = validation.nonzero().squeeze(1).cpu()
    with torch.no_grad():
        validation_loss = (
            torch.stack([losses(spectra)[0] for spectra in held_out.split(max(1, EVALUATION_ROWS // len(rank)))]).mean()
            if len(held_out)
            else torch.tensor(math.nan)
        )
    logger.info("Fitted on {:,} spectra in {:,} steps", len(fitted), n_steps)
    return head, float(validation_loss)
