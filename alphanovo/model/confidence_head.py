"""Probability that a decoded candidate is the peptide of its spectrum, read from the decode output alone.

The decode returns, for every spectrum, candidates ranked by score with the probability of every token.
:func:`candidate_features` turns the best candidates of a spectrum and its precursor into a few numbers per
candidate, and :class:`ConfidenceHead` maps them to a probability. Nothing passes through the model a second time,
and the order of the candidates stays the decode's.
"""

import math
from pathlib import Path

import torch
from alphabase.constants.atom import MASS_ISOTOPE
from torch import nn
from torch.nn import functional

from alphanovo.tokenizers import Alphabet

FEATURE_NAMES = (
    "score_without_precursor_penalty",
    "matches_precursor",
    "mean_log_probability",
    "min_log_probability",
    "is_best_candidate",
    "has_lower_ranked_alternative",
    "score_gap_to_alternative",
    "precursor_error",
    "absolute_precursor_error",
    "precursor_isotope",
    "n_residues",
    "candidate_rank",
    "score_odds",
    "total_odds",
    "share_among_candidates",
    "second_weakest_token_odds",
    "third_weakest_token_odds",
    "tokens_below_0.5",
    "tokens_below_0.9",
    "tokens_below_0.99",
)
WEAK_PROBABILITIES = (0.5, 0.9, 0.99)
# Candidates whose aligned residues all lie within the residue tolerance of the Novor rule
# (``MassMetrics.ind_mass_threshold``) give the same answer, for example with leucine for isoleucine.
SAME_RESIDUE_MASS_DA = 0.1
# Below this a token's log-probability carries no further information and would dominate the feature scale.
LOG_PROBABILITY_MIN = -10.0
TOTAL_LOG_PROBABILITY_MIN = -50.0
PRECURSOR_ERROR_UNIT_PPM = 10.0
PRECURSOR_ERROR_UNITS_MAX = 5.0
RESIDUE_COUNT_UNIT = 20.0
HIDDEN_WIDTH = 512
SPECTRA_PER_CHUNK = 4096
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
BATCH_SIZE = 256
EPOCHS_MAX = 30
EPOCHS_WITHOUT_GAIN_MAX = 5


def log_odds(log_probability: torch.Tensor) -> torch.Tensor:
    """Stretch a log-probability where it nears zero, ``-log(-log p)``, so 0.99 and 0.999 stay apart."""
    return -torch.log((-log_probability).clamp_min(1e-5))


def candidate_features(  # noqa: PLR0913 # one argument per field of the decode output
    prediction: torch.Tensor,
    conf: torch.Tensor,
    token_scores: torch.Tensor,
    charge: torch.Tensor,
    precursor_mz: torch.Tensor,
    alphabet: Alphabet,
    isotope_error_range: tuple[int, int],
) -> torch.Tensor:
    """Describe every candidate of a spectrum by ``FEATURE_NAMES``.

    Rank, score gap and share are taken among the candidates passed.

    Parameters
    ----------
    prediction : torch.Tensor
        Candidate token ids in N-to-C order behind the start token, ranked by descending score, shape ``(B, N, L)``.
    conf : torch.Tensor
        Scores of the candidates, lowered by 1.0 where a candidate misses the precursor, shape ``(B, N)``.
    token_scores : torch.Tensor
        Probability the decode gave every token of ``prediction``, shape ``(B, N, L)``.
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
    if len(prediction) > SPECTRA_PER_CHUNK:
        tensors = (prediction, conf, token_scores, charge, precursor_mz)
        chunks = zip(*(tensor.split(SPECTRA_PER_CHUNK) for tensor in tensors), strict=True)
        return torch.cat(
            [
                candidate_features(
                    chunk_prediction, chunk_conf, chunk_scores, chunk_charge, chunk_mz, alphabet, isotope_error_range
                )
                for chunk_prediction, chunk_conf, chunk_scores, chunk_charge, chunk_mz in chunks
            ]
        )
    n_spectra, n_candidates, _ = prediction.shape
    scored = alphabet.trim_after_eos(prediction)[1] & (prediction != alphabet.cls_idx)
    scored &= prediction != alphabet.padding_idx
    n_scored = scored.sum(dim=-1).clamp_min(1)
    log_probability = token_scores.float().clamp_min(1e-30).log().clamp_min(LOG_PROBABILITY_MIN) * scored
    total = log_probability.sum(dim=-1)
    weakest_first = log_probability.masked_fill(~scored, torch.inf).sort(dim=-1).values.clamp_max(0.0)
    capped_total = total.clamp_min(TOTAL_LOG_PROBABILITY_MIN)
    share = capped_total - torch.logsumexp(capped_total, dim=1, keepdim=True)

    matches_precursor = conf > 0
    score = conf.float() + (~matches_precursor).float()
    masses = alphabet.token_masses[prediction]
    other_answer = (masses.unsqueeze(2) - masses.unsqueeze(1)).abs().amax(dim=-1) > SAME_RESIDUE_MASS_DA
    alternative = other_answer & torch.ones_like(other_answer[0]).triu(1)
    has_alternative = alternative.any(dim=2)
    first_alternative = alternative.float().argmax(dim=2)
    score_gap = (conf - conf.gather(1, first_alternative)).float().masked_fill(~has_alternative, 0.0)

    candidate_mz = alphabet.calc_mass_batch_from_tokens(
        prediction.flatten(0, 1), charge.float().repeat_interleave(n_candidates)
    ).view(n_spectra, n_candidates, 1)
    isotopes = torch.arange(isotope_error_range[0], isotope_error_range[1] + 1, dtype=torch.float64)
    observed_mz = precursor_mz.double()[:, None, None] - isotopes * MASS_ISOTOPE / charge.double()[:, None, None]
    error_ppm = (observed_mz - candidate_mz.double()) / candidate_mz.double() * 1e6
    nearest = error_ppm.abs().argmin(dim=-1, keepdim=True)
    precursor_error = (error_ppm.gather(-1, nearest).squeeze(-1) / PRECURSOR_ERROR_UNIT_PPM).float()
    precursor_error = precursor_error.clamp(-PRECURSOR_ERROR_UNITS_MAX, PRECURSOR_ERROR_UNITS_MAX)
    rank = torch.arange(n_candidates).expand(n_spectra, -1)

    return torch.stack(
        [
            score,
            matches_precursor.float(),
            total / n_scored,
            log_probability.amin(dim=-1),
            (rank == 0).float(),
            has_alternative.float(),
            score_gap,
            precursor_error,
            precursor_error.abs(),
            isotopes[nearest.squeeze(-1)].float(),
            (scored & (prediction != alphabet.eos_idx)).sum(dim=-1) / RESIDUE_COUNT_UNIT,
            rank / n_candidates,
            log_odds(score.clamp_min(1e-30).log()),
            log_odds(capped_total),
            -torch.log((-share).clamp_min(1e-6)),
            log_odds(weakest_first[..., 1]),
            log_odds(weakest_first[..., 2]),
            *[(log_probability < math.log(probability)).sum(dim=-1) / n_scored for probability in WEAK_PROBABILITIES],
        ],
        dim=-1,
    )


def cut_list_features(  # noqa: PLR0913 # one argument per field of the decode output
    prediction: torch.Tensor,
    conf: torch.Tensor,
    token_scores: torch.Tensor,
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
    prediction, conf, token_scores, charge, precursor_mz, alphabet, isotope_error_range
        As for :func:`candidate_features`, with the ``N`` best candidates of every spectrum.

    Returns
    -------
    features : torch.Tensor
        ``FEATURE_NAMES`` of the candidates of every cut list, shape ``(B, N * (N + 1) / 2, len(FEATURE_NAMES))``.
    rank : torch.Tensor
        Rank of the candidate every row of ``features`` describes, shape ``(N * (N + 1) / 2,)``.
    """
    lengths = range(1, prediction.size(1) + 1)
    features = [
        candidate_features(
            prediction[:, :length],
            conf[:, :length],
            token_scores[:, :length],
            charge,
            precursor_mz,
            alphabet,
            isotope_error_range,
        )
        for length in lengths
    ]
    return torch.cat(features, dim=1), torch.cat([torch.arange(length) for length in lengths])


class ConfidenceHead(nn.Module):
    """Probability that a candidate is right, from its ``FEATURE_NAMES``.

    The logit is the candidate's score on the log-odds scale, weighted, plus the output of a small network on the
    standardised features.

    Parameters
    ----------
    mean, deviation : torch.Tensor
        Mean and standard deviation of every feature over the fitted candidates, shape ``(len(FEATURE_NAMES),)``.
    n_candidates : int
        Longest candidate list the head was fitted on, so the most best candidates of a spectrum it describes.
    """

    mean: torch.Tensor
    deviation: torch.Tensor
    n_candidates: torch.Tensor

    def __init__(self, mean: torch.Tensor, deviation: torch.Tensor, n_candidates: int) -> None:
        super().__init__()
        self.register_buffer("mean", mean)
        self.register_buffer("deviation", deviation)
        self.register_buffer("n_candidates", torch.tensor(n_candidates))
        self.network = nn.Sequential(nn.Linear(len(FEATURE_NAMES), HIDDEN_WIDTH), nn.GELU(), nn.Linear(HIDDEN_WIDTH, 1))
        self.score_weight = nn.Parameter(torch.ones(()))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Logits of the candidates described by ``features``, shape ``(..., len(FEATURE_NAMES))``."""
        score_odds = features[..., FEATURE_NAMES.index("score_odds")]
        return self.network((features - self.mean) / self.deviation).squeeze(-1) + self.score_weight * score_odds

    @classmethod
    def load(cls, path: str | Path) -> "ConfidenceHead":
        """Read a head written with ``torch.save(head.state_dict(), path)``."""
        state = torch.load(path, map_location="cpu")
        head = cls(state["mean"], state["deviation"], int(state["n_candidates"]))
        head.load_state_dict(state)
        return head.eval()

    @torch.no_grad()
    def confidence(  # noqa: PLR0913 # one argument per field of the decode output
        self,
        prediction: torch.Tensor,
        conf: torch.Tensor,
        token_scores: torch.Tensor,
        charge: torch.Tensor,
        precursor_mz: torch.Tensor,
        alphabet: Alphabet,
        isotope_error_range: tuple[int, int],
    ) -> torch.Tensor:
        """Confidence of every returned candidate; the arguments are those of :func:`candidate_features`.

        The head reads the best ``n_candidates`` candidates of a decode, or all of them where it returned fewer.

        Returns
        -------
        torch.Tensor
            Probability that each candidate is right, NaN behind the ``n_candidates`` best, shape ``(B, N)``.
        """
        best = min(prediction.size(1), int(self.n_candidates))
        features = candidate_features(
            prediction[:, :best],
            conf[:, :best],
            token_scores[:, :best],
            charge,
            precursor_mz,
            alphabet,
            isotope_error_range,
        )
        return functional.pad(self(features).sigmoid(), (0, prediction.size(1) - best), value=math.nan)


def fit(
    features: torch.Tensor,
    correct: torch.Tensor,
    validation: torch.Tensor,
    n_candidates: int,
    seed: int = 0,
) -> tuple[ConfidenceHead, float]:
    """Fit a head and keep the epoch with the lowest loss on the validation candidates.

    Parameters
    ----------
    features : torch.Tensor
        ``FEATURE_NAMES`` of candidates of labelled spectra, for example of :func:`cut_list_features`, shape
        ``(B, M, len(FEATURE_NAMES))``.
    correct : torch.Tensor
        Whether each described candidate is the peptide of its spectrum, shape ``(B, M)``.
    validation : torch.Tensor
        Spectra that select the epoch, shape ``(B,)``. Their peptides should not occur among the other spectra.
    n_candidates : int
        Longest candidate list among ``features``.
    seed : int
        Seed of the initial weights and of the order of the candidates.

    Returns
    -------
    head : ConfidenceHead
        The fitted head in evaluation mode.
    validation_loss : float
        Loss of the kept epoch on the validation candidates.
    """
    torch.manual_seed(seed)
    fitted, fitted_correct = features[~validation].flatten(0, 1), correct[~validation].flatten().float()
    held, held_correct = features[validation].flatten(0, 1), correct[validation].flatten().float()
    head = ConfidenceHead(fitted.mean(dim=0), fitted.std(dim=0).clamp_min(1e-3), n_candidates)
    head = head.to(features.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_loss, best_state, epochs_without_gain = math.inf, head.state_dict(), 0
    for _ in range(EPOCHS_MAX):
        head.train()
        for rows in torch.randperm(len(fitted), device=features.device).split(BATCH_SIZE):
            optimizer.zero_grad()
            functional.binary_cross_entropy_with_logits(head(fitted[rows]), fitted_correct[rows]).backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            loss = float(functional.binary_cross_entropy_with_logits(head(held), held_correct))
        if loss < best_loss:
            best_loss, epochs_without_gain = loss, 0
            best_state = {name: value.clone() for name, value in head.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain == EPOCHS_WITHOUT_GAIN_MAX:
                break
    head.load_state_dict(best_state)
    return head.eval(), best_loss
