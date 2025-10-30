"""A de novo peptide sequencing model."""

from __future__ import annotations

import collections, itertools
import heapq
from collections.abc import Iterable
from typing import Any

import einops
import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from tqdm import tqdm
import math

import alphabase
from alphanovo.dataset.batch_types import BatchDict
from alphanovo.model.denovo import DeNovoModel
from alphanovo.model.evaluate import get_batchable_metrics
from alphanovo.model.schedulers import CosineWarmupScheduler
from alphanovo.model.transformers import PeptideDecoder, SpectrumEncoder
from alphanovo.tokenizers import Alphabet


class DPWeight():
    def __init__(self, token_masses, factor):
        self.FACTOR = factor # Daltons to int units: 50 allows 0.01 Da error
        self.allowed_error = 0.499 / self.FACTOR 
        self.ROUND = 100
        self.isotope_error_range = (0, 1)

        self.token_to_weights = token_masses
        self.weights = list(set([val.item() for val in token_masses]))

        self.N = len(self.weights)
        self.max_aa_cnt = 10
        self.max_weight = 1200*self.FACTOR*self.ROUND  # at most 1.2kDa
        self.memo = [{} for i in range(0, self.N+1)]
        self.memo[0][0] = 1
        self.lookup = torch.zeros(self.max_weight//self.ROUND + 2, dtype=torch.bool)
        self.pre_compute()

    def pre_compute(self):
        for i in tqdm(range(0, self.N)):
            for cur_weight in self.memo[i]:
                for count in range(self.max_aa_cnt):
                    new_weight = cur_weight + math.floor( self.FACTOR*self.ROUND * count*self.weights[i] ) 
                    if new_weight <= self.max_weight:
                        self.memo[i+1][new_weight] = 1
                    else: break
        for key in self.memo[self.N]:
            self.lookup[ round(key / self.ROUND) ] = True
            self.lookup[ round( (key+self.N) / self.ROUND) ] = True

    def find_possible(self, target):
        target = target.unsqueeze(-1) 
        targets = target - self.token_to_weights 
        out = torch.zeros(targets.shape, dtype=bool)

        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
            # positive error
            de_rounded_targets = torch.round( (targets - isotope*1.00335 + self.allowed_error) * self.FACTOR).to(torch.int64)  # shape: (N,)
            out |= (de_rounded_targets >= self.max_weight//self.ROUND).clone() # more than max weight in feasibility table
            de_rounded_targets[de_rounded_targets < 0] = self.max_weight//self.ROUND+1
            de_rounded_targets = de_rounded_targets.clamp(0, self.max_weight//self.ROUND+1)
            out |= self.lookup[de_rounded_targets]  

            # negative error
            de_rounded_targets = torch.round( (targets - isotope*1.00335 - self.allowed_error) * self.FACTOR).to(torch.int64)  # shape: (N,)
            out |= (de_rounded_targets >= self.max_weight//self.ROUND).clone() # more than max weight in feasibility table
            de_rounded_targets[de_rounded_targets < 0] = self.max_weight//self.ROUND+1
            de_rounded_targets = de_rounded_targets.clamp(0, self.max_weight//self.ROUND+1)
            out |= self.lookup[de_rounded_targets]  

        return out


class Casanovo(pl.LightningModule, DeNovoModel):
    """
    A Transformer model for de novo peptide sequencing.

    Use this model in conjunction with a pytorch-lightning Trainer.

    Parameters
    ----------
    dim_model : int
        The latent dimensionality used by the transformer model.
    n_head : int
        The number of attention heads in each layer. ``dim_model`` must be
        divisible by ``n_head``.
    dim_feedforward : int
        The dimensionality of the fully connected layers in the transformer
        model.
    n_layers : int
        The number of transformer layers.
    activation : str, optional
        The activation function to use in the Transformer layers.
    norm_first : bool, optional
        If True, normalization is applied before each sub-layer.
    dropout : float
        The dropout probability for all layers.
    dim_intensity : Optional[int]
        The number of features to use for encoding peak intensity. The remaining
        (``dim_model - dim_intensity``) are reserved for encoding the m/z value.
        If ``None``, the intensity will be projected up to ``dim_model`` using a
        linear layer, then summed with the m/z encoding for each peak.
    max_length : int
        The maximum peptide length to decode.
    max_charge : int
        The maximum precursor charge to consider.
    precursor_mass_tol : float, optional
        The maximum allowable precursor mass tolerance (in ppm) for correct
        predictions.
    isotope_error_range : Tuple[int, int]
        Take into account the error introduced by choosing a non-monoisotopic
        peak for fragmentation by not penalizing predicted precursor m/z's that
        fit the specified isotope error:
        `abs(calc_mz - (precursor_mz - isotope * 1.00335 / precursor_charge))
        < precursor_mass_tol`
    min_peptide_len : int
        The minimum length of predicted peptides.
    n_beams : int
        Number of beams used during beam search decoding.
    top_match : int
        Number of PSMs to return for each spectrum.
    train_label_smoothing : float
        Smoothing factor when calculating the training loss.
    warmup_iters : int
        The number of iterations for the linear warm-up of the learning rate.
    cosine_schedule_period_iters : int
        The number of iterations for the cosine half period of the learning rate.
    log_train_metrics : bool
        Whether to log training metrics.
    log_val_metrics : bool
        Whether to log validation metrics.
    **kwargs : Dict
        Additional keyword arguments passed to the Adam optimizer.
    """

    def __init__(  # noqa: PLR0913 # Too many arguments
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        activation: str = "gelu",
        dropout: float = 0.0,
        dim_intensity: int | None = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_match: int = 1,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        *,
        norm_first: bool = True,
        reverse: bool = False,
        alphabet: Alphabet | None = None,
        **kwargs: dict,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.save_hyperparameters(ignore=["alphabet"])
        # Build the model.
        self.encoder = SpectrumEncoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            dim_intensity=dim_intensity,
        )
        self.decoder = PeptideDecoder(
            dim_model=dim_model,
            n_head=n_head,
            dim_feedforward=dim_feedforward,
            n_layers=n_layers,
            activation=activation,
            norm_first=norm_first,
            dropout=dropout,
            max_charge=max_charge,
            reverse=reverse,
            alphabet=self.alphabet,
        )
        self.softmax = torch.nn.Softmax(2)
        self.train_loss = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=train_label_smoothing)
        self.valid_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        self.test_loss = torch.nn.CrossEntropyLoss(ignore_index=0)
        # Optimizer settings.
        self.warmup_iters = warmup_iters
        self.cosine_schedule_period_iters = cosine_schedule_period_iters
        self.opt_kwargs = kwargs

        # Data properties.
        self.max_length = max_length
        self.precursor_mass_tol = precursor_mass_tol
        self.isotope_error_range = isotope_error_range
        self.min_peptide_len = min_peptide_len
        self.n_beams = n_beams
        self.top_match = top_match 
        self.peptide_mass_calculator = self.decoder.alphabet
        self.stop_token = self.alphabet.eos_idx
        self.padding_idx = self.alphabet.padding_idx

        self.aa_neg_mass = [None] + [aa for aa, mass in self.peptide_mass_calculator.masses.items() if mass < 0]

        # Precompute N-terminal residue indices
        self.n_term = torch.tensor(
            [self.alphabet.tok_to_idx[aa] for aa in self.peptide_mass_calculator.masses if "@Any_N-term" in aa],
            device=self.device,
            dtype=torch.long,
        )
        self.val_metrics = get_batchable_metrics("val", self.alphabet, self.max_length)
        self.test_metrics = get_batchable_metrics("test", self.alphabet, self.max_length)

        factor = 250//precursor_mass_tol # 0.5 / ( 2000 Da * tol_ppm * 1e6)
        token_masses = self.alphabet.token_masses
        token_masses[token_masses == 100.0] = 0.0
        self.dp = DPWeight(token_masses, factor)

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        *,
        as_tokens: bool = False,
        return_logits: bool = False,
    ) -> list[list[tuple[float, np.ndarray, str]]]:
        """
        Predict peptide sequences for a batch of MS/MS spectra.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.

        as_tokens : bool
            If True, return the predicted peptide as tokens. Otherwise,
            return the predicted peptide as a string.

        return_logits : bool
            If True, return the logits for each position in the peptide sequence.

        Returns
        -------
        pred_peptides : List[List[Tuple[float, np.ndarray, str]]]
            For each spectrum, a list with the top peptide predictions. A
            peptide predictions consists of a tuple with the peptide score,
            the amino acid scores, and the predicted peptide sequence.
        """
        tmp =  self.beam_search_decode(
            spectra.to(self.encoder.device),
            precursors.to(self.decoder.device)
        )
        return tmp


    def beam_search_decode(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        use_logprobs = False,
        use_constrained = False,
    ):
        counter = itertools.count()
        token_masses = self.alphabet.token_masses.to(self.encoder.device)
        token_masses[token_masses == 100.0] = 0.0

        memories, mem_masks = self.encoder(spectra)

        B = spectra.shape[0]  # B
        L = self.max_length + 1  # L
        V = self.alphabet.vocab_size  # V
        S = self.n_beams  # S

        # Initialize scores and tokens.
        scores = torch.full(size=(B, L, V, S), fill_value=torch.nan, dtype=spectra.dtype, device=self.encoder.device)
        if self.trainer.precision == "16-mixed":
            scores = scores.half()
        tokens = torch.zeros((B, L, S), dtype=torch.int64, device=self.encoder.device)

        # Create cache for decoded beams.
        pred_cache = collections.OrderedDict((i, []) for i in range(B))

        # Get the first prediction.
        pred, _ = self.decoder(None, precursors, memories, mem_masks)
        tokens[:, 0, :] = torch.topk(pred[:, 0, :], S, dim=1)[1]
        scores[:, :1, :, :] = einops.repeat(pred, "B L V -> B L V S", S=S)

        # Make all tensors the right shape for decoding.
        precursors = einops.repeat(precursors, "B L -> (B S) L", S=S)
        mem_masks = einops.repeat(mem_masks, "B L -> (B S) L", S=S)
        memories = einops.repeat(memories, "B L V -> (B S) L V", S=S)
        tokens = einops.rearrange(tokens, "B L S -> (B S) L")
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")
        
        logp = F.log_softmax(scores[:,0,:], dim=-1)

        if use_logprobs:
            cumul_score = logp[torch.arange(tokens.shape[0], device=scores.device), tokens[:, 0]]  # normalized log-probability
        else:
            cumul_score = scores[torch.arange(tokens.shape[0], device=scores.device), 0, tokens[:, 0]] # mean logits
        
        delta_masses = ( precursors[:, 1] * precursors[:, 2] - precursors[:, 1]*alphabase.constants.atom.MASS_PROTON -  alphabase.constants.atom.MASS_H2O ) - token_masses[tokens[:, 0]]
        finished_beams, beam_fits_precursor, discarded_beams = self._finish_beams(tokens, precursors, 0)

        # The main decoding loop.
        for step in range(1, self.max_length):
            pred = torch.full((B*S, L, V), -torch.inf, device=tokens.device).half()
            pred[~finished_beams, :step+1, :], _ = self.decoder(
                tokens[~finished_beams, : step],
                precursors[~finished_beams, :],
                memories[~finished_beams, :, :],
                mem_masks[~finished_beams, :],
            )

            if use_constrained:
                weight_feasibility_mask = self.dp.find_possible(delta_masses.cpu()).to(tokens.device) 
                pred[:, step, :][~weight_feasibility_mask] = -float('inf')
            

            logp = F.log_softmax(pred[:, step, :], dim=-1) 
            
            if use_logprobs:
                cand = (cumul_score.unsqueeze(1)* step + logp) / (step+1)  # (B*S, V)  # normalized log-prob
            else:
                cand = (cumul_score.unsqueeze(1) * (step) + pred[:, step, :]) / (step+1) # mean logits
            
            cand_flat = cand.view(B, S, V).view(B, S * V)
            topk_scores, topk_idx = torch.topk(cand_flat, k=S, dim=1)
            prev_beam_idx = topk_idx // V  # (B, S)
            token_ids = topk_idx % V   # (B, S)

            tokens_resh = tokens.view(B, S, L) 
            gather_idx = prev_beam_idx.unsqueeze(-1).expand(-1, -1, L)        # (B, S, L)
            new_tokens = torch.gather(tokens_resh, 1, gather_idx)            # (B, S, L)

            # set chosen token at current step
            new_tokens[:, :, step] = token_ids 

            tokens = new_tokens.view(B * S, L)
            cumul_score = topk_scores.view(B * S)   

            delta_resh = delta_masses.view(B, S)                     # (B, S)
            delta_reordered = torch.gather(delta_resh, 1, prev_beam_idx) 
            delta_masses = delta_reordered - token_masses[token_ids]      
            delta_masses = delta_masses.view(B * S)
            
            finished_beams, beam_fits_precursor, discarded_beams = self._finish_beams(tokens, precursors, step)
            discarded_beams |=  (tokens[:, step] <= 3) | (tokens[:, step] == 5)
            to_cache = finished_beams & ~discarded_beams

            for i in range(len(to_cache)):
                if not to_cache[i]:
                    continue
                # Find the starting index of the spectrum.
                spec_idx = i // self.n_beams
                pred_tokens = tokens[i][: step + 1]
                has_stop_token = pred_tokens[-1] == self.stop_token # should be true
                pred_peptide = pred_tokens[:-1] if has_stop_token else pred_tokens

                pred_peptide_cpu = pred_peptide.cpu()
                duplicate = False
                for pred_cached in pred_cache[spec_idx]:
                    if torch.equal(pred_cached[-2], pred_peptide_cpu):
                        duplicate = True
                        break
                if duplicate:
                    continue

                heapq.heappush(
                    pred_cache[spec_idx], 
                    (np.float64(cumul_score[i].cpu().item()), next(counter), [], torch.clone(pred_peptide_cpu), None) 
                )

            finished_beams |= discarded_beams
            if finished_beams.all():
                break


        prediction_list = list(self._get_top_peptide(pred_cache, as_tokens=True))
        return prediction_list



    def _finish_beams(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        step: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = tokens.device
        n_beams = tokens.shape[0]
        self.n_term = self.n_term.to(device)

        # Initialize status tensors
        finished_beams = torch.zeros(n_beams, dtype=torch.bool, device=device)
        discarded_beams = torch.zeros(n_beams, dtype=torch.bool, device=device)

        # Identify beams that predicted the stop token
        ends_stop_token = tokens[:, step] == self.stop_token
        finished_beams |= ends_stop_token

        # Discard beams with padding token
        discarded_beams |= tokens[:, step] == self.padding_idx

        # Check for N-terminal modification issues (only if step > 1)
        if step > 1:
            final_pos = torch.full((n_beams,), step, device=device, dtype=torch.long)
            final_pos[ends_stop_token] = step - 1

            # Check for multiple N-terminal modifications
            multiple_mods = torch.isin(tokens[torch.arange(n_beams), final_pos], self.n_term) & torch.isin(
                tokens[torch.arange(n_beams), final_pos - 1], self.n_term
            )

            # Check for internal N-terminal modifications
            mask = (final_pos - 1).unsqueeze(1) >= torch.arange(tokens.shape[1], device=device)
            internal_mods = torch.isin(
                torch.where(mask, tokens, torch.tensor(0, device=device)),
                self.n_term,
            ).any(dim=1)

            # Discard beams with invalid N-terminal modifications
            discarded_beams |= multiple_mods | internal_mods

        # Adjust peptide lengths
        peptide_lengths = torch.full((n_beams,), step + 1, dtype=torch.long, device=device)
        peptide_lengths[ends_stop_token] -= 1

        # Discard beams that are too short
        short_finished_beams = finished_beams & (peptide_lengths < self.min_peptide_len)
        discarded_beams |= short_finished_beams

        # Calculate masses for all beams
        precursor_charges = precursors[:, 1]
        precursor_mzs = precursors[:, 2]
        calc_mzs = self.decoder.alphabet.calc_mass_batch_from_tokens(tokens[:, : step + 1], precursor_charges)

        # Compute mass errors
        matches_precursor_mz = torch.zeros(n_beams, dtype=torch.bool, device=device)
        exceeds_precursor_mz = torch.zeros(n_beams, dtype=torch.bool, device=device)
        min_mass_correction = sum(self.decoder.alphabet.masses[aa] for aa in self.aa_neg_mass[1:])

        for isotope in range(self.isotope_error_range[0], self.isotope_error_range[1] + 1):
            delta_mass_ppm = (
                (calc_mzs - (precursor_mzs - isotope * 1.00335 / precursor_charges)) / precursor_mzs
            ) * 1e6
            matches_precursor_mz |= delta_mass_ppm.abs() < self.precursor_mass_tol

            min_calc_mzs = calc_mzs + min_mass_correction / precursor_charges
            delta_mass_ppm_min = (
                (min_calc_mzs - (precursor_mzs - isotope * 1.00335 / precursor_charges)) / precursor_mzs
            ) * 1e6
            exceeds_precursor_mz |= ~finished_beams & (delta_mass_ppm_min > self.precursor_mass_tol)

        # Update beam status
        beam_fits_precursor = torch.zeros(n_beams, dtype=torch.bool, device=device)
        beam_fits_precursor[finished_beams] = matches_precursor_mz[finished_beams]
        finished_beams |= exceeds_precursor_mz

        return finished_beams, beam_fits_precursor, discarded_beams


    def _get_top_peptide(
        self,
        pred_cache: dict[int, list[tuple[float, float, np.ndarray, torch.Tensor, torch.Tensor]]],
        *,
        as_tokens: bool = False,
    ) -> Iterable[list[tuple[float, np.ndarray, str]]]:
        """
        Return the peptide with the highest confidence score for each spectrum.

        Parameters
        ----------
        pred_cache : Dict[
                int, List[Tuple[float, float, np.ndarray, torch.Tensor, torch.Tensor]]
        ]
            Priority queue with finished beams for each spectrum, ordered by
            peptide score. For each finished beam, a tuple with the peptide
            score, a random tie-breaking float, the amino acid-level scores,
            the predicted tokens, and the raw logits is stored.
        as_tokens : bool
            If True, return the predicted peptide as tokens. Otherwise,
            return the predicted peptide as a string.

        Returns
        -------
        pred_peptides : Iterable[List[Tuple[float, np.ndarray, str]]]
            For each spectrum, a list with the top peptide prediction(s). A
            peptide predictions consists of a tuple with the peptide score,
            the amino acid scores, and the predicted peptide sequence.
        """
        for peptides in pred_cache.values():
            if not peptides:
                yield [
                    (
                        0.0,
                        np.zeros(self.alphabet.vocab_size),
                        torch.tensor([0]),
                        torch.Tensor(),
                    )
                ]
                continue

            top_peptides = heapq.nlargest(self.top_match, peptides)
            yield [
                (
                    pep_score,
                    aa_scores,
                    pred_tokens
                    if as_tokens
                    else "".join(
                        self.decoder.detokenize(pred_tokens if pred_tokens.dim() > 0 else pred_tokens.unsqueeze(0))
                    ),
                    raw_logits,
                )
                for pep_score, _, aa_scores, pred_tokens, raw_logits in top_peptides
            ]

    def _post_process_training_predictions(
        self, pred: torch.Tensor, truth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert raw model predictions to final token indices and align with ground-truth.

        This utility is used during *training* to turn the decoder logits into
        padded token predictions that are directly comparable to ``truth``.

        The procedure is:
        1. ``argmax`` over the vocabulary dimension → predicted token indices.
        2. If the decoder runs in *reverse* mode, flip both predictions and
           truth along the sequence dimension so that the first position is the
           amino-terminal residue.
        3. After the first ``<eos>`` (stop token) in each sequence, replace all
           following positions with the padding index.  If no ``<eos>`` is
           present, padding starts after the last valid position.

        Parameters
        ----------
        pred : torch.Tensor
            Raw model logits of shape ``(batch_size * seq_len, vocab_size)``.
        truth : torch.Tensor
            Ground-truth token indices of shape ``(batch_size, seq_len)``.

        Returns
        -------
        pred_tokens_padded : torch.Tensor
            Predicted token indices with correct post-EOS padding, shape
            ``(batch_size, seq_len)``.
        truth : torch.Tensor
            The (possibly flipped) ground-truth tensor, shape
            ``(batch_size, seq_len)``.
        """
        # TODO: move this to a separate method
        batch_size = truth.shape[0]
        pred_tokens = torch.argmax(pred.reshape(batch_size, -1, self.alphabet.vocab_size), dim=-1)
        if self.decoder.reverse:
            pred_tokens = pred_tokens.flip(dims=[1])
            truth = truth.flip(dims=[1])
        eos_positions = pred_tokens == self.stop_token  # Shape: (batch_size, sequence_length)
        eos_found = eos_positions.any(dim=1)  # Shape: (batch_size,)
        sequence_length = pred_tokens.size(1)
        eos_indices = torch.where(
            eos_found,
            eos_positions.float().argmax(dim=1),
            torch.full_like(eos_found, sequence_length),
        )  # Shape: (batch_size,)
        indices = torch.arange(sequence_length).unsqueeze(0).expand(batch_size, -1).to(pred_tokens.device)
        mask = indices > eos_indices.unsqueeze(1)  # Shape: (batch_size, sequence_length)
        pred_tokens_modified = pred_tokens.clone()
        pred_tokens_modified[mask] = self.padding_idx
        return pred_tokens_modified, truth

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward learning step.

        Parameters
        ----------
        spectra : torch.Tensor of shape (n_spectra, n_peaks, 2)
            The spectra for which to predict peptide sequences.
            Axis 0 represents an MS/MS spectrum, axis 1 contains the peaks in
            the MS/MS spectrum, and axis 2 is essentially a 2-tuple specifying
            the m/z-intensity pair for each peak. These should be zero-padded,
            such that all the spectra in the batch are the same length.
        precursors : torch.Tensor of size (n_spectra, 3)
            The measured precursor mass (axis 0), precursor charge (axis 1), and
            precursor m/z (axis 2) of each MS/MS spectrum.
        sequences : List[str] of length n_spectra
            The partial peptide sequences to predict.
        TODO: investigate why the last character of each prediction is missing

        Returns
        -------
        pred : torch.Tensor of shape (batch_size * seq_length, vocab_size)
            The predicted amino acid scores for each position, flattened into a 2D tensor.
            First dimension is batch_size * seq_length, second dimension is vocab_size.
        truth : torch.Tensor of shape (batch_size * seq_length,)
            The ground truth token indices, flattened into a 1D tensor.
            Contains the correct token index for each position.
        """
        pred, truth = self.decoder(sequences, precursors, *self.encoder(spectra))
        return pred[:, :-1, :].reshape(-1, self.alphabet.vocab_size), truth

    def inference_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        *_args,  # TODO: (types) unused args for interface compatibility
        return_logits: bool = True,
    ) -> list[
        tuple[torch.Tensor, float, float, torch.Tensor, float, np.ndarray, torch.Tensor]
    ]:  # TODO: (types) clarify type
        """Common inference step."""
        # TODO: remove this loop and make the predictions a bit more transparent.
        predictions = []
        peptide_predictions = self(spectra, precursors, as_tokens=True, return_logits=return_logits)
        precursor_charges = precursors[:, 1].cpu().detach().numpy()
        precursor_mzs = precursors[:, 2].cpu().detach().numpy()
        for precursor_charge, precursor_mz, spectrum_i, peptide_preds_i in zip(
            precursor_charges,
            precursor_mzs,
            spectra,
            peptide_predictions,
            strict=False,
        ):
            peptide_score, aa_scores, peptide, raw_logits = peptide_preds_i[0]
            predictions.append(
                (
                    spectrum_i,
                    precursor_charge,
                    precursor_mz,
                    peptide,
                    peptide_score,
                    aa_scores,
                    raw_logits,
                )
            )
        return predictions

    def _post_process_inference_predictions(
        self, predictions: list[tuple[Any, ...]], truth: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:  # TODO: (types) clarify type
        """
        Process logits for inference by padding them so that
        they match the sequence length of the ground truth. Padding is applied along the
        sequence dimension to the maximum sequence length among predictions and truth.

        Parameters
        ----------
        predictions : list of tuples
            Each tuple contains information about the prediction, and its 7th element
            (index 6) contains the raw logits for that prediction with shape
            (L, vocab_size), where L can differ per prediction.
        truth : torch.Tensor
            Ground truth tensor of shape (batch, true_sequence_length) containing token indices.

        Returns
        -------
        logits : torch.Tensor
            A padded logits tensor of shape (batch, max_sequence_length, vocab_size).
        truth : torch.Tensor
            The ground truth tensor padded to the same sequence length as logits.
        """
        assert len(predictions) > 0, "Predictions list is empty"
        assert truth.numel() > 0, "Truth tensor is empty"
        assert len(predictions[0]) >= 7, "Prediction tuples must have at least 7 elements"
        logits_list = [p[6] for p in predictions]
        logits_type_device = logits_list[0].device
        vocab_size = self.alphabet.vocab_size
        for i, logit in enumerate(logits_list):
            if logit.numel() == 0:
                logits_list[i] = torch.zeros((1, vocab_size), device=logits_type_device)

        max_logit_length = max(logit.shape[0] for logit in logits_list)

        padded_logits_list = []
        for logit in logits_list:
            padded_logits_list.append(  # noqa: PERF401
                F.pad(
                    logit,
                    pad=(0, 0, 0, max_logit_length - logit.shape[0]),
                    value=0,
                ).to(logits_type_device)
            )
        logits = torch.stack(padded_logits_list)
        truth = truth.cpu()
        max_seq_len = max(logits.shape[1], truth.shape[1])

        if logits.shape[1] < max_seq_len:
            logits = F.pad(logits, pad=(0, 0, 0, max_seq_len - logits.shape[1]), value=0)
        if truth.shape[1] < max_seq_len:
            truth = F.pad(
                truth,
                pad=(0, max_seq_len - truth.shape[1]),
                value=self.padding_idx,
            )
        return logits.cpu(), truth.cpu()

    def training_step(
        self,
        batch: BatchDict,
        *_args,  # TODO: (types) unused args for interface compatibility
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        sequences = batch["seq_tokens"]

        pred, truth = self._forward_step(spectra, precursors, sequences)

        # TODO: this is not the best way to handle this, format pred as part of forward method.
        loss = self.train_loss(pred, truth.flatten())
        self.log(
            "train_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return loss

    """
    Note: this decorator is only required when running model.validate()
    _before_ model.fit() to get random weight performance as a sanity check
    TODO: maybe at some point investigate why this is necessary?
    Vague answer here https://github.com/Lightning-AI/torchmetrics/issues/1993
    """

    @torch.inference_mode()
    def validation_step(self, batch: BatchDict, *_args: Any) -> dict[str, torch.Tensor]:
        """
        A single validation step.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        truth = batch["seq_tokens"]
        pred = self.inference_step(spectra, precursors, return_logits=True)
        pred_logits, truth = self._post_process_inference_predictions(pred, truth)
        peptides_probs = self.softmax(pred_logits)
        peptides_pred = torch.argmax(peptides_probs, dim=-1)

        mask = truth != self.padding_idx
        max_probs = torch.max(peptides_probs, dim=-1).values
        masked_probs = max_probs * mask.float()
        conf = masked_probs.sum(dim=1) / mask.float().sum(dim=1)

        prec_mz = precursors[:, 2]
        prec_charge = precursors[:, 1]
        self._log_metrics(
            self.val_metrics,
            peptides_pred,
            truth,
            prec_mz,
            prec_charge,
            conf=conf,
        )
        valid_loss = self.valid_loss(
            einops.rearrange(pred_logits, "b s v -> (b s) v"),
            einops.rearrange(truth, "b s -> (b s)"),
        )
        self.log(
            "valid_loss",
            valid_loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=True,
        )
        return {"loss": valid_loss, "pred": peptides_pred}

    def test_step(self, batch: BatchDict, *_args: Any) -> torch.Tensor:
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        truth = batch["seq_tokens"]
        pred = self.inference_step(spectra, precursors, return_logits=True)
        pred_logits, truth = self._post_process_inference_predictions(pred, truth)
        peptides_probs = self.softmax(pred_logits)
        peptides_pred = torch.argmax(peptides_probs, dim=-1)

        mask = peptides_pred != self.padding_idx
        max_probs = torch.max(peptides_probs, dim=-1).values
        masked_probs = max_probs * mask.float()
        conf = masked_probs.sum(dim=1) / mask.float().sum(dim=1)

        prec_mz = precursors[:, 2]
        prec_charge = precursors[:, 1]
        self._log_metrics(
            self.test_metrics,
            peptides_pred,
            truth,
            prec_mz,
            prec_charge,
            conf=conf,
        )
        loss = self.test_loss(
            einops.rearrange(pred_logits, "b s v -> (b s) v"),
            einops.rearrange(truth, "b s -> (b s)"),
        )
        self.log(
            "test_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
            prog_bar=False,
        )
        return loss

    def on_test_epoch_end(self) -> None:
        """Log the test metrics at the end of each epoch."""
        for v in self.test_metrics.values():
            v.reset()

    def predict_step(
        self,
        batch: BatchDict,
        *_args: Any,
    ) -> list[dict[str, Any]]:
        """
        A single prediction step.

        TODO: Build a use case of this function where the gt is not available.

        Parameters
        ----------
        batch : BatchDict
            A dict containing the keys specified in BatchDict.

        Returns
        -------
        predictions: List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]
            Model predictions for the given batch of spectra containing spectrum
            ids, precursor information, peptide sequences as well as peptide
            and amino acid-level confidence scores.
        """
        spectra = batch["spectra"]
        precursors = batch["precursors"]
        precursor_charges = precursors[:, 1].cpu().detach()
        precursor_mzs = precursors[:, 2].cpu().detach()
        truths = batch["seq_tokens"].cpu().detach()
        spec_indices = batch["spec_idx"]

        model_outputs = self.forward(spectra, precursors, as_tokens=True)

        predictions = []

        for prec_charge, prec_mz, truth, model_output, spec_idx in zip(
            precursor_charges,
            precursor_mzs,
            truths,
            model_outputs,
            spec_indices,
            strict=True,
        ):
            # we loop over the predictions for each spectrum
            for score, aa_scores, peptide, _ in model_output:
                predictions.append(
                    {
                        "truth": truth,
                        "prec_charge": prec_charge.item(),
                        "prec_mz": prec_mz.item(),
                        "peptide_prediction": peptide,
                        "score": score,
                        "aa_scores": aa_scores,
                        "spec_idx": spec_idx,
                    }
                )

            # # hacky way
            # best_pred = None 
            # for score, aa_scores, peptide, _ in model_output:
            #     #dec_truth = self.alphabet.decode(truth, to_single_char=True, remove_special_tokens=True)
            #     #dec_pep = self.alphabet.decode(peptide, to_single_char=True, remove_special_tokens=True)
            #     if (best_pred == None) or ( dec_truth == dec_pep ):
            #         best_pred = {
            #             "truth": truth,
            #             "prec_charge": prec_charge.item(),
            #             "prec_mz": prec_mz.item(),
            #             "peptide_prediction": peptide,
            #             "score": score,
            #             "aa_scores": aa_scores,
            #             "spec_idx": spec_idx,
            #         }
            #     #print(dec_truth, dec_pep, peptide, dec_truth == dec_pep, aa_scores)
            # predictions.append( best_pred )
            # # end hacky way

        return predictions

    def on_train_epoch_end(self) -> None:
        """Log the training loss at the end of each epoch."""

    def on_validation_epoch_end(self) -> None:
        """Log the validation metrics at the end of each epoch."""
        for v in self.val_metrics.values():
            v.reset()

    def configure_optimizers(
        self,
    ) -> tuple[list[torch.optim.Optimizer], dict[str, Any]]:
        """
        Initialize the optimizer.

        This is used by pytorch-lightning when preparing the model for training.

        Returns
        -------
        Tuple[torch.optim.Optimizer, Dict[str, Any]]
            The initialized Adam optimizer and its learning rate scheduler.
        """
        optimizer = torch.optim.AdamW(self.parameters(), **self.opt_kwargs)
        # Apply learning rate scheduler per step.
        lr_scheduler = CosineWarmupScheduler(optimizer, self.warmup_iters, self.cosine_schedule_period_iters)
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


def _aa_pep_score(aa_scores: np.ndarray, *, fits_precursor_mz: bool) -> tuple[np.ndarray, np.floating[Any]]:
    """
    TODO: move to model.py
    Calculate amino acid and peptide-level confidence score from the raw amino
    acid scores.

    The peptide score is the mean of the raw amino acid scores. The amino acid
    scores are the mean of the raw amino acid scores and the peptide score.

    Parameters
    ----------
    aa_scores : np.ndarray
        Amino acid level confidence scores.
    fits_precursor_mz : bool
        Flag indicating whether the prediction fits the precursor m/z filter.

    Returns
    -------
    aa_scores : np.ndarray
        The amino acid scores.
    peptide_score : float
        The peptide score.
    """
    peptide_score = np.mean(aa_scores)
    aa_scores = (aa_scores + peptide_score) / 2
    if not fits_precursor_mz:
        peptide_score -= 1
    return aa_scores, peptide_score

def _peptide_score(aa_scores: np.ndarray, fits_precursor_mz: bool) -> float:
    """
    Calculate the peptide-level confidence score from the raw
    amino acid scores.

    The peptide score is the product of the raw amino acid scores.

    Parameters
    ----------
    aa_scores : np.ndarray
        Amino acid level confidence scores.
    fits_precursor_mz : bool
        Flag indicating whether the prediction fits the precursor m/z
        filter.

    Returns
    -------
    peptide_score : float
        The peptide score.
    """
    aa_scores = np.clip(aa_scores, np.finfo(np.float64).eps, 1)
    peptide_score = np.exp(np.sum(np.log(aa_scores)))
    if not fits_precursor_mz:
        peptide_score -= 1
    return peptide_score