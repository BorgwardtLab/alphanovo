"""A de novo peptide sequencing model."""

import collections
import heapq
from typing import Any, Dict, Iterable, List, Optional, Tuple

import einops
import lightning.pytorch as pl
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from alphapeptseq.model.evaluate import get_metrics
from alphapeptseq.model.schedulers import CosineWarmupScheduler
from alphapeptseq.model.transformers import PeptideDecoder, SpectrumEncoder
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet, tokens


class Casanovo(pl.LightningModule):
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

    def __init__(
        self,
        dim_model: int = 512,
        n_head: int = 8,
        dim_feedforward: int = 1024,
        n_layers: int = 9,
        activation: str = "gelu",
        norm_first: bool = True,
        dropout: float = 0.0,
        dim_intensity: Optional[int] = None,
        max_length: int = 100,
        max_charge: int = 5,
        precursor_mass_tol: float = 50,
        isotope_error_range: Tuple[int, int] = (0, 1),
        min_peptide_len: int = 6,
        n_beams: int = 1,
        top_match: int = 1,
        train_label_smoothing: float = 0.01,
        warmup_iters: int = 100_000,
        cosine_schedule_period_iters: int = 600_000,
        reverse: bool = False,
        **kwargs: Dict,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.alphabet = Alphabet(tokens, reverse=reverse)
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
        self.train_loss = torch.nn.CrossEntropyLoss(
            ignore_index=0, label_smoothing=train_label_smoothing
        )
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

        self.aa_neg_mass = [None] + [
            aa
            for aa, mass in self.peptide_mass_calculator.masses.items()
            if mass < 0
        ]

        # Precompute N-terminal residue indices
        self.n_term = torch.tensor(
            [
                self.alphabet.tok_to_idx[aa]
                for aa in self.peptide_mass_calculator.masses
                if "@Any_N-term" in aa
            ],
            device=self.device,
            dtype=torch.long,
        )

        self.val_metrics = get_metrics("val", self.alphabet)
        self.test_metrics = get_metrics("test", self.alphabet)

    def forward(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        as_tokens: bool = False,
        return_logits: bool = False,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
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
        return self.beam_search_decode(
            spectra.to(self.encoder.device),
            precursors.to(self.decoder.device),
            as_tokens=as_tokens,
            return_logits=return_logits,
        )

    def beam_search_decode(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        as_tokens: bool = False,
        return_logits: bool = False,
    ) -> List[List[Tuple[float, np.ndarray, str]]]:
        """
        Beam search decoding of the spectrum predictions.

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

        Returns
        -------
        pred_peptides : List[List[Tuple[float, np.ndarray, str]]]
            For each spectrum, a list with the top peptide prediction(s). A
            peptide predictions consists of a tuple with the peptide score,
            the amino acid scores, and the predicted peptide sequence.
        """
        memories, mem_masks = self.encoder(spectra)

        # Sizes.
        batch = spectra.shape[0]  # B
        length = self.max_length + 1  # L
        vocab = self.alphabet.vocab_size  # V
        beam = self.n_beams  # S

        # Initialize scores and tokens.
        scores = torch.full(
            size=(batch, length, vocab, beam), fill_value=torch.nan
        )
        scores = scores.type_as(spectra)
        tokens = torch.zeros(batch, length, beam, dtype=torch.int64)
        tokens = tokens.to(self.encoder.device)

        # Create cache for decoded beams.
        pred_cache = collections.OrderedDict((i, []) for i in range(batch))

        # Get the first prediction.
        pred, _ = self.decoder(None, precursors, memories, mem_masks)
        tokens[:, 0, :] = torch.topk(pred[:, 0, :], beam, dim=1)[1]
        scores[:, :1, :, :] = einops.repeat(pred, "B L V -> B L V S", S=beam)

        # Make all tensors the right shape for decoding.
        precursors = einops.repeat(precursors, "B L -> (B S) L", S=beam)
        mem_masks = einops.repeat(mem_masks, "B L -> (B S) L", S=beam)
        memories = einops.repeat(memories, "B L V -> (B S) L V", S=beam)
        tokens = einops.rearrange(tokens, "B L S -> (B S) L")
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")

        # The main decoding loop.
        for step in range(0, self.max_length):
            # Terminate beams exceeding the precursor m/z tolerance and track
            # all finished beams (either terminated or stop token predicted).
            (
                finished_beams,
                beam_fits_precursor,
                discarded_beams,
            ) = self._finish_beams(tokens, precursors, step)
            # Cache peptide predictions from the finished beams (but not the
            # discarded beams).
            self._cache_finished_beams(
                tokens,
                scores,
                step,
                finished_beams & ~discarded_beams,
                beam_fits_precursor,
                pred_cache,
                cache_logits=return_logits,
            )

            # Stop decoding when all current beams have been finished.
            # Continue with beams that have not been finished and not discarded.
            finished_beams |= discarded_beams
            if finished_beams.all():
                break
            # Update the scores.
            scores[~finished_beams, : step + 2, :], _ = self.decoder(
                tokens[~finished_beams, : step + 1],
                precursors[~finished_beams, :],
                memories[~finished_beams, :, :],
                mem_masks[~finished_beams, :],
            )
            # Find the top-k beams with the highest scores and continue decoding
            # those.
            tokens, scores = self._get_topk_beams(
                tokens, scores, finished_beams, batch, step + 1
            )

        # Return the peptide with the highest confidence score, within the
        # precursor m/z tolerance if possible.
        return list(self._get_top_peptide(pred_cache, as_tokens))

    def _finish_beams(
        self,
        tokens: torch.Tensor,
        precursors: torch.Tensor,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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
            final_pos = torch.full(
                (n_beams,), step, device=device, dtype=torch.long
            )
            final_pos[ends_stop_token] = step - 1

            # Check for multiple N-terminal modifications
            multiple_mods = torch.isin(
                tokens[torch.arange(n_beams), final_pos], self.n_term
            ) & torch.isin(
                tokens[torch.arange(n_beams), final_pos - 1], self.n_term
            )

            # Check for internal N-terminal modifications
            mask = (final_pos - 1).unsqueeze(1) >= torch.arange(
                tokens.shape[1], device=device
            )
            internal_mods = torch.isin(
                torch.where(mask, tokens, torch.tensor(0, device=device)),
                self.n_term,
            ).any(dim=1)

            # Discard beams with invalid N-terminal modifications
            discarded_beams |= multiple_mods | internal_mods

        # Adjust peptide lengths
        peptide_lengths = torch.full(
            (n_beams,), step + 1, dtype=torch.long, device=device
        )
        peptide_lengths[ends_stop_token] -= 1

        # Discard beams that are too short
        short_finished_beams = finished_beams & (
            peptide_lengths < self.min_peptide_len
        )
        discarded_beams |= short_finished_beams

        # Calculate masses for all beams
        precursor_charges = precursors[:, 1]
        precursor_mzs = precursors[:, 2]
        calc_mzs = self.decoder.alphabet.calc_mass_batch_from_tokens(
            tokens[:, : step + 1], precursor_charges
        )

        # Compute mass errors
        matches_precursor_mz = torch.zeros(
            n_beams, dtype=torch.bool, device=device
        )
        exceeds_precursor_mz = torch.zeros(
            n_beams, dtype=torch.bool, device=device
        )
        min_mass_correction = sum(
            self.decoder.alphabet.masses[aa] for aa in self.aa_neg_mass[1:]
        )

        for isotope in range(
            self.isotope_error_range[0], self.isotope_error_range[1] + 1
        ):
            delta_mass_ppm = (
                (
                    calc_mzs
                    - (precursor_mzs - isotope * 1.00335 / precursor_charges)
                )
                / precursor_mzs
            ) * 1e6
            matches_precursor_mz |= (
                delta_mass_ppm.abs() < self.precursor_mass_tol
            )

            min_calc_mzs = calc_mzs + min_mass_correction / precursor_charges
            delta_mass_ppm_min = (
                (
                    min_calc_mzs
                    - (precursor_mzs - isotope * 1.00335 / precursor_charges)
                )
                / precursor_mzs
            ) * 1e6
            exceeds_precursor_mz |= ~finished_beams & (
                delta_mass_ppm_min > self.precursor_mass_tol
            )

        # Update beam status
        beam_fits_precursor = torch.zeros(
            n_beams, dtype=torch.bool, device=device
        )
        beam_fits_precursor[finished_beams] = matches_precursor_mz[
            finished_beams
        ]
        finished_beams |= exceeds_precursor_mz

        return finished_beams, beam_fits_precursor, discarded_beams

    def _cache_finished_beams(
        self,
        tokens: torch.Tensor,
        scores: torch.Tensor,
        step: int,
        beams_to_cache: torch.Tensor,
        beam_fits_precursor: torch.Tensor,
        pred_cache: Dict[
            int, List[Tuple[float, float, np.ndarray, torch.Tensor]]
        ],
        cache_logits: bool = False,
    ):
        """
        Cache terminated beams.

        Parameters
        ----------
        tokens : torch.Tensor of shape (n_spectra * n_beams, max_length)
            Predicted amino acid tokens for all beams and all spectra.
        scores : torch.Tensor of shape
         (n_spectra *  n_beams, max_length, n_amino_acids)
            Scores for the predicted amino acid tokens for all beams and all
            spectra.
        step : int
            Index of the current decoding step.
        beams_to_cache : torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating whether the current beams are ready for
            caching.
        beam_fits_precursor: torch.Tensor of shape (n_spectra * n_beams)
            Boolean tensor indicating whether the beams are within the
            precursor m/z tolerance.
        pred_cache : Dict[
                int, List[Tuple[float, float, np.ndarray, torch.Tensor]]
        ]
            Priority queue with finished beams for each spectrum, ordered by
            peptide score. For each finished beam, a tuple with the (negated)
            peptide score, a random tie-breaking float, the amino acid-level
            scores, and the predicted tokens is stored.
        cache_logits : bool
            If True, cache the logits for each position in the peptide sequence.
        """
        for i in range(len(beams_to_cache)):
            if not beams_to_cache[i]:
                continue
            # Find the starting index of the spectrum.
            spec_idx = i // self.n_beams
            # FIXME: The next 3 lines are very similar as what's done in
            #  _finish_beams. Avoid code duplication?
            pred_tokens = tokens[i][: step + 1]
            # Omit the stop token from the peptide sequence (if predicted).
            has_stop_token = pred_tokens[-1] == self.stop_token
            # pred_peptide = pred_tokens[:-1] if has_stop_token else pred_tokens
            # ! To ensure we have a stop token.
            pred_peptide = pred_tokens if has_stop_token else pred_tokens
            # Don't cache this peptide if it was already predicted previously.
            if any(
                torch.equal(pred_cached[-1], pred_peptide)
                for pred_cached in pred_cache[spec_idx]
            ):
                # TODO: Add duplicate predictions with their highest score.
                continue
            smx = self.softmax(scores[i : i + 1, : step + 1, :])
            aa_scores = smx[0, range(len(pred_tokens)), pred_tokens].tolist()
            # Add an explicit score 0 for the missing stop token in case this
            # was not predicted (i.e. early stopping).
            if not has_stop_token:
                aa_scores.append(0)
            aa_scores = np.asarray(aa_scores)
            # Calculate the updated amino acid-level and the peptide scores.
            aa_scores, peptide_score = _aa_pep_score(
                aa_scores, beam_fits_precursor[i]
            )
            # Omit the stop token from the amino acid-level scores.
            aa_scores = aa_scores[:-1]
            if cache_logits:
                raw_logits = scores[i, : step + 1, :].clone()
                print("Caching logits for beam i:", i, "with shape:", raw_logits.shape)
            else:
                print("Not caching logits for beam i:", i)
                raw_logits = torch.Tensor()
            # Add the prediction to the cache (minimum priority queue, maximum
            # the number of beams elements).
            if len(pred_cache[spec_idx]) < self.n_beams:
                heapadd = heapq.heappush
            else:
                heapadd = heapq.heappushpop
            heapadd(
                pred_cache[spec_idx],
                (
                    peptide_score,
                    np.random.random_sample(),
                    aa_scores,
                    torch.clone(pred_peptide),
                    raw_logits,
                ),
            )

    def _get_topk_beams(
        self,
        tokens: torch.Tensor,
        scores: torch.Tensor,
        finished_beams: torch.Tensor,
        batch: int,
        step: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        beam = self.n_beams  # S
        vocab = self.alphabet.vocab_size  # V

        # Reshape to group by spectrum (B for "batch").
        tokens = einops.rearrange(tokens, "(B S) L -> B L S", S=beam)
        scores = einops.rearrange(scores, "(B S) L V -> B L V S", S=beam)

        # Get the previous tokens and scores.
        prev_tokens = einops.repeat(
            tokens[:, :step, :], "B L S -> B L V S", V=vocab
        )
        prev_scores = torch.gather(
            scores[:, :step, :, :], dim=2, index=prev_tokens
        )
        prev_scores = einops.repeat(
            prev_scores[:, :, 0, :], "B L S -> B L (V S)", V=vocab
        )

        # Get the scores for all possible beams at this step.
        step_scores = torch.zeros(batch, step + 1, beam * vocab).type_as(scores)
        step_scores[:, :step, :] = prev_scores
        step_scores[:, step, :] = einops.rearrange(
            scores[:, step, :, :], "B V S -> B (V S)"
        )

        # Mask out the scores of finished beams.
        active_mask = (
            (~finished_beams.view(batch, beam, 1))
            .repeat(1, 1, vocab)
            .view(batch, beam * vocab)
        )
        step_scores_mean = step_scores.mean(dim=1)
        step_scores_mean[~active_mask] = float("-inf")

        # Find the top K decodings.
        _, top_idx = torch.topk(step_scores_mean, beam, dim=1)

        # Extract beam and vocab indices
        s_idx = top_idx // vocab
        v_idx = top_idx % vocab

        # Gather tokens and scores for the top beams
        tokens = tokens.gather(
            2, s_idx.unsqueeze(1).expand(-1, tokens.size(1), -1)
        )
        tokens[:, step, :] = v_idx

        scores = scores.gather(
            3,
            s_idx.unsqueeze(1)
            .unsqueeze(2)
            .expand(-1, scores.size(1), scores.size(2), -1),
        )

        tokens = einops.rearrange(tokens, "B L S -> (B S) L")
        scores = einops.rearrange(scores, "B L V S -> (B S) L V")

        return tokens, scores

    def _get_top_peptide(
        self,
        pred_cache: Dict[
            int, List[Tuple[float, float, np.ndarray, torch.Tensor]]
        ],
        as_tokens: bool = False,
    ) -> Iterable[List[Tuple[float, np.ndarray, str]]]:
        """
        Return the peptide with the highest confidence score for each spectrum.

        Parameters
        ----------
        pred_cache : Dict[
                int, List[Tuple[float, float, np.ndarray, torch.Tensor]]
        ]
            Priority queue with finished beams for each spectrum, ordered by
            peptide score. For each finished beam, a tuple with the peptide
            score, a random tie-breaking float, the amino acid-level scores,
            and the predicted tokens is stored.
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
                    (0.0, np.zeros(self.alphabet.vocab_size), torch.tensor([0]), torch.Tensor())
                ]
                continue

            top_peptides = heapq.nlargest(self.top_match, peptides)
            yield [
                (
                    pep_score,
                    aa_scores,
                    pred_tokens
                    if as_tokens
                    else "".join(self.decoder.detokenize(pred_tokens)),
                    raw_logits
                )
                for pep_score, _, aa_scores, pred_tokens, raw_logits in top_peptides
            ]

    def _log_valid_metrics(self, peptides_pred, peptide_truth):
        """
        TODO: move to model.py
        """
        device = self.decoder.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.val_metrics.items():
            m = m.to(device)
            m.update(peptides_pred.cpu(), peptide_truth.cpu())
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _log_test_metrics(self, peptides_pred, peptide_truth):
        """
        TODO: move to model.py
        """
        device = self.decoder.device

        if peptide_truth.shape[0] != len(peptides_pred):
            raise ValueError(
                f"Mismatch between true ({peptide_truth.shape[0]}) and "
                f"predicted ({len(peptides_pred)}) peptide counts"
            )

        peptide_truth_list = [seq for seq in peptide_truth]

        peptide_truth = pad_sequence(
            peptide_truth_list, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        peptides_pred = pad_sequence(
            peptides_pred, batch_first=True, padding_value=self.padding_idx
        ).to(device)

        max_len = max(peptide_truth.shape[1], peptides_pred.shape[1])
        if peptide_truth.shape[1] < max_len:
            peptide_truth = F.pad(
                peptide_truth,
                (0, max_len - peptide_truth.shape[1]),
                value=self.padding_idx,
            )

        if peptides_pred.shape[1] < max_len:
            peptides_pred = F.pad(
                peptides_pred,
                (0, max_len - peptides_pred.shape[1]),
                value=self.padding_idx,
            )

        for k, m in self.test_metrics.items():
            m.update(peptides_pred.cpu(), peptide_truth.cpu())
            step_value = m.compute()
            self.log(
                k,
                step_value,
                on_step=True,
                on_epoch=True,
                sync_dist=True,
                prog_bar=False,
            )

    def _post_process_training_predictions(self, pred, truth):
        """Convert raw model predictions to token indices and handle
        end-of-sequence padding.

        Takes raw model logits, converts them to token indices using argmax, and
        adds padding tokens after any end-of-sequence (EOS) tokens. If no EOS
        token is found, pads after the full sequence length. For reverse mode,
        flips both predictions and truth tensors.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            The input batch containing MS/MS spectra and metadata.
        pred : torch.Tensor
            Raw model predictions tensor (logits).
        truth : torch.Tensor
            Ground truth tensor.

        Returns
        -------
        pred_tokens_modified : torch.Tensor
            Token indices with padding after EOS tokens or sequence end.
        truth : torch.Tensor
            Ground truth tensor, reversed if decoder is in reverse mode.
        """
        # TODO: move this to a separate method
        batch_size = truth.shape[0]
        # # fmt: off
        # from IPython import embed; embed(); exit()
        # # fmt: on
        pred_tokens = torch.argmax(
            pred.reshape(batch_size, -1, self.alphabet.vocab_size), dim=-1
        )

        if self.decoder.reverse:
            pred_tokens = pred_tokens.flip(dims=[1])
            truth = truth.flip(dims=[1])

        eos_positions = (
            pred_tokens == self.stop_token
        )  # Shape: (batch_size, sequence_length)

        eos_found = eos_positions.any(dim=1)  # Shape: (batch_size,)

        sequence_length = pred_tokens.size(1)
        eos_indices = torch.where(
            eos_found,
            eos_positions.float().argmax(dim=1),
            torch.full_like(eos_found, sequence_length),
        )  # Shape: (batch_size,)

        indices = (
            torch.arange(sequence_length)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .to(pred_tokens.device)
        )
        mask = indices > eos_indices.unsqueeze(
            1
        )  # Shape: (batch_size, sequence_length)

        pred_tokens_modified = pred_tokens.clone()
        pred_tokens_modified[mask] = self.padding_idx
        return pred_tokens_modified, truth

    def _forward_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        sequences: List[str],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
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
        pred, truth = self.decoder(
            sequences, precursors, *self.encoder(spectra)
        )
        return pred[:, :-1, :].reshape(-1, self.alphabet.vocab_size), truth

    def inference_step(
        self,
        spectra: torch.Tensor,
        precursors: torch.Tensor,
        return_logits: bool = False,
        *args,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Common inference step."""
        # TODO: remove this loop and make the predictions a bit more transparent.
        predictions = []
        for (
            precursor_charge,
            precursor_mz,
            spectrum_i,
            spectrum_preds,
        ) in zip(
            precursors[:, 1].cpu().detach().numpy(),
            precursors[:, 2].cpu().detach().numpy(),
            spectra,
            # TODO: handle as_tokens=False to get logits and calculate loss accurately.
            self.forward(spectra, precursors, as_tokens=True, return_logits=return_logits),
        ):
            for peptide_score, aa_scores, peptide, raw_logits in spectrum_preds:
                print(raw_logits.shape)
                predictions.append(
                    (
                        spectrum_i,
                        precursor_charge,
                        precursor_mz,
                        peptide,
                        peptide_score,
                        aa_scores,
                        raw_logits
                    )
                )
        return predictions

    def _post_process_inference_predictions(self, predictions, truth):
        pred = [p[3] for p in predictions]
        # Pad predictions to longest sequence
        max_len = max(len(p) for p in pred)
        pred = [
            torch.nn.functional.pad(
                p, (0, max_len - len(p)), value=self.padding_idx
            )
            if isinstance(p, torch.Tensor)
            else torch.nn.functional.pad(
                torch.tensor(p, device=self.device),
                (0, max_len - len(p)),
                value=self.padding_idx,
            )
            for p in pred
        ]

        truth = truth.cpu()
        pred = [p.cpu() for p in pred]
        pred = torch.stack(pred)

        max_len = max(pred.shape[-1], truth.shape[-1])

        pred = F.pad(
            pred, (0, max_len - pred.shape[-1]), value=self.padding_idx
        )
        truth = F.pad(
            truth, (0, max_len - truth.shape[-1]), value=self.padding_idx
        )

        return pred, truth

    def training_step(
        self,
        batch: Tuple[torch.Tensor, torch.Tensor, List[str]],
        *args,
    ) -> torch.Tensor:
        """
        A single training step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences as torch Tensors.

        Returns
        -------
        torch.Tensor
            The loss of the training step.
        """
        pred, truth = self._forward_step(*batch)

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
    def validation_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, List[str]], *args
    ) -> torch.Tensor:
        """
        A single validation step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, List[str]]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            peptide sequences.

        Returns
        -------
        torch.Tensor
            The loss of the validation step.
        """
        spectra, precursors, truth = batch
        pred = self.inference_step(spectra, precursors, return_logits=True)

        pred, truth = self._post_process_training_predictions(pred, truth)

        # ! This is not an accurate loss calculation atm!
        pred_one_hot = F.one_hot(
            pred, num_classes=self.alphabet.vocab_size
        ).float()

        self._log_valid_metrics(pred_one_hot, truth)
        # ! This is not an accurate loss calculation atm!
        valid_loss = self.valid_loss(
            einops.rearrange(pred_one_hot, "b s v -> (b s) v"),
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

        return valid_loss

    def test_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> torch.Tensor:
        spectra, precursors, truth = batch
        pred = self.inference_step(spectra, precursors)
        pred, truth = self._post_process_inference_predictions(pred, truth)

        # TODO, remove this in the future and calculate the loss from the logits.
        # ! This is not an accurate loss calculation atm!
        pred_one_hot = F.one_hot(
            pred, num_classes=self.alphabet.vocab_size
        ).float()
        # ! This is not an accurate loss calculation atm!
        loss = self.test_loss(
            einops.rearrange(pred_one_hot, "b s v -> (b s) v"),
            einops.rearrange(truth, "b s -> (b s)"),
        )
        self.log(
            "test_loss",
            loss.detach(),
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        self._log_test_metrics(pred, truth)
        return loss

    def on_test_epoch_end(self) -> None:
        """
        Log the test metrics at the end of each epoch.
        """
        for k, v in self.test_metrics.items():
            v.reset()

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], *args
    ) -> List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]:
        """
        A single prediction step.

        Parameters
        ----------
        batch : Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            A batch of (i) MS/MS spectra, (ii) precursor information, (iii)
            spectrum identifiers as torch Tensors.

        Returns
        -------
        predictions: List[Tuple[np.ndarray, float, float, str, float, np.ndarray]]
            Model predictions for the given batch of spectra containing spectrum
            ids, precursor information, peptide sequences as well as peptide
            and amino acid-level confidence scores.
        """
        predictions = []
        for (
            precursor_charge,
            precursor_mz,
            spectrum_i,
            spectrum_preds,
        ) in zip(
            batch[1][:, 1].cpu().detach().numpy(),
            batch[1][:, 2].cpu().detach().numpy(),
            batch[2],
            self.forward(batch[0], batch[1]),
        ):
            for peptide_score, aa_scores, peptide in spectrum_preds:
                predictions.append(
                    (
                        spectrum_i,
                        precursor_charge,
                        precursor_mz,
                        peptide,
                        peptide_score,
                        aa_scores,
                    )
                )

        return predictions

    def on_train_epoch_end(self) -> None:
        """
        Log the training loss at the end of each epoch.
        """
        pass

    def on_validation_epoch_end(self) -> None:
        """
        Log the validation metrics at the end of each epoch.
        """
        for k, v in self.val_metrics.items():
            v.reset()

    def on_predict_batch_end(
        self,
        outputs: List[Tuple[np.ndarray, List[str], torch.Tensor]],
        *args,
    ) -> None:
        """
        Write the predicted peptide sequences and amino acid scores to the
        output file.
        """
        # Triply nested lists: results -> batch -> step -> spectrum.
        for (
            spectrum_i,
            charge,
            precursor_mz,
            peptide,
            peptide_score,
            aa_scores,
        ) in outputs:
            if len(peptide) == 0:
                continue

    def configure_optimizers(
        self,
    ) -> Tuple[torch.optim.Optimizer, Dict[str, Any]]:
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
        lr_scheduler = CosineWarmupScheduler(
            optimizer, self.warmup_iters, self.cosine_schedule_period_iters
        )
        return [optimizer], {"scheduler": lr_scheduler, "interval": "step"}


def _aa_pep_score(
    aa_scores: np.ndarray, fits_precursor_mz: bool
) -> Tuple[np.ndarray, float]:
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
