"""Dataclasses for the de novo peptide sequencing model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pandas as pd
import torch
from transformers.utils.generic import ModelOutput

from alphanovo.tokenizers import Alphabet

# Constants for Winnow export
_DEFAULT_LOG_PROB = -10.0
_DEFAULT_CONFIDENCE = 0.0
_DEFAULT_PRECURSOR_CHARGE = 2
_DEFAULT_PRECURSOR_MZ = 0.0
_WINNOW_GROUP_NAME = "alphanovo"


@dataclass
class InferenceOutput(ModelOutput):
    """Container for batched inference results.

    Attributes
    ----------
    logits : torch.Tensor | None
        Autoregressive decoder logits with shape ``(batch, seq_len, vocab)`` when
        greedy decoding is used.
    conf : torch.Tensor | None
        Confidence or sequence score tensor. This is ``None`` when the decoding
        path does not emit scores (for example, when mocks only provide tokens or
        when a generation backend omits sequence probabilities).
    prediction : torch.Tensor | None
        Predicted token ids. Beam-search outputs keep the beam dimension
        (``batch, num_return_sequences, seq_len``).
    spec_idx : torch.Tensor | None
        Spectrum indices corresponding to each prediction.
    gen_config : dict[str, Any] | None
        Hugging Face generation configuration used for constrained decoding.
    gt_tokens : torch.Tensor | None
        Ground-truth token ids for supervised evaluation.
    precursors : torch.Tensor | None
        Precursor information (m/z, charge, mass) aligned with each spectrum.
    beam_margin : torch.Tensor | None
        Beam search margin: log_prob(top1) - log_prob(top2). Higher values indicate
        more confident predictions where the model strongly prefers the top choice.
        Shape ``(batch,)``. Only available when ``num_return_sequences >= 2``.
    beam_entropy : torch.Tensor | None
        Entropy of the beam search score distribution, measuring uncertainty across
        candidate sequences. Lower entropy indicates more confident predictions.
        Shape ``(batch,)``. Only available when ``num_return_sequences >= 2``.
    """

    logits: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    prediction: torch.Tensor | None = None
    spec_idx: torch.Tensor | None = None
    gen_config: dict[str, Any] | None = None
    gt_tokens: torch.Tensor | None = None
    precursors: torch.Tensor | None = None
    beam_margin: torch.Tensor | None = None
    beam_entropy: torch.Tensor | None = None

    def to_cpu(self) -> InferenceOutput:
        def _cpu(x: torch.Tensor | None) -> torch.Tensor | None:
            if x is None:
                return None
            if not isinstance(x, torch.Tensor):
                # Handle non-tensor types (e.g., OrderedDict from beam search)
                return None
            return x.detach().cpu()

        return InferenceOutput(
            logits=_cpu(self.logits),
            conf=_cpu(self.conf),
            prediction=_cpu(self.prediction),
            spec_idx=_cpu(self.spec_idx),
            gen_config=self.gen_config,
            gt_tokens=_cpu(self.gt_tokens),
            precursors=_cpu(self.precursors),
            beam_margin=_cpu(self.beam_margin),
            beam_entropy=_cpu(self.beam_entropy),
        )

    @staticmethod
    def _gather_attribute(outputs_cpu: list[InferenceOutput], attr: str) -> torch.Tensor | None:
        """Helper to gather and concatenate attributes (works for 1D, 2D, etc.)."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have '{attr}' while others don't; cannot concatenate.")
        return torch.cat(present, dim=0)

    @staticmethod
    def _gather_attribute_unequal_shape(
        outputs_cpu: list[InferenceOutput], alphabet: Alphabet, attr: str
    ) -> torch.Tensor | None:
        """Helper to gather and pad sequences with potentially unequal lengths."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have `{attr}` while others don't; cannot concatenate.")

        # Determine which dimension represents sequence length for the given attribute.
        # - For logits tensors of shape (B, L, V), the sequence dimension is -2 (dim=1).
        # - For token tensors (prediction, gt_tokens) of shape (..., L), the sequence
        #   dimension is the last dimension (-1).
        if attr == "logits":
            max_seq_len = max(tensor.size(-2) for tensor in present)
            padded_tensors = []
            for tensor in present:
                if tensor.dim() != 3:
                    raise ValueError(f"Expected 3D logits tensor, got {tensor.dim()}D for attr `{attr}`")
                padded, mask = alphabet.pad_to_length(tensor, max_seq_len, dim=1, return_mask=True)
                padded_tensors.append(padded.masked_fill(mask, 0.0))
        else:
            # Token-like tensors: pad along last dimension using alphabet utility.
            max_seq_len = max(tensor.size(-1) for tensor in present)
            padded_tensors = [alphabet.pad_to_length(tensor, max_seq_len) for tensor in present]

        # Concatenate along batch dimension (dim=0)
        return torch.cat(padded_tensors, dim=0)

    @staticmethod
    def concat(outputs: list[InferenceOutput] | None, alphabet: Alphabet) -> InferenceOutput:
        """Concatenate multiple InferenceOutput instances into a single instance.

        This method combines multiple InferenceOutput instances by concatenating
        their tensor attributes along the batch dimension. All outputs are first
        moved to CPU before concatenation. Sequences with unequal lengths (e.g.,
        predictions, ground truth tokens) are padded to the maximum length using
        the provided alphabet.

        Parameters
        ----------
        outputs : list[InferenceOutput] | None
            List of InferenceOutput instances to concatenate. Must not be None
            or empty.
        alphabet : Alphabet
            Alphabet instance used for padding sequences with unequal lengths.

        Returns
        -------
        InferenceOutput
            A new InferenceOutput instance containing concatenated tensors from
            all input outputs.

        Raises
        ------
        ValueError
            If outputs is None or empty, if gen_config configs differ
            between outputs, or if confidence tensors have inconsistent shapes.

        Notes
        -----
        - All outputs are moved to CPU before concatenation.
        - Prediction tensors are padded to the maximum sequence length if they
          have unequal shapes (3D tensors).
        - Ground truth tokens are always padded to the maximum length.
        - Confidence tensors must have consistent shapes (except batch dimension).
        - The generate_prediction config is merged, and all outputs must have
          the same config if present.
        """
        if outputs is None or len(outputs) == 0:
            raise ValueError("No InferenceOutput instances to concatenate.")

        outputs_cpu = [o.to_cpu() for o in outputs]

        configs = [o.gen_config for o in outputs_cpu if o.gen_config is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        prediction = InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "prediction")

        # Handle confidence scores: can be 1D (greedy) or 2D (beam search)
        # Validate all conf tensors have same shape (except batch dimension)
        conf_vals = [o.conf for o in outputs_cpu if o.conf is not None]
        if len(conf_vals) > 0:
            conf_shapes = [tuple(v.shape[1:]) for v in conf_vals]
            if len(set(conf_shapes)) > 1:
                raise ValueError(
                    f"Confidence tensors have inconsistent shapes: {[v.shape for v in conf_vals]}. "
                    "All confidence tensors must have the same shape except for batch dimension."
                )
            conf = InferenceOutput._gather_attribute(outputs_cpu, "conf")
        else:
            conf = None
        return InferenceOutput(
            logits=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "logits"),
            conf=conf,
            prediction=prediction,
            spec_idx=InferenceOutput._gather_attribute(outputs_cpu, "spec_idx"),
            gen_config=merged_config,
            gt_tokens=InferenceOutput._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=InferenceOutput._gather_attribute(outputs_cpu, "precursors"),
            beam_margin=InferenceOutput._gather_attribute(outputs_cpu, "beam_margin"),
            beam_entropy=InferenceOutput._gather_attribute(outputs_cpu, "beam_entropy"),
        )

    def to_df(self) -> pd.DataFrame:
        """Convert inference outputs to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - truth: Ground truth tokens (if available)
            - prec_charge: Precursor charge
            - prec_mz: Precursor m/z
            - peptide_prediction: Predicted peptide tokens
            - conf: Confidence scores (1D for greedy, 2D for beam search)
            - spec_idx: Spectrum indices
            - beam_margin: Beam search margin (if available)
            - beam_entropy: Beam search entropy (if available)

        Notes
        -----
        Expects `prediction` to be available. Fields with None values will
        be represented as None in the DataFrame columns.
        """
        data = {
            "truth": self.gt_tokens.tolist() if self.gt_tokens is not None else None,
            "prec_charge": self.precursors[:, 1].tolist() if self.precursors is not None else None,
            "prec_mz": self.precursors[:, 2].tolist() if self.precursors is not None else None,
            "peptide_prediction": self.prediction.tolist() if self.prediction is not None else None,
            "conf": self.conf.tolist() if self.conf is not None else None,
            "spec_idx": self.spec_idx.tolist() if self.spec_idx is not None else None,
            "beam_margin": self.beam_margin.tolist() if self.beam_margin is not None else None,
            "beam_entropy": self.beam_entropy.tolist() if self.beam_entropy is not None else None,
        }

        # Find length from first non-None value, or use empty list if all None
        length = next((len(v) for v in data.values() if v is not None), 0)
        data = {k: v if v is not None else ([None] * length if length > 0 else []) for k, v in data.items()}

        return pd.DataFrame(data) if length > 0 else pd.DataFrame(columns=data.keys())

    @staticmethod
    def _conf_to_log_prob(conf: float) -> float:
        """Convert confidence score to log probability.

        Parameters
        ----------
        conf : float
            Confidence score (probability in [0, 1]).

        Returns
        -------
        float
            Log probability, or default value if confidence is non-positive.
        """
        return math.log(conf) if conf > 0 else _DEFAULT_LOG_PROB

    def _get_spectrum_id(self, idx: int, spectrum_id_mapping: dict[int, str] | None) -> str:
        """Get spectrum identifier for a given batch index.

        Parameters
        ----------
        idx : int
            Batch index.
        spectrum_id_mapping : dict[int, str] | None
            Optional mapping from spec_idx to spectrum_id string.

        Returns
        -------
        str
            Spectrum identifier string.
        """
        spec_idx = int(self.spec_idx[idx].item()) if self.spec_idx is not None else idx
        if spectrum_id_mapping and spec_idx in spectrum_id_mapping:
            return spectrum_id_mapping[spec_idx]
        return f"spectrum:{spec_idx}"

    def _get_precursor_info(self, idx: int) -> tuple[float, int]:
        """Get precursor m/z and charge for a given batch index.

        Parameters
        ----------
        idx : int
            Batch index.

        Returns
        -------
        tuple[float, int]
            Tuple of (precursor_mz, precursor_charge).
        """
        if self.precursors is not None:
            return (
                float(self.precursors[idx, 2].item()),
                int(self.precursors[idx, 1].item()),
            )
        return _DEFAULT_PRECURSOR_MZ, _DEFAULT_PRECURSOR_CHARGE

    def _build_beam_columns(
        self,
        predictions: torch.Tensor,
        confs: torch.Tensor | None,
        alphabet: Alphabet,
    ) -> dict[str, Any]:
        """Build beam-related columns for a single spectrum.

        Parameters
        ----------
        predictions : torch.Tensor
            Predictions tensor of shape (num_beams, seq_len).
        confs : torch.Tensor | None
            Confidence scores of shape (num_beams,), or None.
        alphabet : Alphabet
            Alphabet for decoding tokens.

        Returns
        -------
        dict[str, Any]
            Dictionary containing top prediction columns and per-beam columns.
        """
        row: dict[str, Any] = {}
        num_beams = predictions.shape[0]

        # Top prediction (beam 0)
        top_seq = alphabet.decode(predictions[0], remove_special_tokens=True, remove_modifications=True)
        top_conf = float(confs[0].item()) if confs is not None else _DEFAULT_CONFIDENCE
        top_log_prob = self._conf_to_log_prob(top_conf)

        row["preds"] = top_seq
        row["confidence"] = top_conf
        row["log_probs"] = top_log_prob

        # InstaNovo compatibility columns
        row["instanovo_predictions"] = str(list(top_seq))
        row["instanovo_prediction_log_probability"] = top_log_prob
        row["preds_tokenised"] = ", ".join(list(top_seq))

        # Per-beam columns (1-indexed for Winnow compatibility)
        for beam_idx in range(num_beams):
            beam_seq = alphabet.decode(
                predictions[beam_idx],
                remove_special_tokens=True,
                remove_modifications=True,
            )
            beam_conf = float(confs[beam_idx].item()) if confs is not None else _DEFAULT_CONFIDENCE
            beam_log_prob = self._conf_to_log_prob(beam_conf)

            col_suffix = beam_idx + 1
            row[f"preds_beam_{col_suffix}"] = beam_seq
            row[f"log_probs_beam_{col_suffix}"] = beam_log_prob
            row[f"token_log_probs_beam_{col_suffix}"] = ""

        return row

    def to_winnow_df(
        self,
        alphabet: Alphabet,
        spectrum_id_mapping: dict[int, str] | None = None,
    ) -> pd.DataFrame:
        """Convert inference outputs to Winnow-compatible format.

        This method exports beam search results in the format expected by
        Winnow's InstaNovoDatasetLoader, with separate columns for each
        beam candidate.

        Parameters
        ----------
        alphabet : Alphabet
            Alphabet instance for decoding token IDs to sequences.
        spectrum_id_mapping : dict[int, str], optional
            Mapping from spec_idx to spectrum_id string (format: "source_file:scan").
            If None, spectrum_id will be generated as "spectrum:{spec_idx}".

        Returns
        -------
        pd.DataFrame
            DataFrame with Winnow-compatible columns:
            - spectrum_id: Spectrum identifier string
            - prediction_id: Unique prediction ID
            - preds: Top predicted sequence (string)
            - log_probs: Log probability of top prediction
            - confidence: Confidence score (exp of log_probs)
            - preds_beam_1, preds_beam_2, ...: Beam search candidates
            - log_probs_beam_1, log_probs_beam_2, ...: Log probabilities
            - precursor_mz, precursor_charge: Precursor information
            - group: Data source identifier ("alphanovo")

        Notes
        -----
        Requires `prediction` to be available. When beam search was used,
        prediction has shape (batch, num_beams, seq_len) and conf has
        shape (batch, num_beams).
        """
        if self.prediction is None:
            raise ValueError("prediction is required for Winnow export")

        batch_size = self.prediction.shape[0]
        is_beam_search = self.prediction.dim() == 3

        rows = []
        for i in range(batch_size):
            # Extract predictions/confs with consistent shape (num_beams, seq_len)
            if is_beam_search:
                predictions_i = self.prediction[i]
                confs_i = self.conf[i] if self.conf is not None else None
            else:
                predictions_i = self.prediction[i].unsqueeze(0)
                confs_i = self.conf[i].unsqueeze(0) if self.conf is not None else None

            precursor_mz, precursor_charge = self._get_precursor_info(i)

            beam_columns = self._build_beam_columns(predictions_i, confs_i, alphabet)

            # Compute delta mass in ppm from predicted vs observed m/z
            theoretical_mz = alphabet.get_sequence_mass(predictions_i[0], precursor_charge)
            if theoretical_mz > 0:
                delta_mass_ppm = (precursor_mz - theoretical_mz) / theoretical_mz * 1e6
            else:
                delta_mass_ppm = float("nan")

            row: dict[str, Any] = {
                "spectrum_id": self._get_spectrum_id(i, spectrum_id_mapping),
                "prediction_id": i,
                "precursor_mz": precursor_mz,
                "precursor_charge": precursor_charge,
                **beam_columns,
                "group": _WINNOW_GROUP_NAME,
                "delta_mass_ppm": delta_mass_ppm,
            }

            # Optional beam features
            if self.beam_margin is not None:
                row["margin"] = float(self.beam_margin[i].item())
            if self.beam_entropy is not None:
                row["entropy"] = float(self.beam_entropy[i].item())

            rows.append(row)

        return pd.DataFrame(rows)
