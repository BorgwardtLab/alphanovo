"""Dataclasses for the de novo peptide sequencing model."""

import math
from dataclasses import dataclass, fields
from typing import Any, Self

import pandas as pd
import torch
from transformers.utils.generic import ModelOutput

from alphanovo.tokenizers import DECODER_DIRECTIONS, Alphabet, DecodeDirection, validate_decode_direction
from alphanovo.utils.window_metadata import ISOLATION_WINDOW_COLUMNS


@dataclass
class InferenceOutput(ModelOutput):
    """Container for batched inference results.

    Attributes
    ----------
    logits : torch.Tensor | None
        Autoregressive decoder logits with shape ``(batch, seq_len, vocab)`` when
        greedy decoding is used. Logits remain aligned to checkpoint model order.
    conf : torch.Tensor | None
        Confidence or sequence score tensor. This is ``None`` when the decoding
        path does not emit scores (for example, when mocks only provide tokens or
        when a generation backend omits sequence probabilities).
    prediction : torch.Tensor | None
        Predicted token ids in canonical N-to-C order. Beam-search outputs keep the beam dimension
        (``batch, num_return_sequences, seq_len``).
    spec_idx : torch.Tensor | None
        Spectrum indices corresponding to each prediction.
    gen_config : dict[str, Any] | None
        Hugging Face generation configuration used for constrained decoding.
    gt_tokens : torch.Tensor | None
        Ground-truth token ids in canonical N-to-C order for supervised evaluation.
    precursors : torch.Tensor | None
        Precursor information (neutral mass, charge, m/z) aligned with each spectrum.
    isolation_windows : torch.Tensor | None
        Optional per-spectrum isolation windows with columns
        ``[target_mz, lower_offset, upper_offset]``.
    logits_decode_direction : DecodeDirection | None
        Checkpoint coordinate system for ``logits``. Required exactly when
        ``logits`` is present. Predictions and ground truth are always N-to-C.
    chosen_direction : torch.Tensor | None
        Index into ``DECODER_DIRECTIONS`` of the decoder that produced each
        fused prediction, shaped like ``conf`` (``(batch,)`` for greedy,
        ``(batch, num_return_sequences)`` for beam search). ``None`` for
        directional (unfused) outputs.
    token_scores : torch.Tensor | None
        Per-token probability of each predicted token, aligned index-for-index
        with ``prediction`` (same shape); unscored positions (padding, and the
        leading CLS of beam outputs) hold 0.0. With a confidence head, the head's
        probability that each residue is right, 0.0 at the CLS and EOS tokens and
        at padding, NaN for the candidates behind those the head describes.
    head_confidence : torch.Tensor | None
        Probability from the confidence head that each prediction is right, shaped like ``conf``; NaN for the
        candidates behind those the head describes. ``None`` without a head.
    """

    logits: torch.Tensor | None = None
    conf: torch.Tensor | None = None
    prediction: torch.Tensor | None = None
    spec_idx: torch.Tensor | None = None
    source_file: list[str] | None = None
    source_spectrum_id: list[str] | None = None
    gen_config: dict[str, Any] | None = None
    gt_tokens: torch.Tensor | None = None
    precursors: torch.Tensor | None = None
    isolation_windows: torch.Tensor | None = None
    logits_decode_direction: DecodeDirection | None = None
    chosen_direction: torch.Tensor | None = None
    token_scores: torch.Tensor | None = None
    head_confidence: torch.Tensor | None = None

    def __post_init__(self) -> None:
        """Validate tensor coordinate-system metadata."""
        if (self.source_file is None) != (self.source_spectrum_id is None):
            raise ValueError("Both original source identity fields are required together")
        if self.source_file is not None:
            if len(self.source_file) != len(self.source_spectrum_id):
                raise ValueError("Source identity fields differ in length")
            if self.prediction is not None and len(self.source_file) != self.prediction.shape[0]:
                raise ValueError("Source identities differ from the prediction batch size")
            if any(
                not isinstance(value, str) or not value.strip()
                for values in (self.source_file, self.source_spectrum_id)
                for value in values
            ):
                raise ValueError("Source identities must be nonempty strings")
        if (self.logits is None) != (self.logits_decode_direction is None):
            raise ValueError("logits and logits_decode_direction must either both be set or both be None")
        if self.logits_decode_direction is not None:
            self.logits_decode_direction = validate_decode_direction(self.logits_decode_direction)
        super().__post_init__()

    def to_cpu(self) -> Self:
        def _cpu(x: torch.Tensor | None) -> torch.Tensor | None:
            if x is None:
                return None
            return x.detach().cpu()

        return type(self)(
            logits=_cpu(self.logits),
            conf=_cpu(self.conf),
            prediction=_cpu(self.prediction),
            spec_idx=_cpu(self.spec_idx),
            source_file=self.source_file,
            source_spectrum_id=self.source_spectrum_id,
            gen_config=self.gen_config,
            gt_tokens=_cpu(self.gt_tokens),
            precursors=_cpu(self.precursors),
            isolation_windows=_cpu(self.isolation_windows),
            logits_decode_direction=self.logits_decode_direction,
            chosen_direction=_cpu(self.chosen_direction),
            token_scores=_cpu(self.token_scores),
            head_confidence=_cpu(self.head_confidence),
        )

    def select(self, index: torch.Tensor) -> Self:
        """Return the spectra at ``index``.

        Parameters
        ----------
        index : torch.Tensor
            Positions along the batch dimension.

        Returns
        -------
        InferenceOutput
            Every tensor indexed along its first dimension, with the configuration fields shared.
        """
        values = {field.name: getattr(self, field.name) for field in fields(self)}
        return type(self)(
            **{name: value[index] if isinstance(value, torch.Tensor) else value for name, value in values.items()}
        )

    @classmethod
    def _gather_identity(cls, outputs: list[Self], name: str) -> list[str] | None:
        values = [output.get(name) for output in outputs]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f"Some inference outputs lack {name}")
        return [item for value in values for item in value]

    @classmethod
    def _gather_attribute(cls, outputs_cpu: list[Self], attr: str) -> torch.Tensor | None:
        """Helper to gather and concatenate attributes (works for 1D, 2D, etc.)."""
        vals = [getattr(o, attr) for o in outputs_cpu]
        present = [v for v in vals if v is not None]
        if len(present) == 0:
            return None
        if len(present) != len(vals):
            raise ValueError(f"Some outputs have '{attr}' while others don't; cannot concatenate.")
        return torch.cat(present, dim=0)

    @classmethod
    def _gather_attribute_unequal_shape(
        cls, outputs_cpu: list[Self], alphabet: Alphabet, attr: str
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

    @classmethod
    def concat(cls, outputs: list[Self] | None, alphabet: Alphabet) -> Self:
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
        - The gen_config config is merged, and all outputs must have
          the same config if present.
        """
        if outputs is None or len(outputs) == 0:
            raise ValueError("No InferenceOutput instances to concatenate.")

        outputs_cpu = [o.to_cpu() for o in outputs]

        configs = [o.gen_config for o in outputs_cpu if o.gen_config is not None]
        if len(configs) > 1 and any(cfg != configs[0] for cfg in configs[1:]):
            raise ValueError("gen_config differs between InferenceOutput instances.")
        merged_config = configs[0] if len(configs) > 0 else None

        prediction = cls._gather_attribute_unequal_shape(outputs_cpu, alphabet, "prediction")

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
            conf = cls._gather_attribute(outputs_cpu, "conf")
        else:
            conf = None
        logits = cls._gather_attribute_unequal_shape(outputs_cpu, alphabet, "logits")
        logits_directions = {output.logits_decode_direction for output in outputs_cpu if output.logits is not None}
        if len(logits_directions) > 1:
            raise ValueError(f"logits_decode_direction differs between outputs: {sorted(logits_directions)}")
        logits_decode_direction = next(iter(logits_directions), None)

        return cls(
            logits=logits,
            conf=conf,
            prediction=prediction,
            spec_idx=cls._gather_attribute(outputs_cpu, "spec_idx"),
            source_file=cls._gather_identity(outputs_cpu, "source_file"),
            source_spectrum_id=cls._gather_identity(outputs_cpu, "source_spectrum_id"),
            gen_config=merged_config,
            gt_tokens=cls._gather_attribute_unequal_shape(outputs_cpu, alphabet, "gt_tokens"),
            precursors=cls._gather_attribute(outputs_cpu, "precursors"),
            isolation_windows=cls._gather_attribute(outputs_cpu, "isolation_windows"),
            logits_decode_direction=logits_decode_direction,
            chosen_direction=cls._gather_attribute(outputs_cpu, "chosen_direction"),
            token_scores=cls._gather_attribute_unequal_shape(outputs_cpu, alphabet, "token_scores"),
            head_confidence=cls._gather_attribute(outputs_cpu, "head_confidence"),
        )

    def to_df(self) -> pd.DataFrame:
        """Convert inference outputs to a pandas DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns:
            - prec_charge: Precursor charge
            - prec_mz: Precursor m/z
            - peptide_prediction: Predicted peptide tokens
            - conf: Confidence scores (1D for greedy, 2D for beam search)
            - spec_idx: Spectrum indices
            - aa_scores: ``token_scores`` of each prediction, an empty list where ``head_confidence`` is NaN
            - head_confidence: Confidence-head probability, omitted without a head
            - chosen_direction: Decode direction that produced each fused
              prediction (``"n_to_c"``/``"c_to_n"``), omitted for unfused outputs
            - isolation_window_target_mz: Isolation-window center m/z, if available
            - isolation_window_lower_offset: Lower isolation-window offset, if available
            - isolation_window_upper_offset: Upper isolation-window offset, if available

        Notes
        -----
        Fields with None values will be represented as None in the DataFrame
        columns. Isolation-window and chosen-direction columns are omitted when
        not available.
        """
        data = {
            "prec_charge": self.precursors[:, 1].tolist() if self.precursors is not None else None,
            "prec_mz": self.precursors[:, 2].tolist() if self.precursors is not None else None,
            "peptide_prediction": self.prediction.tolist() if self.prediction is not None else None,
            "conf": self.conf.tolist() if self.conf is not None else None,
            "spec_idx": self.spec_idx.tolist() if self.spec_idx is not None else None,
        }
        if self.gt_tokens is not None:
            data["truth"] = self.gt_tokens.tolist()
        if self.source_file is not None:
            data["source_file"] = self.source_file
            data["source_spectrum_id"] = self.source_spectrum_id
        if self.token_scores is not None:
            data["aa_scores"] = self.token_scores.tolist()
        if self.head_confidence is not None:
            data["head_confidence"] = self.head_confidence.tolist()
            if self.token_scores is not None:
                data["aa_scores"] = [
                    [] if math.isnan(confidence) else scores
                    for scores, confidence in zip(data["aa_scores"], data["head_confidence"], strict=True)
                ]
        if self.chosen_direction is not None:
            data["chosen_direction"] = [
                DECODER_DIRECTIONS[row] if isinstance(row, int) else [DECODER_DIRECTIONS[i] for i in row]
                for row in self.chosen_direction.tolist()
            ]
        if self.isolation_windows is not None:
            data.update(
                {name: self.isolation_windows[:, i].tolist() for i, name in enumerate(ISOLATION_WINDOW_COLUMNS)}
            )

        # Find length from first non-None value, or use empty list if all None
        length = next((len(v) for v in data.values() if v is not None), 0)
        data = {k: v if v is not None else ([None] * length if length > 0 else []) for k, v in data.items()}

        return pd.DataFrame(data) if length > 0 else pd.DataFrame(columns=data.keys())
