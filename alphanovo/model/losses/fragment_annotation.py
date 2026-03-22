"""Fragment annotation head using search-engine labels.

Classifies each peak into one of four categories using baked annotations
from the spectral library:
  0 — b-ion
  1 — y-ion
  2 — other fragment (a, x, c, z ions)
  3 — noise / unmatched
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

_RAW_TO_CLASS = {
    98: 0,  # b-ion
    121: 1,  # y-ion
    97: 2,  # a-ion
    99: 2,  # c-ion
    120: 2,  # x-ion
    122: 2,  # z-ion
    255: 3,  # noise / unmatched
}

_VALID_RAW_VALUES = frozenset(_RAW_TO_CLASS.keys())


def map_fragment_types(raw_labels: Tensor) -> Tensor:
    """Map raw uint8 fragment type codes to 4-class indices.

    Parameters
    ----------
    raw_labels : Tensor
        Integer tensor of raw fragment type codes. Values of ``-100``
        (ignore index / padding) are passed through unchanged.

    Returns
    -------
    Tensor
        Mapped class indices (0-3), with ``-100`` preserved.

    Raises
    ------
    ValueError
        If any value is not in the known set or ``-100``.
    """
    result = torch.full_like(raw_labels, fill_value=-100)

    for raw_val, class_idx in _RAW_TO_CLASS.items():
        result[raw_labels == raw_val] = class_idx

    ignore_mask = raw_labels == -100
    result[ignore_mask] = -100

    unknown = ~ignore_mask & (result == -100)
    if unknown.any():
        bad_vals = raw_labels[unknown].unique().tolist()
        raise ValueError(f"Unknown fragment type values: {bad_vals}. Valid: {sorted(_VALID_RAW_VALUES)}")

    return result


class FragmentAnnotationHead(nn.Module):
    """Predict per-peak fragment type from encoder embeddings.

    Classifies peaks into ``[b, y, other_fragment, noise]`` using
    cross-entropy against search-engine annotations.

    Parameters
    ----------
    dim_model : int
        Input embedding dimensionality.
    noise_weight : float
        Class weight for the noise class. Lower values reduce the
        penalty for misclassifying noise peaks.
    """

    def __init__(self, dim_model: int, noise_weight: float = 0.1) -> None:
        super().__init__()
        self.head = nn.Linear(dim_model, 4)
        self.register_buffer(
            "class_weights",
            torch.tensor([1.0, 1.0, 1.0, noise_weight]),
        )

    def forward(self, peak_embeddings: Tensor, raw_labels: Tensor) -> Tensor:
        """Compute cross-entropy loss against mapped fragment labels.

        Parameters
        ----------
        peak_embeddings : Tensor
            Encoder peak embeddings of shape ``(B, P, D)``.
        raw_labels : Tensor
            Raw fragment type codes of shape ``(B, P)``. Padding positions
            must be ``-100``.

        Returns
        -------
        Tensor
            Scalar loss.
        """
        mapped = map_fragment_types(raw_labels)
        logits = self.head(peak_embeddings)
        return F.cross_entropy(
            logits.reshape(-1, 4),
            mapped.reshape(-1),
            weight=self.class_weights,
            ignore_index=-100,
        )
