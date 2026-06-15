"""Fragment-annotation field vocabulary and data-boundary validation.

The raw fragment-annotation fields (``fragment_types``, ``fragment_charges``,
``fragment_numbers``) are produced by the dataset and validated once here, during
collation on CPU, before they are moved to the GPU. Keeping the vocabulary and
the validator in the dataset layer lets the model-side loss build targets without
re-validating (and without the per-step device-to-host synchronizations that
per-step validation would force).

The vocabulary is derived directly from ``alphabase`` so it stays in sync if the
fragment series change.
"""

import torch
from alphabase.peptide.fragment import SERIES_MAPPING, UNANNOTATED_TYPE
from torch import Tensor

FRAGMENT_PAD_VALUE = -100
"""Padding fill for the variable-length per-peak fragment fields in collation."""

ALLOWED_FRAGMENT_TYPES = (*sorted(SERIES_MAPPING.values()), UNANNOTATED_TYPE, FRAGMENT_PAD_VALUE)
ALLOWED_FRAGMENT_CHARGES = (1, 2, UNANNOTATED_TYPE, FRAGMENT_PAD_VALUE)


def validate_fragment_annotation_fields(
    fragment_types: Tensor,
    fragment_charges: Tensor,
    fragment_numbers: Tensor,
) -> None:
    """Validate batched fragment-annotation fields against the known vocabulary.

    Parameters
    ----------
    fragment_types : Tensor
        Batched raw fragment type codes of shape ``(B, P)``.
    fragment_charges : Tensor
        Batched raw fragment charge codes of shape ``(B, P)``.
    fragment_numbers : Tensor
        Batched raw fragment numbers of shape ``(B, P)``.

    Raises
    ------
    ValueError
        If any type or charge code is outside the known set, if type and charge
        annotation masks disagree, or if the type, charge, and number padding
        masks disagree.
    """
    allowed_types = torch.tensor(ALLOWED_FRAGMENT_TYPES, dtype=fragment_types.dtype, device=fragment_types.device)
    bad_types = ~torch.isin(fragment_types, allowed_types)
    if bad_types.any():
        raise ValueError(
            f"Unknown fragment type codes: {fragment_types[bad_types].unique().tolist()}. "
            f"Valid: {list(ALLOWED_FRAGMENT_TYPES)}"
        )

    allowed_charges = torch.tensor(
        ALLOWED_FRAGMENT_CHARGES, dtype=fragment_charges.dtype, device=fragment_charges.device
    )
    bad_charges = ~torch.isin(fragment_charges, allowed_charges)
    if bad_charges.any():
        raise ValueError(
            f"Unknown fragment charge codes: {fragment_charges[bad_charges].unique().tolist()}. "
            f"Valid: {list(ALLOWED_FRAGMENT_CHARGES)}"
        )

    type_unannotated = fragment_types == UNANNOTATED_TYPE
    charge_unannotated = fragment_charges == UNANNOTATED_TYPE
    if not torch.equal(type_unannotated, charge_unannotated):
        raise ValueError("Fragment type and charge annotation masks must match.")

    type_padding = fragment_types == FRAGMENT_PAD_VALUE
    if not torch.equal(type_padding, fragment_charges == FRAGMENT_PAD_VALUE) or not torch.equal(
        type_padding, fragment_numbers == FRAGMENT_PAD_VALUE
    ):
        raise ValueError("Fragment type, charge, and number padding masks must match.")
