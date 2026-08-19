"""Tensor coercion helpers for prediction tables.

These helpers convert raw prediction/target columns into ``torch`` tensors, and back into
plain Python lists. They live apart from :mod:`alphanovo.utils.data` so that the parallelism
helpers there (``distribute_function``, ``make_chunks``, ``tqdm_joblib``) stay importable
without paying the cost of importing ``torch``.
"""

import ast
from collections.abc import Iterable
from typing import Any

import pandas as pd
import torch


def _tensor_to_list(val: torch.Tensor | list) -> list:
    return val.tolist() if isinstance(val, torch.Tensor) else val


def coerce_token_sequences(values: Iterable[Any], *, dtype: torch.dtype = torch.long) -> list[torch.Tensor]:
    """
    Normalize raw token sequences into detached 1D tensors.

    Parameters
    ----------
    values : Iterable[Any]
        Collection containing tensors, array-like objects, or stringified lists.
    dtype : torch.dtype, optional
        Target tensor dtype, by default ``torch.long``.

    Returns
    -------
    list[torch.Tensor]
        List of 1D tensors suitable for downstream metric computation.

    Examples
    --------
    >>> from alphanovo.utils.data_tensors import coerce_token_sequences
    >>> values = [[1, 2, 3], [4, 5, 6]]
    >>> coerce_token_sequences(values)
    [tensor([1, 2, 3]), tensor([4, 5, 6])]
    """
    tensors: list[torch.Tensor] = []
    for value in values:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            tensors.append(torch.empty(0, dtype=dtype))
            continue

        if isinstance(value, torch.Tensor):
            tensor = value.detach().to(dtype=dtype)
        else:
            parsed = value
            if isinstance(value, str):
                parsed = ast.literal_eval(value)
            tensor = torch.as_tensor(parsed, dtype=dtype)

        tensors.append(tensor.reshape(-1))
    return tensors
