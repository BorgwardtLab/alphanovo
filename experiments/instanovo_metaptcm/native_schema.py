"""Preserve Boolean audit metadata in native InstaNovo streaming datasets."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import polars as pl
from datasets import Value
from instanovo.utils.data_handler import SpectrumDataFrame


@contextmanager
def native_boolean_schema() -> Iterator[None]:
    """Extend the native schema mapper while datasets are constructed.

    Yields
    ------
    None
        Native schema construction preserves Boolean columns during this scope.
        The original class method is restored even when loading fails.
    """
    descriptor = SpectrumDataFrame.__dict__["_get_unified_schema"]
    original = SpectrumDataFrame._get_unified_schema
    assert isinstance(descriptor, staticmethod)
    assert callable(original)

    def with_boolean_columns(file_paths: list[str]) -> dict[str, Any]:
        features = original(file_paths)
        for file_path in file_paths:
            schema = pl.scan_parquet(file_path).collect_schema()
            for name, dtype in schema.items():
                if dtype == pl.Boolean:
                    expected = Value("bool")
                    if name in features and features[name] != expected:
                        raise ValueError(f"Conflicting Boolean schema for {file_path}: {name}")
                    features[name] = expected
            omitted = set(schema) - set(features)
            if omitted:
                raise ValueError(
                    f"Native InstaNovo schema omitted columns in {file_path}: {sorted(omitted)}"
                )
        return features

    SpectrumDataFrame._get_unified_schema = staticmethod(with_boolean_columns)
    try:
        yield
    finally:
        SpectrumDataFrame._get_unified_schema = descriptor
