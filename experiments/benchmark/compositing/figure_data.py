"""Plot data shared by the species and HLA benchmark figures."""

import io
import json
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import pandas as pd

from experiments.benchmark.plotting import ordered_models

DATASET = "five_deleaked"

type RegimeColumn = tuple[str, Sequence[str], bool]
type RegimeCurves = Mapping[str, Mapping[str, pd.DataFrame]]
type RegimeGroup = tuple[str, Sequence[str]]


@dataclass(frozen=True)
class BenchmarkData:
    """Four-species bars, curves and reference populations for the benchmark panels."""

    direct: pd.DataFrame
    pooled: pd.DataFrame
    table: pd.DataFrame
    columns: tuple[RegimeColumn, ...]
    groups: tuple[RegimeGroup, ...]
    regime_curves: RegimeCurves
    totals: tuple[int, ...]
    bootstrap_replicates: int

    @property
    def models(self) -> list[str]:
        """Displayed models in benchmark order."""
        return ordered_models(self.table.loc[self.table["dataset"].eq(DATASET), "model"])


@dataclass(frozen=True)
class MotifData:
    """Paired sequence-logo populations for one allele."""

    allele: str
    search: list[str]
    prediction: list[str]
    population_counts: dict[str, int | str | None]


@dataclass(frozen=True)
class HlaRowData:
    """Peptide-length, recovery and motif data for one HLA class."""

    kind: str
    counts: pd.Series
    metric_frames: dict[str, pd.DataFrame]
    recall_metric: str
    precision_metric: str
    recovery: pd.DataFrame
    motifs: tuple[MotifData, ...]
    open_groove: bool
    motif_xlabel: str


@dataclass(frozen=True)
class FigureData:
    """Saved plot data for the benchmark and HLA panels."""

    benchmark: BenchmarkData
    hla1: HlaRowData
    hla2: HlaRowData


def load_scored_psms(psm_root: Path, models: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Read the scored PSMs with exact score round-tripping and string identifiers.

    Parameters
    ----------
    psm_root : pathlib.Path
        Benchmark results directory containing the model CSVs under ``psm/``.
    models : sequence of str
        Model roster from the benchmark plot data.

    Returns
    -------
    dict of str to pandas.DataFrame
        Scored PSMs in the supplied model order.
    """
    return {
        model: pd.read_csv(
            psm_root / "psm" / f"{model}_{DATASET}.csv",
            float_precision="round_trip",
            dtype=dict.fromkeys(["spectrum_id", "input_entry_id", "source_spectrum_id"], str),
        )
        for model in models
    }


def regime_psm_groups(
    data: BenchmarkData, frames: Mapping[str, pd.DataFrame]
) -> Iterator[tuple[Sequence[str], dict[str, pd.DataFrame]]]:
    """Select the reference PSMs for each benchmark column.

    Parameters
    ----------
    data : BenchmarkData
        Species membership and reference PSM counts from the composite.
    frames : mapping of str to pandas.DataFrame
        Scored PSMs keyed by model.

    Yields
    ------
    tuple
        Species and per-model PSMs in benchmark column order.
    """
    for (label, species, _), total in zip(data.columns, data.totals, strict=True):
        selected = {model: frame.loc[frame["species"].isin(species)] for model, frame in frames.items()}
        if any(len(frame) != total or set(frame["species"]) != set(species) for frame in selected.values()):
            raise ValueError(f"{label}: scored PSM population differs from the existing composite")
        yield species, selected


def _store_frame(frames: dict[str, pd.DataFrame], frame: pd.DataFrame) -> str:
    key = f"{len(frames):03d}"
    frames[key] = frame
    return key


def _pack_hla_row(row: HlaRowData, frames: dict[str, pd.DataFrame]) -> dict[str, Any]:
    return {
        "kind": row.kind,
        "counts": _store_frame(frames, row.counts.rename("value").to_frame()),
        "counts_name": row.counts.name,
        "metric_frames": {model: _store_frame(frames, frame) for model, frame in row.metric_frames.items()},
        "recall_metric": row.recall_metric,
        "precision_metric": row.precision_metric,
        "recovery": _store_frame(frames, row.recovery),
        "motifs": [(motif.allele, motif.search, motif.prediction, motif.population_counts) for motif in row.motifs],
        "open_groove": row.open_groove,
        "motif_xlabel": row.motif_xlabel,
    }


def _unpack_hla_row(
    payload: Mapping[str, Any],
    frames: Mapping[str, pd.DataFrame],
) -> HlaRowData:
    kind = str(payload["kind"])
    counts = frames[str(payload["counts"])]["value"]
    counts.name = payload["counts_name"]
    return HlaRowData(
        kind=kind,
        counts=counts,
        metric_frames={str(model): frames[str(frame_key)] for model, frame_key in payload["metric_frames"].items()},
        recall_metric=str(payload["recall_metric"]),
        precision_metric=str(payload["precision_metric"]),
        recovery=frames[str(payload["recovery"])],
        motifs=tuple(
            MotifData(str(allele), list(search), list(prediction), dict(population_counts))
            for allele, search, prediction, population_counts in payload["motifs"]
        ),
        open_groove=bool(payload["open_groove"]),
        motif_xlabel=str(payload["motif_xlabel"]),
    )


def _pack_figure_data(data: FigureData) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    frames: dict[str, pd.DataFrame] = {}
    benchmark = data.benchmark
    metadata = {
        "benchmark": {
            "direct": _store_frame(frames, benchmark.direct),
            "pooled": _store_frame(frames, benchmark.pooled),
            "table": _store_frame(frames, benchmark.table),
            "columns": benchmark.columns,
            "groups": benchmark.groups,
            "regime_curves": {
                label: {model: _store_frame(frames, frame) for model, frame in model_frames.items()}
                for label, model_frames in benchmark.regime_curves.items()
            },
            "totals": benchmark.totals,
            "bootstrap_replicates": benchmark.bootstrap_replicates,
        },
        "hla1": _pack_hla_row(data.hla1, frames),
        "hla2": _pack_hla_row(data.hla2, frames),
    }
    return metadata, frames


def _unpack_figure_data(
    payload: Mapping[str, Any],
    frames: Mapping[str, pd.DataFrame],
) -> FigureData:
    benchmark_payload = payload["benchmark"]
    benchmark = BenchmarkData(
        direct=frames[str(benchmark_payload["direct"])],
        pooled=frames[str(benchmark_payload["pooled"])],
        table=frames[str(benchmark_payload["table"])],
        columns=tuple(
            (str(label), tuple(str(species_name) for species_name in species), bool(is_species))
            for label, species, is_species in benchmark_payload["columns"]
        ),
        groups=tuple(
            (str(label), tuple(str(species_name) for species_name in species))
            for label, species in benchmark_payload["groups"]
        ),
        regime_curves={
            str(label): {str(model): frames[str(frame_key)] for model, frame_key in model_frames.items()}
            for label, model_frames in benchmark_payload["regime_curves"].items()
        },
        totals=tuple(int(total) for total in benchmark_payload["totals"]),
        bootstrap_replicates=int(benchmark_payload["bootstrap_replicates"]),
    )
    return FigureData(
        benchmark=benchmark,
        hla1=_unpack_hla_row(payload["hla1"], frames),
        hla2=_unpack_hla_row(payload["hla2"], frames),
    )


def _json_default(value: object) -> object:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def serialize_figure_data(data: FigureData) -> bytes:
    """Encode the figure populations, metadata and indexed frames in a ZIP.

    Parameters
    ----------
    data : FigureData
        Benchmark and HLA data used by the composite.

    Returns
    -------
    bytes
        ZIP containing the JSON metadata and its referenced Parquet frames.
    """
    metadata, frames = _pack_figure_data(data)
    metadata["frame_names"] = list(frames)
    metadata["frame_attrs"] = {key: frame.attrs for key, frame in frames.items() if frame.attrs}
    payload = io.BytesIO()
    with ZipFile(payload, mode="w") as archive:
        for key, frame in frames.items():
            frame_payload = io.BytesIO()
            frame.to_parquet(frame_payload, index=True)
            archive.writestr(f"frames/{key}.parquet", frame_payload.getvalue(), compress_type=ZIP_STORED)
        archive.writestr(
            "data.json",
            json.dumps(metadata, default=_json_default, allow_nan=False).encode(),
            compress_type=ZIP_DEFLATED,
        )
    return payload.getvalue()


def deserialize_figure_data(payload: bytes) -> FigureData:
    """Restore the saved populations, frame attributes and plot groupings.

    Parameters
    ----------
    payload : bytes
        Contents of a composite plot-data ZIP.

    Returns
    -------
    FigureData
        Benchmark and HLA data described by the archive.
    """
    with ZipFile(io.BytesIO(payload), mode="r") as archive:
        metadata = json.loads(archive.read("data.json"))
        frame_names = [str(name) for name in metadata.pop("frame_names")]
        frame_attrs = metadata.pop("frame_attrs")
        expected_members = {"data.json", *(f"frames/{name}.parquet" for name in frame_names)}
        if set(archive.namelist()) != expected_members:
            raise ValueError("cached frame inventory mismatch")
        frames = {}
        for name in frame_names:
            frame = pd.read_parquet(io.BytesIO(archive.read(f"frames/{name}.parquet")))
            frame.attrs.update(frame_attrs.get(name, {}))
            frames[name] = frame
    return _unpack_figure_data(metadata, frames)
