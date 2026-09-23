"""Typed registries for benchmark dataset cells and models."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CFG = Path(os.environ.get("BENCHMARK_CONFIG_ROOT", Path(__file__).resolve().parent / "config"))
DEFAULT_RUNTAG = "20260628"
DIRECT_EXECUTION = "direct"
DERIVED_EXECUTION = "derived"
VALID_EXECUTION_MODES = (DIRECT_EXECUTION, DERIVED_EXECUTION)
#: Window mode reads the per-spectrum isolation window and so requires a cell whose HDF carries the
#: isolation-window columns; ppm needs only the reported precursor m/z.
VALID_PRECURSOR_MATCH_MODES = ("ppm", "window")


@dataclass(frozen=True)
class DatasetCell:
    """One benchmark cell: a species set evaluated under one leakage regime.

    Parameters
    ----------
    key : str
        Stable registry key.
    species_set : str
        Species collection represented by the cell.
    is_deleaked : bool
        Whether declared reference-overlapping spectra were removed, read from the key.
    hdf_dir : Path | None
        AlphaNovo input directory, when available.
    mgf_dir : Path
        Competitor input directory.
    execution : str, default="direct"
        ``"direct"`` when models run on this cell, or ``"derived"`` when its
        predictions are produced by subsetting another cell.
    source_cell : str | None, default=None
        Sole producer cell for a derived cell.
    precursor_match_mode : str, default="ppm"
        How AlphaNovo bounds the precursor during constrained decoding on this
        cell. ``"window"`` reads the per-spectrum isolation window and therefore
        requires a cell whose HDF carries the isolation-window columns; ``"ppm"``
        uses a tolerance on the reported precursor m/z and works on any cell.
        It is a property of the cell because only the cell knows whether those
        columns exist.
    reference_repair : Path | None, default=None
        Explicit source-attested reference repair; never changes inference inputs.
    """

    key: str
    species_set: str
    hdf_dir: Path | None
    mgf_dir: Path
    execution: str = DIRECT_EXECUTION
    source_cell: str | None = None
    precursor_match_mode: str = "ppm"
    reference_repair: Path | None = None

    @property
    def allows_direct_inference(self) -> bool:
        """Return whether inference may be dispatched directly for this cell."""
        return self.execution == DIRECT_EXECUTION

    @property
    def is_deleaked(self) -> bool:
        """Return whether the cell excludes declared reference-overlapping spectra."""
        return self.key.endswith("_deleaked")


@dataclass(frozen=True)
class ModelSpec:
    """One model entry describing execution and scoring.

    Parameters
    ----------
    name : str
        Stable model name.
    kind : str
        ``"alphanovo"`` or ``"competitor"`` execution route.
    tier : int
        Inclusion tier used by matrix filtering.
    output_format : str
        Native prediction format.
    score_sub : str | None
        Competitor scoring adapter.
    env : str | None
        Runtime environment name.
    checkpoint : str | None
        Tracked checkpoint path.
    auxiliary_checkpoints : tuple[tuple[str, str], ...], optional
        Additional required weights keyed by command-template placeholder.
    checkpoint_overrides : tuple[tuple[str, str], ...], optional
        Cell-specific checkpoint paths. The base checkpoint remains authoritative
        for every cell not listed here.
    source_root_overrides : tuple[tuple[str, str], ...], optional
        Cell-specific AlphaNovo source roots used to load selected checkpoints.
    source_revision_overrides : tuple[tuple[str, str], ...], optional
        Exact Git revisions paired with cell-specific AlphaNovo source roots.
    alphabet_contract_overrides : tuple[tuple[str, str], ...], optional
        Cell-specific ordered alphabets used to score saved AlphaNovo token IDs.
    multi_objective_cells : tuple[str, ...], optional
        Cells whose AlphaNovo checkpoints include the auxiliary prediction heads.
    prediction_column : str | None, optional
        Prediction column for tabular outputs.
    run_cmd : str | None, optional
        Competitor command template.
    n_beams : int | None, optional
        Configured beam width.
    prediction_method : str | None, optional
        Configured decoding method.
    pixi_as_is : bool, default=False
        Whether to preserve the current pixi activation.
    applicable_cells : tuple[str, ...] | None, optional
        Exact cell allow-list.
    min_spectra : int | None, optional
        Smallest per-species spectrum count this model can be dispatched on.
        ``None`` imposes no floor. A model whose pipeline needs a minimum data
        volume to produce a result at all is gated per species rather than
        dropped from a whole cell.
    num_return_sequences : int | None, optional
        Number of AlphaNovo sequences retained per spectrum.
    batch_size : int | None, optional
        Accepted AlphaNovo validation batch size.
    prediction_dirs : tuple[tuple[str, str], ...] | None, optional
        Explicit per-cell native or derived prediction directories for an
        authenticated product selection. Missing cells are not inferred.
    """

    name: str
    kind: str
    tier: int
    output_format: str
    score_sub: str | None
    env: str | None
    checkpoint: str | None
    prediction_column: str | None = None
    run_cmd: str | None = None
    n_beams: int | None = None
    prediction_method: str | None = None
    pixi_as_is: bool = False
    applicable_cells: tuple[str, ...] | None = None
    min_spectra: int | None = None
    num_return_sequences: int | None = None
    batch_size: int | None = None
    checkpoint_overrides: tuple[tuple[str, str], ...] = ()
    source_root_overrides: tuple[tuple[str, str], ...] = ()
    source_revision_overrides: tuple[tuple[str, str], ...] = ()
    alphabet_contract_overrides: tuple[tuple[str, str], ...] = ()
    multi_objective_cells: tuple[str, ...] = ()
    auxiliary_checkpoints: tuple[tuple[str, str], ...] = ()
    prediction_dirs: tuple[tuple[str, str], ...] | None = None

    def __post_init__(self) -> None:
        names = [name for name, _ in self.auxiliary_checkpoints]
        if len(set(names)) != len(names) or any(
            not name.isidentifier() or name in {"mgf", "out", "ckpt"} for name in names
        ):
            raise ValueError(f"model {self.name!r} has duplicate or reserved auxiliary checkpoint names")
        if any(not isinstance(path, str) or not path for _, path in self.auxiliary_checkpoints):
            raise ValueError(f"model {self.name!r} auxiliary checkpoints require nonempty paths")
        source_cells = {cell for cell, _ in self.source_root_overrides}
        revision_cells = {cell for cell, _ in self.source_revision_overrides}
        if source_cells != revision_cells:
            raise ValueError(
                f"model {self.name!r} source roots and revisions must cover the same cells: "
                f"{sorted(source_cells)} != {sorted(revision_cells)}"
            )

    def applies_to(self, cell_key: str) -> bool:
        """Return whether this checkpoint is valid for a benchmark cell.

        Parameters
        ----------
        cell_key : str
            Dataset cell key.

        Returns
        -------
        bool
            ``True`` when the checkpoint may be evaluated on the cell.
        """
        return self.applicable_cells is None or cell_key in self.applicable_cells

    def accepts_spectra(self, spectrum_count: int) -> bool:
        """Return whether one species clears this model's spectrum floor.

        Parameters
        ----------
        spectrum_count : int
            Exact number of spectra in the species input.

        Returns
        -------
        bool
            ``True`` when no floor is configured or the count reaches it.
        """
        return self.min_spectra is None or spectrum_count >= self.min_spectra

    def checkpoint_for(self, cell_key: str) -> str | None:
        """Return the checkpoint configured for one benchmark cell.

        Parameters
        ----------
        cell_key : str
            Dataset cell key.

        Returns
        -------
        str | None
            Cell override when configured, otherwise the base checkpoint.
        """
        for override_cell, checkpoint in self.checkpoint_overrides:
            if override_cell == cell_key:
                return checkpoint
        return self.checkpoint

    def source_root_for(self, cell_key: str) -> str | None:
        """Return the AlphaNovo source root configured for one cell."""
        for override_cell, source_root in self.source_root_overrides:
            if override_cell == cell_key:
                return source_root
        return None

    def source_revision_for(self, cell_key: str) -> str | None:
        """Return the exact AlphaNovo source revision configured for one cell."""
        for override_cell, revision in self.source_revision_overrides:
            if override_cell == cell_key:
                return revision
        return None

    def alphabet_contract_for(self, cell_key: str) -> str | None:
        """Return the ordered AlphaNovo scoring alphabet configured for one cell."""
        for override_cell, contract in self.alphabet_contract_overrides:
            if override_cell == cell_key:
                return contract
        return None

    def uses_multi_objective_for(self, cell_key: str) -> bool:
        """Return whether one cell's checkpoint includes auxiliary heads."""
        return cell_key in self.multi_objective_cells


def load_datasets(path: Path) -> dict[str, DatasetCell]:
    """Load dataset cells, resolving relative dirs against ``root``.

    Parameters
    ----------
    path : Path
        Path to the dataset YAML configuration file.

    Returns
    -------
    dict[str, DatasetCell]
        Dictionary mapping cell keys to DatasetCell objects.
    """
    doc = yaml.safe_load(Path(path).read_text())
    root = Path(doc["root"])
    cells: dict[str, DatasetCell] = {}
    for key, c in doc["cells"].items():
        hdf = c["hdf_dir"]
        cells[key] = DatasetCell(
            key=key,
            species_set=c["species_set"],
            hdf_dir=(root / hdf) if hdf else None,
            mgf_dir=root / c["mgf_dir"],
            execution=c.get("execution", DIRECT_EXECUTION),
            source_cell=c.get("source_cell"),
            precursor_match_mode=c.get("precursor_match_mode", "ppm"),
            reference_repair=(root / c["reference_repair"]) if c.get("reference_repair") else None,
        )

    for cell in cells.values():
        _validate_cell(cell, cells)
    return cells


def _validate_cell(cell: DatasetCell, cells: dict[str, DatasetCell]) -> None:
    """Reject a cell whose execution, match mode or derivation is not coherent."""
    if cell.execution not in VALID_EXECUTION_MODES:
        raise ValueError(
            f"cell {cell.key!r} has invalid execution mode {cell.execution!r}; expected one of {VALID_EXECUTION_MODES}"
        )
    if cell.precursor_match_mode not in VALID_PRECURSOR_MATCH_MODES:
        raise ValueError(
            f"cell {cell.key!r} has invalid precursor_match_mode {cell.precursor_match_mode!r}; "
            f"expected one of {VALID_PRECURSOR_MATCH_MODES}"
        )
    if cell.allows_direct_inference:
        if cell.source_cell is not None:
            raise ValueError(f"direct cell {cell.key!r} must not declare source_cell")
        return
    if not isinstance(cell.source_cell, str) or not cell.source_cell:
        raise ValueError(f"derived cell {cell.key!r} must declare exactly one source_cell")
    if cell.source_cell == cell.key:
        raise ValueError(f"derived cell {cell.key!r} cannot produce itself")
    if cell.source_cell not in cells:
        raise ValueError(f"derived cell {cell.key!r} references unknown source_cell {cell.source_cell!r}")
    if not cells[cell.source_cell].allows_direct_inference:
        raise ValueError(f"derived cell {cell.key!r} must name a direct source_cell, got {cell.source_cell!r}")


def _load_alphanovo_path_overrides(
    name: str,
    config: dict[str, object],
    field: str,
) -> tuple[tuple[str, str], ...]:
    overrides = config.get(field, {})
    if not isinstance(overrides, dict):
        raise TypeError(f"model {name!r} {field} must be a mapping")
    if overrides and config["kind"] != "alphanovo":
        raise ValueError(f"model {name!r} {field} is supported only for AlphaNovo")
    result: list[tuple[str, str]] = []
    for cell_key, path in overrides.items():
        if not isinstance(cell_key, str) or not cell_key or not isinstance(path, str) or not path:
            raise ValueError(f"model {name!r} {field} must map non-empty strings to non-empty strings")
        result.append((cell_key, path))
    return tuple(result)


def _load_multi_objective_cells(name: str, config: dict[str, object]) -> tuple[str, ...]:
    cells = config.get("multi_objective_cells", [])
    if not isinstance(cells, list) or any(not isinstance(cell, str) or not cell for cell in cells):
        raise TypeError(f"model {name!r} multi_objective_cells must be a list of non-empty strings")
    if cells and config["kind"] != "alphanovo":
        raise ValueError(f"model {name!r} multi_objective_cells is supported only for AlphaNovo")
    if len(cells) != len(set(cells)):
        raise ValueError(f"model {name!r} multi_objective_cells contains duplicates")
    return tuple(cells)


def _load_min_spectra(name: str, config: dict[str, object]) -> int | None:
    value = config.get("min_spectra")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"model {name!r} min_spectra must be a positive integer, got {value!r}")
    return value


def load_models(path: Path) -> dict[str, ModelSpec]:
    """Load model specs from ``models.yaml``.

    Parameters
    ----------
    path : Path
        Path to the models YAML configuration file.

    Returns
    -------
    dict[str, ModelSpec]
        Dictionary mapping model names to ModelSpec objects.
    """
    doc = yaml.safe_load(Path(path).read_text())
    out: dict[str, ModelSpec] = {}
    for name, m in doc["models"].items():
        prediction_dirs = m.get("prediction_dirs")
        if prediction_dirs is not None and (
            not isinstance(prediction_dirs, dict)
            or any(
                not isinstance(cell, str) or not isinstance(directory, str) or not Path(directory).is_absolute()
                for cell, directory in prediction_dirs.items()
            )
        ):
            raise TypeError(f"model {name!r} prediction_dirs must map cells to absolute directories")
        out[name] = ModelSpec(
            name=name,
            kind=m["kind"],
            tier=m["tier"],
            output_format=m["output_format"],
            score_sub=m.get("score_sub"),
            env=m.get("env"),
            checkpoint=m.get("checkpoint"),
            auxiliary_checkpoints=tuple(sorted(m.get("auxiliary_checkpoints", {}).items())),
            checkpoint_overrides=_load_alphanovo_path_overrides(name, m, "checkpoint_overrides"),
            source_root_overrides=_load_alphanovo_path_overrides(name, m, "source_root_overrides"),
            source_revision_overrides=_load_alphanovo_path_overrides(name, m, "source_revision_overrides"),
            alphabet_contract_overrides=_load_alphanovo_path_overrides(name, m, "alphabet_contract_overrides"),
            multi_objective_cells=_load_multi_objective_cells(name, m),
            prediction_column=m.get("prediction_column"),
            run_cmd=m.get("run_cmd"),
            n_beams=m.get("n_beams"),
            prediction_method=m.get("prediction_method"),
            num_return_sequences=m.get("num_return_sequences"),
            batch_size=m.get("batch_size"),
            pixi_as_is=m.get("pixi_as_is", False),
            applicable_cells=tuple(m["applicable_cells"]) if "applicable_cells" in m else None,
            min_spectra=_load_min_spectra(name, m),
            prediction_dirs=tuple(sorted(prediction_dirs.items())) if prediction_dirs is not None else None,
        )
    return out
