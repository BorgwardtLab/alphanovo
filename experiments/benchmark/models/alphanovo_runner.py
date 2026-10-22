"""Run AlphaNovo over a benchmark cell, reusing the species-benchmark scaffolding."""

import subprocess
from dataclasses import replace
from pathlib import Path

from loguru import logger

from experiments.benchmark.curated_inputs import validate_reference_pair
from experiments.benchmark.registry import DatasetCell
from experiments.benchmark.validate_cells import assert_aligned


def species_hdf_paths(cell: DatasetCell) -> dict[str, Path]:
    """Map species name -> HDF path for an AlphaNovo-ready cell.

    Parameters
    ----------
    cell : DatasetCell
        A dataset cell with preprocessed HDF files.

    Returns
    -------
    dict[str, Path]
        Mapping from species name (HDF filename stem) to Path.

    Raises
    ------
    ValueError
        If cell.hdf_dir is None.
    """
    if cell.hdf_dir is None:
        raise ValueError(f"cell {cell.key} has no hdf_dir (needs preprocessing)")
    return {p.stem: p for p in sorted(Path(cell.hdf_dir).glob("*.hdf"))}


VALID_PREDICTION_METHODS = ("greedy", "constrained")
ALPHANOVO_RUNNER = Path("experiments/benchmark/model_runners/alphanovo/run.sh")


def _build_alphanovo_cmd(  # noqa: PLR0913 # decoding config is explicit, not bundled
    cell: DatasetCell,
    checkpoint: str,
    out_dir: Path,
    *,
    n_beams: int,
    prediction_method: str,
    num_return_sequences: int,
    batch_size: int,
    source_root: str | None,
    multi_objective: bool,
) -> list[str]:
    """Build the subprocess command list for an AlphaNovo benchmark run.

    Parameters
    ----------
    cell : DatasetCell
        A dataset cell with preprocessed HDF files.
    checkpoint : str
        Path to the AlphaNovo checkpoint.
    out_dir : Path
        Output directory for results.
    n_beams : int
        Beam width passed as ``model.n_beams``.
    prediction_method : str
        Decoding method passed as ``model.prediction_method``. Must be one of
        ``("greedy", "constrained")``; an unknown value fails loudly rather than
        silently feeding a mismatched confidence definition into the leaderboard.
    num_return_sequences : int
        Number of decoded sequences retained per spectrum.
    batch_size : int
        Accepted validation batch size passed as ``loaders.val_batch_size``.
    source_root : str | None
        Repository root whose code and environment must load the checkpoint.
    multi_objective : bool
        Whether the checkpoint contains auxiliary prediction heads.

    Returns
    -------
    list[str]
        Command list suitable for ``subprocess.run``.

    Raises
    ------
    ValueError
        If cell.hdf_dir is None, or if prediction_method is not a recognised
        decoding method.
    """
    if cell.hdf_dir is None:
        raise ValueError(f"cell {cell.key} has no hdf_dir (needs preprocessing)")
    if prediction_method not in VALID_PREDICTION_METHODS:
        raise ValueError(f"unknown prediction_method {prediction_method!r}; expected one of {VALID_PREDICTION_METHODS}")
    if num_return_sequences < 1 or num_return_sequences > n_beams:
        raise ValueError(f"num_return_sequences must be between 1 and n_beams ({n_beams}), got {num_return_sequences}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if cell.inference_hdf_dir is None:
        raise ValueError(
            f"benchmark {cell.key!r} requires a configured inference_hdf_dir of curated label-free spectra"
        )
    return [
        str(ALPHANOVO_RUNNER),
        str(cell.inference_hdf_dir),
        str(out_dir),
        cell.key,
        checkpoint,
        str(n_beams),
        str(num_return_sequences),
        prediction_method,
        str(batch_size),
        str(multi_objective).lower(),
        source_root or "-",
        cell.precursor_match_mode,
    ]


def run_alphanovo_cell(  # noqa: PLR0913 # decoding config is explicit, not bundled
    cell: DatasetCell,
    checkpoint: str,
    out_dir: Path,
    *,
    submit: bool,
    n_beams: int,
    prediction_method: str,
    num_return_sequences: int,
    batch_size: int,
    source_root: str | None,
    multi_objective: bool,
) -> Path:
    """Run AlphaNovo inference+scoring for every species in the cell.

    Invokes the canonical AlphaNovo shell runner with the configured source root,
    checkpoint, and decoding profile. Returns the aggregated per-cell metrics
    CSV path.

    Parameters
    ----------
    cell : DatasetCell
        A dataset cell with preprocessed HDF files.
    checkpoint : str
        Path to the AlphaNovo checkpoint.
    out_dir : Path
        Output directory for results.
    submit : bool
        If True, run the command. If False, only construct and return the path.
    n_beams : int
        Beam width passed to the model.
    prediction_method : str
        Decoding method; see :func:`_build_alphanovo_cmd`.
    num_return_sequences : int
        Number of decoded sequences retained per spectrum.
    batch_size : int
        Accepted validation batch size.
    source_root : str | None
        Repository root whose code and environment must load the checkpoint.
    multi_objective : bool
        Whether the checkpoint contains auxiliary prediction heads.

    Returns
    -------
    Path
        Path to the aggregated per-cell metrics CSV.

    Raises
    ------
    ValueError
        If cell.hdf_dir is None, the HDF and MGF species sets do not match
        (species mismatch guard via ``assert_aligned``), or prediction_method
        is not a recognised decoding method.
    """
    logger.info("Checking HDF/MGF species alignment for cell '{}'", cell.key)
    assert_aligned(cell)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_csv = out_dir / f"{cell.key}_alphanovo.csv"
    cmd = _build_alphanovo_cmd(
        cell,
        checkpoint,
        out_dir,
        n_beams=n_beams,
        prediction_method=prediction_method,
        num_return_sequences=num_return_sequences,
        batch_size=batch_size,
        source_root=source_root,
        multi_objective=multi_objective,
    )
    if submit:
        _run_native(cell, out_dir, cmd)
    return results_csv


def _exact_species_cell(cell: DatasetCell, species: str) -> DatasetCell:
    """Return a cell narrowed to one exact, aligned species artifact pair."""
    if not species or Path(species).name != species:
        raise ValueError(f"species must be an exact filename stem, got {species!r}")
    if cell.hdf_dir is None:
        raise ValueError(f"cell {cell.key} has no hdf_dir (needs preprocessing)")
    hdf_path = Path(cell.hdf_dir) / f"{species}.hdf"
    mgf_path = Path(cell.mgf_dir) / f"{species}.mgf"
    if not hdf_path.is_file():
        raise FileNotFoundError(f"no exact HDF for species {species!r} in {cell.hdf_dir}")
    if not mgf_path.is_file():
        raise FileNotFoundError(f"no exact MGF for species {species!r} in {cell.mgf_dir}")
    if cell.inference_hdf_dir is None:
        raise ValueError(f"benchmark {cell.key!r} requires a configured inference_hdf_dir")
    input_hdf = cell.inference_hdf_dir / f"{species}.hdf"
    if not input_hdf.is_file():
        raise FileNotFoundError(f"no curated inference HDF for species {species!r}: {input_hdf}")
    return replace(cell, hdf_dir=hdf_path, mgf_dir=mgf_path, inference_hdf_dir=input_hdf)


def run_alphanovo_species(  # noqa: PLR0913 # decoding config is explicit, not bundled
    cell: DatasetCell,
    species: str,
    checkpoint: str,
    out_dir: Path,
    *,
    n_beams: int,
    prediction_method: str,
    num_return_sequences: int,
    batch_size: int,
    source_root: str | None,
    multi_objective: bool,
) -> Path:
    """Run one exact AlphaNovo species through the canonical cell runner.

    Parameters
    ----------
    cell : DatasetCell
        Registered cell that owns the species artifacts.
    species : str
        Exact HDF and MGF filename stem.
    checkpoint : str
        Cell-resolved AlphaNovo checkpoint.
    out_dir : Path
        Registered prediction cell directory.
    n_beams : int
        Beam width passed to the model.
    prediction_method : str
        Decoding method passed to the model.
    num_return_sequences : int
        Number of decoded sequences retained per spectrum.
    batch_size : int
        Accepted validation batch size.
    source_root : str | None
        Repository root whose code and environment load the checkpoint.
    multi_objective : bool
        Whether the checkpoint contains auxiliary prediction heads.

    Returns
    -------
    Path
        Species prediction artifact root.

    Raises
    ------
    ValueError
        If the species is not an exact safe filename stem or the cell lacks HDF
        input.
    FileNotFoundError
        If either registered species artifact is absent.
    """
    species_cell = _exact_species_cell(cell, species)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_alphanovo_cmd(
        species_cell,
        checkpoint,
        out_dir,
        n_beams=n_beams,
        prediction_method=prediction_method,
        num_return_sequences=num_return_sequences,
        batch_size=batch_size,
        source_root=source_root,
        multi_objective=multi_objective,
    )
    _run_native(species_cell, out_dir, cmd)
    return out_dir / species


def _run_native(cell: DatasetCell, out_dir: Path, command: list[str]) -> None:
    assert cell.inference_hdf_dir is not None, "curated inference paths must be configured"
    hdf_root = cell.inference_hdf_dir
    hdfs = [hdf_root] if hdf_root.is_file() else sorted(hdf_root.glob("*.hdf"))
    if not hdfs:
        raise FileNotFoundError(f"prepare curated inference inputs in {hdf_root} first")
    assert cell.hdf_dir is not None, "labelled reference paths must be configured"
    reference_root = Path(cell.hdf_dir)
    references = [reference_root] if reference_root.is_file() else sorted(reference_root.glob("*.hdf"))
    reference_paths = {path.name: path for path in references}
    if set(reference_paths) != {path.name for path in hdfs}:
        raise ValueError(f"benchmark {cell.key!r}: curated inference and reference HDF filenames differ")
    outputs = [out_dir / path.stem / f"{path.stem}_predictions.csv" for path in hdfs]
    for output in outputs:
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"use a fresh AlphaNovo prediction path; existing output: {output}")
    for hdf in hdfs:
        validate_reference_pair(reference_paths[hdf.name], hdf, precursor_match_mode=cell.precursor_match_mode)
    subprocess.run(command, check=True)  # noqa: S603
    for output in outputs:
        if not output.is_file() or output.stat().st_size == 0:
            raise ValueError(f"AlphaNovo did not produce a nonempty prediction file: {output}")
