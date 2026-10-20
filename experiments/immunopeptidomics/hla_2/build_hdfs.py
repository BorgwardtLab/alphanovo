"""Batch-build AlphaNovo inference HDFs from mono-allelic mzML files.

Each mzML -> one HDF SpecLib (MS2 spectra) consumable by `scripts/inference.py`
(`data.dataset_type=in_memory`). Skips already-built HDFs so it is resumable.
"""

import glob
import tempfile
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.converters.mzml_to_speclib import MzMLParser
from alphanovo.utils.logging import configure_logging

app = typer.Typer(add_completion=False)


def _convert_acquisition(source: Path, output: Path) -> int:
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=f".{source.stem}.") as temporary:
        staging = Path(temporary)
        count = MzMLParser.process_single_file(file_path=source, output_folder=staging)
        completed = staging / output.name
        if count <= 0 or not completed.is_file() or completed.stat().st_size == 0:
            raise ValueError(f"No inference spectra were converted from {source}")
        completed.replace(output)
    assert output.is_file()
    assert output.stat().st_size > 0
    return count


@app.command()
def main(src_glob: str, out_dir: Path) -> None:
    """Build nonempty inference HDFs and fail if any acquisition cannot convert.

    Parameters
    ----------
    src_glob : str
        Glob selecting source mzML acquisitions.
    out_dir : pathlib.Path
        Destination for completed HDFs and the conversion log.
    """
    files = sorted(glob.glob(src_glob, recursive=True))
    if not files:
        raise ValueError(f"No mzML acquisitions match {src_glob!r}")
    assert all(Path(path).is_file() for path in files)
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out_dir / "build_hdfs.log")
    logger.info("Converting {} mzML acquisitions to {}", len(files), out_dir)
    failures = []
    for i, f in enumerate(files, 1):
        source = Path(f)
        out = out_dir / f"{source.stem}.hdf"
        if out.exists() and out.stat().st_size > 0:
            logger.info("[{}/{}] skip {}", i, len(files), out.name)
            continue
        try:
            count = _convert_acquisition(source, out)
            logger.info("[{}/{}] wrote {} spectra to {}", i, len(files), count, out.name)
        except Exception:  # noqa: BLE001
            failures.append(source)
            logger.exception("[{}/{}] failed {}", i, len(files), source.name)
    if failures:
        raise RuntimeError(f"Failed to convert {len(failures)} mzML acquisitions: {failures}")
    logger.info("Built or retained HDF inputs for {} mzML acquisitions", len(files))


if __name__ == "__main__":
    app()
