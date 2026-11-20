"""Use the configured MMseqs database, optionally copying it to local scratch.

The complete database prefix and its index members are copied with two workers.
Only the directory created for this search is removed after successful output
retention; failures preserve its files for inspection.
"""

import shutil
import tempfile
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from loguru import logger

from experiments.plasma.provenance.search_residual_mmseqs import PreparedTarget


def prepare_target(database: Path, mmseqs: Path) -> PreparedTarget:
    """Resolve the configured database prefix and executable.

    Parameters
    ----------
    database : Path
        Prefix of the existing full MMseqs target database.
    mmseqs : Path
        MMseqs executable used for native searching.

    Returns
    -------
    PreparedTarget
        Configured paths shared by all query searches.
    """
    return PreparedTarget(database.resolve(), mmseqs.resolve())


def _copy_members(members: list[Path], directory: Path, total_bytes: int) -> None:
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(shutil.copyfile, source, directory / source.name) for source in members}
        while pending:
            finished, pending = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            for future in finished:
                future.result()
            copied_bytes = sum(path.stat().st_size for path in directory.iterdir())
            logger.info("MMseqs target staging: {:,}/{:,} bytes copied", copied_bytes, total_bytes)


@contextmanager
def stage_target(target: PreparedTarget, scratch_root: Path | None) -> Iterator[PreparedTarget]:
    """Stage a complete target for one search and retain failed working files.

    Parameters
    ----------
    target : PreparedTarget
        Configured source database prefix and executable.
    scratch_root : Path or None
        Node-local parent directory for a new private copy; None uses the source.

    Yields
    ------
    PreparedTarget
        Runtime database prefix. The caller records the original source prefix
        separately and retains completed search artifacts before exiting.
    """
    if scratch_root is None:
        yield target
        return
    if not target.database.is_file():
        raise FileNotFoundError(target.database)
    members = sorted(target.database.parent.glob(f"{target.database.name}*"))
    total_bytes = sum(path.stat().st_size for path in members)
    scratch_root.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(scratch_root).free
    if free_bytes < total_bytes:
        raise OSError(f"MMseqs target requires {total_bytes:,} scratch bytes; {free_bytes:,} are free")
    directory = Path(tempfile.mkdtemp(prefix="plasma-mmseqs-target-", dir=scratch_root))
    logger.info(
        "Staging {} target files ({:,} bytes) from {} to {}", len(members), total_bytes, target.database, directory
    )
    try:
        _copy_members(members, directory, total_bytes)
        yield PreparedTarget(directory / target.database.name, target.mmseqs)
    except BaseException:
        logger.exception("Failed MMseqs target stage or search; scratch retained at {}", directory)
        raise
    else:
        shutil.rmtree(directory)
        logger.info("Removed completed MMseqs target scratch {}", directory)
