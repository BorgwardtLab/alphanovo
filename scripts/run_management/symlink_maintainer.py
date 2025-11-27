"""Symlink maintainer for run directories.

This script creates a directory that mirrors the run directories and symlinks each item inside.
Certain directories are intentionally excluded from symlinking to prevent TensorBoard from scanning locations that are
inaccessible, irrelevant, or unnecessary for monitoring purposes.
"""

import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from loguru import logger
from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers.polling import PollingObserver

# Configure logging
logger.remove()
logger.add(sys.stderr, level="DEBUG")

TIMEZONE = "Europe/Amsterdam"


def get_username_from_run_path(run_path: Path) -> str:
    """Extract username from run path.

    The run path structure is expected to be:
    .../runs/{username}/{subdir}/{run_name}

    Parameters
    ----------
    run_path : Path
        Path to the run directory.

    Returns
    -------
    str
        Username extracted from the path (2 levels up from run_path).
    """
    return run_path.parent.parent.name


def get_subfolder_from_run_path(run_path: Path) -> str:
    """Extract subfolder name from run path.

    The run path structure is expected to be:
    .../runs/{username}/{subdir}/{run_name}

    Parameters
    ----------
    run_path : Path
        Path to the run directory.

    Returns
    -------
    str
        Subfolder name extracted from the path (1 level up from run_path).
    """
    return run_path.parent.name


EXCLUDED_DIRS = {"wandb"}


def create_run_mirror(run_path: Path, target_path: Path) -> None:
    """Create a directory that mirrors a run with symlinks, excluding certain dirs.

    Instead of symlinking the entire run directory, this creates a real directory
    and symlinks each item inside (excluding directories in EXCLUDED_DIRS).
    This prevents tensorboard from scanning excluded directories.

    Parameters
    ----------
    run_path : Path
        Path to the source run directory.
    target_path : Path
        Path where the mirror directory should be created.
    """
    target_path.mkdir(exist_ok=True)

    for item in run_path.iterdir():
        if item.is_dir() and item.name in EXCLUDED_DIRS:
            continue

        link_path = target_path / item.name
        if not link_path.exists():
            link_path.symlink_to(item.absolute())


class RunWatcher(FileSystemEventHandler):
    def __init__(self, source_dirs: list[Path], target_dir: str | Path) -> None:
        # Resolve all paths to ensure consistent comparison
        self.source_dirs = {Path(d).resolve() for d in source_dirs}
        self.target_dir = Path(target_dir)
        self.target_dir.mkdir(exist_ok=True)
        # Track mapping from source run path to target mirror path
        self.run_mappings: dict[Path, Path] = {}

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            run_path = Path(event.src_path).resolve()
            parent_resolved = run_path.parent
            if parent_resolved in self.source_dirs:
                self.create_run_entry(run_path)
            else:
                logger.debug(f"Ignoring {run_path} - parent {parent_resolved} not in watched dirs")

    def create_run_entry(self, run_path: Path) -> None:
        if run_path.name in EXCLUDED_DIRS:
            return

        ctime = run_path.stat().st_ctime
        timestamp = datetime.fromtimestamp(ctime, tz=ZoneInfo(TIMEZONE)).strftime("%y-%m-%d_%H-%M-%S")
        username = get_username_from_run_path(run_path)
        subfolder = get_subfolder_from_run_path(run_path)

        # Count existing entries to get index
        existing = len(list(self.target_dir.iterdir()))
        entry_name = f"{existing:03d}_{timestamp}_{subfolder}_{username}_{run_path.name}"

        entry_path = self.target_dir / entry_name
        if not entry_path.exists():
            create_run_mirror(run_path, entry_path)
            self.run_mappings[run_path] = entry_path
            logger.info(f"Created run mirror: {entry_name}")

    def register_existing_mirror(self, run_path: Path, mirror_path: Path) -> None:
        """Register an existing run-mirror mapping for periodic updates."""
        self.run_mappings[run_path.resolve()] = mirror_path

    def update_all_mirrors(self) -> None:
        """Update all tracked mirrors with any new symlinks."""
        for run_path, mirror_path in self.run_mappings.items():
            if run_path.exists() and mirror_path.exists():
                self._update_mirror(run_path, mirror_path)

    def _update_mirror(self, run_path: Path, mirror_path: Path) -> None:
        """Create symlinks for any new items in the run directory."""
        for item in run_path.iterdir():
            if item.is_dir() and item.name in EXCLUDED_DIRS:
                continue
            link_path = mirror_path / item.name
            if not link_path.exists():
                link_path.symlink_to(item.absolute())
                logger.info(f"Added symlink: {item.name} in {mirror_path.name}")


if __name__ == "__main__":
    # Parent directories containing run subdirectories
    parent_dirs = [
        Path("/dais/fs/scratch/phih/alphanovo/runs/phih"),
        Path("/dais/fs/scratch/phih/alphanovo/runs/mleb"),
    ]
    target = "/dais/fs/scratch/phih/alphanovo/runs_sorted"

    # Create initial run mirrors for existing runs
    target_path = Path(target)
    target_path.mkdir(exist_ok=True)

    # Collect all run directories from all parent directories
    run_times: list[tuple[Path, float]] = []
    source_dirs: list[Path] = []

    for parent_dir in parent_dirs:
        if parent_dir.exists():
            # Each subdir of the parent is a source directory to watch
            subdirs = [d for d in parent_dir.iterdir() if d.is_dir()]
            source_dirs.extend(subdirs)
            # Collect runs from all source directories (excluding wandb directories)
            for source_dir in subdirs:
                run_times.extend(
                    (run_path, run_path.stat().st_ctime)
                    for run_path in source_dir.iterdir()
                    if run_path.is_dir() and run_path.name not in EXCLUDED_DIRS
                )

    # Sort all runs by creation time
    run_times.sort(key=lambda x: x[1])

    # Resolve all source_dirs for consistency with the handler
    source_dirs = [d.resolve() for d in source_dirs]

    # Create handler first so we can register existing mirrors
    event_handler = RunWatcher(source_dirs, target)

    # Create initial mirrors and register them with the handler
    for idx, (run_path, ctime) in enumerate(run_times):
        timestamp = datetime.fromtimestamp(ctime, tz=ZoneInfo(TIMEZONE)).strftime("%y-%m-%d_%H-%M-%S")
        username = get_username_from_run_path(run_path)
        subfolder = get_subfolder_from_run_path(run_path)
        entry_name = f"{idx:03d}_{timestamp}_{subfolder}_{username}_{run_path.name}"
        entry_path = target_path / entry_name
        if not entry_path.exists():
            create_run_mirror(run_path, entry_path)
            logger.info(f"Created initial run mirror: {entry_name}")
        # Register all mirrors (existing and new) for periodic updates
        event_handler.register_existing_mirror(run_path, entry_path)

    # Start watching all source directories
    # Use PollingObserver for network filesystems (inotify doesn't work on NFS/GPFS/Lustre)
    observer = PollingObserver(timeout=5)  # Poll every 5 seconds
    for source_dir in source_dirs:
        observer.schedule(event_handler, str(source_dir), recursive=False)
        logger.info(f"Watching: {source_dir}")
    observer.start()

    logger.info(f"Run mirrors created in {target}")
    logger.info("Watching for new runs and updating existing mirrors every 30 seconds")
    logger.info("Press Ctrl+C to stop")

    try:
        last_update = time.time()
        update_interval = 30  # seconds
        while True:
            time.sleep(1)
            # Periodically update existing mirrors with new symlinks
            if time.time() - last_update > update_interval:
                event_handler.update_all_mirrors()
                last_update = time.time()
    except KeyboardInterrupt:
        observer.stop()
    observer.join()
