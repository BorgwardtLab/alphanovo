"""Write text metadata atomically, preserving destination permissions."""

import os
import stat
import tempfile
from pathlib import Path


def _default_file_mode() -> int:
    """Return ordinary file permissions after applying the process umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def write_text_atomic(text: str, out: str | Path) -> None:
    """Write text atomically, preserving destination permissions.

    Failed writes raise an error and leave the previous file intact.

    Parameters
    ----------
    text : str
        Content to write.
    out : str | Path
        Final path. Its parent directory is created if missing.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(out.stat().st_mode) if out.exists() else _default_file_mode()
    fd, tmp = tempfile.mkstemp(dir=out.parent, prefix=f".{out.name}.")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, out)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
