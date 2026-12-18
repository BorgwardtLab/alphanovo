"""Provide the .NET runtime that reads Thermo raw files, downloading it on first use."""

import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from clr_loader import find_dotnet_root
from loguru import logger

from alphanovo.utils.checkout import checkout_root

DOTNET_MAJOR_MIN = 8
DOTNET_CHANNEL = "8.0"
DOTNET_DOWNLOAD_URL = "https://aka.ms/dotnet/{channel}/dotnet-runtime-{platform}.tar.gz"
DOTNET_RUNTIME_ENV = "ALPHARAW_DOTNET_RUNTIME"
_SYSTEMS = {"darwin": "osx", "linux": "linux"}
_ARCHITECTURES = {"arm64": "arm64", "aarch64": "arm64", "x86_64": "x64", "amd64": "x64"}


def default_install_dir() -> Path:
    """Return where a downloaded .NET runtime goes.

    Returns
    -------
    pathlib.Path
        ``.dotnet/`` at the root of a source checkout, or ``alphanovo/dotnet`` in the user's cache directory
        (``$XDG_CACHE_HOME`` if it is absolute, as the XDG specification requires, else ``~/.cache``) for an
        installed package.

    Example
    -------
    >>> from alphanovo.utils.dotnet import default_install_dir
    >>> default_install_dir().name in {".dotnet", "dotnet"}
    True
    """
    checkout = checkout_root()
    if checkout is not None:
        return checkout / ".dotnet"
    xdg_cache_home = Path(os.environ.get("XDG_CACHE_HOME", ""))
    cache = xdg_cache_home if xdg_cache_home.is_absolute() else Path.home() / ".cache"
    return cache / "alphanovo" / "dotnet"


def has_dotnet_runtime(dotnet_root: Path) -> bool:
    """Check a .NET installation for a runtime that loads Thermo's .NET 8 reader.

    Parameters
    ----------
    dotnet_root : pathlib.Path
        Root directory of a .NET installation.

    Returns
    -------
    bool
        True if ``dotnet_root`` holds a ``Microsoft.NETCore.App`` runtime of version 8 or newer.

    Example
    -------
    >>> from pathlib import Path
    >>> from alphanovo.utils.dotnet import has_dotnet_runtime
    >>> has_dotnet_runtime(Path("/nonexistent"))
    False
    """
    runtime_dir = dotnet_root / "shared" / "Microsoft.NETCore.App"
    if not runtime_dir.is_dir():
        return False
    majors = [version.name.split(".")[0] for version in runtime_dir.iterdir() if version.is_dir()]
    return any(major.isdigit() and int(major) >= DOTNET_MAJOR_MIN for major in majors)


def dotnet_platform() -> str:
    """Return Microsoft's name for this machine's operating system and processor.

    Downloaded runtimes are kept apart by this name, since a home directory shared by x64 and ARM64 nodes
    needs one native runtime for each.

    Returns
    -------
    str
        The platform part of the runtime archive name, such as ``linux-x64`` or ``osx-arm64``.

    Raises
    ------
    RuntimeError
        If Microsoft publishes no runtime archive that this function knows for the machine.

    Example
    -------
    >>> import sys
    >>> from alphanovo.utils.dotnet import dotnet_platform
    >>> sys.platform == "win32" or dotnet_platform() in {"linux-x64", "linux-arm64", "osx-x64", "osx-arm64"}
    True
    """
    machine = platform.machine().lower()
    if sys.platform not in _SYSTEMS or machine not in _ARCHITECTURES:
        raise RuntimeError(
            f"No automatic .NET download for {sys.platform}/{machine}. Install a .NET {DOTNET_MAJOR_MIN} runtime "
            "from https://dotnet.microsoft.com/download and set DOTNET_ROOT to its directory."
        )
    return f"{_SYSTEMS[sys.platform]}-{_ARCHITECTURES[machine]}"


def dotnet_download_url() -> str:
    """Return the download address of the .NET runtime for this machine.

    Returns
    -------
    str
        Address of the runtime archive for the operating system and processor.
    """
    return DOTNET_DOWNLOAD_URL.format(channel=DOTNET_CHANNEL, platform=dotnet_platform())


def install_dotnet_runtime(install_dir: Path) -> None:
    """Download Microsoft's .NET runtime archive and unpack it into ``install_dir``.

    The archive is unpacked next to ``install_dir`` and moved into place at the end,
    so an interrupted download leaves no partial installation. A runtime that another
    process installed in the meantime is kept.

    Parameters
    ----------
    install_dir : pathlib.Path
        Directory that will hold the runtime. Its parent is created if missing.

    Raises
    ------
    RuntimeError
        If the download fails, for example on a machine without internet access.
    """
    url = dotnet_download_url()
    install_dir.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"No .NET {DOTNET_MAJOR_MIN} runtime found. Downloading it once from {url} to {install_dir}.")
    with tempfile.TemporaryDirectory(dir=install_dir.parent) as staging:
        archive = Path(staging) / "dotnet.tar.gz"
        unpacked = Path(staging) / "dotnet"
        try:
            with urllib.request.urlopen(url) as response, archive.open("wb") as handle:  # noqa: S310 # Fixed https address.
                shutil.copyfileobj(response, handle)
        except OSError as error:
            raise RuntimeError(
                f"Could not download the .NET runtime from {url}. On a machine without internet access, unpack that "
                f"archive into {install_dir} or set DOTNET_ROOT to an installed .NET {DOTNET_MAJOR_MIN} runtime."
            ) from error
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        if has_dotnet_runtime(install_dir):
            return
        if install_dir.exists():
            shutil.rmtree(install_dir)
        unpacked.rename(install_dir)


def ensure_dotnet_runtime() -> None:
    """Make a .NET runtime available to alpharaw before it is imported.

    alpharaw picks its .NET backend once, at import. This function selects the
    Mono-free ``coreclr`` backend unless ``ALPHARAW_DOTNET_RUNTIME`` names another,
    and points ``DOTNET_ROOT`` at a runtime: an installed one if there is one,
    otherwise a copy downloaded on first use to ``<default_install_dir()>/<platform>``,
    with the platform from :func:`dotnet_platform`. Windows keeps alpharaw's default, the
    built-in .NET Framework.

    Raises
    ------
    RuntimeError
        If ``DOTNET_ROOT`` is set and holds no runtime of version 8 or newer.
    """
    if sys.platform == "win32":
        return
    if os.environ.setdefault(DOTNET_RUNTIME_ENV, "coreclr") != "coreclr":
        return
    if "DOTNET_ROOT" in os.environ:
        if not has_dotnet_runtime(Path(os.environ["DOTNET_ROOT"])):
            raise RuntimeError(
                f"DOTNET_ROOT={os.environ['DOTNET_ROOT']} holds no .NET runtime of version {DOTNET_MAJOR_MIN} or newer."
            )
        return
    try:
        if has_dotnet_runtime(find_dotnet_root()):
            return
    except RuntimeError:
        logger.debug("No system .NET installation found.")
    install_dir = default_install_dir() / dotnet_platform()
    if not has_dotnet_runtime(install_dir):
        install_dotnet_runtime(install_dir)
    os.environ["DOTNET_ROOT"] = str(install_dir)
