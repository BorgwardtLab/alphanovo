"""One place that knows how to invoke every MHC binding predictor.

Two kinds of dependency, handled differently because they have to be:

* **Python predictors** (MHCflurry, MHCnuggets, peptdeep, BigMHC's runner) live in the pixi manifest at
  ``envs/mhc_predictors/pixi.toml``, one environment each -- they pin mutually exclusive numpy/pandas/TF
  versions, so they cannot share a solve. Call them through :func:`predictor_python`.
* **Licence-gated binaries** (NetMHCpan-4.2, NetMHCIIpan-4.3, MixMHCpred, MixMHC2pred) and the BigMHC source
  checkout cannot be redistributed through any package index, so they stay as installed trees under
  ``$IMMUNO``. Their paths are constants here rather than repeated in every ``add_*`` script.

Nothing in this module resolves anything lazily or silently: a missing predictor raises, because a benchmark
that quietly drops one predictor changes every consensus number it feeds.
"""

import os
import shutil
import subprocess
from pathlib import Path

IMMUNO = Path("/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics")
PIXI_MANIFEST = Path(__file__).resolve().parents[1] / "envs" / "mhc_predictors" / "pixi.toml"
# pixi is a per-user install, so a batch job that did not inherit the submitting shell's PATH still needs to
# find it. Lookup order is explicit: PATH, then the default user install, then fail loudly.
PIXI_FALLBACK = Path.home() / ".pixi" / "bin" / "pixi"

# Licence-gated installs: obtained per-user from DTU (NetMHC*) and the Gfeller lab (MixMHC*).
NETMHCPAN = IMMUNO / "netmhcpan4.2" / "netMHCpan-4.2" / "netMHCpan"
NETMHCIIPAN = Path(os.environ.get("NETMHCIIPAN_HOME", str(IMMUNO / "netMHCIIpan-4.3"))) / "netMHCIIpan"
MIXMHCPRED = IMMUNO / "MixMHCpred" / "MixMHCpred"
MIXMHCPRED_ALLELES = IMMUNO / "MixMHCpred" / "lib" / "alleles_list.txt"
BIGMHC_SRC = IMMUNO / "bigmhc" / "src"

PIXI_ENVS = ("mhcflurry", "mhcnuggets", "peptdeep", "bigmhc")


def predictor_python(env: str) -> list[str]:
    """Command prefix that runs ``python`` inside one predictor's pixi environment.

    Parameters
    ----------
    env : str
        Environment name, one of :data:`PIXI_ENVS`.

    Returns
    -------
    list[str]
        Argv prefix to prepend to the script and its arguments.

    Raises
    ------
    ValueError
        If ``env`` is not one of the manifest's environments.
    FileNotFoundError
        If the ``pixi`` executable is not on PATH.

    Example
    -------
    >>> from experiments.immunopeptidomics.shared.predictor_envs import predictor_python
    >>> predictor_python("peptdeep")[-3:]
    ['-e', 'peptdeep', 'python']
    """
    if env not in PIXI_ENVS:
        raise ValueError(f"unknown predictor env {env!r}; manifest defines {PIXI_ENVS}")
    found = shutil.which("pixi")
    pixi = found or (str(PIXI_FALLBACK) if PIXI_FALLBACK.exists() else None)
    if pixi is None:
        raise FileNotFoundError(f"pixi not on PATH and not at {PIXI_FALLBACK}; install it to run predictors")
    return [pixi, "run", "--manifest-path", str(PIXI_MANIFEST), "-e", env, "python"]


def require(*paths: Path) -> None:
    """Raise unless every licence-gated predictor path exists, naming the ones that do not."""
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"predictor install(s) missing: {', '.join(missing)}")


def run_predictor(env: str, script: Path | str, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run ``script`` with ``args`` inside a predictor's pixi environment.

    Parameters
    ----------
    env : str
        Environment name, one of :data:`PIXI_ENVS`.
    script : Path | str
        Script path, passed to the environment's interpreter.
    *args : str
        Arguments forwarded to the script.
    check : bool
        Raise ``CalledProcessError`` on a non-zero exit.

    Returns
    -------
    subprocess.CompletedProcess
        Captured stdout/stderr as text.
    """
    cmd = [*predictor_python(env), str(script), *args]
    return subprocess.run(cmd, capture_output=True, text=True, check=check)  # noqa: S603
