"""Generic per-species runner that drives each competitor in its own pixi environment."""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from experiments.benchmark.registry import DatasetCell, ModelSpec

_EXT = {"mztab": "mztab", "csv": "csv", "tsv": "tsv"}
#: Single pixi workspace holding one named environment per external tool.
#: ``ModelSpec.env`` is the environment name inside it, not a directory.
MANIFEST = Path("experiments/benchmark/envs/pixi.toml")


def output_ext(model: ModelSpec) -> str:
    """File extension for this model's raw prediction output.

    Parameters
    ----------
    model : ModelSpec
        The model whose output format drives the extension lookup.

    Returns
    -------
    str
        File extension string (e.g. ``"mztab"``, ``"csv"``, ``"tsv"``).
    """
    return _EXT[model.output_format]


def build_run_command(model: ModelSpec, mgf: Path, out: Path) -> list[str]:
    """Build one isolated competitor command for one MGF.

    Every competitor runs through the one shared pixi workspace at
    :data:`MANIFEST`; ``model.env`` selects the named environment inside it via
    ``--environment``. That workspace re-exports ``$PIXI_PROJECT_ROOT`` per
    environment as ``<envs>/<env>``, so ``run_cmd`` strings that reference it
    resolve to the tool's own directory exactly as they did when each tool had
    its own manifest.

    Parameters
    ----------
    model : ModelSpec
        Competitor model with a configured command and environment.
    mgf : pathlib.Path
        Exact input MGF path.
    out : pathlib.Path
        Exact prediction output path.

    Returns
    -------
    list[str]
        One ``pixi run`` invocation, scoping the native runtime with
        ``--environment``.

    Raises
    ------
    ValueError
        If the model has no configured command or environment, or its command
        requires a checkpoint that is not configured.
    """
    if not model.run_cmd or not model.env:
        raise ValueError(f"{model.name} missing run_cmd/env")
    if "{ckpt}" in model.run_cmd and model.checkpoint is None:
        raise ValueError(f"{model.name} missing checkpoint required by run_cmd")
    inner = model.run_cmd.format(
        mgf=shlex.quote(str(mgf)),
        out=shlex.quote(str(out)),
        ckpt=shlex.quote(model.checkpoint) if model.checkpoint is not None else "",
        **{name: shlex.quote(path) for name, path in model.auxiliary_checkpoints},
    )
    # --frozen --no-install: never let `pixi run` mutate a benchmark environment. Several envs are
    # only partly pixi-managed -- ctc, adanovo and helixnovo have their upstream stack pip-installed
    # by setup.sh from the authors' requirements.txt -- so pixi sees unmanaged packages and tries to
    # "update PyPI packages" whenever its cache is cold, which is every fresh compute node. On
    # 2026-08-05 that half-replaced ctc's pinned numpy==1.23.5 with numpy 2.2.6 and left the package
    # unimportable, failing every RefineNovo task with "Failed to update PyPI packages". A benchmark
    # environment is built once by setup.sh and must be read-only thereafter: a run that cannot use
    # the env as built has to fail loudly, not silently re-resolve it under the model.
    pixi_args = ["pixi", "run", "--frozen", "--no-install"]
    if model.pixi_as_is:
        pixi_args.append("--as-is")
    # Login profiles can prepend host pyenv shims after pixi activates the author
    # environment. Preserve the activated PATH instead of reloading user profiles.
    pixi_args.extend(["--manifest-path", str(MANIFEST), "--environment", model.env, "bash", "-c", inner])
    return pixi_args


def build_run_commands(model: ModelSpec, cell: DatasetCell, pred_dir: Path) -> list[list[str]]:
    """One native ``pixi run`` command per species MGF in the cell.

    Output file is ``<pred_dir>/<species>.<ext>`` so scoring pairs it with
    ``<species>.mgf`` by name.

    Parameters
    ----------
    model : ModelSpec
        Model to run; must have ``run_cmd`` and ``env`` set.
    cell : DatasetCell
        Dataset cell whose ``mgf_dir`` contains per-species ``.mgf`` files.
    pred_dir : Path
        Directory where per-species prediction files will be written.

    Returns
    -------
    list[list[str]]
        One native command per species MGF, sorted by stem.

    Raises
    ------
    ValueError
        If ``model.run_cmd`` or ``model.env`` is falsy, or if the checkpoint is
        not applicable to ``cell``.
    """
    if not model.run_cmd or not model.env:
        raise ValueError(f"{model.name} missing run_cmd/env")
    if not model.applies_to(cell.key):
        raise ValueError(f"{model.name} is not applicable to {cell.key}")
    return [
        build_run_command(model, mgf, pred_dir / f"{mgf.stem}.{output_ext(model)}")
        for mgf in sorted(Path(cell.mgf_dir).glob("*.mgf"))
    ]


def run_commands_allowing_progress(commands: list[list[str]]) -> int:
    """Run every species command and report failure if any child fails.

    Parameters
    ----------
    commands : list[list[str]]
        Child commands to execute in order.

    Returns
    -------
    int
        Zero when every child succeeds, otherwise one after all commands have
        had an opportunity to run.
    """
    failures: list[int] = []
    for command in commands:
        print("RUN:", command[-1][:120], flush=True)
        result = subprocess.run(command, check=False)  # noqa: S603
        print("  rc", result.returncode, flush=True)
        if result.returncode != 0:
            failures.append(result.returncode)
    if failures:
        print(f"{len(failures)} species failed; return codes: {failures}", file=sys.stderr, flush=True)
        return 1
    return 0
