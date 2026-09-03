"""Collect finished figure panels from every tree into ONE directory to composite from.

Panels are produced into three unrelated roots — the HLA per-dataset dirs, the shared HLA ``panels/``
dir, and the species benchmark's report dir — because each is written by a different pipeline. That is
fine for the pipelines and hostile to whoever assembles the figures, who otherwise has to remember
three paths and which of them is current.

This publishes a flat, self-describing snapshot instead. It is deliberately NOT a symlink farm:
Illustrator follows a copy reliably and a symlink into a pipeline dir silently changes underneath an
open document. The cost of copying is that a snapshot can go stale, so every publish writes
``MANIFEST.tsv`` recording each panel's source path, source mtime and SHA-256, and ``check`` re-hashes
the sources to say exactly which panels have drifted.

That staleness check is the whole point. The convention this replaces was a hand-populated
``report/compositing_figures/`` directory: 816 files copied in by hand, nothing in the repository
referencing it, and no way to tell that its newest content predated the pipeline it came from. A
snapshot you cannot verify is worse than three paths you have to remember.

    uv run python -m experiments.benchmark.publish_panels publish
    uv run python -m experiments.benchmark.publish_panels publish --group pxd6939
    uv run python -m experiments.benchmark.publish_panels check
"""

import hashlib
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import typer
from loguru import logger

from experiments.benchmark.registry import DEFAULT_RUNTAG
from experiments.benchmark.staging import bench_root

HLA_FIGURES = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/figures")
DEFAULT_DEST = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/composite")
MANIFEST_NAME = "MANIFEST.tsv"
#: Extensions published for each panel. SVG is deliberately excluded: PDF already carries editable
#: vector text for Illustrator, and shipping a third format only multiplies the asset count.
EXTENSIONS = ("pdf", "png")


@dataclass(frozen=True)
class PanelSource:
    """One directory contributing panels, and the glob selecting them.

    Attributes
    ----------
    directory : pathlib.Path
        Directory holding the rendered panels.
    pattern : str
        Glob applied per extension, with ``{ext}`` substituted. Explicit rather than ``*`` so a
        publish cannot silently pick up an unrelated panel that happens to land in a shared dir.
    """

    directory: Path
    pattern: str

    def paths(self) -> list[Path]:
        """Every panel this source contributes, sorted for a stable manifest."""
        found: list[Path] = []
        for extension in EXTENSIONS:
            found.extend(self.directory.glob(self.pattern.format(ext=extension)))
        return sorted(found)


def _species_report(runtag: str) -> Path:
    return bench_root(runtag) / "report" / "figures"


def groups(runtag: str) -> dict[str, list[PanelSource]]:
    """Publishable panel groups, keyed by the name passed to ``--group``.

    ``species`` covers the five- and nine-species benchmark cells; its main stacks are the composite
    panels and the per-cell bar legends are the shared keys those panels read against.
    """
    return {
        "pxd6939": [
            PanelSource(HLA_FIGURES / "hla_1" / "pxd6939_hla1", "pxd6939_hla1_*.{ext}"),
            PanelSource(HLA_FIGURES / "hla_2" / "pxd6939", "pxd6939_*.{ext}"),
            PanelSource(HLA_FIGURES / "panels", "pxd6939_*.{ext}"),
        ],
        "species": [
            PanelSource(_species_report(runtag), "main_precision_*_stack*.{ext}"),
            PanelSource(_species_report(runtag), "gallery_*_bar_legend.{ext}"),
        ],
    }


def _digest(path: Path) -> str:
    """SHA-256 of one file, read in chunks so a 100 MB PNG does not land in memory."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


#: Code that actually RENDERS panels. A panel older than the newest file here was produced by
#: superseded logic and cannot be trusted to reflect it, however faithfully the published copy
#: matches that stale render.
#:
#: Scoped deliberately, not to `experiments/benchmark` wholesale. This module lives there and only
#: copies files, so including it made editing the publisher invalidate every panel it publishes —
#: which is both wrong and the kind of false alarm that trains people to ignore the check.
CODE_INPUTS = (
    Path("experiments/immunopeptidomics"),
    Path("alphanovo/utils/figures"),
    Path("experiments/benchmark/report.py"),
    Path("experiments/benchmark/gallery_figures.py"),
    Path("experiments/benchmark/publication_figures.py"),
    Path("experiments/benchmark/species_precision_curves.py"),
    Path("experiments/benchmark/plotting.py"),
    Path("experiments/benchmark/figures.py"),
)

#: A file under those roots only counts as a renderer if it reaches for the figure toolkit. The
#: immunopeptidomics tree also holds the binding-predictor pipeline — materializers, rank joins,
#: assemblers — which writes parquet, never a panel. Editing one of those marked all 164 published
#: panels outdated three times in one afternoon, which is exactly the false alarm the scoping above
#: was meant to prevent, just one level deeper. Membership is derived from the source rather than
#: from a hand-kept exclusion list, so a new renderer is covered the day it is written.
_RENDERER_MARKERS = ("apply_panel_style", "save_tile", "save_legend_panel", "create_figure", "savefig")


def _renders_panels(path: Path) -> bool:
    """Whether a module draws figures, as opposed to preparing the data behind them."""
    try:
        source = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return any(marker in source for marker in _RENDERER_MARKERS)


def newest_code_mtime() -> tuple[float, Path | None]:
    """Most recent mtime across the rendering code, with the file responsible.

    Compiled artefacts are skipped: a ``__pycache__`` entry is rewritten by merely importing a
    module, which would make every panel look outdated after any unrelated run.
    """
    newest, culprit = 0.0, None
    for entry in CODE_INPUTS:
        candidates = entry.rglob("*.py") if entry.is_dir() else [entry]
        for path in candidates:
            if "__pycache__" in path.parts or not path.exists():
                continue
            if entry.is_dir() and not _renders_panels(path):
                continue
            mtime = path.stat().st_mtime
            if mtime > newest:
                newest, culprit = mtime, path
    return newest, culprit


def _manifest_rows(manifest: Path) -> list[tuple[str, str, str, str]]:
    if not manifest.exists():
        raise FileNotFoundError(f"no manifest at {manifest}; run `publish` first")
    rows = []
    for line in manifest.read_text().splitlines()[1:]:
        if line.strip():
            name, source, mtime, digest = line.split("\t")
            rows.append((name, source, mtime, digest))
    return rows


app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)


@app.command()
def publish(
    dest: Path = typer.Option(DEFAULT_DEST, help="Directory to publish into; created if absent."),
    group: list[str] = typer.Option(None, help="Groups to publish; repeatable. Default: all."),
    runtag: str = typer.Option(DEFAULT_RUNTAG, help="Suite run tag selecting the species report root."),
) -> None:
    """Copy every selected panel into one flat directory and write ``MANIFEST.tsv``."""
    available = groups(runtag)
    selected = list(group) if group else list(available)
    unknown = set(selected).difference(available)
    if unknown:
        raise typer.BadParameter(f"unknown group(s) {sorted(unknown)}; known: {sorted(available)}")

    dest.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, str, str, str]] = []
    collisions: dict[str, Path] = {}
    for name in selected:
        for source in available[name]:
            if not source.directory.is_dir():
                raise FileNotFoundError(f"panel source missing: {source.directory}")
            for path in source.paths():
                # A flat destination means two trees could contribute the same filename. Fail rather
                # than let one silently overwrite the other -- that is how a composite ends up mixing
                # a 12-model panel with the 6-model one it replaced.
                if path.name in collisions and collisions[path.name] != path:
                    raise ValueError(f"filename collision for {path.name}: {collisions[path.name]} and {path}")
                collisions[path.name] = path
                shutil.copy2(path, dest / path.name)
                stat = path.stat()
                rows.append((path.name, str(path), f"{stat.st_mtime:.0f}", _digest(path)))

    manifest = dest / MANIFEST_NAME
    body = "".join("\t".join(row) + "\n" for row in sorted(rows))
    manifest.write_text("name\tsource\tsource_mtime\tsource_sha256\n" + body)
    logger.info(f"published {len(rows)} files from groups {selected} -> {dest}")
    typer.echo(len(rows))


@app.command()
def check(
    dest: Path = typer.Option(DEFAULT_DEST, help="Published directory to verify."),
) -> None:
    """Report every way a published panel can be untrustworthy.

    Two independent failure modes, and conflating them is how a snapshot lies:

    DRIFTED
        The published copy no longer matches its source, i.e. the source was re-rendered after the
        publish. Caught by comparing SHA-256.
    OUTDATED
        The source itself predates the newest figure code, so it was produced by superseded logic. A
        copy can be a byte-perfect reproduction of a render that is months out of date, which is
        exactly the state this directory was published in on 2026-08-05: 58 of 68 PXD006939 panels
        matched their sources perfectly while showing none of the five baselines added that day.

    Exits non-zero on any of the three problems so it can gate an assembly step rather than being a
    courtesy warning nobody reads.
    """
    code_mtime, culprit = newest_code_mtime()
    drifted, outdated, missing, ok = [], [], [], 0
    for name, source, _mtime, digest in _manifest_rows(dest / MANIFEST_NAME):
        path = Path(source)
        if not path.exists():
            missing.append(name)
        elif _digest(path) != digest:
            drifted.append(name)
        elif path.stat().st_mtime < code_mtime:
            outdated.append(name)
        else:
            ok += 1
    for name in sorted(drifted):
        logger.warning(f"DRIFTED  {name} — source re-rendered since publish; re-run `publish`")
    for name in sorted(outdated):
        logger.warning(f"OUTDATED {name} — rendered before the current figure code; re-render it")
    for name in sorted(missing):
        logger.error(f"GONE     {name} — source no longer exists")
    if culprit is not None:
        rendered = time.strftime("%Y-%m-%d %H:%M", time.localtime(code_mtime))
        logger.info(f"newest figure code: {culprit} ({rendered})")
    logger.info(f"{ok} current, {len(drifted)} drifted, {len(outdated)} outdated, {len(missing)} missing")
    if drifted or outdated or missing:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
