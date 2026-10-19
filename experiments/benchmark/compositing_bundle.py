"""Assemble the figure, data and script bundle used to composite the paper figures.

Final figures are assembled by hand in Illustrator from standalone panels. Doing
that well needs three things at once: the panels, the numbers behind them, and
the code that drew them. They live in three different trees, and the suite root
is ~100 GB, so the bundle links rather than copies.

``--freeze`` copies the scripts instead, for a submission bundle that must keep
drawing the same panels after the worktree moves on.
"""

import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import typer
from loguru import logger

from alphanovo.utils.figures.fonts import MANUSCRIPT_FONT_FAMILY, MANUSCRIPT_FONT_URL
from experiments.benchmark.registry import DEFAULT_RUNTAG
from experiments.benchmark.staging import bench_root

REPO_ROOT = Path(__file__).resolve().parents[2]

# The modules that build or export a panel. Linked so a compositor can read what
# drew a figure without knowing the repository layout.
FIGURE_MODULES = (
    "report.py",
    "figures.py",
    "nine_species_composite.py",
    "publication_figures.py",
    "gallery_figures.py",
    "gallery_data.py",
    "plotting.py",
    "pr_reporting.py",
    "species_precision_curves.py",
)

# Suite-relative sources of every number a panel can show, bundled under data/.
DATA_SOURCES = {
    "master_table.csv": "master_table.csv",
    "coverage.csv": "coverage.csv",
    "bootstrap_summary.csv": "bootstrap/summary.csv",
    "metrics": "metrics",
    "psm": "psm",
    "bootstrap_results": "bootstrap/results",
}

# Rebuilding replaces only what the builder writes. Anything else a compositor has
# added beside them — a variant comparison, a hand-assembled draft — is left alone.
# "fonts" is listed although the builder no longer writes it: the faces are installed
# system-wide now, and keeping the entry reaps the directory older bundles still carry.
BUILDER_OWNED_ENTRIES = ("README.md", "figures", "data", "scripts", "fonts")


@dataclass(frozen=True)
class BundleProvenance:
    """Repository state that produced a bundle."""

    commit: str
    branch: str
    tracked_clean: bool
    built_at: str


def repository_provenance(repo_root: Path = REPO_ROOT) -> BundleProvenance:
    """Record the commit a bundle was built from, and whether it was clean.

    Parameters
    ----------
    repo_root : Path
        Repository or worktree to describe.

    Returns
    -------
    BundleProvenance
        Commit, branch, tracked-tree cleanliness and build timestamp.

    Raises
    ------
    RuntimeError
        If no ``git`` executable is on PATH, leaving the bundle unattributable.
    """
    executable = shutil.which("git")
    if executable is None:
        raise RuntimeError("no git on PATH: a bundle must record the commit that drew its panels")

    def git(*args: str) -> str:
        return subprocess.run(  # noqa: S603 - absolute executable, literal arguments
            [executable, "-C", str(repo_root), *args],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    status = git("status", "--porcelain", "--untracked-files=no")
    return BundleProvenance(
        commit=git("rev-parse", "HEAD"),
        branch=git("branch", "--show-current"),
        tracked_clean=not status,
        built_at=datetime.now(UTC).astimezone().isoformat(timespec="seconds"),
    )


def _link(source: Path, destination: Path) -> None:
    """Point ``destination`` at ``source``, replacing any previous entry."""
    if not source.exists():
        raise FileNotFoundError(f"bundle source is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or destination.exists():
        destination.unlink()
    destination.symlink_to(source)
    assert destination.resolve() == source.resolve()


def _panel_counts(figure_dir: Path) -> dict[str, int]:
    """Count exported panels per filename prefix, separator included."""
    stems = {path.stem for path in figure_dir.glob("*.pdf")}
    counts: dict[str, int] = {}
    for stem in stems:
        cut = min((stem.index(separator) for separator in "_-" if separator in stem), default=len(stem) - 1)
        prefix = stem[: cut + 1]
        counts[prefix] = counts.get(prefix, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


def _write_readme(
    bundle: Path,
    figure_dir: Path,
    root: Path,
    provenance: BundleProvenance,
    *,
    frozen: bool,
) -> None:
    """Describe the bundle, its provenance, and how to redraw a panel."""
    counts = _panel_counts(bundle / "figures")
    rows = "\n".join(f"| `{prefix}` | {count} |" for prefix, count in counts.items())
    extras = "".join(
        f"\n    {entry.name + '/':10} kept across rebuilds; see {entry.name}/README.md"
        for entry in sorted(bundle.iterdir())
        if entry.name not in BUILDER_OWNED_ENTRIES and entry.is_dir()
    )
    scripts = (
        "copied at build time, so they keep drawing these panels"
        if frozen
        else ("symlinked into a live worktree: panels regenerated after later commits may differ")
    )
    (bundle / "README.md").write_text(
        f"""# Compositing bundle — {root.name}

Panels, the numbers behind them, and the code that drew them. Entries are
symlinks unless noted: the suite root is large and the scripts must track the
repository rather than a stale copy.

Built {provenance.built_at} from `{provenance.branch}` at `{provenance.commit}`,
tracked tree {"clean" if provenance.tracked_clean else "DIRTY"}.

## Layout

    figures/   standalone panels, each as PDF and PNG
    data/      every number a panel can show
    scripts/   the modules that draw them, plus the repo root{extras}

## Fonts

Panels are set in **{MANUSCRIPT_FONT_FAMILY}**, the Arial-metric Apache-2.0 face, embedded as a
TrueType subset. Install it system-wide before opening a panel — {MANUSCRIPT_FONT_URL} —
because without it Illustrator reports the face missing and substitutes one with
different metrics, which moves every label. Text is never converted to outlines
(`pdf.fonttype: 42`, `svg.fonttype: "none"`), so labels stay selectable and
editable once the font is installed.

Matplotlib always writes a CID-keyed composite (`/Type0` over
`/CIDFontType2`) at `fonttype 42`, so `pdffonts` reports "CID TrueType" rather
than plain "TrueType". The only alternative its PDF backend offers is
`fonttype 3`, which is outlines.

## Panels

One panel per file, no panel letters, legends as separate files.

| prefix | panels |
| ------ | ------ |
{rows}

Source: `{figure_dir}`

## Data

| path | contents |
| ---- | -------- |
| `data/master_table.csv` | point estimates: model, dataset, species, metric, value |
| `data/bootstrap_summary.csv` | percentile intervals with replicate counts and seed |
| `data/bootstrap_results/` | per-group bundles: summary CSV, replicate NPZ, provenance JSON |
| `data/metrics/` | per-model scored metrics with provenance sidecars |
| `data/psm/` | per-PSM tables backing the precision-recall curves |
| `data/coverage.csv` | complete, partial and not-applicable model-cell pairs |

There is no per-panel source-data CSV. A number is traceable by joining
`master_table.csv` and `bootstrap_summary.csv` on
(model, dataset, species, metric).

## Redrawing

Render the catalog and the per-species precision curves concurrently. The two pipelines write to
separate directories and share a content-keyed bootstrap-band cache:

```bash
cd scripts/repo
uv run python -m experiments.benchmark.figures all \\
  --figure-dir <destination> \\
  --curve-dir <destination>/precision-curves \\
  --bootstrap-root {root}/bootstrap/results/spectrum \\
  --pooled-regime-root {root}/bootstrap/results/regime \\
  --supplementary-dir outputs/supplementary_figures \\
  --workers 64
```

On SLURM, `uv run python -m alphanovo.cli.submit benchmark/render` runs that command with the configured
CPU and memory request, then rebuilds this compositing bundle after every panel is present.

Colours, markers and display names come from
`alphanovo/utils/figures/baselines.yaml` and `plotting.py`, so a model keeps one
colour and one glyph across every panel. Change them there, never per script.

## Caveats

- Scripts are {scripts}.
- Copying this tree elsewhere needs `rsync -L` or `cp -rL` to dereference the
  links; `figures/` alone is what Illustrator needs.
- Rebuild with `python -m experiments.benchmark.compositing_bundle`.
""",
        encoding="utf-8",
    )


def build_bundle(
    runtag: str = DEFAULT_RUNTAG,
    bundle: Path | None = None,
    figure_dir: Path | None = None,
    *,
    freeze: bool = False,
) -> Path:
    """Assemble the compositing bundle for one suite run.

    Parameters
    ----------
    runtag : str
        Suite run tag selecting the benchmark root.
    bundle : Path, optional
        Destination. Defaults to ``<root>/report/compositing``.
    figure_dir : Path, optional
        Exported panels. Defaults to ``<root>/report/figures``.
    freeze : bool, optional
        Copy the drawing modules instead of linking them.

    Returns
    -------
    Path
        The bundle directory.

    Raises
    ------
    FileNotFoundError
        If the panels or any registered data source are absent.
    """
    root = bench_root(runtag)
    figure_dir = figure_dir or root / "report" / "figures"
    bundle = bundle or root / "report" / "compositing"
    if not figure_dir.is_dir():
        raise FileNotFoundError(f"no exported panels at {figure_dir}")

    for name in BUILDER_OWNED_ENTRIES:
        entry = bundle / name
        if entry.is_symlink() or entry.is_file():
            entry.unlink()
        elif entry.is_dir():
            shutil.rmtree(entry)
    bundle.mkdir(parents=True, exist_ok=True)
    _link(figure_dir, bundle / "figures")
    for name, relative in DATA_SOURCES.items():
        _link(root / relative, bundle / "data" / name)

    scripts = bundle / "scripts"
    scripts.mkdir()
    for name in FIGURE_MODULES:
        source = REPO_ROOT / "experiments" / "benchmark" / name
        if freeze:
            shutil.copy2(source, scripts / name)
        else:
            _link(source, scripts / name)
    _link(REPO_ROOT, scripts / "repo")

    provenance = repository_provenance()
    _write_readme(bundle, figure_dir, root, provenance, frozen=freeze)

    dangling = [path for path in bundle.rglob("*") if path.is_symlink() and not path.exists()]
    if dangling:
        raise FileNotFoundError(f"bundle has {len(dangling)} dangling links; first: {dangling[0]}")
    logger.info(f"bundle at {bundle}: {len(list((bundle / 'figures').glob('*.pdf')))} panels")
    return bundle


app = typer.Typer(add_completion=False)


@app.command()
def main(
    runtag: str = typer.Option(DEFAULT_RUNTAG, "--runtag", help="Suite run tag."),
    bundle: Path = typer.Option(None, "--bundle", help="Destination; defaults to <root>/report/compositing."),
    figure_dir: Path = typer.Option(None, "--figure-dir", help="Panels; defaults to <root>/report/figures."),
    freeze: bool = typer.Option(False, "--freeze", help="Copy the drawing modules instead of linking them."),  # noqa: FBT001, FBT003
) -> None:
    """Rebuild the compositing bundle for a suite run."""
    destination = build_bundle(runtag, bundle, figure_dir, freeze=freeze)
    typer.echo(f"{destination}{os.sep}")


if __name__ == "__main__":
    app()
