"""Collect finished figure panels from every tree into ONE directory to composite from.

Panels are produced into three unrelated roots — the HLA per-dataset dirs, the shared HLA ``panels/``
dir, and the species benchmark's report dir — because each is written by a different pipeline. That is
fine for the pipelines and hostile to whoever assembles the figures, who otherwise has to remember
three paths and which of them is current.

This publishes a flat, self-describing snapshot instead. It is deliberately NOT a symlink farm:
Illustrator follows a copy reliably and a symlink into a pipeline dir silently changes underneath an
open document. Every publish writes ``MANIFEST.tsv`` recording source panel paths;
``check`` checks the publication structure, not content authenticity or source freshness.

    uv run python -m experiments.benchmark.publish_panels publish
    uv run python -m experiments.benchmark.publish_panels publish --group pxd6939
    uv run python -m experiments.benchmark.publish_panels check
"""

import shutil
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


def _manifest_rows(manifest: Path) -> list[tuple[str, str]]:
    if not manifest.exists():
        raise FileNotFoundError(f"no manifest at {manifest}; run `publish` first")
    lines = manifest.read_text().splitlines()
    header = "name\tsource"
    if not lines or lines[0] != header:
        raise ValueError(f"unsupported publication manifest: {manifest}; run `publish` again")
    rows = []
    for line in lines[1:]:
        if line.strip():
            name, source = line.split("\t")
            if not name or name in {".", ".."} or Path(name).name != name:
                raise ValueError(f"unsafe panel filename in manifest: {name}")
            rows.append((name, source))
    if not rows or len({row[0] for row in rows}) != len(rows):
        raise ValueError(f"empty or duplicate publication manifest: {manifest}")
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

    rows: list[tuple[str, str]] = []
    collisions: dict[str, Path] = {}
    for name in selected:
        for source in available[name]:
            if not source.directory.is_dir():
                raise FileNotFoundError(f"panel source missing: {source.directory}")
            paths = source.paths()
            if not paths:
                raise ValueError(f"no panels matched {source.directory}/{source.pattern}")
            for path in paths:
                # A flat destination means two trees could contribute the same filename. Fail rather
                # than let one silently overwrite the other -- that is how a composite ends up mixing
                # a 12-model panel with the 6-model one it replaced.
                if path.name in collisions and collisions[path.name] != path:
                    raise ValueError(f"filename collision for {path.name}: {collisions[path.name]} and {path}")
                collisions[path.name] = path
                rows.append((path.name, str(path.resolve())))

    dest.mkdir(parents=True, exist_ok=True)
    for name, source in rows:
        shutil.copy2(source, dest / name)

    manifest = dest / MANIFEST_NAME
    body = "".join("\t".join(row) + "\n" for row in sorted(rows))
    manifest.write_text("name\tsource\n" + body)
    logger.info(f"published {len(rows)} files from groups {selected} -> {dest}")
    typer.echo(len(rows))


def _validate_published_row(dest: Path, row: tuple[str, str]) -> None:
    name, _source = row
    if not (dest / name).is_file():
        raise ValueError("published panel is missing")


@app.command()
def check(
    dest: Path = typer.Option(DEFAULT_DEST, help="Published directory to verify."),
) -> None:
    """Check manifest structure and the presence of every published panel."""
    errors = []
    rows = _manifest_rows(dest / MANIFEST_NAME)
    for row in rows:
        try:
            _validate_published_row(dest, row)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"{row[0]}: {error}")
    for error in errors:
        logger.error(error)
    logger.info("{} present, {} rejected", len(rows) - len(errors), len(errors))
    if errors:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
