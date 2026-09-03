"""Stage the five-species cell's source acquisitions into the benchmark suite.

The published cell ships HDF/MGF/Arrow but not the acquisitions they were built from, and the
acquisitions are what carry per-spectrum isolation windows. Anything that needs a window --
``precursor_match_mode='window'`` scoring, or a ppm/window ablation -- has to start here.

Sources are read from the read-only project pool and copied under the suite root; nothing is ever
written back to the project pool.

Two commands, because resolution and copying fail for different reasons and at different cost:

``resolve``
    Map every ``raw_name`` in each cell HDF to a file on disk and record the plan. Cheap, and the
    place where a naming mismatch surfaces as a named missing run rather than a silent gap.

``stage``
    Copy one species' files and verify each by size. Separated so it can run per-species as an
    array task, since the whole set is ~62 GiB.
"""

import json
import shutil
from pathlib import Path

import h5py
import typer
from loguru import logger

app = typer.Typer(add_completion=False, help=__doc__)

SUITE = Path("/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite")
CELL_HDF = SUITE / "suite_20260628/curated/five_v083_deleaked/hdf"
PROJECTS = Path("/fs/pool/pool-mann-projects/metaptcm/projects")
STAGE_ROOT = SUITE / "raw_sources"
PLAN_PATH = STAGE_ROOT / "copy_plan.json"
SPECTRA_SUFFIXES = {".raw", ".mzml"}


def _decode(values: object) -> list[str]:
    return [v.decode() if isinstance(v, bytes) else str(v) for v in values]  # type: ignore[union-attr]


def _match_key(name: str) -> str:
    """Collapse the difference between an HDF ``raw_name`` and its file on disk.

    muller_2020 records ``..._Phaeodactylum_tricornutum+iRT_F1`` while the file is
    ``..._Phaeodactylum_tricornutumiRT_F1.raw``. The ``+`` is an annotation artefact that exists in
    no filename, so matching on the stripped, case-folded form is what makes the two agree. Without
    this every muller_2020 run reads as missing.
    """
    return name.replace("+", "").lower()


@app.command()
def resolve(plan_path: Path = typer.Option(PLAN_PATH, help="Where to write the resolved plan")) -> None:
    """Map each cell HDF's acquisitions to source files and record the plan."""
    plan: dict[str, dict] = {}
    for hdf in sorted(CELL_HDF.glob("*.hdf")):
        with h5py.File(hdf, "r") as handle:
            frame = handle["library/precursor_df"]
            spectra = frame["sequence"].shape[0]
            projects = sorted(set(_decode(frame["metadata_project_name"][:])))
            raw_names = sorted(set(_decode(frame["raw_name"][:])))

        index: dict[str, Path] = {}
        for project in projects:
            for path in (PROJECTS / project).rglob("*"):
                if path.is_file() and path.suffix.lower() in SPECTRA_SUFFIXES:
                    index.setdefault(_match_key(path.stem), path)

        found: list[Path] = []
        missing: list[str] = []
        for name in raw_names:
            hit = index.get(_match_key(name))
            if hit is None:
                missing.append(name)
            else:
                found.append(hit)

        plan[hdf.stem] = {
            "spectra": spectra,
            "projects": projects,
            "acquisitions": len(raw_names),
            "bytes": sum(path.stat().st_size for path in found),
            "missing": missing,
            "files": sorted(str(path) for path in found),
        }
        logger.info(
            f"{hdf.stem}: {len(found)}/{len(raw_names)} acquisitions, "
            f"{plan[hdf.stem]['bytes'] / 2**30:.1f} GiB{', MISSING ' + str(len(missing)) if missing else ''}"
        )

    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2))
    total = sum(entry["bytes"] for entry in plan.values())
    logger.info(f"plan written to {plan_path}: {total / 2**30:.1f} GiB total")


@app.command()
def stage(
    species: str = typer.Argument(..., help="Cell species whose acquisitions to copy"),
    plan_path: Path = typer.Option(PLAN_PATH, help="Plan produced by `resolve`"),
) -> None:
    """Copy one species' acquisitions under the suite root, verifying each by size."""
    plan = json.loads(plan_path.read_text())
    if species not in plan:
        raise typer.BadParameter(f"{species!r} is not in the plan; have {sorted(plan)}")
    entry = plan[species]
    if entry["missing"]:
        raise RuntimeError(f"{species} has unresolved acquisitions, refusing to stage: {entry['missing']}")

    copied = skipped = 0
    for source_str in entry["files"]:
        source = Path(source_str)
        # Mirror <project>/<acquisition-dir>/<file> so the staged tree reads like its origin. The
        # project is the first component under PROJECTS, not `source.parent.parent`: every project
        # nests its acquisitions under `raw_data/`, so walking up two levels names that instead and
        # collapses every project into one `raw_data/` directory.
        project = source.relative_to(PROJECTS).parts[0]
        destination = STAGE_ROOT / project / source.parent.name / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        expected = source.stat().st_size
        if destination.is_file() and destination.stat().st_size == expected:
            skipped += 1
            continue
        shutil.copy2(source, destination)
        actual = destination.stat().st_size
        if actual != expected:
            raise RuntimeError(f"size mismatch for {destination}: expected {expected}, got {actual}")
        copied += 1
        logger.info(f"copied {source.name} ({expected / 2**30:.2f} GiB)")

    logger.info(f"{species}: {copied} copied, {skipped} already present, {entry['acquisitions']} total")


if __name__ == "__main__":
    app()
