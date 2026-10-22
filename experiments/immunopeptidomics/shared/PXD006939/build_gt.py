"""PXD006939 ground truth for both HLA classes, from the Chong-2018 reproduction speclib HDFs.

Two source variants share this builder:

* ``build`` reads the complete 1% FDR reproduction (957,626 class-I and 478,032 class-II PSMs).
* ``build-deleaked`` reads the 10% peptide-hash holdout built for the MetaPTCM v0.8.3 holdout training
  split (94,523 class-I and 47,261 class-II PSMs). Those spectra are absent from training, including
  spectra assigned a conflicting training label.

Nothing is re-searched, re-scored, re-FDR'd, deduplicated or length-filtered. Both sources retain the
reproduction's precursor rows and validated ``sequence``, ``mods``, ``mod_sites`` chemistry;
the builder adds ``scan = spec_idx + 1``, sample genotype columns from the corresponding
``samples.csv``, ``peptide_unmod`` and ``nAA``. Missing chemistry columns are fatal.

**Spectrum index convention.** The reproduction's ``spec_idx`` is one less than the ``scan`` our
predictions are keyed on, so this writes ``scan = spec_idx + 1``. That offset was established by joining
against the previous ground truth on twelve runs across both classes: it reaches 98.6-99.3% peptide
agreement while the zero and minus-one offsets reach 1.7-2.3%. The residual ~1% is genuine search-engine
and modification-set disagreement, not misalignment. :func:`verify_offset` re-runs that check against any
earlier ground-truth parquet.

The complete reproduction covers 97 runs (54 class I + 43 class II) under one search configuration:
MSFragger 4.3 + MSBooster + Percolator (FragPipe 23.1), unspecific digest, 6 ppm precursor / 20 ppm
fragment, 8-25 aa, 1% peptide / ion / PSM FDR, no fixed modifications and variable carbamidomethyl.

    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build-deleaked
    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt verify-offset \\
        --previous /path/to/old_gt.parquet --hla-class I
"""

import os
import re
import stat
import tempfile
from pathlib import Path

import h5py
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from external_model_evals.peptide import _canonicalize_reference_row

# Both source directories are inputs. The full reproduction is owned by another group; the strict
# heldout subset is a released dataset artifact. Derived parquets always land in benchmark output dirs.
REPRO_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking")
DELEAKED_REPRO_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/PXD006939_deleaked")
SAMPLES_CSV = REPRO_DIR / "samples.csv"
DELEAKED_EXPECTED_ROWS = {"I": 94_523, "II": 47_261}
CLASS_COLUMNS = {
    "I": ("rawbase", "scan", "sequence", "mods", "mod_sites", "peptide_unmod", "nAA", "sample", "hla"),
    "II": ("rawbase", "scan", "sequence", "mods", "mod_sites", "peptide_unmod", "nAA", "sample", "dr"),
}
type ClassBuild = tuple[pd.DataFrame, Path, str, int]

# The reproduction's spec_idx is zero-based over the run's MS2 spectra; our predictions are keyed one
# higher. Verified empirically, see the module docstring and `verify_offset`.
SCAN_OFFSET = 1

# No length filtering happens here. The ground truth is the reproduction's PSM table verbatim (8-25 aa as
# searched); restricting to a class-I ligand window is an analysis choice and belongs to whichever figure
# makes it, not to the ground truth. `MIN_LEN`/`MAX_LEN` in the per-class path modules carry that window.

# Chong 2018 supplemental Table S1 is transcribed verbatim into samples.csv, quirks included: RA957 carries
# `B*39.01` with a period where the colon belongs. Repairing it here rather than in the source table keeps
# the provenance honest while still emitting allele names NetMHCpan will accept.
ALLELE_RE = re.compile(r"^[A-C]\*\d{2}:\d{2}$|^DRB1\*\d{2}:\d{2}$")

app = typer.Typer(add_completion=False, help=__doc__)


def reject_source_dir(
    *paths: Path,
    source_dirs: tuple[Path, ...] = (),
) -> None:
    """Raise if any output path resolves inside an immutable input directory.

    Parameters
    ----------
    *paths : Path
        Candidate output paths.
    source_dirs : tuple[Path, ...], optional
        Additional runtime input roots. Both canonical source roots are always protected.

    Raises
    ------
    ValueError
        If an output is inside an input directory.
    """
    immutable_roots = (REPRO_DIR, DELEAKED_REPRO_DIR, *source_dirs)
    resolved_paths = [(path, path.resolve()) for path in paths]
    for source_dir in immutable_roots:
        source = source_dir.resolve()
        for path, resolved_path in resolved_paths:
            if source == resolved_path or source in resolved_path.parents:
                raise ValueError(f"{path} is inside the read-only source directory {source}")


def parse_alleles(cell: object) -> list[str]:
    """Allele names from one comma-separated ``samples.csv`` typing cell, deduplicated in order.

    Parameters
    ----------
    cell : object
        Cell value; missing typing is ``NaN`` or the literal ``n.a``.

    Returns
    -------
    list[str]
        Unique allele names in source order, or an empty list for missing typing.

    Raises
    ------
    ValueError
        If a non-empty cell contains no allele matching the expected pattern.
    """
    if not isinstance(cell, str) or cell.strip().lower() in {"", "nan", "n.a", "n/a"}:
        return []
    out, bad = [], []
    for token in cell.split(","):
        allele = token.strip().replace(".", ":")
        if not ALLELE_RE.match(allele):
            bad.append(token.strip())
            continue
        if allele not in out:
            out.append(allele)
    if not out:
        raise ValueError(f"no well-formed allele in typing cell {cell!r}")
    if bad:
        logger.warning(f"ignored unparseable allele token(s) {bad} in {cell!r}")
    return out


def read_run(path: Path) -> pd.DataFrame:
    """Read precursor labels and required modification fields, skipping fragment tables."""
    with h5py.File(path, "r") as handle:
        precursors = handle["library/precursor_df"]
        required = {"sequence", "mods", "mod_sites", "spec_idx"}
        columns = set(precursors.dtype.names or ()) if isinstance(precursors, h5py.Dataset) else set(precursors)
        if not required <= columns:
            raise ValueError(f"{path} lacks reference chemistry columns {sorted(required - columns)}")
        fields = {}
        for column in ("sequence", "mods", "mod_sites"):
            values = [value.decode() if isinstance(value, bytes) else value for value in precursors[column][:]]
            if any(not isinstance(value, str) for value in values):
                raise TypeError(f"{path}: missing or non-string reference {column}")
            fields[column] = values
        frame = pd.DataFrame(fields)
        frame["scan"] = precursors["spec_idx"][:].astype(int) + SCAN_OFFSET
    for row in frame.itertuples():
        if not row.sequence:
            raise ValueError(f"{path}: empty reference sequence at scan {row.scan}")
        try:
            _canonicalize_reference_row(row.sequence, row.mods, row.mod_sites)
        except ValueError as error:
            raise ValueError(f"{path}: invalid reference chemistry at scan {row.scan}: {error}") from error
    frame["peptide_unmod"] = frame["sequence"]
    frame["nAA"] = frame["sequence"].str.len()
    return frame


def build_class(samples: pd.DataFrame, hla_class: str, *, source_dir: Path = REPRO_DIR) -> pd.DataFrame:
    """Ground truth for one HLA class over every selected reproduction run.

    Parameters
    ----------
    samples : pd.DataFrame
        ``samples.csv``, the reproduction's run-to-sample-to-genotype table.
    hla_class : str
        ``"I"`` or ``"II"``.
    source_dir : Path
        Directory containing the HDF files named by ``samples``.

    Returns
    -------
    pd.DataFrame
        Every PSM row of that class, unfiltered. Class I:
        ``[rawbase, scan, sequence, mods, mod_sites, peptide_unmod, nAA, sample, hla]``
        with ``hla`` the semicolon-joined A/B/C genotype. Class II uses ``dr``,
        the DRB1 genotype, because the deposit carries no DQA1 for complete DQ pairing.
    """
    rows = samples[samples["hla_class"] == hla_class]
    genotype_col, loci = ("hla", ("hla_a", "hla_b", "hla_c")) if hla_class == "I" else ("dr", ("hla_drb1",))

    frames, untyped = [], []
    for row in rows.itertuples():
        alleles = [a for locus in loci for a in parse_alleles(getattr(row, locus))]
        if not alleles:
            untyped.append(row.sample_name)
        frame = read_run(source_dir / row.hdf_file)
        frame["rawbase"] = row.ms_run_name
        frame["sample"] = row.sample_name
        frame[genotype_col] = ";".join(alleles)
        frames.append(frame[list(CLASS_COLUMNS[hla_class])])

    gt = pd.concat(frames, ignore_index=True)
    if untyped:
        # A genuinely untyped sample is a property of the deposit (UWB.1 289 is an ovarian line, not a
        # B-cell line, so absent class-II typing is expected). Recall is still measurable; only the
        # allele-resolved binder panels lose those runs.
        logger.warning(f"class {hla_class}: no genotype for {sorted(set(untyped))}; binder panels will skip them")
    return gt


def summarize(gt: pd.DataFrame, genotype_col: str) -> str:
    """Per-sample PSM counts and genotype, for the build log."""
    return gt.groupby("sample").agg(psms=("scan", "size"), genotype=(genotype_col, "first")).to_string()


def _validate_class_frame(frame: pd.DataFrame, hla_class: str, expected_rows: int) -> None:
    """Validate one materialized class table before publication."""
    expected_columns = CLASS_COLUMNS[hla_class]
    observed_columns = tuple(frame.columns)
    if observed_columns != expected_columns:
        raise ValueError(
            f"class {hla_class} schema changed: expected {list(expected_columns)}, observed {list(observed_columns)}"
        )
    if len(frame) != expected_rows:
        raise ValueError(f"class {hla_class} row count changed: expected {expected_rows:,}, observed {len(frame):,}")
    for column in ("scan", "nAA"):
        if not pd.api.types.is_integer_dtype(frame[column]):
            raise TypeError(f"class {hla_class} column {column!r} must have integer dtype, got {frame[column].dtype}")
    for column in expected_columns:
        if column in {"scan", "nAA"}:
            continue
        inferred_dtype = pd.api.types.infer_dtype(frame[column], skipna=False)
        if inferred_dtype not in {"empty", "string"}:
            raise TypeError(f"class {hla_class} column {column!r} must contain only strings")


def _stage_class_parquet(frame: pd.DataFrame, out: Path, hla_class: str, expected_rows: int) -> Path:
    """Write and validate a sibling parquet without touching ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    mode = stat.S_IMODE(out.stat().st_mode) if out.exists() else _default_file_mode()
    file_descriptor, temporary_name = tempfile.mkstemp(
        dir=out.parent,
        prefix=f".{out.name}.",
        suffix=".parquet",
    )
    staged = Path(temporary_name)
    try:
        os.close(file_descriptor)
        frame.to_parquet(staged, index=False)
        os.chmod(staged, mode)
        staged_frame = pd.read_parquet(staged)
        _validate_class_frame(staged_frame, hla_class, expected_rows)
    except BaseException:
        staged.unlink(missing_ok=True)
        raise
    return staged


def _default_file_mode() -> int:
    """Return ordinary creation permissions: ``0666`` minus the process umask."""
    umask = os.umask(0)
    os.umask(umask)
    return 0o666 & ~umask


def _validate_build_paths(source_dir: Path, samples_csv: Path, out_i: Path, out_ii: Path) -> None:
    """Reject unsafe outputs and missing immutable inputs before reading data."""
    reject_source_dir(out_i, out_ii, source_dirs=(source_dir,))
    if out_i.resolve() == out_ii.resolve():
        raise ValueError(f"class-I and class-II outputs must be distinct: {out_i}")
    if not source_dir.is_dir():
        raise FileNotFoundError(f"PXD006939 source directory missing: {source_dir}")
    if not samples_csv.is_file():
        raise FileNotFoundError(f"PXD006939 sample manifest missing: {samples_csv}")


def _load_samples(source_dir: Path, samples_csv: Path) -> pd.DataFrame:
    """Load and validate the source manifest and every HDF it names."""
    samples = pd.read_csv(samples_csv)
    required = {"hla_class", "hdf_file", "ms_run_name", "sample_name", "hla_a", "hla_b", "hla_c", "hla_drb1"}
    missing_columns = sorted(required - set(samples.columns))
    if missing_columns:
        raise ValueError(f"{samples_csv} lacks required columns: {missing_columns}")
    duplicate_runs = samples.loc[samples["ms_run_name"].duplicated(), "ms_run_name"].astype(str).tolist()
    if duplicate_runs:
        raise ValueError(f"{samples_csv} repeats run names, e.g. {duplicate_runs[:3]}")
    missing_hdfs = [str(source_dir / name) for name in samples["hdf_file"] if not (source_dir / name).is_file()]
    if missing_hdfs:
        raise FileNotFoundError(
            f"{len(missing_hdfs)} HDF files named by {samples_csv} are missing, e.g. {missing_hdfs[:3]}"
        )
    return samples


def _build_classes(
    samples: pd.DataFrame,
    source_dir: Path,
    out_i: Path,
    out_ii: Path,
    expected_rows: dict[str, int] | None,
) -> dict[str, ClassBuild]:
    """Materialize and validate both class tables before staging either."""
    built = {}
    for hla_class, out, genotype_col in (("I", out_i, "hla"), ("II", out_ii, "dr")):
        gt = build_class(samples, hla_class, source_dir=source_dir)
        expected_count = len(gt) if expected_rows is None else expected_rows[hla_class]
        _validate_class_frame(gt, hla_class, expected_count)
        built[hla_class] = (gt, out, genotype_col, expected_count)
    return built


def _write_classes(built: dict[str, ClassBuild]) -> None:
    """Stage every class before atomically replacing each public parquet."""
    assert set(built) == {"I", "II"}, "both HLA classes must be built before writing either"
    assert len({out.resolve() for _, out, _, _ in built.values()}) == len(built), "class outputs overlap"
    staged: dict[str, Path] = {}
    try:
        for hla_class, (gt, out, _, expected_count) in built.items():
            staged[hla_class] = _stage_class_parquet(gt, out, hla_class, expected_count)
        for hla_class, (_, out, _, _) in built.items():
            temporary_path = staged[hla_class]
            os.replace(temporary_path, out)
            del staged[hla_class]
    finally:
        for temporary_path in staged.values():
            temporary_path.unlink(missing_ok=True)


def _log_classes(built: dict[str, ClassBuild]) -> None:
    """Log saved class summaries."""
    for hla_class, (gt, out, genotype_col, _) in built.items():
        logger.info(
            f"class {hla_class}: runs={gt['rawbase'].nunique()} samples={gt['sample'].nunique()} "
            f"PSMs={len(gt):,} peptides={gt['peptide_unmod'].nunique():,} medlen={int(gt['nAA'].median())} "
            f"-> {out}"
        )
        logger.info("\n" + summarize(gt, genotype_col))


def _build_outputs(
    source_dir: Path,
    samples_csv: Path,
    out_i: Path,
    out_ii: Path,
    *,
    expected_rows: dict[str, int] | None = None,
) -> None:
    """Build, validate, and write both class parquets from one source directory."""
    _validate_build_paths(source_dir, samples_csv, out_i, out_ii)
    samples = _load_samples(source_dir, samples_csv)
    logger.info(f"{len(samples)} reproduction runs from {source_dir}: {samples['hla_class'].value_counts().to_dict()}")
    built = _build_classes(samples, source_dir, out_i, out_ii, expected_rows)
    _write_classes(built)
    _log_classes(built)


@app.command()
def build(
    out_i: Path | None = typer.Option(None, help="Class-I ground-truth parquet."),
    out_ii: Path | None = typer.Option(None, help="Class-II ground-truth parquet."),
) -> None:
    """Write complete PXD006939 ground truth from the 1% FDR reproduction."""
    out_i = Path(BENCHMARKS["hla1_pxd6939"].gt) if out_i is None else out_i
    out_ii = Path(BENCHMARKS["hla2_pxd6939"].gt) if out_ii is None else out_ii
    _build_outputs(REPRO_DIR, SAMPLES_CSV, out_i, out_ii)


@app.command("build-deleaked")
def build_deleaked(
    source_dir: Path = typer.Option(DELEAKED_REPRO_DIR, help="Strict heldout PXD006939 HDF directory."),
    out_i: Path | None = typer.Option(None, help="Class-I heldout parquet."),
    out_ii: Path | None = typer.Option(None, help="Class-II heldout parquet."),
) -> None:
    """Write strict PXD006939 heldout ground truth for both HLA classes."""
    out_i = Path(BENCHMARKS["hla1_pxd6939"].gt_deleaked) if out_i is None else out_i
    out_ii = Path(BENCHMARKS["hla2_pxd6939"].gt_deleaked) if out_ii is None else out_ii
    _build_outputs(
        source_dir,
        source_dir / "samples.csv",
        out_i,
        out_ii,
        expected_rows=DELEAKED_EXPECTED_ROWS,
    )


@app.command()
def verify_offset(
    previous: Path = typer.Option(..., help="Earlier ground-truth parquet to check the scan offset against."),
    hla_class: str = typer.Option(..., "--hla-class", help="'I' or 'II'."),
    runs: int = typer.Option(6, help="How many shared runs to check."),
) -> None:
    """Report peptide agreement at offsets -1/0/+1 against an earlier ground truth, per shared run."""
    samples = pd.read_csv(SAMPLES_CSV)
    old = pd.read_parquet(previous)
    old["pep"] = old["peptide_unmod"].str.replace("I", "L", regex=False)
    hdf_by_run = dict(zip(samples["ms_run_name"], samples["hdf_file"], strict=True))
    shared = [r for r in sorted(set(old["rawbase"])) if r in hdf_by_run][:runs]
    if not shared:
        raise ValueError(f"{previous} shares no run name with the reproduction")

    report = []
    for run in shared:
        raw = read_run(REPRO_DIR / hdf_by_run[run])
        raw["pep_new"] = raw["peptide_unmod"].str.replace("I", "L", regex=False)
        ours = old[old["rawbase"] == run][["scan", "pep"]].drop_duplicates("scan")
        row = {"run": run, "class": hla_class}
        for offset in (-1, 0, 1):
            keyed = raw.assign(key=raw["scan"] - SCAN_OFFSET + offset).drop_duplicates("key")
            joined = ours.merge(keyed[["key", "pep_new"]], left_on="scan", right_on="key")
            row[f"agree{offset:+d}"] = (joined["pep"] == joined["pep_new"]).mean() if len(joined) else float("nan")
        report.append(row)
    logger.info("\n" + pd.DataFrame(report).to_string(index=False))


if __name__ == "__main__":
    app()
