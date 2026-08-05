"""PXD006939 ground truth for both HLA classes, from the Chong-2018 reproduction speclib HDFs.

The source is a deliberate reproduction of the original publication's search configuration, run against
the authors' own deposited ``parameters.txt`` rather than the paper text: MSFragger 4.3 + MSBooster +
Percolator (FragPipe 23.1), unspecific digest, 6 ppm precursor / 20 ppm fragment, 8-25 aa, 1% peptide /
ion / PSM FDR, no fixed modifications and variable carbamidomethyl. It recovers 93.9% of the authors'
deposited MaxQuant peptides and adds 110,225 more, so it is a superset rather than a different answer.

It supersedes the earlier in-house per-class MSFragger reruns for three reasons: it covers 97 runs
(54 class I + 43 class II) against their 34 and 39, it therefore labels every run we hold predictions
for, and both classes come out of one search configuration instead of two.

**Spectrum index convention.** The reproduction's ``spec_idx`` is one less than the ``scan`` our
predictions are keyed on, so this writes ``scan = spec_idx + 1``. That offset is not assumed: it was
established by joining against the previous ground truth on twelve runs across both classes, where it
reaches 98.6-99.3% peptide agreement while the zero and minus-one offsets reach 1.7-2.3%. The residual
~1% is genuine engine and modification-set disagreement between the two searches (the reproduction models
neither cysteinylation nor phospho, pyro-Glu or deamidation), not misalignment. :func:`verify_offset`
re-runs that check against any earlier ground-truth parquet.

**The reproduction's PSM table is passed through verbatim.** All 1,435,658 rows are kept (957,626 class I
+ 478,032 class II, 8-25 aa as searched); nothing is re-searched, re-scored, re-FDR'd, deduplicated or
length-filtered here. The only values this module adds are the ``scan`` offset above, the per-sample
genotype columns copied out of ``samples.csv``, and ``nAA``. Restricting to a class-I ligand window is an
analysis choice that belongs to whichever figure makes it, not to the ground truth.

    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt build
    uv run python -m experiments.immunopeptidomics.shared.PXD006939.build_gt verify-offset \\
        --previous /path/to/old_gt.parquet --hla-class I
"""

import re
from pathlib import Path

import h5py
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS

# Owned by another group and group-writable by us, which is exactly why the guard below exists: this
# directory is an input, never an output. Nothing in this module may write inside it.
REPRO_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking")
SAMPLES_CSV = REPRO_DIR / "samples.csv"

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


def reject_source_dir(*paths: Path) -> None:
    """Raise if any output path resolves inside :data:`REPRO_DIR`.

    Parameters
    ----------
    *paths : Path
        Candidate output paths.

    Raises
    ------
    ValueError
        If a path is inside the source directory, which is read-only by policy.
    """
    source = REPRO_DIR.resolve()
    for path in paths:
        if source == path.resolve() or source in path.resolve().parents:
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
        Well-formed allele names. A cell that is present but yields nothing well-formed raises, so a
        transcription quirk we have not seen cannot silently empty a sample's genotype.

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
    """One reproduction HDF's precursor table as ``(scan, peptide_unmod, nAA)``.

    Reads only the three columns the ground truth needs; the fragment tables in these files are two orders
    of magnitude larger than the precursor table and are never used here.
    """
    with h5py.File(path, "r") as handle:
        precursors = handle["library/precursor_df"]
        sequence = precursors["sequence"][:]
        frame = pd.DataFrame(
            {
                "scan": precursors["spec_idx"][:].astype(int) + SCAN_OFFSET,
                "peptide_unmod": [s.decode() if isinstance(s, bytes) else s for s in sequence],
            }
        )
    frame["peptide_unmod"] = frame["peptide_unmod"].str.upper()
    frame["nAA"] = frame["peptide_unmod"].str.len()
    return frame


def build_class(samples: pd.DataFrame, hla_class: str) -> pd.DataFrame:
    """Ground truth for one HLA class over every reproduction run of that class.

    Parameters
    ----------
    samples : pd.DataFrame
        ``samples.csv``, the reproduction's run-to-sample-to-genotype table.
    hla_class : str
        ``"I"`` or ``"II"``.

    Returns
    -------
    pd.DataFrame
        Every PSM row of that class, unfiltered. Class I:
        ``[rawbase, scan, peptide_unmod, nAA, sample, hla]`` with ``hla`` the semicolon-joined A/B/C
        genotype. Class II: the same with ``dr``, the semicolon-joined DRB1 genotype, because the deposit
        carries no DQA1 and DQ pairing would be incomplete.
    """
    rows = samples[samples["hla_class"] == hla_class]
    genotype_col, loci = ("hla", ("hla_a", "hla_b", "hla_c")) if hla_class == "I" else ("dr", ("hla_drb1",))

    frames, untyped = [], []
    for row in rows.itertuples():
        alleles = [a for locus in loci for a in parse_alleles(getattr(row, locus))]
        if not alleles:
            untyped.append(row.sample_name)
        frame = read_run(REPRO_DIR / row.hdf_file)
        frame["rawbase"] = row.ms_run_name
        frame["sample"] = row.sample_name
        frame[genotype_col] = ";".join(alleles)
        frames.append(frame[["rawbase", "scan", "peptide_unmod", "nAA", "sample", genotype_col]])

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


@app.command()
def build(
    out_i: Path = typer.Option(Path(BENCHMARKS["hla1_pxd6939"].gt), help="Class-I ground-truth parquet."),
    out_ii: Path = typer.Option(Path(BENCHMARKS["hla2_pxd6939"].gt), help="Class-II ground-truth parquet."),
) -> None:
    """Write both PXD006939 ground-truth parquets from the reproduction HDFs."""
    reject_source_dir(out_i, out_ii)
    samples = pd.read_csv(SAMPLES_CSV)
    logger.info(f"{len(samples)} reproduction runs: {samples['hla_class'].value_counts().to_dict()}")

    for hla_class, out, genotype_col in (("I", out_i, "hla"), ("II", out_ii, "dr")):
        gt = build_class(samples, hla_class)
        gt.to_parquet(out, index=False)
        logger.info(
            f"class {hla_class}: runs={gt['rawbase'].nunique()} samples={gt['sample'].nunique()} "
            f"PSMs={len(gt):,} peptides={gt['peptide_unmod'].nunique():,} medlen={int(gt['nAA'].median())} "
            f"-> {out}"
        )
        logger.info("\n" + summarize(gt, genotype_col))


@app.command()
def verify_offset(
    previous: Path = typer.Option(..., help="Earlier ground-truth parquet to check the scan offset against."),
    hla_class: str = typer.Option(..., "--hla-class", help="'I' or 'II'."),
    runs: int = typer.Option(6, help="How many shared runs to check."),
) -> None:
    """Report peptide agreement at offsets -1/0/+1 against an earlier ground truth, per shared run."""
    samples = pd.read_csv(SAMPLES_CSV)
    old = pd.read_parquet(previous)
    old["pep"] = old["peptide_unmod"].map(ev.il)
    hdf_by_run = dict(zip(samples["ms_run_name"], samples["hdf_file"], strict=True))
    shared = [r for r in sorted(set(old["rawbase"])) if r in hdf_by_run][:runs]
    if not shared:
        raise ValueError(f"{previous} shares no run name with the reproduction")

    report = []
    for run in shared:
        raw = read_run(REPRO_DIR / hdf_by_run[run])
        raw["pep_new"] = raw["peptide_unmod"].map(ev.il)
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
