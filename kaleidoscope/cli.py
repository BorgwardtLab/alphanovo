"""Command-line adapters for the Kaleidoscope proteogenomic mapping pipeline.

Three commands are published: ``run`` maps one mass-spectrometry sample
(:mod:`kaleidoscope.pipeline`), ``cohort-fdr`` recalibrates several completed runs together
(:mod:`kaleidoscope.cohort_fdr`), and ``cohort-attribution`` builds the cohort origin and
repertoire-attribution tables (:mod:`kaleidoscope.cohort_attribution`).

Nothing here decides anything. Each command declares its options, converts them to the types the
implementation takes, and calls exactly one function, so the pipeline can be driven from a script
or a notebook without going through Typer.
"""

from pathlib import Path

import typer

from kaleidoscope.cohort_attribution import run_cohort_attribution
from kaleidoscope.cohort_fdr import read_run_manifest, run_cohort_fdr
from kaleidoscope.pipeline import run_pipeline
from kaleidoscope.work_units import WINDOW_SIZE_DEFAULT

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Kaleidoscope proteogenomic mapping pipeline."""


@app.command("run")
def run_cmd(  # noqa: PLR0913
    sample: str = typer.Option(..., help="stable sample label written to mapping outputs"),
    predictions: str = typer.Option(..., help="AlphaNovo prediction CSV"),
    spectrum_hdf: str = typer.Option(
        ...,
        help="source spectrum HDF for in-run prediction completeness certification",
    ),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    somatic_vcf: str | None = typer.Option(None, help="optional curated somatic VCF"),
    germline_candidate_vcf: str | None = typer.Option(
        None,
        help="optional tumor-only VCF for conservative germline-candidate selection",
    ),
    variant_sample: str | None = typer.Option(
        None,
        help="variant-source sample identity encoded by VCF names and headers",
    ),
    ig_airr: str | None = typer.Option(None, help="optional sample AIRR TSV for IG assignment"),
    ig_min_len: int = typer.Option(9, min=9, help="minimum AIRR source and realized target/null length"),
    out_dir: str = typer.Option(..., help="new immutable result directory; an existing path is refused"),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(
        WINDOW_SIZE_DEFAULT,
        min=1,
        help="genomic bases per canonical work unit",
    ),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
    bag_min_seed: int = typer.Option(
        6,
        min=3,
        help=(
            "minimum exact anchor for extra bag-order search; source and selected-fragment exact searches are retained"
        ),
    ),
) -> None:
    """Map one sample's de novo predictions to its genome and publish the calibrated result."""
    run_pipeline(
        predictions,
        ref_fasta,
        gtf,
        out_dir,
        sample=sample,
        spectrum_hdf=spectrum_hdf,
        somatic_vcf=somatic_vcf,
        germline_candidate_vcf=germline_candidate_vcf,
        variant_sample=variant_sample,
        ig_airr=ig_airr,
        ig_min_len=ig_min_len,
        min_len=min_len,
        max_len=max_len,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
        bag_min_seed=bag_min_seed,
    )


@app.command("cohort-fdr")
def cohort_fdr_cmd(
    run_dir: list[str] | None = typer.Option(
        None,
        "--run-dir",
        help="completed `kaleidoscope run` output directory; repeat once per sample",
    ),
    manifest: str | None = typer.Option(
        None,
        help="alternative to --run-dir: text file with one completed run directory per line",
    ),
    out_dir: str = typer.Option(
        ...,
        help="new cohort result directory; an existing path is refused because published results are immutable",
    ),
    q_cutoff: float = typer.Option(0.01, help="inclusive cohort Q-value threshold for the recomputed accepted flag"),
) -> None:
    """Recalibrate several completed runs as one cohort.

    The cohort Q-value it publishes describes the pooled cohort, not any single sample, and is a
    different claim from the per-sample Q-value `kaleidoscope run` writes. Both are kept, as
    `cohort_Q` and `sample_Q`.
    """
    if bool(run_dir) == (manifest is not None):
        raise ValueError("give either --run-dir, repeated once per run, or --manifest, but not both")
    run_dirs = read_run_manifest(Path(manifest)) if manifest is not None else [Path(entry) for entry in run_dir or []]
    run_cohort_fdr(run_dirs, Path(out_dir), q_cutoff=q_cutoff)


@app.command("cohort-attribution")
def cohort_attribution_cmd(  # noqa: PLR0913
    results_root: Path = typer.Option(..., exists=True, file_okay=False),
    manifest: Path = typer.Option(..., exists=True, dir_okay=False),
    out_dir: Path = typer.Option(
        Path("results/kaleidoscope_cohort_attribution"),
        help="new attribution result directory; an existing path is refused",
    ),
    exclude_sample: list[str] | None = typer.Option(None, "--exclude-sample"),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
) -> None:
    """Generate auditable cohort-level origin and repertoire-attribution tables."""
    run_cohort_attribution(
        results_root,
        manifest,
        out_dir,
        exclude_samples=tuple(exclude_sample or ()),
        min_len=min_len,
        max_len=max_len,
    )


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
