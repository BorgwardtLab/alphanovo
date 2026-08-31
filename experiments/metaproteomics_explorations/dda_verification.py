"""DDA tryptic verification of de novo predictions against a citable UHGP search space.

Replicates the search design of Duong et al. 2024 (Proteomics, PMC11576236), the only
published direct (non-two-step) UHGP metaproteomics search: a flat UHGP catalogue searched
with MSFragger/FragPipe, database split into 8, philosopher ``rev_`` target-decoy, and
PeptideProphet/ProteinProphet FDR <= 1%. Their exact build ("10,231,988 sequences") matches
no documented UHGP clustering level at either v1.0 or v2.0.2, so this pipeline states its
own level instead: UHGP-90 v2.0.2, 13,811,247 protein sequences, plus human and cRAP.

The reference is extended with the cohort's own novel de novo peptides by
``alphanovo.cli.extend_fasta`` with mass-equivalent filtering on and anchor bags off, so a
peptide is appended only when neither it nor any mass-equivalent variant is already a
subsequence of the reference.

One pooled database serves every run at UHGP-90 scale, where per-run FASTAs would cost
~1 TB and 58 philosopher invocations. Pooling cannot, however, separate same-run evidence
(the peptide came from that very spectrum, so the match is circular) from cross-run evidence
(contributed by a different run, genuinely independent). ``extend_fasta`` does write a
``samples=`` list into every appended header, but it derives each sample id from a plate
well-position pattern and falls back to the *parent directory name* when none matches. This
cohort is a flat directory of ``{run}_predictions.csv``, so no well position matches and all
1,072,871 appended headers carry one constant value -- measured on the built FASTA, not
assumed. The ``per-run`` command supplies the distinction by construction instead: one
search per run against only that run's own predictions, so every PSM is same-run, and
cross-run evidence is a search of one run against another run's predictions.
Read either against the ``rev_alphanovo_*`` decoy rate, which bounds chance matching.

Two search spaces are supported:

* ``uhgp90`` -- the citable baseline above.
* ``preds`` -- the de novo peptides alone over a cRAP background, no microbial reference.
  This is a fast smoke test of the whole toolchain and of how many spectra a search engine
  will assign to the predictions at all. It cannot estimate precision: with no reference
  proteins competing, a spectrum is assigned its best de novo peptide even when a reference
  peptide would explain it better, so the target rate is inflated by construction. Only the
  reversed-decoy rate is interpretable on its own.

Commands:

  build-reference   concatenate the full UHGP-90 + human + cRAP partitions
  build-fasta       append the cohort's novel predictions to a chosen background
  add-decoys        philosopher target+decoy formatting
  manifest          FragPipe manifest over every analysed run, plus the workflow
  per-run           one run's own predictions as its entire search space, for array fan-out
  summarize         PSMs on predictions vs background, and the decoy rate bounding them
"""

import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, extend_fasta
from alphanovo.utils.logging import configure_logging
from experiments.metaproteomics_explorations.manuscript import MIN_RESOLVED, MIN_SCORE

DEFAULT_OUTPUT_ROOT = Path("/fs/pool/pool-mann-borgwardt/alphanovo/metaproteomics/explorations")
DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files/alphanovo_inference_2026_07_03"
)
DEFAULT_MZML_DIR = Path("/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files")
FRAGPIPE_ROOT = Path("/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe")
PHILOSOPHER_BIN = FRAGPIPE_ROOT / "tools" / "Philosopher" / "philosopher-v5.1.1"
WORKFLOW_TEMPLATE = FRAGPIPE_ROOT / "workflows" / "Default.workflow"
DECOY_PREFIX = "rev_"
# One pooled experiment group across all runs, so FDR is computed once over the cohort.
EXPERIMENT_NAME = "stool"
# The UHGP-90 partition, not the subset of proteins our own exact matches happened to hit:
# selecting reference proteins with the data under test is not a defensible search space.
REFERENCE_PARTITIONS = ("microbial.faa", "human.faa", "contaminant.faa")
# The `human` basis is the conventional search a metaproteomics lab would run before trying de
# novo: the host proteome plus the contaminant list, and no gut catalogue. It exists so the
# additions panel can measure what AlphaNovo contributes over a database that has real proteins
# competing for every spectrum, which the cRAP-only `preds` space cannot do. Read its additions
# as "beyond the host proteome", NOT as "absent from any reference": most of a stool sample is
# bacterial, so a peptide can be new to this basis and still sit in UHGP-90.
HUMAN_BASIS_PARTITIONS = ("human.faa", "contaminant.faa")

PSM_COLUMNS = ["Spectrum File", "Peptide", "Protein"]
# extend_fasta writes appended entries as ">a|{prefix}_{n}|{prefix}_{n}"; background entries keep
# their source headers, so cRAP stays "sp|...". Philosopher prepends DECOY_PREFIX to both.
PREDICTION_TAG = "a|alphanovo"
_FILTER_PSMS = re.compile(r'msg="Database search results".*?psms=(\d+)')
_FILTER_CHARGE = re.compile(r'msg="\d\+ Charge profile" decoy=(\d+) target=(\d+)')

# Per search space: the background FASTA it extends, how many slices MSFragger's own standalone
# splitter should cut, whether mass-equivalent filtering is worth running, and whether MSFragger
# mass calibration is enabled.
#
# Slices: Duong et al. 2024 split their UHGP database into 8. Splitting is an implementation
# detail for bounding MSFragger's fragment index, not a scientific parameter -- the chunks are
# searched separately and merged, so results are identical either way. FragPipe 22 headless
# refuses to write fragger_*.params for this database regardless of the configured slice count
# (fails identically at 1 and at 8) and regardless of --ram (fails at 160 and 320), even though
# its own --dry-run plans the same commands validly and exits 0 -- the fault is in its Java-side
# slicing wrapper. `msfragger_pep_split.py`, MSFragger's own standalone splitter, works: it runs
# one MSFragger JVM per slice sequentially, so peak memory is bounded by one slice, not by all of
# them at once. It is invoked directly (uhgp90.workflow's slice-db key is therefore unused; the
# manifest command still writes it for FragPipe's dry-run/param-generation path).
#
# Calibration: MSFragger's OWN mass-calibration pre-pass runs before any split and needs a
# near-full-scale search over the WHOLE database to sample calibration data, so splitting does
# not bound its memory. It failed with MSFragger's own "Not enough memory allocated" at -Xmx440G
# against 27.6M target+decoy entries x 58 files. MSFragger's error text names the fix: set
# calibrate_mass = 0. This is a real deviation -- Duong et al. did not report disabling
# calibration, and it foregoes MSFragger's per-run mass-drift correction -- but it is the fix the
# tool itself prescribes for this exact failure, on Q Exactive-class instruments with typically
# small drift. `preds` never hit this: same 58 files, but its database is 189 MB, so its
# calibration pass finishes cheaply and default calibration (2) stays on.
#
# Mass equivalence: the filter exists to drop predictions the *reference* already explains
# at the same nominal mass. Over a cRAP-only background there is nothing to be equivalent
# to, and it would build a ~40M-pattern automaton to remove almost nothing, so it is off for
# ``preds`` and on for ``uhgp90``. ``human`` keeps it on: 20k real proteins are enough to
# explain a prediction isobarically, and an addition that the host proteome already accounts
# for at the same nominal mass is not an addition.
SEARCH_SPACES = {
    "uhgp90": {
        "background": "verification/reference_uhgp90.faa",
        "slices": 8,
        "mass_equiv": True,
        "calibrate_mass": 0,
    },
    "preds": {"background": "reference/contaminant.faa", "slices": 1, "mass_equiv": False, "calibrate_mass": 2},
    "human": {
        "background": "verification/reference_human.faa",
        "slices": 1,
        "mass_equiv": True,
        "calibrate_mass": 2,
    },
}

app = typer.Typer(add_completion=False, help=__doc__)


def _space(name: str) -> dict:
    """Return a search-space definition, failing loudly on an unknown name."""
    if name not in SEARCH_SPACES:
        raise typer.BadParameter(f"unknown search space {name!r}; choose from {sorted(SEARCH_SPACES)}")
    return SEARCH_SPACES[name]


def _analysed_runs(output_root: Path) -> list[str]:
    """Return the run stems the taxonomy analysis kept, i.e. the DC series already dropped."""
    runs = pd.read_csv(output_root / "summary" / "analysis_runs.csv", usecols=["sample"])
    return sorted(runs["sample"].astype(str))


def _fasta_for(output_root: Path, space: str) -> Path:
    """Path of a search space's extended FASTA."""
    return output_root / "verification" / "fasta" / f"{space}.faa"


def _decoy_for(output_root: Path, space: str) -> Path:
    """Return the target+decoy FASTA philosopher produced for a search space, if any."""
    fasta_dir = output_root / "verification" / "fasta"
    matches = sorted(fasta_dir.glob(f"*decoys*{space}*.fas"))
    return matches[-1] if matches else fasta_dir / f"{space}.decoys.fas"


def _per_run_dir(output_root: Path, space: str, run: str) -> Path:
    """Directory owning one run's search space, database, philosopher workspace and workdir."""
    return output_root / "verification" / "perrun" / space / run


REFERENCE_BASES = {
    "uhgp90": (REFERENCE_PARTITIONS, "reference_uhgp90.faa"),
    "human": (HUMAN_BASIS_PARTITIONS, "reference_human.faa"),
}


@app.command("build-reference")
def build_reference(
    basis: str = typer.Option("uhgp90", help=f"Which reference to concatenate; one of {sorted(REFERENCE_BASES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Concatenate a reference basis from the downloaded partitions.

    ``uhgp90`` is the full gut catalogue plus host plus contaminants; ``human`` is host plus
    contaminants only, the conventional database a lab would search before trying de novo.
    """
    if basis not in REFERENCE_BASES:
        raise typer.BadParameter(f"unknown basis {basis!r}; choose from {sorted(REFERENCE_BASES)}")
    partitions, filename = REFERENCE_BASES[basis]
    reference = output_root / "reference"
    verification = output_root / "verification"
    verification.mkdir(parents=True, exist_ok=True)

    destination = verification / filename
    with destination.open("wb") as out:
        for name in partitions:
            part = reference / name
            if not part.is_file():
                raise typer.BadParameter(f"reference partition missing: {part}")
            with part.open("rb") as handle:
                shutil.copyfileobj(handle, out)
    logger.info(f"Wrote {destination} ({destination.stat().st_size / 1e6:.1f} MB, {len(partitions)} partitions)")


@app.command("build-fasta")
def build_fasta(
    space: str = typer.Option("uhgp90", help=f"Search space to build; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = MIN_SCORE,
    min_resolved: int = MIN_RESOLVED,
) -> None:
    """Append the cohort's novel predictions to the chosen background, pooled over runs.

    Headers carry a ``samples=`` list, which is what lets a later PSM be classified as
    same-run or cross-run evidence.
    """
    definition = _space(space)
    background = output_root / definition["background"]
    if not background.is_file():
        raise typer.BadParameter(f"background FASTA missing: {background}")

    runs = _analysed_runs(output_root)
    predictions = [predictions_dir / f"{run}_predictions.csv" for run in runs]
    missing = [str(path) for path in predictions if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"{len(missing)} prediction files missing, first: {missing[0]}")
    logger.info(f"Pooling {len(predictions)} analysed runs into search space {space!r} over {background.name}")

    out_fasta = _fasta_for(output_root, space)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(out_fasta.with_suffix(".extend_fasta.log"))

    result = extend_fasta(
        [str(path) for path in predictions],
        background,
        out_fasta,
        min_score,
        FilterOptions(use_anchor_bags=False, mass_equiv=definition["mass_equiv"], min_resolved=min_resolved),
        prefix="alphanovo",
    )
    stats = result.stats
    logger.info(
        f"{space}: rows={stats.total_rows:,} score_pass={stats.total_passed_score:,} "
        f"unique={stats.unique_count:,} collapsed={stats.collapsed_count:,} "
        f"exact={stats.exact_match:,} mass_equiv={stats.mass_equiv_match:,} appended={stats.appended:,}"
    )
    logger.info(f"Wrote {out_fasta} ({out_fasta.stat().st_size / 1e9:.2f} GB)")


@app.command("add-decoys")
def add_decoys(
    space: str = typer.Option("uhgp90", help=f"Search space to format; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Format an extended FASTA as a target+decoy database with philosopher.

    The reversed twins of the appended de novo entries are the entrapment control: a PSM on
    a ``rev_alphanovo_*`` entry is a false verification, so their rate bounds how much of
    the verified fraction the enlarged search space yields by chance.
    """
    _space(space)
    fasta = _fasta_for(output_root, space)
    if not fasta.is_file():
        raise typer.BadParameter(f"FASTA not found, run build-fasta first: {fasta}")

    workspace = fasta.parent
    # Both argv lists are module constants plus a path this command already validated, so
    # there is no shell and no untrusted input; S603 does not apply.
    subprocess.run([str(PHILOSOPHER_BIN), "workspace", "--init"], cwd=workspace, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [str(PHILOSOPHER_BIN), "database", "--custom", str(fasta), "--prefix", DECOY_PREFIX],
        cwd=workspace,
        check=True,
    )
    logger.info(f"Target+decoy database: {_decoy_for(output_root, space)}")


@app.command()
def manifest(
    space: str = typer.Option("uhgp90", help=f"Search space to search; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    mzml_dir: Path = DEFAULT_MZML_DIR,
) -> None:
    """Write the FragPipe manifest over every analysed run, plus the search workflow."""
    definition = _space(space)
    run_dir = output_root / "verification" / "search" / space
    run_dir.mkdir(parents=True, exist_ok=True)

    fasta = _decoy_for(output_root, space)
    if not fasta.is_file():
        raise typer.BadParameter(f"target+decoy FASTA not found, run add-decoys first: {fasta}")

    runs = _analysed_runs(output_root)
    mzml_paths = [mzml_dir / f"{run}.mzML" for run in runs]
    missing = [str(path) for path in mzml_paths if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"{len(missing)} mzML files missing, first: {missing[0]}")

    # Every run joins ONE experiment group. Giving each run its own experiment makes FragPipe
    # set up 58 separate groups and per-experiment MSFragger params, which fails with
    # "Could not save fragger_*.params file to working dir"; it would also compute 58
    # independent FDRs instead of the single pooled one this design wants. Per-run
    # attribution survives regardless, via the spectrum-file column of psm.tsv.
    manifest_path = run_dir / f"{space}.fp-manifest"
    manifest_path.write_text(
        "".join(f"{path}\t{EXPERIMENT_NAME}\t\tDDA\n" for path in mzml_paths),
        encoding="utf-8",
    )

    overrides = {
        "database.db-path": str(fasta),
        "msfragger.misc.slice-db": str(definition["slices"]),
        "msfragger.calibrate_mass": str(definition["calibrate_mass"]),
    }
    workflow = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
    lines = [line for line in workflow.splitlines() if line.split("=", 1)[0] not in overrides]
    lines.extend(f"{key}={value}" for key, value in overrides.items())
    workflow_path = run_dir / f"{space}.workflow"
    workflow_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info(f"Wrote {manifest_path} ({len(runs)} runs)")
    logger.info(
        f"Wrote {workflow_path} (slice-db={definition['slices']}, calibrate_mass={definition['calibrate_mass']})"
    )


@app.command("per-run")
def per_run(  # noqa: PLR0913
    run: str = typer.Option(..., help="Run stem whose own predictions become the entire search space."),
    space: str = typer.Option("preds", help=f"Search space to build; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    mzml_dir: Path = DEFAULT_MZML_DIR,
    augmented: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Append this run's de novo predictions. --no-augmented searches the basis alone.",
    ),
) -> None:
    """Build one run's search space, target+decoy database, manifest and workflow.

    Every PSM the resulting search yields is same-run evidence by construction, which is the
    distinction a pooled search cannot recover for this cohort. Each run owns a directory so
    that concurrent array tasks never share a philosopher workspace. The score threshold is
    the module constant rather than an option, so a per-run space cannot silently diverge
    from the pooled one it is compared against.

    ``--no-augmented`` searches the background alone, which is the before arm of the additions
    comparison: the same spectra, the same engine and the same FDR against a database holding
    no de novo peptide at all. Both arms must exist for a difference between them to mean
    anything, and they land in sibling directories (``<space>`` and ``<space>_standard``) so
    neither overwrites the other's philosopher workspace.
    """
    definition = _space(space)
    if run not in _analysed_runs(output_root):
        raise typer.BadParameter(f"run is not in the analysed set: {run}")

    background = output_root / definition["background"]
    predictions = predictions_dir / f"{run}_predictions.csv"
    mzml = mzml_dir / f"{run}.mzML"
    required = [("background FASTA", background), ("mzML", mzml)]
    if augmented:
        required.append(("predictions", predictions))
    for label, path in required:
        if not path.is_file():
            raise typer.BadParameter(f"{label} missing: {path}")

    arm = space if augmented else f"{space}_standard"
    run_dir = _per_run_dir(output_root, arm, run)
    run_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(run_dir / "per_run.log")

    out_fasta = run_dir / f"{arm}.faa"
    if augmented:
        stats = extend_fasta(
            [str(predictions)],
            background,
            out_fasta,
            MIN_SCORE,
            FilterOptions(use_anchor_bags=False, mass_equiv=definition["mass_equiv"], min_resolved=MIN_RESOLVED),
            prefix="alphanovo",
        ).stats
        logger.info(
            f"{run}: rows={stats.total_rows:,} score_pass={stats.total_passed_score:,} "
            f"unique={stats.unique_count:,} appended={stats.appended:,}"
        )
    else:
        shutil.copyfile(background, out_fasta)
        logger.info(f"{run}: basis-only search, {out_fasta.stat().st_size / 1e6:.1f} MB, no predictions appended")

    # Both argv lists are module constants plus paths this command already validated, so
    # there is no shell and no untrusted input; S603 does not apply.
    subprocess.run([str(PHILOSOPHER_BIN), "workspace", "--init"], cwd=run_dir, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [str(PHILOSOPHER_BIN), "database", "--custom", str(out_fasta), "--prefix", DECOY_PREFIX],
        cwd=run_dir,
        check=True,
    )
    decoys = sorted(run_dir.glob(f"*decoys*{arm}*.fas"))
    if not decoys:
        raise typer.BadParameter(f"philosopher wrote no target+decoy FASTA in {run_dir}")

    # The manifest points at a symlink INSIDE the run directory, not at the shared mzML.
    # MSFragger writes its pepXML/pin beside whatever input path it was given and FragPipe
    # then moves them into the workdir with --no-err: two arms searching the same run
    # concurrently therefore raced on one shared temp path next to the real mzML, one arm
    # stole the other's search output and the other died in the Percolator conversion with a
    # missing pepXML. Beside the symlink, every intermediate lands in this run's own
    # directory -- which also keeps the search from writing into the read-only source pool.
    mzml_link = run_dir / mzml.name
    mzml_link.unlink(missing_ok=True)
    mzml_link.symlink_to(mzml)
    manifest_path = run_dir / f"{arm}.fp-manifest"
    manifest_path.write_text(f"{mzml_link}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")

    # A per-run database is a few MB, so it is never sliced: this is the code path that
    # avoids FragPipe's broken Java-side slicing wrapper entirely, and needs no interpreter.
    overrides = {
        "database.db-path": str(decoys[-1]),
        "msfragger.misc.slice-db": "1",
        "msfragger.calibrate_mass": str(definition["calibrate_mass"]),
    }
    workflow = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
    lines = [line for line in workflow.splitlines() if line.split("=", 1)[0] not in overrides]
    lines.extend(f"{key}={value}" for key, value in overrides.items())
    workflow_path = run_dir / f"{arm}.workflow"
    workflow_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info(f"Wrote {manifest_path} ({out_fasta.stat().st_size / 1e6:.1f} MB search space)")
    logger.info(f"Wrote {workflow_path} (slice-db=1, calibrate_mass={definition['calibrate_mass']})")


def _psm_counts(psm_path: Path) -> dict[str, int]:
    """Count PSMs per search-space partition, streamed so a multi-GB table stays bounded."""
    counts = {"psms": 0, "prediction": 0, "background": 0, "decoy": 0}
    peptides: set[str] = set()
    for chunk in pd.read_csv(psm_path, sep="\t", usecols=PSM_COLUMNS, chunksize=500_000, dtype=str):
        protein = chunk["Protein"].fillna("")
        label = pd.Series("background", index=chunk.index)
        label[protein.str.startswith(PREDICTION_TAG)] = "prediction"
        label[protein.str.startswith(DECOY_PREFIX)] = "decoy"
        counts["psms"] += len(chunk)
        for value, count in label.value_counts().items():
            counts[str(value)] += int(count)
        peptides.update(chunk.loc[label == "prediction", "Peptide"].dropna())
    counts["prediction_peptides"] = len(peptides)
    return counts


def _filter_log_counts(log_path: Path) -> dict[str, float]:
    """Read the unfiltered target and decoy counts philosopher reports before FDR filtering.

    Fails loudly when the log matches neither regex: the decoy rate is the number that
    bounds chance matching for the whole verification argument, and a scrape miss reported
    as zero would publish a fabricated bound the moment philosopher rewords its log.
    """
    text = log_path.read_text(encoding="utf-8")
    searched = _FILTER_PSMS.search(text)
    decoy = target = 0
    for match in _FILTER_CHARGE.finditer(text):
        decoy += int(match.group(1))
        target += int(match.group(2))
    total = decoy + target
    if searched is None or total == 0:
        raise RuntimeError(
            f"{log_path}: philosopher's filter log matched no count pattern; its log format "
            f"changed, and a scrape miss must not read as a zero decoy rate"
        )
    return {
        "raw_psms": int(searched.group(1)),
        "raw_target": target,
        "raw_decoy": decoy,
        "decoy_rate": decoy / total,
    }


@app.command()
def summarize(
    space: str = typer.Option("preds", help=f"Search space to summarise; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    per_run: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Summarise the per-run searches instead of the pooled one.",
    ),
) -> None:
    """Report how many PSMs landed on de novo predictions, and the decoy rate bounding them.

    ``psm.tsv`` is already FDR-filtered, so it cannot show the decoy rate; that comes from
    philosopher's ``filter.log``, which records the unfiltered target and decoy counts. The
    fraction of PSMs on predictions is NOT precision: over a background this small, a spectrum
    is assigned its best de novo peptide even when a reference peptide would explain it better,
    so the target rate is inflated by construction and only the decoy rate stands alone.
    """
    _space(space)
    if per_run:
        pattern = f"*/{EXPERIMENT_NAME}/psm.tsv"
        searches = {
            path.parent.parent.name: path
            for path in sorted((output_root / "verification" / "perrun" / space).glob(pattern))
        }
    else:
        searches = {"pooled": output_root / "verification" / "search" / space / EXPERIMENT_NAME / "psm.tsv"}
    if not searches:
        raise typer.BadParameter(f"no psm.tsv found for space {space!r} (per_run={per_run})")

    rows: list[dict] = []
    for name, psm_path in searches.items():
        if not psm_path.is_file():
            logger.warning(f"{name}: no psm.tsv yet, skipping")
            continue
        counts = _psm_counts(psm_path)
        raw = _filter_log_counts(psm_path.parent / "filter.log")
        rows.append({"search": name, **counts, **raw})
        logger.info(
            f"{name}: psms={counts['psms']:,} on_predictions={counts['prediction']:,} "
            f"on_background={counts['background']:,} peptides={counts['prediction_peptides']:,} "
            f"raw_decoy_rate={raw['decoy_rate']:.4f}"
        )

    if not rows:
        raise typer.BadParameter("no completed search produced a psm.tsv yet")
    table = pd.DataFrame(rows).set_index("search").sort_index()
    suffix = "_perrun" if per_run else ""
    destination = output_root / "verification" / f"summary_{space}{suffix}.csv"
    table.to_csv(destination)
    logger.info(f"Wrote {destination} ({len(table)} searches)")


if __name__ == "__main__":
    app()
