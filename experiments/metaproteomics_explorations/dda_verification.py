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

Per-run searches bind one prediction CSV and one mzML input to one search directory.
Run-level peptide support retains every prediction row carrying an accepted normalized
peptide in that run. Root provenance fixes the complete run cohort; every reader rejects
missing, extra, partial, or stale run directories.

Three search spaces are supported:

* ``uhgp90`` -- the citable baseline above.
* ``preds`` -- the de novo peptides over a cRAP background. With no competing proteome,
  its prediction assignment rate is inflated by construction and is not precision.
  Philosopher's raw target/decoy fraction pools the whole search. It remains an all-search
  diagnostic, not an estimate of false appended-prediction support.
* ``human`` -- the human+cRAP basis, optionally augmented with that run's AlphaNovo
  entries. Figure 5 uses only the augmented arm for assignment attribution.

Commands:

  build-reference   concatenate the full UHGP-90 + human + cRAP partitions
  build-fasta       append the cohort's novel predictions to a chosen background
  add-decoys        philosopher target+decoy formatting
  manifest          FragPipe manifest over every analysed run, plus the workflow
  per-run           execute one input-bound run search and atomically publish completion
  summarize         require the complete cohort and report run-level peptide support
"""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pandas as pd
import typer
from loguru import logger

from alphanovo.cli.extend_fasta import FilterOptions, FilterResult, extend_fasta
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.metaproteomics_explorations.cli import (
    DEFAULT_OUTPUT_ROOT,
    _materialize_analysis_predictions,
    validate_frozen_root_provenance,
)
from experiments.metaproteomics_explorations.manuscript import MIN_LENGTH, MIN_RESOLVED, MIN_SCORE

DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files/alphanovo_inference_2026_07_03"
)
DEFAULT_MZML_DIR = Path("/fs/pool/pool-mann-projects/Peter/Masters_Thesis_RAW_files")
FRAGPIPE_ROOT = Path("/fs/pool/pool-mann-projects/Peter/FragPipe-22.0-new/fragpipe")
FRAGPIPE_BIN = FRAGPIPE_ROOT / "bin" / "fragpipe"
PHILOSOPHER_BIN = FRAGPIPE_ROOT / "tools" / "Philosopher" / "philosopher-v5.1.1"
WORKFLOW_TEMPLATE = FRAGPIPE_ROOT / "workflows" / "Default.workflow"
DECOY_PREFIX = "rev_"
# FragPipe experiment directory name inside each isolated per-run workspace.
EXPERIMENT_NAME = "stool"
# The UHGP-90 partition, not the subset of proteins our own exact matches happened to hit:
# selecting reference proteins with the data under test is not a defensible search space.
REFERENCE_PARTITIONS = ("microbial.faa", "human.faa", "contaminant.faa")
# The `human` basis is the original host proteome plus contaminants. Figure 5 reads only its
# augmented arm and partitions accepted assignments by whether the assigned protein is an
# appended AlphaNovo entry or an original basis entry. This is not a comparison with the
# standard arm and not a gain estimate.
HUMAN_BASIS_PARTITIONS = ("human.faa", "contaminant.faa")

PSM_COLUMNS = ["Spectrum File", "Peptide", "Protein"]
# extend_fasta writes appended entries as ">a|{prefix}_{n}|{prefix}_{n}"; background entries keep
# their source headers, so cRAP stays "sp|...". Philosopher prepends DECOY_PREFIX to both.
PREDICTION_TAG = "a|alphanovo"
_FILTER_PSMS = re.compile(r'msg="Database search results".*?psms=(\d+)')
_FILTER_CHARGE = re.compile(r'msg="\d\+ Charge profile" decoy=(\d+) target=(\d+)')
# Written into every completion manifest and re-checked by every reader. One accepted
# normalized peptide retains all prediction rows carrying it in the same run.
SUPPORT_SEMANTICS = "run-level peptide support retains all same normalized-peptide prediction rows in that run"

# Per search space: the background FASTA it extends, how many slices MSFragger's own standalone
# splitter should cut, whether mass-equivalent filtering is worth running, and whether MSFragger
# mass calibration is enabled.
#
# Slices: Duong et al. 2024 split their UHGP database into 8. Splitting is an implementation
# detail for bounding MSFragger's fragment index, not a scientific parameter -- the chunks are
# searched separately and merged, so results are identical either way. The pooled 58-file
# search could not get FragPipe 22 headless to write fragger_*.params for this database; the
# per-run path does not hit that: with one run per experiment and `--config-python` set,
# FragPipe drives `msfragger_pep_split.py` itself, running one MSFragger JVM per slice
# sequentially, so peak memory is bounded by one slice rather than the whole catalogue.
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
# Mass equivalence filters which predictions enter a search database. It is unnecessary over
# the cRAP-only ``preds`` background and retained for the larger ``uhgp90`` and ``human``
# backgrounds. Figure 5 does not turn this filter into a peptide-class or gain calculation.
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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_identity(path: Path) -> dict[str, str | int]:
    if not path.is_file():
        raise FileNotFoundError(f"required DDA input is missing: {path}")
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sha256": _sha256(path),
    }


def _validate_file_identity(identity: dict, label: str) -> None:
    path = Path(str(identity.get("path", "")))
    if _file_identity(path) != identity:
        raise ValueError(f"stale per-run artifact: {label} identity changed: {path}")


def _json_digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _write_json_atomic(path: Path, value: object) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def validated_analysis_identity(
    output_root: Path,
    *,
    require_current_producer: bool = True,
    frozen_provenance: dict | None = None,
) -> dict:
    """Validate and freeze the root provenance identity shared by a DDA cohort."""
    root_path = output_root / "PROVENANCE.json"
    if frozen_provenance is not None:
        provenance = frozen_provenance
    elif require_current_producer:
        provenance = json.loads(root_path.read_text())
    else:
        provenance = validate_frozen_root_provenance(output_root)
    if require_current_producer:
        if provenance.get("schema") != "metaproteomics_root_provenance/v1":
            raise ValueError(f"unsupported root provenance schema in {root_path}")
        cli_path = Path(__file__).with_name("cli.py")
        if provenance.get("producer_digest") != _sha256(cli_path):
            raise ValueError(f"{root_path}: summary producer code changed")
    analysis = provenance.get("summary_outputs", {}).get("analysis_runs")
    if analysis is None:
        raise ValueError(f"{root_path}: analysis_runs.csv is not bound in root provenance")
    _validate_file_identity(analysis, "analysis_runs.csv")
    return {
        "root_provenance": _file_identity(root_path),
        "analysis_runs": analysis,
        "cohort": provenance["cohort"],
    }


def _space(name: str) -> dict:
    """Return a search-space definition, failing loudly on an unknown name."""
    if name not in SEARCH_SPACES:
        raise typer.BadParameter(f"unknown search space {name!r}; choose from {sorted(SEARCH_SPACES)}")
    return SEARCH_SPACES[name]


def _analysed_runs(
    output_root: Path,
    *,
    analysis_identity: dict | None = None,
) -> list[str]:
    """Return the complete filtered cohort bound by one validated root identity."""
    if analysis_identity is None:
        analysis_identity = validated_analysis_identity(output_root)
    identity_root = Path(str(analysis_identity["root_provenance"]["path"])).parent
    if identity_root.resolve() != output_root.resolve():
        raise ValueError("analysis identity belongs to a different output root")
    runs = pd.read_csv(
        analysis_identity["analysis_runs"]["path"],
        usecols=["sample", "total"],
        dtype={"sample": str},
    )
    samples = runs["sample"].astype(str).tolist()
    if len(samples) != len(set(samples)):
        raise ValueError("analysis_runs.csv contains duplicate samples")
    expected = [str(sample) for sample in analysis_identity["cohort"]["samples"]]
    if sorted(samples) != sorted(expected):
        raise ValueError("analysis_runs.csv does not equal the root-provenance cohort")
    if len(samples) != int(analysis_identity["cohort"]["run_count"]):
        raise ValueError("analysis_runs.csv run count disagrees with root provenance")
    if int(runs["total"].sum()) != int(analysis_identity["cohort"]["filtered_prediction_rows"]):
        raise ValueError("analysis_runs.csv does not cover every filtered prediction row")
    return sorted(samples)


def _fasta_for(output_root: Path, space: str) -> Path:
    """Path of a search space's extended FASTA."""
    return output_root / "verification" / "fasta" / f"{space}.faa"


@dataclass(frozen=True, slots=True)
class _AnalysisFilters:
    min_score: float
    min_length: int
    min_resolved: int
    mass_equiv: bool


def _extend_analysis_predictions(
    prediction_paths: list[Path],
    background: Path,
    output: Path,
    filters: _AnalysisFilters,
) -> FilterResult:
    """Extend a FASTA with prediction rows that meet the analysis filters."""
    with TemporaryDirectory(prefix=".eligible-predictions-", dir=output.parent) as temporary_dir:
        temporary_root = Path(temporary_dir)
        eligible_paths = [
            _materialize_analysis_predictions(
                path,
                temporary_root / path.parent.name / path.name,
                filters.min_length,
                filters.min_resolved,
            )
            for path in prediction_paths
        ]
        return extend_fasta(
            [str(path) for path in eligible_paths],
            background,
            output,
            FilterOptions(
                score_min=filters.min_score,
                use_anchor_bags=False,
                use_mass_equiv=filters.mass_equiv,
            ),
            prefix="alphanovo",
        )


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


def _invalidate_reference_consumers(output_root: Path, basis: str) -> None:
    """Remove publication markers that bind searches to the reference being rebuilt."""
    per_run_root = output_root / "verification" / "perrun"
    for arm in (basis, f"{basis}_standard"):
        arm_root = per_run_root / arm
        if arm_root.is_dir():
            for run_dir in arm_root.iterdir():
                if run_dir.is_dir() and not run_dir.is_symlink():
                    (run_dir / "COMPLETE.json").unlink(missing_ok=True)
    pooled_manifest = output_root / "verification" / "search" / basis / f"{basis}.fp-manifest"
    pooled_manifest.unlink(missing_ok=True)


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
    parts = [reference / name for name in partitions]
    missing = [part for part in parts if not part.is_file()]
    if missing:
        raise typer.BadParameter(f"reference partition missing: {missing[0]}")

    verification = output_root / "verification"
    verification.mkdir(parents=True, exist_ok=True)
    _invalidate_reference_consumers(output_root, basis)

    destination = verification / filename
    temporary_path = destination.with_name(f".{filename}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("xb") as temporary:
            for part in parts:
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    logger.info(f"Wrote {destination} ({destination.stat().st_size / 1e6:.1f} MB, {len(partitions)} partitions)")


@app.command("build-fasta")
def build_fasta(  # noqa: PLR0913
    space: str = typer.Option("uhgp90", help=f"Search space to build; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    min_score: float = MIN_SCORE,
    min_resolved: int = MIN_RESOLVED,
    frozen_analysis: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Allow a fully validated frozen analysis root produced by an older cli.py.",
    ),
) -> None:
    """Append the cohort's novel predictions to a pooled search background.

    This legacy pooled builder cannot establish run-level support. The per-run completion
    pipeline is the required path for summaries.
    """
    definition = _space(space)
    background = output_root / definition["background"]
    if not background.is_file():
        raise typer.BadParameter(f"background FASTA missing: {background}")

    runs = _analysed_runs(
        output_root,
        analysis_identity=validated_analysis_identity(output_root, require_current_producer=not frozen_analysis),
    )
    predictions = [predictions_dir / f"{run}_predictions.csv" for run in runs]
    missing = [str(path) for path in predictions if not path.is_file()]
    if missing:
        raise typer.BadParameter(f"{len(missing)} prediction files missing, first: {missing[0]}")
    logger.info(f"Pooling {len(predictions)} analysed runs into search space {space!r} over {background.name}")

    out_fasta = _fasta_for(output_root, space)
    out_fasta.parent.mkdir(parents=True, exist_ok=True)
    configure_logging(out_fasta.with_suffix(".extend_fasta.log"))

    result = _extend_analysis_predictions(
        predictions,
        background,
        out_fasta,
        _AnalysisFilters(
            min_score=min_score,
            min_length=MIN_LENGTH,
            min_resolved=min_resolved,
            mass_equiv=definition["mass_equiv"],
        ),
    )
    stats = result.stats
    logger.info(
        f"{space}: rows={stats.rows_total:,} score_pass={stats.rows_passed_score:,} "
        f"unique={stats.peptide_count_unique:,} collapsed={stats.peptide_count_collapsed:,} "
        f"exact={stats.match_exact:,} mass_equiv={stats.match_mass_equiv:,} appended={stats.appended:,}"
    )
    logger.info(f"Wrote {out_fasta} ({out_fasta.stat().st_size / 1e9:.2f} GB)")


@app.command("add-decoys")
def add_decoys(
    space: str = typer.Option("uhgp90", help=f"Search space to format; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
) -> None:
    """Format an extended FASTA as a target+decoy database with Philosopher.

    The raw target/decoy counts describe the whole search. They are not an estimator for
    false support among appended predictions.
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
    frozen_analysis: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Allow a fully validated frozen analysis root produced by an older cli.py.",
    ),
) -> None:
    """Write the FragPipe manifest over every analysed run, plus the search workflow."""
    definition = _space(space)
    run_dir = output_root / "verification" / "search" / space
    run_dir.mkdir(parents=True, exist_ok=True)

    fasta = _decoy_for(output_root, space)
    if not fasta.is_file():
        raise typer.BadParameter(f"target+decoy FASTA not found, run add-decoys first: {fasta}")

    runs = _analysed_runs(
        output_root,
        analysis_identity=validated_analysis_identity(output_root, require_current_producer=not frozen_analysis),
    )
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


def _tool_record(path: Path, version: str | None) -> dict:
    return {"identity": _file_identity(path), "version": version}


def _expected_filters(definition: dict) -> dict:
    """The filter contract every per-run search declares and every reader re-derives."""
    return {
        "min_score": MIN_SCORE,
        "min_length": MIN_LENGTH,
        "min_resolved": MIN_RESOLVED,
        "use_anchor_bags": False,
        "mass_equiv": definition["mass_equiv"],
    }


@dataclass(frozen=True, slots=True)
class RunInputs:
    """Every input binding one per-run DDA search, and the paths derived from them."""

    output_root: Path
    predictions_dir: Path
    mzml_dir: Path
    run: str
    space: str
    augmented: bool
    threads: int
    ram_gb: int

    @property
    def definition(self) -> dict:
        return _space(self.space)

    @property
    def arm(self) -> str:
        return self.space if self.augmented else f"{self.space}_standard"

    @property
    def predictions(self) -> Path:
        return self.predictions_dir / f"{self.run}_predictions.csv"

    @property
    def mzml(self) -> Path:
        return self.mzml_dir / f"{self.run}.mzML"

    @property
    def background(self) -> Path:
        return self.output_root / self.definition["background"]

    @property
    def run_dir(self) -> Path:
        return _per_run_dir(self.output_root, self.arm, self.run)


def _run_source_identity(inputs: RunInputs, analysis_identity: dict) -> dict:
    fragpipe_version = FRAGPIPE_ROOT.parent.name if FRAGPIPE_ROOT.name.lower() == "fragpipe" else FRAGPIPE_ROOT.name
    tools: dict[str, dict | None] = {
        "philosopher": _tool_record(PHILOSOPHER_BIN, PHILOSOPHER_BIN.name),
        "fragpipe": _tool_record(FRAGPIPE_BIN, fragpipe_version),
    }
    msfragger = sorted((FRAGPIPE_ROOT / "tools").glob("MSFragger-*/MSFragger-*.jar"))
    tools["msfragger"] = _tool_record(msfragger[-1], msfragger[-1].stem) if msfragger else None
    java = shutil.which("java")
    tools["java"] = _tool_record(Path(java), os.environ.get("JAVA_VERSION")) if java else None
    return {
        "run": inputs.run,
        "space": inputs.space,
        "arm": inputs.arm,
        "augmented": inputs.augmented,
        "execution": {"threads": inputs.threads, "ram_gb": inputs.ram_gb},
        "filters": _expected_filters(inputs.definition),
        "analysis": analysis_identity,
        "files": {
            "prediction_csv": _file_identity(inputs.predictions),
            "mzml": _file_identity(inputs.mzml),
            "background_fasta": _file_identity(inputs.background),
            "workflow_template": _file_identity(WORKFLOW_TEMPLATE),
        },
        "tools": tools,
        "tool_metadata_limitations": [
            "FragPipe and Philosopher versions are inferred from installed paths.",
            "Java version is recorded only when the launcher exports JAVA_VERSION.",
            "MSFragger version is inferred from its bundled jar name when present.",
        ],
    }


def _completion_path(run_dir: Path) -> Path:
    return run_dir / "COMPLETE.json"


def _run_lock_path(run_dir: Path) -> Path:
    """Place workspace locks outside the per-arm cohort directories."""
    verification_root = run_dir.parents[2]
    return verification_root / "locks" / run_dir.parent.name / f"{run_dir.name}.lock"


@contextmanager
def _locked_run_workspace(run_dir: Path) -> Iterator[None]:
    lock_dir = _run_lock_path(run_dir)
    lock_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        lock_dir.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"per-run workspace lock is already held: {lock_dir}") from error
    try:
        yield
    finally:
        lock_dir.rmdir()


def _validate_completion_declarations(
    path: Path,
    completion: dict,
    *,
    require_current_producer: bool,
) -> None:
    """Reject a completion manifest written by a different schema or invalid producer."""
    if completion.get("schema") != "dda_per_run_completion/v1":
        raise ValueError(f"unsupported per-run completion schema in {path}")
    producer_digest = completion.get("producer_digest")
    if not isinstance(producer_digest, str) or len(producer_digest) != 64:
        raise ValueError(f"{path}: missing DDA producer digest")
    if require_current_producer and producer_digest != _sha256(Path(__file__)):
        raise ValueError(f"{path}: DDA producer code changed")


def _validate_completion_binding(path: Path, completion: dict, expected_source: dict | None) -> None:
    """Bind the published completion to one source identity and the inputs generated from it."""
    source = completion["source_identity"]
    if expected_source is not None and source != expected_source:
        raise ValueError(f"{path}: stale per-run source identity")
    if completion.get("input_digest") != _json_digest(completion["input_identity"]):
        raise ValueError(f"{path}: input identity digest mismatch")
    if completion["input_identity"].get("source") != source:
        raise ValueError(f"{path}: source identity is not the one used by generated search inputs")


def _validate_completion_contract(
    path: Path,
    completion: dict,
    *,
    analysis_identity: dict,
) -> None:
    """Reject a completion whose arm, filters, support semantics or analysed cohort moved."""
    source = completion["source_identity"]
    definition = _space(source["space"])
    expected_arm = source["space"] if source["augmented"] else f"{source['space']}_standard"
    if source.get("arm") != expected_arm or source.get("filters") != _expected_filters(definition):
        raise ValueError(f"{path}: arm or filters changed")
    if completion.get("support_semantics") != SUPPORT_SEMANTICS:
        raise ValueError(f"{path}: missing run-level peptide-support semantics")
    if source["analysis"] != analysis_identity:
        raise ValueError(f"{path}: analysed cohort provenance changed")


def _validate_completion_identities(completion: dict) -> None:
    """Re-derive every recorded input, tool and output identity from the current filesystem."""
    source = completion["source_identity"]
    for label, identity in source["files"].items():
        _validate_file_identity(identity, label)
    for label, record in source["tools"].items():
        if record is not None:
            _validate_file_identity(record["identity"], f"{label} tool")
    for label, identity in completion["input_identity"]["generated"].items():
        _validate_file_identity(identity, f"generated {label}")
    for label, identity in completion["outputs"].items():
        _validate_file_identity(identity, f"DDA output {label}")


def _validate_completion_counts(path: Path, completion: dict) -> None:
    """Recount the accepted PSMs and the all-search diagnostic the manifest published."""
    outputs = completion["outputs"]
    counts = _psm_counts(Path(outputs["psm"]["path"]), expected_run=completion["source_identity"]["run"])
    diagnostic = _filter_log_counts(Path(outputs["filter_log"]["path"]))
    if completion.get("validated_counts") != {**counts, **diagnostic}:
        raise ValueError(f"{path}: validated PSM counts changed")


def _validate_run_completion(
    run_dir: Path,
    expected_source: dict | None = None,
    *,
    analysis_identity: dict,
    require_current_producer: bool = True,
) -> dict:
    path = _completion_path(run_dir)
    if not path.is_file():
        raise FileNotFoundError(f"missing atomic DDA completion manifest: {path}")
    completion = json.loads(path.read_text())
    _validate_completion_declarations(
        path,
        completion,
        require_current_producer=require_current_producer,
    )
    _validate_completion_binding(path, completion, expected_source)
    _validate_completion_contract(
        path,
        completion,
        analysis_identity=analysis_identity,
    )
    _validate_completion_identities(completion)
    _validate_completion_counts(path, completion)
    return completion


def _reuse_completed_run(inputs: RunInputs, source: dict, analysis_identity: dict) -> bool:
    """Report whether this run's directory already holds a search bound to ``source``.

    A directory that fails validation is stale or partial and is removed so the caller
    rebuilds it; a symlinked directory is never removed. The caller must hold the sibling
    workspace lock throughout this check and any subsequent rebuild.
    """
    run_dir = inputs.run_dir
    if not run_dir.exists():
        return False
    if run_dir.is_symlink():
        raise RuntimeError(f"refusing to replace symlinked per-run directory: {run_dir}")
    try:
        _validate_run_completion(
            run_dir,
            expected_source=source,
            analysis_identity=analysis_identity,
        )
    except (FileNotFoundError, ValueError, KeyError, RuntimeError, pd.errors.ParserError) as error:
        logger.warning(f"{inputs.run}: removing stale or partial search directory: {error}")
        shutil.rmtree(run_dir)
        return False
    return True


def _run_fragpipe(inputs: RunInputs, workflow_path: Path, manifest_path: Path) -> None:
    run_dir = inputs.run_dir
    fragpipe_home = run_dir / "fragpipe_home"
    fragpipe_home.mkdir()
    environment = os.environ.copy()
    java_options = environment.get("JAVA_OPTS", "")
    environment["JAVA_OPTS"] = f"{java_options} -Duser.home={fragpipe_home}".strip()
    command = [
        str(FRAGPIPE_BIN),
        "--headless",
        "--workflow",
        str(workflow_path),
        "--manifest",
        str(manifest_path),
        "--workdir",
        str(run_dir),
        "--config-tools-folder",
        str(FRAGPIPE_ROOT / "tools"),
        "--ram",
        str(inputs.ram_gb),
        "--threads",
        str(inputs.threads),
    ]
    if inputs.definition["slices"] > 1:
        # FragPipe drives MSFragger's database split through msfragger_pep_split.py, which
        # needs a Python with numpy and pandas; this interpreter has both.
        command.extend(["--config-python", sys.executable])
    subprocess.run(command, cwd=run_dir, env=environment, check=True)  # noqa: S603


def _generate_search_inputs(inputs: RunInputs) -> tuple[Path, Path, dict]:
    """Write this run's search FASTA, target+decoy database, manifest and workflow."""
    run_dir = inputs.run_dir
    arm = inputs.arm
    definition = inputs.definition
    out_fasta = run_dir / f"{arm}.faa"
    if inputs.augmented:
        stats = _extend_analysis_predictions(
            [inputs.predictions],
            inputs.background,
            out_fasta,
            _AnalysisFilters(
                min_score=MIN_SCORE,
                min_length=MIN_LENGTH,
                min_resolved=MIN_RESOLVED,
                mass_equiv=definition["mass_equiv"],
            ),
        ).stats
        logger.info(
            f"{inputs.run}: rows={stats.rows_total:,} score_pass={stats.rows_passed_score:,} "
            f"unique={stats.peptide_count_unique:,} appended={stats.appended:,}"
        )
    else:
        shutil.copyfile(inputs.background, out_fasta)

    subprocess.run([str(PHILOSOPHER_BIN), "workspace", "--init"], cwd=run_dir, check=True)  # noqa: S603
    subprocess.run(  # noqa: S603
        [str(PHILOSOPHER_BIN), "database", "--custom", str(out_fasta), "--prefix", DECOY_PREFIX],
        cwd=run_dir,
        check=True,
    )
    decoys = sorted(run_dir.glob(f"*decoys*{arm}*.fas"))
    if not decoys:
        raise RuntimeError(f"philosopher wrote no target+decoy FASTA in {run_dir}")

    mzml_link = run_dir / inputs.mzml.name
    mzml_link.symlink_to(inputs.mzml)
    manifest_path = run_dir / f"{arm}.fp-manifest"
    manifest_path.write_text(f"{mzml_link}\t{EXPERIMENT_NAME}\t\tDDA\n", encoding="utf-8")
    overrides = {
        "database.db-path": str(decoys[-1]),
        "msfragger.misc.slice-db": str(definition["slices"]),
        "msfragger.calibrate_mass": str(definition["calibrate_mass"]),
    }
    workflow = WORKFLOW_TEMPLATE.read_text(encoding="utf-8")
    lines = [line for line in workflow.splitlines() if line.split("=", 1)[0] not in overrides]
    lines.extend(f"{key}={value}" for key, value in overrides.items())
    workflow_path = run_dir / f"{arm}.workflow"
    workflow_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    generated = {
        "search_fasta": _file_identity(out_fasta),
        "target_decoy_fasta": _file_identity(decoys[-1]),
        "fragpipe_manifest": _file_identity(manifest_path),
        "workflow": _file_identity(workflow_path),
    }
    return workflow_path, manifest_path, generated


def _build_run_search(inputs: RunInputs, source: dict) -> None:
    """Build and publish one search while its caller holds the workspace lock."""
    run_dir = inputs.run_dir
    run_dir.mkdir(parents=True)
    configure_logging(run_dir / "per_run.log")
    workflow_path, manifest_path, generated = _generate_search_inputs(inputs)
    input_identity = {"source": source, "generated": generated}
    _run_fragpipe(inputs, workflow_path, manifest_path)

    psm_path = run_dir / EXPERIMENT_NAME / "psm.tsv"
    filter_log = psm_path.parent / "filter.log"
    counts = _psm_counts(psm_path, expected_run=inputs.run)
    diagnostic = _filter_log_counts(filter_log)
    completion = {
        "schema": "dda_per_run_completion/v1",
        "run": inputs.run,
        "arm": inputs.arm,
        "source_identity": source,
        "input_identity": input_identity,
        "input_digest": _json_digest(input_identity),
        "outputs": {"psm": _file_identity(psm_path), "filter_log": _file_identity(filter_log)},
        "validated_counts": {**counts, **diagnostic},
        "support_semantics": SUPPORT_SEMANTICS,
        "producer_digest": _sha256(Path(__file__)),
    }
    _write_json_atomic(_completion_path(run_dir), completion)
    logger.info(f"{inputs.run}: atomically completed {inputs.arm} with {counts['psms']:,} accepted assignments")


@app.command("per-run")
def per_run(  # noqa: PLR0913
    run: str = typer.Option(..., help="Run stem whose own predictions become the search space."),
    space: str = typer.Option("preds", help=f"Search space to build; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    predictions_dir: Path = DEFAULT_PREDICTIONS_DIR,
    mzml_dir: Path = DEFAULT_MZML_DIR,
    augmented: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Append this run's de novo predictions. --no-augmented searches the basis alone.",
    ),
    frozen_analysis: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Allow a fully validated frozen analysis root produced by an older cli.py.",
    ),
    threads: int = 16,
    ram_gb: int = 8,
) -> None:
    """Run one input-bound search and publish completion only after PSM validation.

    Run-level peptide support retains every prediction row with the accepted normalized
    peptide in this run. Frozen analysis roots require an explicit opt-in; their recorded
    artifacts are revalidated before the search starts.
    """
    if threads < 1 or ram_gb < 1:
        raise typer.BadParameter("threads and ram-gb must both be positive")
    _space(space)
    analysis_identity = validated_analysis_identity(
        output_root,
        require_current_producer=not frozen_analysis,
    )
    if run not in _analysed_runs(output_root, analysis_identity=analysis_identity):
        raise typer.BadParameter(f"run is not in the complete filtered cohort: {run}")
    inputs = RunInputs(
        output_root=output_root,
        predictions_dir=predictions_dir,
        mzml_dir=mzml_dir,
        run=run,
        space=space,
        augmented=augmented,
        threads=threads,
        ram_gb=ram_gb,
    )
    source = _run_source_identity(inputs, analysis_identity)
    with _locked_run_workspace(inputs.run_dir):
        if _reuse_completed_run(inputs, source, analysis_identity):
            logger.info(f"{run}: current completed search already matches every input")
            return
        _build_run_search(inputs, source)


def _psm_counts(psm_path: Path, expected_run: str | None = None) -> dict[str, int]:
    """Count assignments and distinct normalized appended peptides; reject mixed runs."""
    counts = {"psms": 0, "prediction": 0, "background": 0, "decoy": 0}
    peptides: set[str] = set()
    for chunk in pd.read_csv(psm_path, sep="\t", usecols=PSM_COLUMNS, chunksize=500_000, dtype=str):
        if expected_run is not None:
            spectrum_runs = (
                chunk["Spectrum File"]
                .str.replace(r"^interact-", "", regex=True)
                .str.replace(r"\.pep\.xml$", "", regex=True)
            )
            unexpected = sorted(set(spectrum_runs.dropna()) - {expected_run})
            if unexpected:
                raise ValueError(f"{psm_path}: spectra belong to unexpected runs {unexpected}")
        protein = chunk["Protein"].fillna("")
        label = pd.Series("background", index=chunk.index)
        label[protein.str.startswith(PREDICTION_TAG)] = "prediction"
        label[protein.str.startswith(DECOY_PREFIX)] = "decoy"
        counts["psms"] += len(chunk)
        for value, count in label.value_counts().items():
            counts[str(value)] += int(count)
        peptides.update(chunk.loc[label == "prediction", "Peptide"].dropna().map(normalize_peptide_sequence))
    counts["prediction_peptides"] = len(peptides)
    return counts


def _filter_log_counts(log_path: Path) -> dict[str, float | int]:
    """Read Philosopher's raw all-search target/decoy diagnostic.

    These counts pool background and appended entries. Their decoy fraction is not an
    estimate of false appended-prediction support.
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
            f"{log_path}: Philosopher's filter log matched no count pattern; "
            "a scrape miss must not read as a zero all-search decoy fraction"
        )
    return {
        "all_search_raw_psms": int(searched.group(1)),
        "all_search_raw_target": target,
        "all_search_raw_decoy": decoy,
        "all_search_decoy_fraction": decoy / total,
    }


def _completed_searches(
    output_root: Path,
    arm: str,
    *,
    require_current_producer: bool = True,
    analysis_identity: dict | None = None,
) -> dict[str, dict]:
    if analysis_identity is None:
        analysis_identity = validated_analysis_identity(
            output_root,
            require_current_producer=require_current_producer,
        )
    runs = _analysed_runs(output_root, analysis_identity=analysis_identity)
    expected = set(runs)
    root = output_root / "verification" / "perrun" / arm
    actual = {path.name for path in root.iterdir() if path.is_dir()} if root.is_dir() else set()
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(f"incomplete DDA cohort for {arm}: missing={missing}, extra={extra}")
    completions = {}
    for run in runs:
        completion = _validate_run_completion(
            root / run,
            require_current_producer=require_current_producer,
            analysis_identity=analysis_identity,
        )
        if completion.get("run") != run or completion.get("arm") != arm:
            raise ValueError(f"{root / run}: completion manifest names the wrong run or arm")
        completions[run] = completion
    return completions


@dataclass(frozen=True, slots=True)
class ValidatedRunSearch:
    """Paths from one complete per-run search after every recorded identity validates."""

    run: str
    arm: str
    psm_path: Path
    search_fasta_path: Path
    completion: dict


def validated_run_searches(
    output_root: Path,
    arm: str,
    *,
    require_current_producer: bool = True,
    analysis_identity: dict | None = None,
) -> dict[str, ValidatedRunSearch]:
    """Return the exact provenance-bound cohort for ``arm``.

    Current pipeline stages require the producer source to match. Downstream figures may
    explicitly consume frozen completions after every recorded artifact identity validates.
    A supplied cohort identity avoids repeating root validation; every nested per-run
    artifact identity and validated count is still re-derived.
    """
    completions = _completed_searches(
        output_root,
        arm,
        require_current_producer=require_current_producer,
        analysis_identity=analysis_identity,
    )
    searches: dict[str, ValidatedRunSearch] = {}
    for run, completion in completions.items():
        searches[run] = ValidatedRunSearch(
            run=run,
            arm=arm,
            psm_path=Path(completion["outputs"]["psm"]["path"]),
            search_fasta_path=Path(completion["input_identity"]["generated"]["search_fasta"]["path"]),
            completion=completion,
        )
    return searches


@app.command()
def summarize(
    space: str = typer.Option("preds", help=f"Per-run search arm to summarise; one of {sorted(SEARCH_SPACES)}."),
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    per_run: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Required. Pooled DDA summaries are intentionally unsupported.",
    ),
    augmented: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Use the augmented arm. --no-augmented summarizes the sibling standard arm.",
    ),
) -> None:
    """Summarize a complete cohort of input-bound per-run searches.

    Run-level peptide support retains every prediction row with the accepted normalized
    peptide in that run. Philosopher's raw decoy fraction remains an all-search diagnostic,
    not an appended-prediction error estimate.
    """
    _space(space)
    if not per_run:
        raise typer.BadParameter("pooled DDA summaries are retired; use the completed per-run cohort")
    arm = space if augmented else f"{space}_standard"
    completions = _completed_searches(output_root, arm)
    rows = []
    for run, completion in completions.items():
        counts = completion["validated_counts"]
        rows.append(
            {
                "search": run,
                **counts,
                "support_unit": "run-level normalized-peptide support",
                "retained_rows": "all same normalized-peptide prediction rows in run",
                "all_search_diagnostic_scope": "background and appended entries",
            }
        )
        logger.info(
            f"{run}: accepted_assignments={counts['psms']:,} appended_assignments={counts['prediction']:,} "
            f"supported_peptides={counts['prediction_peptides']:,} "
            f"all_search_decoy_fraction={counts['all_search_decoy_fraction']:.4f}"
        )
    table = pd.DataFrame(rows).set_index("search").sort_index()
    destination = output_root / "verification" / f"summary_{arm}_perrun.csv"
    temporary = destination.with_name(f".{destination.name}.tmp")
    table.to_csv(temporary)
    temporary.replace(destination)
    logger.info(f"Wrote {destination} ({len(table)} complete searches)")


if __name__ == "__main__":
    app()
