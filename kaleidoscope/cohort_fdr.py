"""Calibrate several finished runs together, as one cohort.

**A cohort q-value describes the cohort, not any single sample.** It is the expected fraction of
false positives among the rows accepted across every pooled run at once, and it says nothing about
the false discovery rate inside any one of them. That is a different scientific claim from the
per-sample q-value ``kaleidoscope run`` publishes. A reader who takes a cohort q-value as a
statement about one sample has over-claimed. Both numbers are kept side by side in the output,
prefixed ``cohort_`` and ``sample_``, so that no column called plain ``Q`` can be mistaken for
either one.

What this module does, in order: read the ``psm_results.parquet`` of several completed runs, refuse
the set unless every run is comparable, concatenate the calibration-eligible rows into one frame,
call :func:`kaleidoscope.fdr.ecdf_fdr` **once** over that frame, and write the recalibrated table
plus a per-sample summary. There is no calibration arithmetic here. ``ecdf_fdr`` is the single
entry point, so any change to how it strata-splits its input is inherited automatically.

Why pool at all. Calibration splits rows into strata and needs enough decoys in a stratum to
estimate a null score distribution; a stratum that is too thin is refused and its rows get no
q-value. Pooling multiplies the decoys available to every stratum. Measured on the seven MPNST
runs in ``.context/dark/runs``: calibrated one run at a time, no row at all reaches q <= 0.01;
pooled, 3,619 do, of which 581 are annotated outside protein-coding sequence. Pooling rescues thin
strata; whether any row then clears the requested cutoff is an assay result, not a property of
cohort calibration.

This is a second pass over finished runs, not a mode of ``kaleidoscope run``: a run processes one
sample and writes one directory, and a cohort needs several of those directories to already exist.

Terms, for a reader who knows statistics but not proteomics. A **spectrum** is one mass measurement
of one peptide; a run reports at most one peptide identification per spectrum, and each such row is
a **PSM**. A **target** row proposes a peptide that really occurs in the genome searched; a
**decoy** row proposes a deliberately fabricated peptide that does not, and the decoys are the null
sample the calibration measures against. A **sample** is the biological specimen one run analysed,
and a **cohort** is a set of samples searched with the same configuration. ``CDS`` is the
annotation for a peptide falling in known protein-coding sequence; every other annotation is the
"dark" proteome this pipeline exists to find. FDR, q-value and PEP are defined in
:mod:`kaleidoscope.fdr`; target/decoy competition in :mod:`kaleidoscope.competition`.

Scope: the genomic calibration pool only. A run may also carry AIRR (antibody repertoire) target
rows, whose null is one donor's own repertoire with the residue order shuffled. That null is
specific to a donor and cannot be pooled across a cohort, so those rows are published with their
per-sample values, an empty cohort q-value, and a ``cohort_calibration_reason`` saying why. They
are never silently dropped.
"""

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
from loguru import logger

import kaleidoscope.cohort_validation as cohort_validation_module
import kaleidoscope.competition as competition_module
import kaleidoscope.fdr as fdr_module
import kaleidoscope.result_io as result_io_module
from alphanovo.utils.prediction_provenance import canonical_json_digest
from kaleidoscope.cohort_validation import load_run_contract
from kaleidoscope.competition import CALIBRATION_RESULT_COLUMNS, PSM_RESULT_DTYPES
from kaleidoscope.fdr import ecdf_fdr
from kaleidoscope.prediction_validation import validate_prediction_generation_identity
from kaleidoscope.result_io import (
    RUN_CONTRACT_KEY,
    publish_output_directory,
    read_parquet_contract,
    validate_output_path,
    write_parquet,
)
from kaleidoscope.run_contract import artifact_identity, is_safe_sample_id

COHORT_CONTRACT_KEY = "kaleidoscope.cohort_fdr_contract"
COHORT_PSM_FILE = "cohort_psm_results.parquet"
COHORT_SUMMARY_FILE = "cohort_summary.csv"
COHORT_RESULT_FILES = (COHORT_PSM_FILE, COHORT_SUMMARY_FILE)
_COHORT_IMPLEMENTATION_DEPENDENCIES: tuple[ModuleType, ...] = (
    competition_module,
    cohort_validation_module,
    fdr_module,
    result_io_module,
)

# The one acceptance predicate this pipeline publishes, quoted from the ``acceptance_rule`` key of
# ``statistical_control_contract`` in :mod:`kaleidoscope.competition`. Every input run is required
# to publish this exact string, and :func:`apply_acceptance_rule` is checked against each run's
# already-published ``accepted`` column before it is trusted to recompute anything.
ACCEPTANCE_RULE = "target and calibration_valid and Q <= q_cutoff"

# ``ecdf_fdr`` fits a mixture against a reference component; this is the annotation of that
# component, matching the genomic branch of ``calibrate_competition_table``.
ANCHOR_ANNOTATION = "CDS"
CALIBRATION_POOL = "genomic"

# A cohort q-value for an AIRR row would mean pooling one donor's shuffled repertoire with another
# donor's, which is not a null for either. The rows are kept and labelled instead.
AIRR_NULL_IS_PER_DONOR = "airr_null_is_per_donor"

# Columns this module reads out of a published run. Everything else in the file rides along
# untouched, and a run publishes whichever calibration columns its pipeline version wrote, so a
# run older than a calibration column simply has no ``sample_`` twin for it. Comparability across
# the pooled runs is enforced by requiring one identical file schema, not by requiring the schema
# this code was compiled against.
_REQUIRED_COLUMNS = frozenset(
    {
        "sample",
        "Sequence",
        "Annotation",
        "Decoy",
        "Score",
        "fdr_score",
        "competition_state",
        "calibration_pool",
        "Q",
        "calibration_valid",
        "accepted",
    }
)
_SCOPED_COLUMNS = (*CALIBRATION_RESULT_COLUMNS, "accepted")
# The ``sample_`` columns keep the dtypes the run published; only the ``cohort_`` columns are
# built here, out of the object array ``ecdf_fdr`` hands back, and need casting.
_COHORT_DTYPES = {f"cohort_{name}": PSM_RESULT_DTYPES[name] for name in _SCOPED_COLUMNS}

# What a row that cohort calibration never attempted looks like, one entry per calibration column
# ``kaleidoscope.competition`` publishes. Only the published columns are written, so a column that
# has a default here but is not yet published is simply unused; a published column with no default
# stops the import.
_UNCALIBRATED: dict[str, object] = {
    "pi": np.nan,
    "pi_lower": np.nan,
    "PEP": np.nan,
    "Q": np.nan,
    "calibration_valid": False,
    "calibration_reason": AIRR_NULL_IS_PER_DONOR,
    # A row that was never calibrated was never assigned a length stratum either.
    "calibration_length_stratum": pd.NA,
    "calibration_n_targets": 0,
    "calibration_n_decoys": 0,
    "calibration_n_anchor_decoys": 0,
    "calibration_target_decoy_auc": np.nan,
    "calibration_target_decoy_pvalue": np.nan,
    "calibration_component_separation": np.nan,
    "calibration_gof_distance": np.nan,
    "calibration_gof_bound": np.nan,
}
assert set(CALIBRATION_RESULT_COLUMNS) <= set(_UNCALIBRATED), "every published calibration column needs a default"


@dataclass(frozen=True)
class CohortCalibration:
    """One cohort recalibration, before it is written anywhere.

    Attributes
    ----------
    psms : pandas.DataFrame
        Every calibration-eligible row of every pooled run, carrying a ``sample`` column, the
        run's published ``sample_``-prefixed calibration columns, and the new ``cohort_``-prefixed
        ones.
    summary : pandas.DataFrame
        One row per sample plus one cohort row. See :func:`calibrate_cohort`.
    contract : dict[str, object]
        Audit metadata embedded in the published Parquet file.
    """

    psms: pd.DataFrame
    summary: pd.DataFrame
    contract: dict[str, object]


def apply_acceptance_rule(
    competition_state: pd.Series,
    calibration_valid: pd.Series,
    q_values: pd.Series,
    q_cutoff: float,
) -> pd.Series:
    """Apply the published acceptance predicate ``target and calibration_valid and Q <= q_cutoff``.

    This is the pipeline's only acceptance rule, applied here to whichever scope's columns are
    passed in. A missing q-value compares false, so an uncalibrated row is rejected.

    Parameters
    ----------
    competition_state : pandas.Series
        Per-row competition outcome; only ``"target"`` can be accepted.
    calibration_valid : pandas.Series
        Whether calibration produced a usable q-value for the row.
    q_values : pandas.Series
        Q-values in the same scope as ``calibration_valid``.
    q_cutoff : float
        Inclusive q-value threshold.

    Returns
    -------
    pandas.Series
        Boolean acceptance flag.
    """
    return competition_state.eq("target") & calibration_valid.astype(bool) & q_values.le(q_cutoff)


def calibrate_cohort(run_dirs: Sequence[Path], *, q_cutoff: float) -> CohortCalibration:
    """Pool several completed runs and calibrate them as one cohort.

    Reads each run, refuses the set unless every run is comparable (see :func:`load_cohort_rows`),
    calls :func:`kaleidoscope.fdr.ecdf_fdr` once over the pooled rows, and recomputes acceptance at
    ``q_cutoff`` from the cohort q-value.

    The summary has one row per sample and one ``scope="cohort"`` total row. Its ``sample_*``
    counts are the runs' own published decisions, taken at the q-cutoff each run was published
    with, which the contract records as ``run_q_cutoff``; its ``cohort_*`` counts are taken at
    ``q_cutoff``. Compare the two columns only when those cutoffs agree.

    Parameters
    ----------
    run_dirs : Sequence[pathlib.Path]
        At least two completed ``kaleidoscope run`` output directories.
    q_cutoff : float
        Inclusive cohort q-value threshold for ``cohort_accepted``.

    Returns
    -------
    CohortCalibration
        Pooled rows, per-sample summary, and audit contract.

    Raises
    ------
    ValueError
        If fewer than two runs are given, if ``q_cutoff`` is not a probability, or if the runs are
        not comparable.
    RuntimeError
        If the acceptance predicate does not reproduce the runs' own published decisions, or if
        calibration returns a non-positive q-value.
    """
    if not np.isfinite(q_cutoff) or not 0 <= q_cutoff <= 1:
        raise ValueError("q_cutoff must be finite and between 0 and 1")
    pooled, identity, run_q_cutoff, run_paths, run_results = load_cohort_rows(run_dirs)

    # Reuse, not reimplementation: the predicate below is about to decide the cohort's accepted
    # set, so it is first required to reproduce every published per-sample decision from that
    # run's own columns. If this ever fails, the published rule and this one have drifted apart
    # and neither result can be trusted.
    reproduced = apply_acceptance_rule(
        pooled["competition_state"],
        pooled["sample_calibration_valid"],
        pooled["sample_Q"],
        run_q_cutoff,
    )
    disagreements = int((reproduced != pooled["sample_accepted"]).sum())
    if disagreements:
        raise RuntimeError(
            f"the published acceptance rule {ACCEPTANCE_RULE!r} does not reproduce "
            f"{disagreements} of {len(pooled)} published per-sample decisions"
        )

    for name in CALIBRATION_RESULT_COLUMNS:
        pooled[f"cohort_{name}"] = _UNCALIBRATED[name]
    calibrated_index = pooled.index[pooled["calibration_pool"].eq(CALIBRATION_POOL)]
    if len(calibrated_index):
        # ``fdr_score`` is the column the FDR stage ranks on, handed over as ``Score`` exactly as
        # ``calibrate_competition_table`` does, so this pass sees the same input the run saw.
        calibrated = ecdf_fdr(
            pooled.loc[calibrated_index].assign(
                Score=pooled.loc[calibrated_index, "fdr_score"],
                _cohort_row=calibrated_index,
            ),
            seq_col="Sequence",
            out_col="Q",
            anchor_annotation=ANCHOR_ANNOTATION,
        ).set_index("_cohort_row")
        pooled.loc[calibrated_index, [f"cohort_{name}" for name in CALIBRATION_RESULT_COLUMNS]] = calibrated.loc[
            calibrated_index,
            list(CALIBRATION_RESULT_COLUMNS),
        ].to_numpy()

    pooled["cohort_calibration_valid"] = pooled["cohort_calibration_valid"].astype(bool)
    if (pooled.loc[pooled["cohort_calibration_valid"], "cohort_Q"] <= 0).any():
        raise RuntimeError("cohort calibration produced a non-positive Q-value")
    pooled["cohort_accepted"] = apply_acceptance_rule(
        pooled["competition_state"],
        pooled["cohort_calibration_valid"],
        pooled["cohort_Q"],
        q_cutoff,
    )
    pooled = pooled.astype(_COHORT_DTYPES)

    contract = {
        "unit": "one calibration-eligible spectrum of one completed run",
        "scope": "cohort",
        "inference": (
            "a cohort q-value is the expected false discovery rate over the pooled cohort, not "
            "within any single sample. It is not the per-sample q-value and must not be reported "
            "as one"
        ),
        "calibration_entry_point": "kaleidoscope.fdr.ecdf_fdr",
        "calibration_pool": CALIBRATION_POOL,
        "anchor_annotation": ANCHOR_ANNOTATION,
        "excluded_pool_reason": AIRR_NULL_IS_PER_DONOR,
        "acceptance_rule": ACCEPTANCE_RULE,
        "cohort_q_cutoff": float(q_cutoff),
        "run_q_cutoff": run_q_cutoff,
        "samples": sorted(run_paths),
        "run_dirs": {sample: str(path) for sample, path in sorted(run_paths.items())},
        "search_identity": identity,
        "run_results": dict(sorted(run_results.items())),
        "cohort_implementation": _cohort_implementation_identity(),
        "artifacts": sorted(COHORT_RESULT_FILES),
    }
    return CohortCalibration(pooled, _summarize(pooled, run_paths), contract)


def load_cohort_rows(
    run_dirs: Sequence[Path],
) -> tuple[pd.DataFrame, dict[str, object], float, dict[str, Path], dict[str, dict[str, object]]]:
    """Read completed runs and pool their calibration-eligible rows.

    Pooling runs that were not searched the same way would be silently wrong, so every
    comparability requirement is a refusal rather than a guess: each directory must hold a
    ``psm_results.parquet``, the files must share one column-and-dtype schema, no sample may
    appear twice, and every run must publish the same search and prediction-generation
    configuration. Comparability is judged on what the run contract records: its ``search``,
    ``search_implementation``, ``statistical_control``, prediction checkpoint/configuration, and
    the content hashes of the reference FASTA and GTF.

    Parameters
    ----------
    run_dirs : Sequence[pathlib.Path]
        At least two completed ``kaleidoscope run`` output directories.

    Returns
    -------
    pooled : pandas.DataFrame
        Target and decoy rows of every run, with the runs' calibration columns renamed to a
        ``sample_`` prefix.
    identity : dict[str, object]
        The search configuration every run shares.
    run_q_cutoff : float
        Q-value threshold every run published its own ``accepted`` column at.
    run_paths : dict[str, pathlib.Path]
        Directory each sample was read from.
    run_results : dict[str, dict[str, object]]
        Content identity of each ``psm_results.parquet`` source artifact and its embedded run
        contract.

    Raises
    ------
    ValueError
        If a directory holds no readable result, if two runs disagree on schema or search
        configuration, or if a sample appears twice.
    TypeError
        If a run contract's search configuration is not shaped the way the pipeline writes it.
    """
    if len(run_dirs) < 2:
        raise ValueError(f"a cohort needs at least two runs, got {len(run_dirs)}")
    first = _load_run(Path(run_dirs[0]))
    frames = [first.rows]
    run_paths = {first.sample: Path(run_dirs[0])}
    run_results = {first.sample: first.result_identity}
    for run_dir in run_dirs[1:]:
        run = _load_run(Path(run_dir))
        if run.sample in run_paths:
            raise ValueError(f"sample {run.sample!r} appears twice: {run_paths[run.sample]} and {run_dir}")
        if run.schema != first.schema:
            raise ValueError(
                f"sample {run.sample!r} publishes a different psm_results schema from {first.sample!r}: "
                f"{sorted(set(run.schema) ^ set(first.schema))}"
            )
        if run.identity != first.identity:
            differing = sorted(key for key in run.identity if run.identity[key] != first.identity[key])
            raise ValueError(
                f"sample {run.sample!r} was not searched like {first.sample!r} and cannot be pooled with it; "
                f"the run contracts differ on: {differing}"
            )
        run_paths[run.sample] = Path(run_dir)
        run_results[run.sample] = run.result_identity
        frames.append(run.rows)
    pooled = pd.concat(frames, ignore_index=True)
    return (
        pooled.rename(columns={name: f"sample_{name}" for name in _SCOPED_COLUMNS if name in pooled.columns}),
        first.identity,
        first.q_cutoff,
        run_paths,
        run_results,
    )


def read_run_manifest(path: Path) -> list[Path]:
    """Read a cohort manifest: one completed run directory per line.

    Blank lines are skipped, and so is any line whose first non-space character is ``#``. A ``#``
    elsewhere is part of the path, because directory names may legitimately contain one.

    Parameters
    ----------
    path : pathlib.Path
        Manifest file.

    Returns
    -------
    list[pathlib.Path]
        Run directories, in manifest order.

    Raises
    ------
    ValueError
        If the manifest is not a readable file or lists no directories.
    """
    if not path.is_file():
        raise ValueError(f"cohort manifest is not a file: {path}")
    directories = []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            directories.append(Path(line))
    if not directories:
        raise ValueError(f"cohort manifest lists no run directories: {path}")
    return directories


def run_cohort_fdr(run_dirs: Sequence[Path], out_dir: Path, *, q_cutoff: float) -> Path:
    """Calibrate a cohort and publish its immutable result directory.

    Parameters
    ----------
    run_dirs : Sequence[pathlib.Path]
        At least two completed ``kaleidoscope run`` output directories.
    out_dir : pathlib.Path
        New cohort result directory.
    q_cutoff : float
        Inclusive cohort q-value threshold.

    Returns
    -------
    pathlib.Path
        The published directory.
    """
    out = Path(out_dir)
    validate_output_path(out)
    calibration = calibrate_cohort(run_dirs, q_cutoff=q_cutoff)
    with publish_output_directory(out) as staged:
        summary_path = staged / COHORT_SUMMARY_FILE
        calibration.summary.to_csv(summary_path, index=False)
        contract = {
            **calibration.contract,
            "csv_artifacts": {COHORT_SUMMARY_FILE: artifact_identity(summary_path)},
        }
        write_parquet(
            calibration.psms,
            staged / COHORT_PSM_FILE,
            metadata_key=COHORT_CONTRACT_KEY,
            contract=contract,
        )
    cohort_row = calibration.summary.iloc[-1]
    logger.info(
        "cohort-calibrated {} samples: {} rows, {} accepted at cohort q <= {} ({} outside CDS), against "
        "{} accepted per sample; wrote {}",
        int(cohort_row["n_samples"]),
        len(calibration.psms),
        int(cohort_row["cohort_accepted"]),
        q_cutoff,
        int(cohort_row["cohort_accepted_non_cds"]),
        int(cohort_row["sample_accepted"]),
        out,
    )
    return out


def _sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _cohort_implementation_identity() -> dict[str, object]:
    """Identify the loaded cohort-calibration code and every direct calibration dependency."""
    sources = [("kaleidoscope.cohort_fdr", Path(__file__))]
    for module in _COHORT_IMPLEMENTATION_DEPENDENCIES:
        if module.__file__ is None:
            raise RuntimeError(f"cohort calibration module has no source file: {module.__name__}")
        sources.append((module.__name__, Path(module.__file__)))
    sources.sort(key=lambda item: item[0])

    digest = hashlib.sha256()
    modules: dict[str, dict[str, str]] = {}
    for module_name, path in sources:
        source = path.read_bytes()
        source_sha256 = hashlib.sha256(source).hexdigest()
        modules[module_name] = {"path": str(path.resolve()), "sha256": source_sha256}
        digest.update(module_name.encode())
        digest.update(b"\0")
        digest.update(source)
        digest.update(b"\0")
    return {"sha256": digest.hexdigest(), "modules": modules}


def _result_identity(path: Path, contract: Mapping[str, object]) -> dict[str, object]:
    """Identify one exact source result and its embedded run contract."""
    return {
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
        "run_contract_sha256": canonical_json_digest(contract),
    }


def _validate_competition_labels(sample: str, table: pd.DataFrame) -> None:
    """Reject calibration labels that disagree with a target or decoy state."""
    state = table["competition_state"]
    eligible = state.isin(("target", "decoy"))
    selected = table.loc[eligible]
    expected_labels = state.loc[eligible].map({"target": "T", "decoy": "D"})
    if not selected["Decoy"].astype("string").equals(expected_labels.astype("string")):
        raise ValueError(f"{sample}: target/decoy labels disagree with competition state")
    if selected[["calibration_pool", "Annotation"]].isna().any().any():
        raise ValueError(f"{sample}: calibration-eligible rows contain missing labels")
    if not set(selected["calibration_pool"]) <= {"genomic", "airr"}:
        raise ValueError(f"{sample}: calibration-eligible rows contain an unknown pool")


@dataclass(frozen=True)
class _Run:
    """One completed run, reduced to what pooling needs."""

    sample: str
    rows: pd.DataFrame
    # Ordered (column, dtype) pairs of the whole published file, so a reordered or widened schema
    # is a difference and not a silent alignment.
    schema: tuple[tuple[str, str], ...]
    identity: dict[str, object]
    q_cutoff: float
    result_identity: dict[str, object]


def _load_run(run_dir: Path) -> _Run:
    """Read one run's calibration-eligible rows, its schema, and its search identity."""
    path = run_dir / "psm_results.parquet"
    if not path.is_file():
        raise ValueError(f"run directory holds no psm_results.parquet: {run_dir}")
    embedded_contract = read_parquet_contract(path, metadata_key=RUN_CONTRACT_KEY)
    sample = embedded_contract.get("sample")
    if not is_safe_sample_id(sample):
        raise ValueError(f"run contract carries no publishable sample identity: {sample!r} in {path}")
    assert isinstance(sample, str)
    contract = load_run_contract(sample, run_dir)
    table = pd.read_parquet(path)
    schema = tuple((str(name), str(dtype)) for name, dtype in table.dtypes.items())
    published_samples = set(table["sample"].unique()) if "sample" in table.columns else set()
    if published_samples - {sample}:
        raise ValueError(f"{sample}: psm_results rows are labelled {sorted(published_samples)}")
    missing = _REQUIRED_COLUMNS - set(table.columns)
    if missing:
        raise ValueError(f"{sample}: psm_results lacks columns cohort calibration reads: {sorted(missing)}")
    _validate_competition_labels(sample, table)
    rows = table[table["competition_state"].isin(("target", "decoy"))].reset_index(drop=True)
    identity, q_cutoff = _search_identity(sample, contract)
    return _Run(sample, rows, schema, identity, q_cutoff, _result_identity(path, contract))


def _statistical_control_identity(sample: str, value: object) -> tuple[dict[str, object], float]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{sample}: run contract statistical_control is not an object")
    if value.get("acceptance_rule") != ACCEPTANCE_RULE:
        raise ValueError(
            f"{sample}: run was published under acceptance rule "
            f"{value.get('acceptance_rule')!r}, not {ACCEPTANCE_RULE!r}"
        )
    # An incomplete score population has no valid q-values and contributes decoys drawn from an
    # unknown fraction of the spectra.
    if value.get("score_population_complete") is not True:
        raise ValueError(f"{sample}: run was published from an incomplete score population")
    q_cutoff = value.get("q_cutoff")
    if isinstance(q_cutoff, bool) or not isinstance(q_cutoff, (int, float)) or not 0 <= q_cutoff <= 1:
        raise ValueError(f"{sample}: run contract q_cutoff is not a probability: {q_cutoff!r}")
    return dict(value), float(q_cutoff)


def _reference_identity(sample: str, inputs: Mapping[str, object]) -> dict[str, str]:
    reference: dict[str, str] = {}
    for name in ("ref_fasta", "gtf"):
        identity = inputs.get(name)
        digest = identity.get("sha256") if isinstance(identity, Mapping) else None
        if not isinstance(digest, str):
            raise TypeError(f"{sample}: run contract records no content hash for {name}")
        reference[name] = digest
    return reference


def _prediction_generation_identity(sample: str, value: object) -> dict[str, object]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{sample}: run contract records no prediction identity")
    try:
        generation = validate_prediction_generation_identity(value.get("generation"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{sample}: run contract has an invalid prediction-generation identity") from error
    checkpoint = generation["checkpoint"]
    manifest = generation["generation_implementation_manifest"]
    assert isinstance(checkpoint, Mapping)
    assert isinstance(manifest, Mapping)
    return {
        "checkpoint_sha256": checkpoint["sha256"],
        "score_generation_config": generation["score_generation_config"],
        "score_generation_config_sha256": generation["score_generation_config_sha256"],
        "implementation_sha256": manifest["sha256"],
    }


def _search_identity(sample: str, contract: Mapping[str, object]) -> tuple[dict[str, object], float]:
    """Extract what the run contract already records about how the search was configured.

    Returns that identity and the q-cutoff the run published its own ``accepted`` column at.
    Reference inputs enter the identity by content hash alone. The contract also records their
    path and mtime, which differ between two hosts that staged the same file and are provenance
    rather than identity.
    """
    missing = {"search", "search_implementation", "statistical_control", "inputs"} - set(contract)
    if missing:
        raise ValueError(f"{sample}: run contract is missing {sorted(missing)}")
    statistical_control, q_cutoff = _statistical_control_identity(sample, contract["statistical_control"])
    inputs = contract["inputs"]
    if not isinstance(inputs, Mapping):
        raise TypeError(f"{sample}: run contract inputs is not an object")
    return {
        "search": contract["search"],
        "search_implementation": contract["search_implementation"],
        "statistical_control": statistical_control,
        "reference": _reference_identity(sample, inputs),
        "prediction_generation": _prediction_generation_identity(sample, inputs.get("predictions")),
    }, q_cutoff


def _summarize(pooled: pd.DataFrame, run_paths: Mapping[str, Path]) -> pd.DataFrame:
    """Count rows, valid calibrations and acceptances per sample, then for the cohort."""
    targets = pooled["competition_state"].eq("target")
    non_cds = pooled["Annotation"].ne(ANCHOR_ANNOTATION)
    counts = pd.DataFrame(
        {
            "sample": pooled["sample"],
            "n_rows": 1,
            "n_targets": targets.astype(int),
            "n_decoys": pooled["competition_state"].eq("decoy").astype(int),
            "sample_valid_targets": (targets & pooled["sample_calibration_valid"]).astype(int),
            "cohort_valid_targets": (targets & pooled["cohort_calibration_valid"]).astype(int),
            "sample_accepted": pooled["sample_accepted"].astype(int),
            "cohort_accepted": pooled["cohort_accepted"].astype(int),
            "sample_accepted_non_cds": (pooled["sample_accepted"] & non_cds).astype(int),
            "cohort_accepted_non_cds": (pooled["cohort_accepted"] & non_cds).astype(int),
        }
    )
    per_sample = (
        counts.groupby("sample", sort=True)
        .sum()
        # A run with no calibration-eligible row is a legitimate result, and it still belongs in
        # the summary as a zero.
        .reindex(sorted(run_paths), fill_value=0)
        .reset_index()
    )
    per_sample.insert(0, "scope", "sample")
    per_sample.insert(2, "run_dir", per_sample["sample"].map(lambda name: str(run_paths[name])))
    per_sample.insert(3, "n_samples", 1)
    totals = per_sample.drop(columns=["scope", "sample", "run_dir"]).sum()
    cohort = pd.DataFrame([{"scope": "cohort", "sample": "", "run_dir": "", **totals.to_dict()}])
    return pd.concat([per_sample, cohort], ignore_index=True)
