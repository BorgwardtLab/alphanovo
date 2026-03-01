# PR Review: feat/new_benchmark

**Branch:** `feat/new_benchmark` vs `main`
**Scope:** ~21,000 lines added across 64 files
**Review agents:** Security Sentinel, Architecture Strategist, Performance Oracle, Pattern Recognition Specialist, Python Code Quality Reviewer, Code Simplicity Reviewer, Git History Analyzer

---

## Executive Summary

This PR adds a comprehensive benchmark pipeline for comparing de novo peptide sequencing models (AlphaNovo vs InstaNovo) on a SLURM-managed HPC cluster. The pipeline spans 5 numbered stages (data prep, inference, calibration, FASTA mapping, analysis) with ~20,000 lines of experiment code and ~130 lines of core library changes.

The experiment code is generally well-structured for research code. The most significant issues are in the **core library changes** (disabled precursor mass penalty, `getattr` violations, `Any` typing) and in **code duplication** across pipeline scripts.

### Findings Summary

| Severity | Count | Description |
|----------|-------|-------------|
| P1 - Critical (blocks merge) | 3 | Core library regressions / convention violations |
| P2 - Important (should fix) | 12 | Architecture, performance, security, duplication |
| P3 - Nice-to-have | 8 | Cleanup, optimization, style |

---

## P1 - Critical (Blocks Merge)

### P1-1: Precursor mass penalty disabled in core library without config toggle

**File:** `alphanovo/model/mixins/inference.py:249-252`

```python
# DISABLED: Precursor mass penalty for comparison experiment
# matches_precursor = self._compute_precursor_match_mask(predictions, precursors)
# penalty = (~matches_precursor).to(dtype=confidence.dtype)
# confidence = confidence - penalty
```

This is a **behavioral regression** committed into the core library. Any user loading a model checkpoint and running inference will silently get different confidence scores. This must either be reverted or put behind a configuration flag (`use_precursor_penalty: true/false` in the config).

**Agents:** Python Reviewer, Architecture Strategist

---

### P1-2: `getattr` usage violates project convention (CLAUDE.md)

**Files:**
- `scripts/inference.py:120` — `getattr(config.inference, "save_winnow", False)`
- `alphanovo/model/outputs.py:99,112` — `getattr(o, attr)` in `_gather_attribute`

CLAUDE.md states: *"Avoid using `getattr` to access attributes. We want things to fail if they are not accessible."*

The `inference.py` usage should be replaced with direct attribute access (the config key is already defined in `default.yaml`). The `outputs.py` usage needs either explicit attribute access at each call site or documentation explaining why the convention is intentionally bypassed.

**Agents:** Python Reviewer, Security Sentinel

---

### P1-3: `inference_output: Any` on Results dataclass

**File:** `alphanovo/utils/data.py:216`

```python
inference_output: Any = None  # InferenceOutput for Winnow export
```

Should be properly typed as `InferenceOutput | None`. Using `Any` defeats the purpose of type hints and violates the project's strictness conventions.

**Agents:** Python Reviewer, Architecture Strategist

---

## P2 - Important (Should Fix)

### P2-1: Shell injection via unsanitized `suffix` parameter in SLURM scripts

**Files:** `submit_calibration.py:118`, `winnow_prosit/submit_scoring.py:306-372`, `winnow_ptcm/submit_scoring.py:179-207`

The `--suffix` CLI parameter is directly interpolated into bash scripts submitted to SLURM. A crafted value like `"; rm -rf /; echo "` could execute arbitrary commands. The `dataset` parameter is properly validated with a regex, but `suffix` is not.

**Fix:** Add `_SUFFIX_RE = re.compile(r"^[a-zA-Z0-9_-]*$")` validation.

**Agent:** Security Sentinel

---

### P2-2: Shell injection via `koina_url` — validator exists but is never called

**Files:** `winnow_prosit/submit_scoring.py:298-329`, `common.py:825-837`

The `koina_url` parameter is interpolated into SLURM scripts without validation. A `validate_url()` function with a restrictive regex already exists in `common.py` but is never called.

**Fix:** Wire in `validate_url(koina_url, "koina-url")` at submission time.

**Agents:** Security Sentinel, Code Simplicity Reviewer

---

### P2-3: `.last_job_id` file contents used without validation

**Files:** `run_full_pipeline.py:293-294`, `submit_noconstraint_experiment.py:164,192`

Job IDs read from `.last_job_id` files are passed to SLURM dependency arguments without validating they match `^\d+$`. On a shared filesystem, a tampered file could inject unexpected values.

**Agent:** Security Sentinel

---

### P2-4: O(n * m) Python loop in `compute_spectral_features` — hottest loop in scoring

**File:** `common.py:239-321`

Called once per spectrum inside a Python `for` loop. With 1M spectra and ~100 predicted peaks each, this results in ~100M Python-level `bisect` calls. Should be vectorized with `np.searchsorted`.

**Estimated speedup:** 10-50x on scoring wall time.

**Agent:** Performance Oracle

---

### P2-5: O(n * t) threshold sweep in analysis plots

**Files:** `run_all.py:493-504` (precision-at-coverage), `run_all.py:572-573` (cumulative IDs)

Both functions iterate over 500 thresholds, each computing a boolean mask over the full 1M+ row DataFrame. Should use sort + `np.searchsorted` for O(n log n + t) instead of O(n * t).

**Estimated speedup:** 100-500x on analysis plot generation.

**Agent:** Performance Oracle

---

### P2-6: `common.py` is a 861-line "god module" with 10+ responsibilities

**File:** `experiments/new_benchmark/03_calibration/common.py`

Serves as: path registry, HDF I/O, spectral matching, sequence processing, beam feature calculator, FASTA loader, context mapper, two ML trainers, SLURM utilities, and URL validator.

**Recommended split:** `config.py`, `spectral.py`, `sequences.py`, `classifiers.py`, `slurm.py`

**Agents:** Architecture Strategist, Code Simplicity Reviewer

---

### P2-7: `submit_job` defined 9 separate times across the codebase

**Files:** 8 files in `02_model_inference/` + `submit_all_compute.py` each define their own `submit_job`, while `common.py` has the canonical shared version.

**Fix:** Import from `common.py` instead of re-defining. Saves ~180 LOC.

**Agents:** Pattern Recognition, Code Simplicity

---

### P2-8: `predict_unlabeled()` mutates input arrays in-place

**File:** `common.py:783-787`

```python
for arr in (X_labeled, X_unlabeled):
    mask = ~np.isfinite(arr)
    if mask.any():
        arr[mask] = 0.0  # Mutates caller's arrays!
```

`train_winnow_mlp()` correctly copies first (line 624), but `predict_unlabeled()` does not. This is a latent bug.

**Agents:** Pattern Recognition, Python Reviewer

---

### P2-9: Backward dependency — stage 03 imports from stage 05

**File:** `calibrate.py:57-60`

```python
_ANALYSIS_DIR = str(Path(__file__).resolve().parent.parent / "05_analysis")
sys.path.insert(0, _ANALYSIS_DIR)
from search_engine_loader import load_search_engine_results
```

The numbered stages suggest linear dependencies, but stage 03 depends on stage 05. `search_engine_loader.py` should live in a shared location.

**Agent:** Architecture Strategist

---

### P2-10: Duplicate `FEATURE_COLUMNS` in two files

**Files:** `calibrate.py:69-83` and `analysis_utils.py:75-89`

Identical 13-element lists. If one changes, the other silently diverges. Should be defined once in `common.py`.

**Agents:** Pattern Recognition, Code Simplicity, Architecture Strategist

---

### P2-11: Full DataFrame copy in `compute_beam_features`

**File:** `common.py:468`

`df = df.copy()` creates a complete deep copy of a 1M+ row DataFrame, doubling peak memory. The caller already reassigns the result, so in-place modification or `copy(deep=False)` would suffice.

**Agent:** Performance Oracle

---

### P2-12: CSV I/O for 1M+ row intermediate files

**File:** `calibrate.py:294`, `score_prosit.py:474`, `score_ptcm.py:596`

CSV serialization of large DataFrames with float columns is slow and produces large files. Parquet would be 5-10x faster and 5x smaller.

**Agent:** Performance Oracle

---

## P3 - Nice-to-Have

### P3-1: 5 legacy inference scripts should be deleted

**Dir:** `02_model_inference/`

`submit_alphanovo_pipeline.py`, `submit_alphanovo_parallel.py`, `submit_alphanovo_winnow.py`, `submit_alphanovo_no_penalty.py`, `submit_benchmark_pipeline.py` appear superseded by `submit_alphanovo_parallel_winnow.py`. ~1200 LOC can be removed.

**Agent:** Code Simplicity

---

### P3-2: Dead code in `common.py`

- `load_fasta_labels()` (lines 502-527) — never called, ~26 LOC
- `validate_url()` (lines 825-837) — never called, ~13 LOC (but should be wired in per P2-2)

**Agent:** Code Simplicity

---

### P3-3: `train_winnow_mlp` and `train_tabpfn` are 90% identical

**File:** `common.py:581-745`

Both share identical guard clauses, NaN replacement, feature logging, OOF initialization, CV loop structure. Only the classifier construction differs. Extract a `_train_cv` helper with a classifier factory. Saves ~75 LOC.

**Agents:** Code Simplicity, Pattern Recognition

---

### P3-4: Duplicated `_normalize_sequence` in `run_fasta_mapping.py`

**File:** `04_fasta_mapping/run_fasta_mapping.py:54-66`

Reimplements `normalize_sequence` from `common.py` despite already importing other symbols from `common.py`.

**Agents:** Pattern Recognition, Code Simplicity

---

### P3-5: MLPClassifier/TabPFNClassifier hyperparameters duplicated

**File:** `common.py`

Same classifier config appears in `train_winnow_mlp()` and `predict_unlabeled()`, and same for TabPFN. Extract factory functions to ensure hyperparameters stay synchronized.

**Agents:** Pattern Recognition, Python Reviewer

---

### P3-6: `normalize_sequence` should be vectorized

**Files:** `calibrate.py:216`, `analysis_utils.py:235`, `search_engine_loader.py:61,107`

Called via `.apply()` on 1M+ row Series. Vectorize using pandas string methods (`str.replace`, `str.upper`) for 3-5x speedup.

**Agent:** Performance Oracle

---

### P3-7: NaN/Inf warning says "replacing with 0" but doesn't actually replace

**File:** `calibrate.py:259-262`

The log message says "replacing with 0" but no replacement code exists at this point. Either fix the message or add the replacement.

**Agent:** Python Reviewer

---

### P3-8: Koina API calls lack connection pooling and retry logic

**File:** `winnow_prosit/score_prosit.py:119-181`

Uses raw `requests.post()` without `requests.Session()` for connection reuse or retry logic. Adding a session with retry adapter would save ~50ms per batch and add resilience.

**Agent:** Performance Oracle

---

## Git History Assessment

| Criterion | Assessment |
|-----------|-----------|
| Development progression | Clear 4-phase evolution over 36 days |
| Oversized commits | 4 commits too large (15.7k, 12.3k, 4.2k, 3.6k lines) |
| Commit message conventions | Good in later phases, inconsistent in first 7 commits |
| Design churn | High — 38 Python files added then deleted |
| Force pushes / rebases | 3 rebases, 2 resets |
| **Merge strategy** | **Squash merge recommended** |

The commit history has significant churn (38 files created and later deleted). The first 7 commits (hyperparameter experiments) may be topically unrelated to the benchmark pipeline. A squash merge with a well-written summary is the pragmatic choice.

---

## Positive Findings

- No hardcoded secrets or credentials
- No `shell=True` in subprocess calls — all use list arguments
- No `eval`/`exec`/`pickle.load` or unsafe deserialization
- Dataset names validated against path traversal regex
- Model names validated against whitelist
- Well-documented code with clear docstrings
- Clean separation between experiment code and core library (mostly)
- Good use of typer for CLI interfaces with proper type annotations
- SLURM dependency chaining is well-implemented

---

## Recommended Merge Checklist

### Must fix before merge:
- [ ] P1-1: Restore precursor mass penalty or add config toggle
- [ ] P1-2: Replace `getattr` with direct attribute access
- [ ] P1-3: Type `inference_output` as `InferenceOutput | None`

### Should fix:
- [ ] P2-1: Add suffix parameter validation regex
- [ ] P2-2: Wire in `validate_url()` for koina_url
- [ ] P2-8: Fix `predict_unlabeled()` in-place mutation
- [ ] P2-10: Single-source `FEATURE_COLUMNS`

### Can fix post-merge:
- [ ] P2-4, P2-5: Performance vectorization
- [ ] P2-6: Split `common.py`
- [ ] P2-7: Consolidate `submit_job` definitions
- [ ] P3-*: All nice-to-have items
