# Isolation-window precursor matching: `ppm | window` + explicit loading — design

## Motivation

Two coupled problems:

1. **Implicit, sniffing-based loading.** Whether isolation-window columns are loaded
   is currently derived from `auto_include_isolation_windows = columns is None`, which
   then opens every source file to sniff for the columns and silently includes them if
   the complete triple happens to be present. This overloads `columns`, makes the data
   layer guess the model's intent, runs an asymmetric validation path, and silently
   degrades when columns are absent.
2. **Too many precursor-matching modes.** `precursor_match_mode` has four values
   (`none`, `ppm`, `fixed_window`, `per_spectrum_window`). In practice the user wants a
   single explicit choice: match by ppm tolerance, or match by isolation window (using
   the per-spectrum window when present, falling back to a configured fixed width).

The fix unifies both: a single string config knob `precursor_match_mode: ppm | window`,
where `window` resolves the isolation window **per-spectrum-from-mzML → configured
fixed width**, and loading is driven explicitly by the mode rather than sniffed.

## Decisions (from brainstorming)

- **Mode set collapses to `ppm | window`.** Drop `none` and `fixed_window`.
- **`window` resolution = 2 tiers:** per-spectrum mzML window if present, else config
  `isolation_window_width` (symmetric, centred on precursor m/z). No "run-level" tier —
  mzML carries no native run-level isolation window (verified against a Q Exactive HF-X
  file: `referenceableParamGroup` holds instrument identity, not isolation params).
- **Missing per-spectrum data is NOT an error.** It is the documented fallback to the
  configured width. Isolation columns are therefore *optional* dataset inputs.
- **Loading is explicit and intent-driven:** `load_isolation_windows = (precursor_match_mode == "window")`,
  derived once in the runtime and threaded to the data layer. No file-sniffing.
- **Removing `none` means precursor matching is always applied.** Generation pruning
  remains independently switchable via the existing `use_constraints` flag.
- **The ablation experiment is reworked** to sweep `[ppm, window]`; its `none`-based
  offline-rerank path is removed.

## mzML reality (verified)

- Isolation window is per-MS2-spectrum only: `precursorList/precursor/isolationWindow`
  with CV terms MS:1000827 (target m/z), MS:1000828 (lower offset), MS:1000829 (upper
  offset). Tier-1 extraction already exists in
  `alphanovo/utils/converters/mzml_to_speclib.py:_extract_isolation_window_info`
  (writes NaN triple when absent). **No conversion changes needed.**
- No standard CV term for a run-level isolation window; the only run-level metadata
  block (`referenceableParamGroup`) carries instrument model/serial number.

## Scope of consumption (verified)

- `training_step` (`alphanovo/model/alphanovo.py:458`): teacher-forcing loss only;
  never reads `isolation_windows`.
- `validation_step` / `test_step` / `predict_step`: go through `inference_step`, which
  reads `batch.get("isolation_windows")`. So validation (run during `fit`) needs them
  under `window`. Only the pure-training dataset never reads them; it loads them
  harmlessly (uniform flag across splits).

## Design

### 1. Config surface

`precursor_match_mode` becomes a single string with values `ppm | window`,
default `window`.

- `alphanovo/utils/isolation_windows.py`:
  - `PRECURSOR_MATCH_MODES = ("ppm", "window")`
  - `PrecursorMatchMode = Literal["ppm", "window"]`
  - `validate_precursor_match_mode` unchanged in logic; new value set.
- Defaults updated: `alphanovo/model/alphanovo.py` and
  `alphanovo/model/constraints.py` (`precursor_match_mode: ... = "window"`).
- `config/inference/*.yaml`: replace `precursor_match_mode: per_spectrum_window` with
  `window`. `isolation_window_width` retained as the documented fallback.

### 2. Scoring — `compute_isotope_adjusted_precursor_bounds`

Two branches only:

- `ppm`: unchanged (`_ppm_centers_offsets`).
- `window`: the existing `_per_spectrum_window_centers_offsets` logic, which already
  implements the 2-tier resolution — per-row NaN → configured `half_width`, and full
  fallback to configured width when the `isolation_windows` tensor is `None`.

Delete the standalone `fixed_window` branch (`_fixed_window_centers_offsets` stays as a
helper used by the `window` fallback). `_validate_common_inputs` no longer special-cases
`mode == "none"`.

### 3. Removing `none`

Remove the `none` short-circuits so matching is always computed:

- `alphanovo/model/mixins/inference.py:186` (`_compute_precursor_match_mask`) — drop the
  early all-true return.
- `alphanovo/model/mixins/inference.py:371` — always append
  `PrecursorMassLogitsProcessor` (still inside the existing `if self.use_constraints:`
  guard at `inference.py:441`).
- `alphanovo/model/constraints.py:89` — drop the early `return scores`.

Net behavioural change: there is no longer an "unpenalized confidence" mode. Generation
pruning is still disabled by `use_constraints=False`.

### 4. Explicit loading

- `RuntimeMixin.initialize_data_module` (`alphanovo/runtime/mixins.py`) derives:
  ```python
  load_isolation_windows = self.config.inference.precursor_match_mode == "window"
  ```
  `precursor_match_mode` is already read three lines away (mixins.py:321) to build the
  model, so no new config plumbing into the runtime.
- `DeNovoDataModule.__init__` gains `load_isolation_windows: bool`, forwarded to every
  dataset via the shared `dataset_kwargs` (uniform across train/valid/test/predict).
- Both `InMemoryDataset` and `StreamingDataset` gain `load_isolation_windows: bool` and
  drop the `auto_include_isolation_windows = columns is None` derivation.

When `load_isolation_windows=True`, the three `ISOLATION_WINDOW_COLUMNS` are added to the
precursor columns **as optional columns**:

- `InMemoryDataset` (`dataset.py`): append the triple to `self._columns`, and pass it as
  `optional_columns` to `load_speclibs`. `load_precursors` already fills NaN for optional
  float columns absent from a file (`spectra_utils.py:277`), so files lacking windows
  yield NaN rows that scoring resolves to the configured width. No file-sniffing.
- `StreamingDataset` (`arrow_dataset.py`): `_validate_schema` collapses to a single
  branch — when `load_isolation_windows`, append the triple to `self._columns` only if
  the materialized schema provides the complete triple (the HF schema is fixed per
  dataset; a column cannot be NaN-filled per-row across shards the way an optional HDF
  column can). The partial-triple integrity guard
  (`validate_isolation_window_completeness`) is retained.

The **outcome is symmetric** across both datasets even though the mechanism differs:
under `window`, a source that lacks the triple yields no per-spectrum windows, and
scoring falls back to the configured width — NaN-per-row for HDF, no-tensor for HF.
The mechanism difference is forced by the storage model, not by an intent guess.

When `load_isolation_windows=False`, the columns are never requested. `columns` reverts
to meaning only "which columns to select."

### 5. `ColumnConfig`

Replace the two sniffing helpers with one unconditional appender:

```python
@classmethod
def with_isolation_window_columns(cls, columns: list[str]) -> list[str]:
    """Return `columns` with the isolation-window triple appended (deduped)."""
    result = list(columns)
    for col in cls.isolation_window_columns:
        if col not in result:
            result.append(col)
    return result
```

Delete `append_isolation_window_columns_if_available` and (in `spectra_utils.py`)
`append_available_hdf_isolation_window_columns`. Retain
`validate_isolation_window_column_selection` (rejects a partial triple in
user-supplied `columns`).

### 6. Ablation experiment rework

`experiments/isolation_window_ablation`:

- `default.yaml`: `modes: [ppm, window]`.
- Remove the `offline_rerank` section (it requires `candidate_mode: none`).
- `run_ablation.py`: remove `_run_offline_reranking` and the `none`-requirement check.
- `README.md`: document the two surviving modes; remove `none`/`fixed_window` rows.

(Note: an unpenalized candidate source can be rebuilt later on `use_constraints=False`
if reranking is wanted again — out of scope here.)

## Error handling

- `window` + a source lacking the triple → **not** an error; NaN rows fall back to the
  configured width (documented tier-2 fallback).
- Partial triple in any source → raise (existing `validate_isolation_window_completeness`
  guard, retained on both the HDF and HF paths).
- Unknown `precursor_match_mode` value → raise (`validate_precursor_match_mode`).

## Testing

- Scoring: `window` with a per-spectrum tensor → per-spectrum bounds; `window` with NaN
  rows → those rows use configured width; `window` with `isolation_windows=None` → all
  rows use configured width (equals the old `fixed_window`). `ppm` unchanged.
- Loading: `load_isolation_windows=True` over sources with / without / mixed windows →
  columns present with NaN where absent; collator builds the tensor when any present.
  `load_isolation_windows=False` → columns absent regardless of source.
- Runtime derivation: `precursor_match_mode='window'` → flag `True`; `'ppm'` → `False`.
- Mode validation: only `ppm`/`window` accepted; `none`/`fixed_window`/`per_spectrum_window`
  rejected.
- Update/remove tests asserting old modes or the sniffing helpers
  (`tests/unit/test_constraints.py`, `test_confidence_scores.py`, `test_runtime.py`,
  dataset loading tests).

## Out of scope

- Run-level isolation-window tier (no source in mzML).
- Any change to mzML conversion / tier-1 extraction.
- Rebuilding the offline-reranking candidate path on `use_constraints=False`.
