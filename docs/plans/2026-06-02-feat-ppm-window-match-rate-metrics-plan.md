---
title: Dual-mode precursor match-rate metrics (ppm + window)
type: feat
date: 2026-06-02
---

# ✨ Dual-mode precursor match-rate metrics (`match_rate_ppm` + `match_rate_window`)

## Overview

Log two precursor match-rate metrics side by side — `match_rate_ppm` and
`match_rate_window` — for every evaluation (validation, test, and the offline
`evaluate()` path used by the ablation). Both are computed from a **single shared
code path** parametrized by a matching mode; the only difference is the tolerance /
bounds used (`ppm` tolerance vs. per-spectrum isolation window).

The shared primitive is the existing `compute_isotope_adjusted_precursor_bounds`
(`alphanovo/utils/isolation_windows.py`), which already implements `ppm` and `window`
bounds with isotope adjustment and the per-row fixed-width fallback. Reusing it makes
the metric's match definition **identical** to the decoding/scoring match
(`_compute_precursor_match_mask`), eliminating the current metric-vs-decoding
discrepancy (the existing `MassMatchesPrecursor` uses a hardcoded 50 ppm tolerance).

## Motivation

- The only precursor mass-match metric today (`MassMatchesPrecursor` →
  `matches_preds`) uses a **fixed ppm tolerance**, regardless of the active
  `precursor_match_mode`. When decoding in `window` mode there is no metric that
  reflects window matching.
- For the isolation-window ablation we want to compare ppm vs. window matching as a
  **metric**, on the same predictions, in every arm.
- Reusing the decoding bounds for the metric unifies the two precursor-matching
  computations that currently diverge.

## Decisions (from refinement)

- **Always load isolation windows at eval.** Decouple isolation-window loading from
  the decode mode so `match_rate_window` always uses the real per-spectrum windows
  (falling back to the fixed `isolation_window_width` only when the data genuinely
  lacks them). This supersedes the current
  `load_isolation_windows = (precursor_match_mode == "window")` derivation.
- **Predictions only.** Log the match rate of the predicted peptides (two scalars per
  evaluation). No ground-truth match-rate variant.

## Proposed Solution

### 1. New metric: `PrecursorMatchRate`

A focused `MassMetrics` subclass parametrized by `match_mode ∈ {"ppm", "window"}`,
emitting a single scalar (predicted-peptide match rate).

`alphanovo/utils/metrics.py`:

```python
class PrecursorMatchRate(MassMetrics):
    """Fraction of predicted peptides whose theoretical m/z matches the precursor.

    Matching uses `compute_isotope_adjusted_precursor_bounds` in either `ppm` or
    `window` mode, so it is identical to the decoding/scoring precursor match.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        *,
        match_mode: str,                       # "ppm" | "window"
        precursor_mass_tol: float,
        isolation_window_width: float,
        isotope_error_range: tuple[int, int],
        **kwargs,
    ) -> None:
        super().__init__(alphabet, isotope_error_range=list(isotope_error_range), **kwargs)
        self.match_mode = validate_precursor_match_mode(match_mode)  # rejects no_penalty here
        self.precursor_mass_tol = precursor_mass_tol
        self.isolation_window_width = isolation_window_width
        self.add_state("matches_preds", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool: return False
    @property
    def prec_mz_required(self) -> bool: return True
    @property
    def prec_charge_required(self) -> bool: return True
    @property
    def is_batchable(self) -> bool: return True
    @property
    def isolation_windows_required(self) -> bool:
        return self.match_mode == "window"

    def update(self, preds, targets, prec_mz=None, prec_charge=None, conf=None,
               isolation_windows=None) -> None:
        # validate prec_mz / prec_charge (reuse MassMatchesPrecursor checks)
        preds, _ = self.pad_and_stack_sequences(preds, preds)
        calc_mz = self.alphabet.calc_mass_batch_from_tokens(preds, prec_charge)         # (N,)
        neutral_mass = (prec_mz - MASS_PROTON) * prec_charge
        precursors = torch.stack([neutral_mass, prec_charge, prec_mz], dim=-1).float()  # (N,3)
        lower, upper = compute_isotope_adjusted_precursor_bounds(
            precursors=precursors,
            isolation_windows=isolation_windows,           # None -> fixed-width fallback
            isolation_window_width=self.isolation_window_width,
            precursor_mass_tol=self.precursor_mass_tol,
            isotope_error_range=tuple(self.isotope_error_range),
            precursor_match_mode=self.match_mode,
            device=calc_mz.device,
            dtype=calc_mz.dtype,
        )                                                   # (N, n_isotopes)
        matched = ((calc_mz[:, None] >= lower) & (calc_mz[:, None] <= upper)).any(dim=1)
        self.matches_preds += matched.sum()
        self.count += matched.shape[0]

    def compute(self) -> torch.Tensor:
        if self.count == 0:
            return torch.tensor(float("nan"), device=self.matches_preds.device)
        return self.matches_preds.float() / self.count.float()

    def reset(self) -> None:
        super().reset()
        self.matches_preds = torch.tensor(0.0, device=self.matches_preds.device)
        self.count = torch.tensor(0, device=self.count.device)
```

`compute()` returns a **scalar**, so `_log_metric_value` logs it under the registry
key directly (`{prefix}/match_rate_ppm`), not via dict-key flattening.

### 2. Base-class flag

`AbstractPeptideMetric` (`alphanovo/utils/metrics.py:54`): add a **concrete**
(non-abstract) property so existing metrics are untouched:

```python
@property
def isolation_windows_required(self) -> bool:
    return False
```

### 3. Register two instances

`alphanovo/model/evaluate.py` — extend `get_batchable_metrics` to receive the config
tolerances and register both modes:

```python
def get_batchable_metrics(prefix, alphabet, max_len=100, *,
                          precursor_mass_tol, isolation_window_width, isotope_error_range):
    return {
        ...,
        f"{prefix}/match_rate_ppm": PrecursorMatchRate(
            alphabet, match_mode="ppm", precursor_mass_tol=precursor_mass_tol,
            isolation_window_width=isolation_window_width,
            isotope_error_range=isotope_error_range, max_len=max_len),
        f"{prefix}/match_rate_window": PrecursorMatchRate(
            alphabet, match_mode="window", precursor_mass_tol=precursor_mass_tol,
            isolation_window_width=isolation_window_width,
            isotope_error_range=isotope_error_range, max_len=max_len),
    }
```

Callers to update:
- `alphanovo/model/alphanovo.py:273-274` (`val`/`test` construction) — pass
  `self.precursor_mass_tol`, `self.isolation_window_width`, `self.isotope_error_range`.
- `alphanovo/runtime/mixins.py:599-600` (`_compute_dataset_metrics`) — pass
  `self.config.inference.precursor_mass_tol`, `…​.isolation_window_width`,
  `tuple(self.config.inference.isotope_error_range)`.

(`get_unbatchable_metrics` is unchanged.)

### 4. Thread isolation windows into the two update paths

`PrecursorMatchRate` needs per-spectrum windows for `window` mode. Today neither
update path supplies them.

**In-training path** (`alphanovo/model/mixins/evaluation.py`):
- `_store_eval_outputs` (`:27`): also store windows, using a NaN `(N,3)` tensor when
  `output.isolation_windows is None` so concatenation stays uniform:
  ```python
  iw = output.isolation_windows
  "isolation_windows": (iw.detach().cpu() if iw is not None
                        else torch.full((output.gt_tokens.shape[0], 3), float("nan"))),
  ```
- `_concatenate_outputs` (`:173`): `torch.cat` the windows; return them (tuple grows
  from 6 → 7; update the type hint and the single caller).
- `_process_epoch_end` (`:446`): apply `owned_mask` to windows and pass conditionally:
  ```python
  extra = {"isolation_windows": isolation_windows} if metric.isolation_windows_required else {}
  metric.update(peptides_pred, peptide_truth,
                prec_mz if metric.prec_mz_required else None,
                prec_charge if metric.prec_charge_required else None,
                conf if metric.conf_required else None, **extra)
  ```
  Only `PrecursorMatchRate(window)` receives `isolation_windows`; all other metrics'
  `update` signatures are unchanged.

**Offline path** (`alphanovo/runtime/mixins.py:_compute_dataset_metrics`):
- Build windows from the predictions DataFrame (it already carries the three columns
  via `InferenceOutput.to_df`), else `None`:
  ```python
  iso_cols = list(ISOLATION_WINDOW_COLUMNS)
  isolation_windows = (torch.tensor(predictions_df[iso_cols].to_numpy(dtype=float))
                       if all(c in predictions_df for c in iso_cols) else None)
  ```
- Pass `isolation_windows` conditionally in the `update(...)` loop, same gate as above.

### 5. Decouple isolation-window loading from decode mode

`alphanovo/runtime/mixins.py:initialize_data_module` (`:404`):

```python
# Isolation windows feed window-mode decoding AND the always-logged
# match_rate_window metric, so load them uniformly when available.
load_isolation_windows = True
```

Datasets already treat the columns as optional (NaN-filled where absent), so this is
safe for corpora without windows. Update the design doc
(`docs/plans/2026-06-02-001-explicit-isolation-window-loading-design.md`) note that
loading is now driven by "window-mode decoding OR the window metric," not by the
decode mode alone.

## Files to change

| File | Change |
|---|---|
| `alphanovo/utils/metrics.py` | Add `PrecursorMatchRate`; add concrete `isolation_windows_required=False` to `AbstractPeptideMetric` |
| `alphanovo/model/evaluate.py` | Extend `get_batchable_metrics` signature; register `match_rate_ppm` / `match_rate_window` |
| `alphanovo/model/alphanovo.py` | Pass config tolerances at `get_batchable_metrics` call (`:273-274`) |
| `alphanovo/model/mixins/evaluation.py` | Store/concat/thread `isolation_windows` (`_store_eval_outputs`, `_concatenate_outputs`, `_process_epoch_end`) |
| `alphanovo/runtime/mixins.py` | `load_isolation_windows = True`; pass tolerances + build/thread windows in `_compute_dataset_metrics` |
| `tests/unit/test_metrics.py` | New metric unit tests + wiring tests |
| `docs/plans/2026-06-02-001-...-design.md` | Note the loading-derivation change |

## Technical Considerations

- **Tolerance source change:** `match_rate_ppm` uses `config.inference.precursor_mass_tol`
  (50 in all current configs) instead of the old hardcoded 50 — same value today, now
  config-driven. The existing `mass_matches_precursor` metric is left untouched.
- **Distributed:** `matches_preds`/`count` use `dist_reduce_fx="sum"`, matching the
  existing mass-metric pattern; values stay on-device during `update`.
- **`_concatenate_outputs` arity:** returns a 7-tuple now — grep for other callers
  (only `_process_epoch_end` today) and update the type hint.
- **Tensor build in metric:** `precursors` is reconstructed as
  `[neutral_mass, charge, prec_mz]` exactly as the collator does
  (`collate.py:134`), so bounds are computed on the same observed-precursor basis.

## Edge cases (flow analysis)

- [ ] `count == 0` (rank with no owned samples / empty df) → `compute()` returns NaN,
  not a division error.
- [ ] `isolation_windows is None` (data lacks windows, or ppm/no_penalty arm without
  the always-load change in older data) → `window` mode falls back to fixed width for
  all rows; metric still computes.
- [ ] Partial/empty predicted sequence → `calc_mass_batch_from_tokens` ignores pad
  tokens; a degenerate prediction simply won't match (no crash).
- [ ] NaN-stored windows for None batches must round-trip through concat + `owned_mask`
  and be interpreted as "missing" by `compute_isotope_adjusted_precursor_bounds`
  (which treats all-NaN rows as fallback) — verify partial-NaN rows never occur (a row
  is all-NaN or fully finite, matching the converter's guarantee).
- [ ] DDP: window tensor must be gathered/owned consistently with the other per-sample
  tensors (same `owned_mask`).
- [ ] `no_penalty` must be rejected by `PrecursorMatchRate.__init__`
  (`validate_precursor_match_mode` permits it, but the bounds function raises for it —
  fail fast at construction instead).

## Acceptance Criteria

- [ ] `val/match_rate_ppm`, `val/match_rate_window`, `test/match_rate_ppm`,
  `test/match_rate_window` are logged during validation/test.
- [ ] `evaluate()` (and therefore the ablation) returns `test/match_rate_ppm` and
  `test/match_rate_window` in its metrics dict / CSV.
- [ ] Both metrics share one `PrecursorMatchRate` code path; mode only changes the
  bounds via `compute_isotope_adjusted_precursor_bounds`.
- [ ] `match_rate_window` uses real per-spectrum windows in **all** arms (windows
  loaded regardless of decode mode), with fixed-width fallback only when data lacks
  them.
- [ ] Existing metrics and their logged names are unchanged; full `pytest` + `ruff`
  green.

## Testing

- [ ] `PrecursorMatchRate(ppm)`: prediction inside / outside `precursor_mass_tol` →
  matched / not; `match_rate` equals the matched fraction.
- [ ] `PrecursorMatchRate(window)` with explicit per-spectrum `isolation_windows`:
  inside / outside the window → matched / not.
- [ ] `window` with `isolation_windows=None` equals a fixed-width window match
  (parity with `isolation_window_width`).
- [ ] `count == 0` → NaN.
- [ ] `match_mode="no_penalty"` → raises at construction.
- [ ] Wiring (in-training): `_store_eval_outputs` stores windows (NaN when None);
  `_concatenate_outputs` returns them; `_process_epoch_end` passes them only to the
  window metric. A small integration check that the metrics dict contains both keys.
- [ ] Wiring (offline): `_compute_dataset_metrics` builds windows from df columns when
  present and `None` when absent; both metrics computed.
- [ ] Update any test asserting the old `_concatenate_outputs` arity.

## Dependencies & Risks

- Low risk: additive metric; existing metrics untouched.
- Main risk is the `_concatenate_outputs` signature change and the DDP ownership
  threading of the new windows tensor — covered by wiring tests and the existing
  multi-GPU metric tests.
- `load_isolation_windows = True` slightly increases memory for the in-memory training
  set (three float columns/precursor); negligible for streaming. Accepted per the
  "always load at eval" decision.

## References

- Shared bounds primitive: `alphanovo/utils/isolation_windows.py:compute_isotope_adjusted_precursor_bounds`
- Existing match metric: `alphanovo/utils/metrics.py:1189` (`MassMatchesPrecursor`)
- Metric registry: `alphanovo/model/evaluate.py:27` (`get_batchable_metrics`)
- In-training update/log: `alphanovo/model/mixins/evaluation.py:366` (`_process_epoch_end`),
  `:27` (`_store_eval_outputs`), `:173` (`_concatenate_outputs`), `:203` (`_log_metric_value`)
- Offline update: `alphanovo/runtime/mixins.py:_compute_dataset_metrics`
- Loading derivation: `alphanovo/runtime/mixins.py:404`
- Decoding match (parity target): `alphanovo/model/mixins/inference.py:_compute_precursor_match_mask`
- Related design: `docs/plans/2026-06-02-001-explicit-isolation-window-loading-design.md`
