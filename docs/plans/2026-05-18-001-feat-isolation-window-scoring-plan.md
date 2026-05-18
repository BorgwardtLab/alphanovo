---
title: feat: add isolation-window-aware precursor scoring
type: feat
status: active
date: 2026-05-18
---

# feat: add isolation-window-aware precursor scoring

## Summary

Implement a tunable isolation-window-based precursor mismatch penalty for constrained predictions. Instead of penalizing beam confidence when the predicted peptide m/z is outside a fixed ppm tolerance, AlphaNovo will penalize only when the predicted m/z falls outside a configurable isolation window around each isotope-adjusted precursor m/z.

---

## Problem Frame

Current beam confidence scoring subtracts `1.0` when a predicted peptide m/z does not match `precursor_mz` within `precursor_mass_tol` ppm. This can over-penalize predictions that are valid for the instrument isolation window, especially when the isolation window is much wider than the ppm tolerance.

---

## Requirements

- R1. Add a tunable inference setting for isolation window width in m/z/Da units.
- R2. Use the isolation window, not `precursor_mass_tol`, to decide whether beam confidence receives the precursor mismatch penalty.
- R3. Preserve existing isotope error handling by checking the prediction against every isotope-adjusted isolation window.
- R4. Keep existing datasets/checkpoints usable without adding required per-spectrum isolation metadata.
- R5. Ensure constrained generation does not prune candidates that are inside the configured isolation window but outside the old ppm tolerance.
- R6. Ensure the visible top prediction reflects adjusted confidence after the isolation-window penalty.

---

## Scope Boundaries

- This plan uses a global configurable isolation window width centered on the stored precursor m/z; it does not require per-spectrum isolation offsets in the dataset.
- This plan does not change `MassMatchesPrecursor` metrics, which remain ppm-based unless separately planned.
- This plan does not add mzML/MGF extraction or propagation of per-spectrum isolation window metadata.
- This plan does not change greedy decoding confidence, which currently does not apply this precursor mismatch penalty.

### Deferred to Follow-Up Work

- Add per-spectrum isolation metadata columns such as `isolation_window_target_mz`, `isolation_window_lower_offset`, and `isolation_window_upper_offset` from mzML conversion through datasets and inference.
- Add an explicit scoring mode if users need to switch between `precursor_ppm`, fixed isolation-window, and per-spectrum isolation-window scoring.
- Make evaluation metrics isolation-window-aware if downstream reports should match confidence scoring semantics.

---

## Context & Research

### Relevant Code and Patterns

- `alphanovo/model/mixins/inference.py` computes beam confidence in `_compute_beam_confidence()` and currently applies the penalty through `_compute_precursor_match_mask()`.
- `alphanovo/model/mixins/inference.py` already supports isotope-adjusted precursor matching by shifting target m/z values with `MASS_ISOTOPE / charge`.
- `alphanovo/model/constraints.py` contains `PrecursorMassLogitsProcessor`, which currently masks tokens using `precursor_mass_tol`; this must be aligned with the new scoring window to avoid pruning valid in-window candidates.
- `alphanovo/runtime/mixins.py` passes flat Hydra inference configuration values into `AlphaNovo`; new config should be accessed directly, not through silent defaults.
- `config/inference/*.yaml` files define `precursor_mass_tol`, `isotope_error_range`, and `min_peptide_len` as flat keys.
- `tests/unit/test_confidence_scores.py` already covers beam confidence, mismatch penalty, isotope-aware matching, multi-beam behavior, and batch behavior.
- `tests/unit/test_constraints.py` already covers `PrecursorMassLogitsProcessor` behavior.

### Institutional Learnings

- No `docs/solutions/` knowledge base exists in this repository, so there are no prior local learnings to carry forward.

### External References

- No external research is needed; this is a local scoring/config behavior change using existing mass and isotope utilities.

---

## Key Technical Decisions

- Use a global `inference.isolation_window_width` value in Da/m/z units: this matches the user's request for a tunable isolation window without expanding scope into per-spectrum metadata plumbing.
- Treat `isolation_window_width` as the full window width and compute `half_width = isolation_window_width / 2`: this is unambiguous in config and maps naturally to common ± offset terminology.
- Use inclusive bounds: a predicted m/z exactly on the lower or upper isolation-window boundary is considered in-window.
- Preserve isotope behavior by shifting the isolation-window center for each configured isotope: `center_i = precursor_mz - isotope * MASS_ISOTOPE / charge`.
- Keep `precursor_mass_tol` available for existing metric behavior and any unrelated uses, but stop using it for the beam confidence mismatch penalty.
- Sort beam predictions by adjusted confidence after applying the penalty so the first returned sequence is the best adjusted prediction.

---

## Open Questions

### Resolved During Planning

- Should this use per-spectrum isolation metadata now? Resolution: no; implement a fixed configurable isolation window and defer per-spectrum metadata.
- Should generation constraints be updated too? Resolution: yes; otherwise constrained generation can still prune candidates that scoring would consider valid.
- Should the penalty value become configurable? Resolution: no for this plan; preserve the existing hard-coded `1.0` penalty and keep scope focused on the window definition.

### Deferred to Implementation

- Exact default value for `isolation_window_width`: propose `1.4` Da because the test mzML fixtures show ±0.7 Da offsets, but implementation should confirm with the project owner if a different default is desired.
- Whether helper naming should refer to “precursor match” or “isolation window match”: choose names that keep call sites clear while minimizing churn.

---

## High-Level Technical Design

> *This illustrates the intended approach and is directional guidance for review, not implementation specification. The implementing agent should treat it as context, not code to reproduce.*

For each predicted sequence and each configured isotope:

1. Calculate predicted peptide m/z from tokens and charge.
2. Calculate the isotope-adjusted isolation center:
   `center_i = precursor_mz - isotope * MASS_ISOTOPE / charge`.
3. Calculate inclusive bounds:
   `lower_i = center_i - isolation_window_width / 2`,
   `upper_i = center_i + isolation_window_width / 2`.
4. Consider the prediction matched if it falls inside any isotope-adjusted window.
5. Subtract the existing mismatch penalty only when the prediction is outside all windows.

---

## Implementation Units

### U1. Add isolation window configuration and model wiring

**Goal:** Add a tunable isolation-window width to inference configuration and make it available on `AlphaNovo`.

**Requirements:** R1, R4

**Dependencies:** None

**Files:**
- Modify: `config/inference/default.yaml`
- Modify: `config/inference/test.yaml`
- Modify: `config/inference/nine_sp_filtered.yaml`
- Modify: `config/inference/nine_sp_filtered_debug.yaml`
- Modify: `config/inference/nine_sp_unfiltered.yaml`
- Modify: `alphanovo/model/alphanovo.py`
- Modify: `alphanovo/runtime/mixins.py`
- Test: `tests/unit/test_runtime.py`
- Test: `tests/unit/test_alphanovo.py`

**Approach:**
- Add `isolation_window_width` as a flat `inference` config key, documented as full width in Da/m/z units.
- Add `isolation_window_width: float` to `AlphaNovo.__init__`, store it as `self.isolation_window_width`, and document it in the class docstring.
- Pass `self.config.inference.isolation_window_width` directly from `alphanovo/runtime/mixins.py` into `AlphaNovo`.
- Keep `precursor_mass_tol` in the config and model for compatibility with metrics and existing concepts, but update comments so users understand the score penalty uses `isolation_window_width`.

**Patterns to follow:**
- Existing direct config wiring for `precursor_mass_tol` and `isotope_error_range` in `alphanovo/runtime/mixins.py`.
- Existing constructor parameter documentation style in `alphanovo/model/alphanovo.py`.

**Test scenarios:**
- Happy path: Hydra test config includes `inference.isolation_window_width` and model initialization stores the same value on `AlphaNovo`.
- Error path: omitting the key from config should fail during runtime config access rather than silently falling back.
- Regression: direct `AlphaNovo` construction in existing tests still works via the constructor default.

**Verification:**
- All inference YAMLs contain the new key.
- Runtime model initialization passes the configured value through to `AlphaNovo`.

---

### U2. Replace ppm-based confidence penalty matching with isolation-window matching

**Goal:** Change beam confidence penalty logic so predictions are penalized only when outside the configured isolation window.

**Requirements:** R2, R3

**Dependencies:** U1

**Files:**
- Modify: `alphanovo/model/mixins/inference.py`
- Test: `tests/unit/test_confidence_scores.py`

**Approach:**
- Update `_compute_precursor_match_mask()` or extract a focused helper that compares calculated prediction m/z against isotope-adjusted isolation-window bounds.
- Use `precursors[:, 1]` for charge and `precursors[:, 2]` for precursor m/z, matching the current collator layout.
- Replace `abs(delta_mass_ppm) <= self.precursor_mass_tol` with inclusive window checks against `center ± isolation_window_width / 2`.
- Preserve existing vectorization over batch, return sequences, and isotope range.
- Update docstrings from “precursor mass tolerance” wording to “isolation window” wording where the scoring behavior changes.

**Patterns to follow:**
- Current vectorized shape handling in `_compute_precursor_match_mask()`.
- Existing isotope adjustment in `alphanovo/model/mixins/inference.py`.

**Test scenarios:**
- Happy path: exact predicted m/z equal to precursor m/z is in-window and receives no penalty.
- Happy path: predicted m/z outside `precursor_mass_tol` ppm but inside `isolation_window_width` receives no penalty.
- Edge case: predicted m/z exactly on lower bound is in-window.
- Edge case: predicted m/z exactly on upper bound is in-window.
- Error/negative path: predicted m/z outside all isotope-adjusted windows receives the existing `-1.0` confidence penalty.
- Isotope path: prediction inside the isotope-1 adjusted window but outside isotope-0 window receives no penalty.
- Batch path: different spectra in the same batch use their own precursor m/z and charge.
- Multi-beam path: one beam in-window and one beam out-of-window produce different adjusted confidences.

**Verification:**
- Confidence score tests prove the old ppm tolerance no longer controls penalty behavior.
- Existing confidence score product-of-probabilities behavior remains unchanged before penalty application.

---

### U3. Align generation mass pruning with the isolation window upper bound

**Goal:** Prevent constrained generation from pruning candidates that could be valid within the configured isolation window.

**Requirements:** R5

**Dependencies:** U1

**Files:**
- Modify: `alphanovo/model/constraints.py`
- Modify: `alphanovo/model/mixins/inference.py`
- Test: `tests/unit/test_constraints.py`

**Approach:**
- Add `isolation_window_width` to `PrecursorMassLogitsProcessor`.
- When evaluating hypothetical next-token m/z values, mask only tokens whose hypothetical m/z exceeds every isotope-adjusted upper bound: `center_i + isolation_window_width / 2`.
- Keep EOS unmasked by this processor, preserving existing behavior where final scoring determines whether a completed sequence is acceptable.
- Pass `self.isolation_window_width` into the processor from `_create_generation_constraints()`.
- Rename docstrings/comments to avoid implying this processor enforces a symmetric final match; it is an upper-bound pruning constraint during generation.

**Patterns to follow:**
- Current `PrecursorMassLogitsProcessor` beam expansion and isotope tensor construction.
- Existing tests in `tests/unit/test_constraints.py` that assert EOS remains unmasked and smaller precursor masses mask more tokens.

**Test scenarios:**
- Happy path: a token that would exceed old ppm tolerance but remains under the isolation-window upper bound is not masked.
- Negative path: a token that exceeds all isotope-adjusted isolation-window upper bounds is masked.
- Edge case: a token exactly at an upper bound is not masked.
- Regression: EOS remains unmasked by `PrecursorMassLogitsProcessor`.
- Batch path: rows with different precursor m/z values produce different mask counts.

**Verification:**
- Constraint tests show generation pruning and final confidence scoring use compatible window semantics.

---

### U4. Re-rank beam outputs by adjusted confidence

**Goal:** Ensure the top prediction returned downstream reflects the isolation-window penalty.

**Requirements:** R6

**Dependencies:** U2

**Files:**
- Modify: `alphanovo/model/mixins/inference.py`
- Modify: `alphanovo/model/outputs.py` if reshaping/gathering helpers are needed
- Test: `tests/unit/test_confidence_scores.py`
- Test: `tests/unit/test_alphanovo.py`

**Approach:**
- After `_compute_beam_confidence()` returns adjusted confidence, sort `gen_ids` and `beam_conf` along the `num_return_sequences` dimension in descending confidence order.
- Keep all returned beams, but make index `0` the highest adjusted-confidence prediction so existing runtime code that selects `[:, 0, :]` benefits from the penalty.
- Preserve shape conventions for both `num_return_sequences == 1` and `num_return_sequences > 1`.

**Patterns to follow:**
- Existing `einops.rearrange` handling in `_constrained_generation()`.
- Existing `InferenceOutput` confidence shape validation in `alphanovo/model/outputs.py`.

**Test scenarios:**
- Happy path: when beam 0 has higher raw score but is outside the isolation window, and beam 1 has lower raw score but is inside, beam 1 becomes the first returned prediction after adjusted scoring.
- Regression: with a single returned sequence, prediction and confidence shapes remain `(batch, 1, seq_len)` and `(batch, 1)`.
- Regression: when beam order already matches adjusted confidence, output order is unchanged.

**Verification:**
- Runtime code that takes the first beam receives the best adjusted-confidence candidate.

---

### U5. Refresh docs, comments, and regression coverage around scorer semantics

**Goal:** Make the new behavior discoverable and prevent future confusion between ppm tolerance, isolation window scoring, and metrics.

**Requirements:** R1, R2, R4

**Dependencies:** U1, U2, U3, U4

**Files:**
- Modify: `config/inference/default.yaml`
- Modify: `config/inference/test.yaml`
- Modify: `alphanovo/model/alphanovo.py`
- Modify: `alphanovo/model/mixins/inference.py`
- Modify: `alphanovo/model/constraints.py`
- Test: `tests/unit/test_confidence_scores.py`
- Test: `tests/unit/test_constraints.py`

**Approach:**
- Update comments near `precursor_mass_tol` to clarify that the beam score penalty now uses `isolation_window_width`.
- Update NumPy-style docstrings for new parameters and changed methods.
- Add tests with names that explicitly mention “isolation window” rather than “mass tolerance” for the new behavior.
- Avoid changing unrelated metric names or output DataFrame columns.

**Patterns to follow:**
- Repo docstring requirement for NumPy-style docstrings.
- Test style in `tests/unit/test_confidence_scores.py` with focused fixtures and clear assertions.

**Test scenarios:**
- Test expectation: no standalone behavioral tests beyond U2-U4; this unit verifies documentation and naming are consistent with those regression tests.

**Verification:**
- Code comments/config comments no longer imply the confidence penalty is controlled by ppm tolerance.
- Tests and docstrings provide enough context for future maintainers to distinguish scoring, pruning constraints, and metrics.

---

## System-Wide Impact

- **Interaction graph:** Inference config flows through `alphanovo/runtime/mixins.py` into `AlphaNovo`, then into confidence scoring and constrained generation logits processors.
- **Error propagation:** Missing `inference.isolation_window_width` in Hydra config should fail early by direct config access, consistent with project guidance against silent fallbacks.
- **State lifecycle risks:** No checkpoint migration is required; the new constructor default supports direct construction while Hydra configs are updated explicitly.
- **API surface parity:** Python direct construction and Hydra runtime construction both need the new parameter.
- **Integration coverage:** Beam confidence tests must prove adjusted scores affect returned beam ordering because runtime prediction export currently keeps the first beam.
- **Unchanged invariants:** The `precursors` tensor layout remains `[neutral_mass, charge, precursor_mz]` plus optional RT; metrics remain ppm-based.

---

## Risks & Dependencies

| Risk | Mitigation |
|------|------------|
| The default isolation window changes score distributions compared with prior ppm-based scoring. | Document the new config clearly and keep the value tunable in all inference YAMLs. |
| Constrained generation and scoring semantics diverge. | Update `PrecursorMassLogitsProcessor` to use the same isolation-window upper bound. |
| Users expect per-spectrum mzML isolation offsets immediately. | Explicitly scope this plan to a global tunable window and defer per-spectrum metadata plumbing. |
| Existing downstream metrics still report ppm-based precursor matching. | Keep metric behavior unchanged but document that confidence scoring and metrics answer different questions after this change. |
| Adjusted confidence sorting could surprise code that expected original HuggingFace beam order. | Sort only within returned beams after scoring and add tests documenting that index `0` is best adjusted confidence. |

---

## Documentation / Operational Notes

- Update inference YAML comments so users know `isolation_window_width` is a full width in Da/m/z units.
- If this materially changes benchmark results, note the configured isolation window in experiment logs or report captions.
- Consider documenting the final behavior in `docs/solutions/` after implementation, since this establishes a recurring pattern for scoring semantics versus metric semantics.

---

## Sources & References

- Related code: `alphanovo/model/mixins/inference.py`
- Related code: `alphanovo/model/constraints.py`
- Related code: `alphanovo/model/alphanovo.py`
- Related code: `alphanovo/runtime/mixins.py`
- Related code: `alphanovo/dataset/collate.py`
- Related config: `config/inference/default.yaml`
- Related tests: `tests/unit/test_confidence_scores.py`
- Related tests: `tests/unit/test_constraints.py`
