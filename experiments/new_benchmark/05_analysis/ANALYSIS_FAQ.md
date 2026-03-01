# Analysis Plots FAQ (Monodelphis)

## 1. Why does InstaNovo (IN) show longer peptides?

**AlphaNovo uses constrained decoding** — its predictions are forced to produce
sequences whose theoretical mass matches the precursor within a tolerance. This
indirectly constrains sequence length because very long or very short peptides
are unlikely to satisfy the mass constraint for a given precursor m/z.

**InstaNovo+ does NOT use constrained decoding** (see
`preprocess_instanovo.py:106`). It uses a refinement model that can freely
predict sequences of any length. There is no mechanism preventing it from
generating peptides that are unusually long for the given precursor m/z.

Additionally, Prosit (used for scoring) enforces hard bounds: `MIN_SEQ_LEN=7`,
`MAX_SEQ_LEN=30` (`score_prosit.py:55-57`). When the peptide-length plot
filters to confident predictions (`cal_col >= 0.5`), AlphaNovo predictions that
fall outside these bounds tend to have bad spectral features and low calibrated
scores, so they are filtered out. InstaNovo predictions with unusual lengths may
still retain higher calibrated scores because their missingness pattern is
different.

## 2. How are sequences with unsupported symbols handled (IN vs search)?

Both models go through the same `clean_sequence()` function
(`common.py:327-343`):

```python
seq = _UNIMOD_RE.sub("", str(seq))       # strip [UNIMOD:X]
return "".join(c for c in seq if c in VALID_AA)  # keep only ACDEFGHIKLMNPQRSTVWY
```

Any non-standard character is **silently dropped**. Both models are treated
identically — only the 20 standard amino acids survive.

The difference is **what produces those unsupported characters**:

- **AlphaNovo** uses an alphabet from `alphabase` and may output `[UNIMOD:35]`
  (oxidation) etc., which get stripped to the bare AA sequence. Its constrained
  decoding inherently limits what it can produce.
- **InstaNovo+** predicts freely and could in principle produce any token in its
  vocabulary. After stripping, the resulting clean sequence may be shorter or
  have different AAs than what the model "intended."

For **Prosit scoring**, sequences failing any of these checks get
`is_missing_spectral=True` (`score_prosit.py:190-211`):

- Length outside [7, 30]
- Charge > 6
- Contains non-`VALID_AA` characters

For **PTCM scoring**, unsupported sequences are dropped via
`drop_unsupported=True` in the PeptDeepPTCM API.

## 3. How many spectra does this affect?

The pipeline **does not log this as a separate metric**. The closest indicator
is the Prosit log line `"Valid sequences for Koina: X / Y"`
(`score_prosit.py:111`), but this lumps together all rejection causes (length,
charge, and unsupported AAs). There is no breakdown.

To quantify it, check the actual scored/calibrated CSVs — look at the
`is_missing_spectral` column to see how many spectra have `True` for each model.

## 4. What does "coverage" mean in precision vs coverage?

From `_match_rate_by_topk()` (`run_all.py:140-160`):

- **Coverage (x-axis)** = fraction of all predictions retained, after sorting by
  score descending. Coverage = 0.2 means "keep only the top 20% most confident
  predictions."
- **Precision (y-axis)** = FASTA match rate among retained predictions.

It is a "precision-at-top-k" curve. You sweep from the most confident
prediction down to the least confident, and at each point measure what fraction
of retained predictions actually map to the reference proteome. A good score
gives high precision even at high coverage.

## 5. What are the calibration curves showing? What are the axes?

From `plot_calibration_reliability()` (`run_all.py:387-436`):

- **X-axis: "Predicted confidence"** — the model's calibrated score (from each
  calibration strategy).
- **Y-axis: "Observed accuracy"** — the fraction of predictions at that
  confidence level that actually match the FASTA proteome.

Computed via a **sliding window** of 501 samples
(`_sliding_window_calibration`, `run_all.py:309-351`): predictions are sorted by
score, a window slides across, and for each window the mean predicted confidence
and mean FASTA match rate are plotted.

The **diagonal** = perfect calibration (if the model says 80% confident,
exactly 80% should match). Curves above the diagonal mean the model is
**underconfident** (actual accuracy is higher than claimed). Below means
**overconfident**. Each curve is annotated with its **ECE (Expected Calibration
Error)** — the mean absolute deviation from the diagonal.
