# Benchmark Visualization Narratives

An interpretation guide for the benchmark analysis figures, using Monodelphis
domestica as the reference dataset. The same structure applies to all five
benchmark organisms.

## Narrative A — Can we trust the calibrated scores?

**Question:** Do the calibrated P(correct) scores actually mean what they say?

**A1 (Precision-Recall):** Compares all four calibration strategies
(Winnow-Prosit, Winnow-PTCM, TabPFN-Prosit, TabPFN-PTCM) across three models.
Each strategy produces calibrated scores; here we ask whether those scores rank
predictions well. AlphaNovo RoPE consistently achieves the highest AP (~0.68),
AlphaNovo base is close (~0.60), and InstaNovo lags (~0.40). The strategies
perform similarly — the model matters more than the calibration method.
TabPFN-PTCM is selected as best for AlphaNovo/RoPE.

**A2 (Calibration Curve):** Reliability diagrams showing whether
"P(correct) = 0.7" actually means 70% of those PSMs are correct. Perfect
calibration follows the diagonal. Raw scores are far off-diagonal — they're not
probabilities. All four calibration strategies bring the curves much closer to
the diagonal (ECE drops from ~0.5 to ~0.10). But none are perfect: most curves
fall below the diagonal in the 0.4–0.8 range, meaning the calibrated scores are
somewhat overconfident. InstaNovo's raw scores are already better calibrated
(ECE=0.093) since its raw scores are more spread out.

**A3 (Score Distribution):** Shows where the calibrated scores land. For
AlphaNovo and RoPE, most spectra cluster near 0 (low confidence), with a smaller
peak near 1.0 (high confidence). The green "Match" group is concentrated at high
scores, orange "No match" at low scores — good separation. RoPE has more matches
(73k vs 61k) pushed to higher scores. InstaNovo has a more diffuse distribution.

**Takeaway:** Calibration works — it turns arbitrary model scores into
approximate probabilities. TabPFN-PTCM is marginally best. But all strategies
slightly overestimate confidence, especially in the mid-range.

## Narrative B — Which model finds the most correct peptides?

**Question:** If you use the calibrated scores to filter predictions, which model
gives you the most high-quality identifications?

**B1 (Precision at Coverage):** As you retain more spectra (moving right on
x-axis), precision drops. AlphaNovo RoPE dominates — it stays above 90%
precision even at 40% coverage, while AlphaNovo base drops below 80% by that
point. InstaNovo is consistently lowest. This means RoPE gives you more spectra
before quality degrades.

**B2 (Cumulative IDs):** Sweeping the score threshold from strict (1.0, left) to
permissive (0.0, right). Solid lines = total spectra accepted, dashed = search
engine matches among those. The dotted black line is the search engine baseline
(~98k PSMs). RoPE's dashed line rises faster and higher than AlphaNovo's — it
accumulates more correct IDs at every threshold. At the most permissive
threshold, all models accept ~570k spectra, but RoPE has ~73k search matches vs
AlphaNovo's ~61k.

**B3 (FASTA Match Rate):** An orthogonal validation — what fraction of predicted
peptide sequences exist in the organism's proteome FASTA? At strict thresholds,
all models achieve ~85% FASTA match rate. As thresholds relax, the rate drops.
RoPE maintains a slightly higher match rate throughout, consistent with B1 and
B2. The search engine baseline is 100% by definition.

**Takeaway:** AlphaNovo RoPE recovers substantially more correct identifications
than AlphaNovo base at every quality level, and InstaNovo trails both
significantly.

## Narrative C — Can we use these scores for FDR control without a database?

**Question:** In practice, de novo sequencing has no database to compute FDR
against. Can we use the calibrated scores alone as reliable FDR proxies?

**C1 (Q-value Profile):** The critical validation. The solid colored line is the
q-value a user would compute in practice (non-parametric, from calibrated scores
alone). The dashed line is the ground-truth q-value (using database labels). If
the solid line is below the dashed line, the scores are overconfident — the user
thinks FDR is lower than it actually is. For AlphaNovo base, there's a large
gap: at 200k PSMs accepted, the non-parametric estimate says ~20% FDR while
ground truth says ~55%. RoPE is much better — the curves track more closely,
especially in the critical high-confidence region (first ~100k PSMs). InstaNovo
also shows a significant gap.

**C2 (FDR vs PEP Profile):** PEP (dashed, = 1 - score) is the per-spectrum
error probability. FDR (solid) is the cumulative average. PEP always rises
faster than FDR because FDR averages over all preceding spectra. The key signal
is how long FDR stays near zero: RoPE keeps FDR < 0.05 for ~100k PSMs, while
AlphaNovo base only manages ~30k. This confirms RoPE has a much larger pool of
genuinely high-confidence predictions.

**C3 (FDR Estimation Comparison):** Three FDR curves overlaid per model. The gap
between the solid (non-parametric) and dashed (DB-grounded on calibrated scores)
quantifies calibration error. The comparison between dashed and dotted
(DB-grounded on raw scores) shows whether calibration improves the ranking. For
RoPE, all three curves are relatively close, especially at low FDR — the
calibrated scores are doing their job. For AlphaNovo base, the non-parametric
curve significantly underestimates FDR.

**C4 (PSM Recovery at FDR):** The bottom line. At the standard 1% FDR threshold:
RoPE recovers 451 correct PSMs, AlphaNovo base only 21, and InstaNovo 0. At 5%:
2,593 vs 1,378 vs 4. At 10%: 3,602 vs 2,249 vs 167. RoPE's better calibration
translates directly into ~20x more identifications at stringent FDR control.

**Takeaway:** RoPE's calibrated scores are reliable enough for label-free FDR
control, recovering an order of magnitude more correct identifications than
AlphaNovo base at standard thresholds. AlphaNovo base's calibrated scores are
too optimistic for trustworthy FDR estimation without further refinement.

## How the narratives connect

The three narratives build on each other: **A** shows calibration works but isn't
perfect, **B** shows this translates into more identifications, and **C** shows
whether you can actually trust the scores for the ultimate operational question —
FDR control without a database.
