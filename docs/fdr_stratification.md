# How Kaleidoscope groups scores for genomic FDR

Kaleidoscope turns peptide-spectrum match scores into q-values. It does not compare every peptide
with one shared set of wrong answers. A wrong match can reach a different score for an 8-residue
peptide than for a 16-residue peptide, so peptide length matters.

At the same time, one group for every length can leave too few wrong answers in each group. A tiny
control group cannot support a useful q-value. Kaleidoscope therefore uses this rule:

1. Start with one group per peptide length.
2. Join neighbouring lengths when their decoy score distributions are too similar to tell apart
   with the available data.
3. Refuse to report a q-value when the resulting group is still too small or fails a calibration
   check.

The rule follows the data. It does not contain a special case for plasma, MPNST, or any other
cohort. This document explains the rule, the measurements that motivated it, and what its q-values
do and do not mean.

## Terms used here

- **PSM** means peptide-spectrum match: one candidate peptide assigned to one observed spectrum.
- A **target** is a candidate answer that the pipeline could report.
- A **decoy** is a deliberately wrong search sequence. Its scores show what chance matches look
  like. Genome and transcript decoys are made from reversed nucleotide search axes and pass through
  the same search code as targets.
- **CDS** means an annotated protein-coding region. CDS targets are the high-prior-probability
  reference class used to calibrate the genomic model.
- **Non-CDS** covers intronic, intergenic, antisense, ncRNA, UTR, and off-frame coding matches. These
  are the dark calls that need the strongest supporting evidence.
- A **run** is one mass-spectrometry acquisition. A **cohort** is a compatible set of runs analysed
  together.
- A **stratum** is one group of rows that shares a calibration. This document usually calls it a
  group.

## What the genomic estimator compares

`ecdf_fdr` in [`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py) estimates two reference score curves:

- the decoy curve, which describes wrong matches; and
- a true-target curve, estimated from the difference between CDS target and decoy curves.

For each annotation, it fits a mixture of those two curves. The fitted true-target fraction is
called `pi`. The implementation uses a lower confidence bound, `pi_lower`, when it calculates FDR,
so uncertainty cannot turn into false precision.

The estimator is only meaningful when the rows in one group share a suitable decoy curve. Peptide
length is the main grouping variable because short sequences match a large genome by chance much
more often than long sequences.

## Why one pool for all lengths is wrong

The following development measurement compared two fixed choices on the pooled MPNST runs. It used
one group per peptide length in one case and one group for every length in the other. The values are
median q-values for calibrated target rows. They were used to choose the method; they are not the
current final cohort counts.

| Peptide length | non-CDS, separate lengths | non-CDS, one pool | CDS, separate lengths | CDS, one pool |
|---|---:|---:|---:|---:|
| 8-9 | 0.998 | 0.957 | 0.031 | 0.007 |
| 10-11 | 0.637 | 0.956 | 0.006 | 0.007 |
| 12+ | 0.219 | 0.957 | 0.019 | 0.009 |

One pool gave non-CDS peptides almost the same answer at every length. It was too generous for short
coding peptides and too harsh for longer non-coding peptides. The error went in both directions, so
one global pool was not conservative.

## Why one group per length is also wrong

Every split divides a fixed supply of decoys. In the development plasma data, 3,210 decoys were
spread over 33 peptide lengths. Only lengths 8 and 9 had at least 100 decoys. Every other length had
25 or fewer.

The calibration requires at least 100 targets and 100 pooled decoys. Under the old unconditional
length split, no plasma row calibrated. Pooling all plasma lengths raised the calibrated share, but
the previous section shows why unconditional pooling is also unsafe.

The useful choice lies between those two extremes: keep a length boundary only when the decoys show
that the boundary is measurable.

## The merge rule

Kaleidoscope walks from the shortest observed peptide length to the longest. It compares the decoy
scores in the current group with the decoy scores at the next length.

- If either side has fewer than 100 decoys, the groups join. The smaller group could not calibrate on
  its own, and joining can only add evidence.
- Otherwise, the code measures the largest gap between the two empirical score curves. This is the
  Kolmogorov-Smirnov (KS) distance.
- It compares that gap with the uncertainty in the two curves. The uncertainty is the combined
  Dvoretzky-Kiefer-Wolfowitz (DKW) radius.
- If the gap is no larger than the uncertainty, the groups join. If the gap is larger, a new group
  starts.

For a sample of size $n$, the DKW radius is

$$
\varepsilon = \sqrt{\frac{\ln(2/\alpha)}{2n}}.
$$

In plain terms, the KS distance says how different the observed curves are. The DKW radius says how
well the available rows can measure that difference. The code keeps a boundary only when the
difference is larger than the measurement noise.

The sweep has four important details:

1. It compares only neighbouring observed lengths. A missing length does not break a group.
2. It compares the full group built so far with the next length. This stops a chain of weak pairwise
   matches from joining two clearly different ends.
3. The implementation can group separate `UniqueGenome` values, but the current pipeline does not
   write that column. Its fallback is constant, so production grouping is by peptide length alone.
4. It writes the chosen label, such as `11-14`, to every row as
   `calibration_length_stratum`. A reader can therefore see the decision without reconstructing it
   from the code.

The merge rule uses effect size against measurement error. It does not use a p-value alone. With
many rows, a tiny and unimportant gap can have a very small p-value. Sample count should improve the
resolution of the decision, not decide the biology by itself.

This rule applies only to genomic calibration. AIRR calibration has 1,000 independent shuffled-null
searches and keeps each peptide length separate.

## Groups in the reviewed cohort outputs

The reviewed outputs produced these groups with the current code. The target and decoy counts are
the rows available to each genomic calibration group, not accepted discoveries.

| Cohort | Length group | Genomic targets | Pooled decoys |
|---|---|---:|---:|
| plasma | `8` | 8,430 | 2,948 |
| plasma | `9-40` | 139,429 | 1,366 |
| MPNST | `8` | 2,457 | 3,818 |
| MPNST | `9` | 22,469 | 2,397 |
| MPNST | `10` | 8,556 | 730 |
| MPNST | `11-14` | 8,200 | 1,282 |
| MPNST | `15-17` | 1,893 | 798 |
| MPNST | `18-37` | 3,555 | 633 |

The older development data produced fewer groups. The change is expected: the rule responds to the
score population and decoy supply in the inputs. The cohort name is never read by the merge code.

A group can still fail for one annotation even when it has enough total rows. For example, the
annotation's target curve may not fit the two-component model. Failed rows keep their explicit
`calibration_reason` and have no q-value.

## Why cohort pooling helps

A single run often has too few decoys to resolve its length structure. Compatible runs can instead
be calibrated together. Pooling adds decoys without changing the estimator.

`kaleidoscope cohort-fdr` checks the embedded run contracts before it pools anything. Runs must
agree on their prediction checkpoint contents, score-generation settings, inference
implementation, search settings, and statistical meaning. The command then calls `ecdf_fdr` once on
the combined genomic rows.

The output keeps two answers:

- columns starting with `sample_` describe the original per-run calibration; and
- columns starting with `cohort_` describe the pooled calibration.

There is no unqualified `Q` column in the cohort output. A cohort q-value controls the pooled set of
spectra. It does not control the false-discovery rate inside one patient. Write "accepted in the
cohort analysis," not "accepted at 1% FDR in this patient."

AIRR rows are not pooled across donors. Their null comes from shuffling that donor's own repertoire.
Combining one donor's shuffled repertoire with another donor's would not be a valid control for
either person. These rows keep their sample values and carry
`cohort_calibration_reason = "airr_null_is_per_donor"`.

## Current cohort result

The reviewed current outputs contain:

| Cohort | Samples | Target rows | Decoy rows | Cohort-accepted targets | Accepted non-CDS spectra |
|---|---:|---:|---:|---:|---:|
| MPNST | 8 | 68,043 | 9,658 | 37,565 | 95 |
| plasma | 18 | 172,440 | 4,314 | 475 | 0 |

The MPNST non-CDS set contains 54 distinct peptides. Plasma has no cohort-accepted dark call. These
are cohort statements, not per-patient statements.

## What zero observed decoys means

A null score tail is never estimated as zero. When no pooled decoy reaches a score, Kaleidoscope
uses the exact one-sided 95% Clopper-Pearson upper bound. The first few bounds are:

| Decoys in the group | Upper bound on an unseen null tail |
|---:|---:|
| 100 | 0.02951 |
| 150 | 0.01977 |
| 299 | 0.00997 |
| 1,000 | 0.002991 |

This table describes the uncertainty in the decoy tail. It is not a direct table of q-value floors:
the final q-value also uses the fitted false-target fraction and the number of targets above each
score. The practical lesson is simpler. A small decoy pool cannot support a precise statement about
rare false matches, and zero observed decoys never means zero false matches.

AIRR calibration applies the same principle with a one-sided Poisson bound over its 1,000 shuffled
searches. With zero null matches, the upper expected count is 2.9957/1,000.

## A rejected alternative

AlphaNovo scores can be negative when the precursor-mass penalty applies. Splitting negative and
non-negative scores into separate groups looked reasonable because it separated two score modes.

It was tested over both cohorts, per-run and cohort-pooled scopes, and separate-length and pooled-
length settings. It reduced accepted targets in every tested configuration. In the clearest MPNST
case, 598 accepted targets fell to zero. The extra split spent more decoys than the better score
model returned, so the pipeline does not use it.

## Independent check of the MPNST dark spectra

FDR calibration asks whether a match is unlikely under the search null. It does not directly ask
whether a sequence predicts the observed fragment intensities. We therefore repeated the
Peptide-PRISM predicted-versus-observed MS2 cosine check on all 54 distinct accepted MPNST dark
peptides.

Each dark peptide was compared with one accepted CDS peptide of the same length and precursor
charge. The dark median cosine was 0.917, compared with 0.901 for the CDS control. Their 25th to
75th percentile ranges were 0.845-0.952 and 0.831-0.940. Every dark representative had at least nine
matched fragments.

The two distributions are consistent with comparable sequence-spectrum support. The result does
not choose one genomic origin and is not an independent estimate of FDR. Analysis files are stored
at `/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/dark-cosine-validation/`.

## Limits on interpretation

- The calibration model controls a reported set of spectrum competitions. It does not prove that
  every accepted peptide is biologically real.
- One peptide can have several compatible origins. A q-value does not choose between them.
- The cohort result says what the pooled cohort supports. It does not make a patient-level FDR
  claim.
- An AIRR match shows sequence compatibility, not antibody origin.
- The cosine comparison supports sequence-spectrum agreement, not genomic provenance.
- The final q-values should still be checked with held-out, entrapment, or orthogonal evidence
  before they are treated as measured false-discovery proportions.

## Implementation and checks

The genomic estimator and length merge are in [`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py).
Spectrum competition and published calibration columns are in
[`kaleidoscope/competition.py`](../kaleidoscope/competition.py). Cohort pooling is in
[`kaleidoscope/cohort_fdr.py`](../kaleidoscope/cohort_fdr.py).

The test suite covers sparse groups, merge boundaries, deterministic output, null-tail bounds,
sample-versus-cohort columns, and AIRR isolation:

```bash
uv run pytest -q tests/kaleidoscope/test_fdr.py tests/kaleidoscope/test_cohort_fdr.py
```
