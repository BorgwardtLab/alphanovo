# FDR stratification

`ecdf_fdr` in [`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py) turns peptide-spectrum
match scores into q-values. It never fits one model to all rows. It splits the rows into
**strata**, calibrates each stratum against its own null, and refuses to report anything
for a stratum whose null is too small to trust. This document explains how the strata are
chosen and why, so the choice does not have to be reconstructed from the code and the
commit history.

The rule, stated whole before the parts: start from one stratum per peptide length, then
merge adjacent lengths whose decoy score distributions cannot be told apart at the
resolution the sample sizes allow. Merging is decided by the decoys, not by a fixed
policy, so one rule produces a different answer per cohort. On the two cohorts measured
here it collapses plasma's 33 lengths to a single stratum and keeps MPNST's as four, and
both verdicts are the right ones.

The second change is a way to calibrate a whole cohort at once, because the merge rule
needs decoys to work with and a single run does not have enough of them.

Every empirical number below was measured on the 25 completed runs in
`.context/dark/runs/` (18 plasma, 7 MPNST); the rest is arithmetic from the module's own
constants. See [Reproducing the measurements](#reproducing-the-measurements) for how each
table was produced. Nothing here is an estimate or a projection, and where a quantity was
not measured this document says so.

## Vocabulary

Five domain terms, each used many times below.

- **PSM** — peptide-spectrum match. One row: a candidate peptide sequence assigned to one
  observed mass spectrum, with a model **score**.
- **Decoy** — a deliberately wrong search axis, used as the null. Genomic and transcript decoys
  are translated from reversed nucleotide axes and traverse the same search machinery as targets;
  they are not per-candidate reversed peptides and need not preserve a matched peptide's length or
  amino-acid composition.
- **Target** — a row that is not a decoy, i.e. a candidate answer the pipeline would
  report.
- **`CDS`** — coding sequence: the genomic regions the reference genome annotation already
  predicts as protein-coding. `CDS` is the **anchor annotation**, the reference class
  every other class is calibrated against. The other classes in this corpus are
  `intronic`, `intergenic`, `antisense`, `ncRNA`, `5'UTR`, `3'UTR`, and `off-frame-CDS`;
  this document calls them collectively **non-CDS**. A non-CDS PSM is a **dark** hit: a
  peptide the reference genome does not predict. Those are the discoveries the pipeline
  exists to find, and they are the hardest to defend.
- **Run** / **cohort** — one run is one mass-spectrometry acquisition of one sample. A
  cohort is the set of runs from one experiment. `plasma` has 18 runs, `mpnst` has 7.

## 1. The estimator needs a null

Target-decoy FDR needs a set of answers known to be wrong. The decoy score distribution
is what a wrong answer looks like. The estimator compares the target score curve against
it and attributes the difference to real matches.

Concretely, `ecdf_fdr` models each annotation's target score ECDF as a two-component
mixture. One component is the decoy ECDF. The other is the true-target ECDF, estimated by
subtracting the anchor's decoy ECDF out of the anchor's target ECDF. The fitted mixture
weight `pi` is the fraction of that annotation's rows drawn from the true-target
component, and the q-value follows from it. The module docstring in
[`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py) gives the full estimator; this document
covers only the question of which rows share a null.

That question matters because the estimator is only as good as the null it subtracts. Two
things can go wrong, and both do.

## 2. Why strata exist at all

Score distributions differ between subpopulations. Compare a peptide against the wrong
reference population and the answer is wrong in both directions: too generous for some
rows, too harsh for others.

Peptide length is the subpopulation variable that matters here, for a mechanical reason.
A short peptide matches a three-billion-letter genome by chance constantly; an 8-mer has
few enough possible sequences that the genome contains most of them somewhere. A 12-mer
does not. So the score a wrong answer can reach depends strongly on length, and a null
built from all lengths at once describes no length correctly.

The measurement. Calibrating the pooled MPNST cohort two ways — once with one stratum per
peptide length, once with a single pool over all lengths — and taking the median q-value
of the calibrated target rows in each length band. Both columns predate the merge rule of
section 4; they are the two fixed extremes it sits between.

| Length band | non-CDS, length strata | non-CDS, one pool | CDS, length strata | CDS, one pool |
| --- | --- | --- | --- | --- |
| 8-9 | 0.998 | 0.957 | 0.031 | 0.007 |
| 10-11 | 0.637 | 0.956 | 0.006 | 0.007 |
| 12+ | 0.219 | 0.957 | 0.019 | 0.009 |

Read the two non-CDS columns first. With a single pool, non-CDS peptides receive
essentially the same median q of 0.957 at every length: the estimator has been told that
length carries no information, so it reports none. With length strata the same rows are
correctly separated — 0.998 for 8-9mers, which match the genome by chance constantly, and
0.219 for 12+mers, which do not.

The CDS columns show the same failure pointing the other way. Pooling makes short coding
peptides look better than they are: median q 0.007 against 0.031. One pool is
simultaneously too lenient on short coding peptides and too harsh on long non-coding
ones. That is not a conservative error and not an aggressive one. It is both at once,
which is what "the wrong reference population" means.

## 3. Why more strata is not simply better

Each split divides a fixed supply of decoys. Decoys are not free: a run produces the
decoys it produces.

The plasma cohort has **3,210 decoys** in total, spread over **33** distinct peptide
lengths. `CALIBRATION_DECOYS_MIN` requires 100 pooled decoys before a stratum may be
calibrated at all, and only **2** of the 33 length strata clear it — lengths 8 and 9,
holding 2,623 and 506 decoys between them. Every other length has 25 decoys or fewer.

The consequence, replaying `ecdf_fdr` per run under the old unconditional split:
**0%** of plasma rows calibrate. Not a low number: zero. Pooling plasma's lengths into one
stratum takes that to **57.7%**.

So plasma is shredding its decoys across 33 strata to model a difference that, as section
6 shows, it cannot measure. The cost is total: no plasma row gets a q-value at all.

## 4. The rule the pipeline uses

Merge adjacent length strata when the Kolmogorov-Smirnov gap between their decoy score
curves is smaller than the combined Dvoretzky-Kiefer-Wolfowitz radius — that is, when the
observed difference is smaller than the error in measuring it.

Three quantities, one plain sentence each.

- The **KS statistic** is the largest vertical gap between two empirical CDFs. It is an
  effect size in probability units: 0.343 means that at some score, the two curves
  disagree about what fraction of decoys lie below it by 34.3 percentage points.
- The **KS p-value** is the chance of seeing a gap that big if the two distributions were
  in fact identical. It answers "is this gap real", not "is this gap large".
- The **DKW radius** is how far an empirical CDF built from `n` samples can sit from the
  distribution it was drawn from. It shrinks as $\sqrt{1/n}$:
  $\varepsilon = \sqrt{\ln(2/\alpha) / 2n}$, which is `_dkw_radius` in
  [`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py). It is the resolution of the
  measurement, and the sum of the two curves' radii is the noise floor below which a gap
  between them means nothing.

The implementation is `_merge_length_strata`, `_merged_length_runs`, and `_ks_distance` in
[`kaleidoscope/fdr.py`](../kaleidoscope/fdr.py). `ecdf_fdr` calls `_merge_length_strata`
after the rows are prepared and before the calibration loop, so the merge changes which
rows a gate sees and never changes a gate. Every caller — per-run and cohort alike —
inherits it with no argument change. Lengths are merged within each `UniqueGenome` value,
because that is the other dimension of the calibration key.

Four details of the sweep, each with its reason.

- **It sweeps shortest length upward and is transitive.** Each comparison is the running
  merged decoy pool against the next length up, not the previous length alone, because
  what has to be indistinguishable is the stratum that will actually be calibrated. A run
  of indistinguishable lengths therefore becomes one stratum rather than a chain of
  overlapping pairs, and the chain cannot drift.
- **Only adjacent lengths are ever compared** — adjacent among the lengths actually
  present in the frame, not numerically consecutive, so an absent length does not break a
  run. Length is an ordered variable and the effect it carries is graded: the non-CDS
  medians in section 2 fall 0.998, 0.637, 0.219 across the bands. An 8-mer and a 20-mer
  are not candidates for merging with each other unless everything between them merged
  first; a non-adjacent merge would let two unlike ends be joined through an unrelated
  middle group.
- **When either side holds fewer than `CALIBRATION_DECOYS_MIN` decoys the test is skipped
  and the lengths merge.** A stratum with fewer than 100 decoys cannot be calibrated
  alone, so leaving it separate discards it, and merging only ever adds decoys. The test
  would have had little to say there anyway: the DKW radius at 99 decoys is 0.184, over
  half the largest length effect in the corpus (KS 0.343). This is also what places the
  lengths that contributed no decoy row at all.
- **The DKW radius uses `_dkw_radius`'s default $\alpha$ of `CALIBRATION_ALPHA / 4` and is
  deliberately not Bonferroni-divided across the sweep.** Dividing $\alpha$ widens every
  band, and a wider band can only merge more. Over-merging is the direction with measured
  harm (section 2), so the correction would push the wrong way.

`ecdf_fdr` returns the chosen stratum on every row as `calibration_length_stratum`, a
string: `"8-11"` for a merged run of lengths, `"9"` for a length that stayed on its own.
It reaches the published PSM table the same way every other calibration diagnostic does,
by being listed in `CALIBRATION_RESULT_COLUMNS` in
[`kaleidoscope/competition.py`](../kaleidoscope/competition.py). The verdict is therefore
auditable per row rather than inferred from the code.

The merge applies to `ecdf_fdr` only. `empirical_replicate_fdr`, the AIRR null-repertoire
estimator in the same module, still calibrates every length on its own; its null comes
from repeated independent searches rather than from a fixed decoy supply, so the scarcity
argument in section 3 does not apply to it.

## 5. Why the p-value alone is not the criterion

With 6,452 decoys, a trivially small gap is still significant. MPNST's Kruskal-Wallis
p-value across lengths is 6e-135. Plasma's is 0.14. If significance were the criterion,
the answer would be driven by how many decoys the cohort happens to contain, which is a
property of the experiment's size and not of its biology.

Effect size against the noise floor is what decides. The question is not "is there a
difference" but "is the difference larger than my ability to measure it". Below the floor,
splitting buys a distinction the data cannot support while paying the full price in
section 3.

This is the same yardstick the existing `reference_components_not_separated` gate already
uses. That gate refuses to calibrate a stratum whose two reference components — the
subtracted target ECDF and the pooled decoy ECDF — are closer together than the sum of
their own DKW band widths, on the grounds that the mixture weight would then be reading
sampling error rather than telling the components apart. The merge rule applies the same
test one level up, to two decoy curves instead of a target curve and a decoy curve.

## 6. The measured outcome on the two cohorts

Both cohorts, pooled across their runs, comparing the shortest and longest length groups
that hold enough decoys to compare:

| Cohort | Kruskal-Wallis across lengths | KS, shortest vs longest | Combined DKW floor | Verdict |
| --- | --- | --- | --- | --- |
| plasma | p = 0.14 | 0.049 (lengths 8 vs 9; n = 2,623 and 506) | 0.117 | pool the lengths |
| MPNST | p = 6e-135 | 0.343 (lengths 8 vs 16; n = 3,715 and 66) | 0.255 | keep the strata |

The same unconditional split is right for one cohort and wrong for the other. That is the
whole argument for making the split conditional on evidence.

One honest qualification on the MPNST row. Its KS comparison rests on the 66-decoy group
at length 16, whose own curve is uncertain to ±0.225 — that single group contributes 0.225
of the 0.255 floor, and the 3,715-decoy group at length 8 contributes only 0.030. A
comparison in which one side is that badly resolved is weak evidence on its own. The
Kruskal-Wallis across all lengths, at p = 6e-135, is the stronger evidence for MPNST, and
the per-length decoy counts (3,715 / 1,539 / 479 / 214 / … down to 66) show the effect is
carried by groups that are individually well measured. The two agree, which is why the
verdict stands.

### What the rule actually produces

Running `ecdf_fdr` over the calibration-eligible rows of each cohort and reading back
`calibration_length_stratum`:

| Input | Lengths present | Strata after merging | Labels |
| --- | --- | --- | --- |
| plasma, cohort pooled | 33 | 1 | `8-40` |
| MPNST, cohort pooled | 28 | 4 | `8`, `9`, `10-13`, `14-36` |
| plasma, each run alone | 23-29 | 1, in all 18 runs | one merged run, `8-33` through `8-40` |
| MPNST, each run alone | 23-26 | 1 or 2 | `8-31` … `8-36`, or `8` plus `9-34`/`9-36` |

A label is the first and last length in the merged run, and adjacency is defined on the
lengths actually present rather than on numeric consecutiveness — a length no peptide in
the frame happens to have does not break a run. That is why plasma's single stratum reads
`8-40` even though most values in between are absent.

The first two rows are the verdicts section 6 predicts, reached from the decoys alone with
nothing in the code reading which cohort it is looking at. Plasma collapses to a single
stratum. MPNST keeps 8-mers apart from 9-mers and both apart from everything longer, which
is exactly the structure the medians in section 2 show is real.

The last two rows are the honest caveat, and they matter. A single MPNST run holds about
918 decoys spread over 23 to 26 lengths, so only lengths 8 and 9 clear the 100-decoy floor
and every other length falls into the sparse fallback and merges. Per run, MPNST's length
structure is not preserved, because there is not enough data to preserve it. Only the
pooled cohort has the decoys to resolve four strata. The merge rule and cohort pooling are
therefore not independent improvements: pooling is what gives the merge rule enough
evidence to refuse a merge.

## 7. What was tried and rejected

**Splitting the score at zero.** A negative AlphaNovo score is the precursor-mass penalty,
so the decoy score distribution is really two modes glued together: 10.4% of plasma decoys
and 59.0% of MPNST decoys are negative. Separating them into two strata is a natural idea
and it looks like better modelling.

It was tested across all 8 configurations formed by cohort (plasma, MPNST) × sample scope
(per run, cohort pooled) × length handling (per length, pooled), and it lost accepted hits
in every one. The clearest case: MPNST, per run, lengths pooled, went from **598 accepted
targets at q ≤ 0.01 to 0**.

The reason is section 3 again. Splitting the score at zero halves the decoys available to
each stratum, and the modelling gain never repaid the resolution lost. Do not reimplement
it.

## 8. Cohort pooling

Pooling *samples* multiplies the decoys available to every stratum, and it is the change
that rescues dark hits. First the two fixed extremes, measured by replaying `ecdf_fdr` as
it stood before the merge rule landed:

| Cohort | Scope | Length handling | Valid % of all rows | Min q | Accepted q ≤ 0.01 | of which non-CDS |
| --- | --- | --- | --- | --- | --- | --- |
| plasma | per run | one per length (old rule) | 0.0 | – | 0 | 0 |
| plasma | per run | one pool | 57.7 | 0.122 | 0 | 0 |
| MPNST | per run | one per length (old rule) | 48.9 | 0.030 | 0 | 0 |
| MPNST | per run | one pool | 79.2 | 0.008 | 598 | 0 |
| MPNST | cohort pooled | one per length | 57.5 | 0.0023 | 2,482 | **242** |
| MPNST | cohort pooled | one pool | 73.5 | 0.005 | 6,292 | 0 |

The last two rows are the point of the whole document. Cohort pooling is what takes
non-CDS acceptances from **0 to 242** at q ≤ 0.01. Cohort pooling with lengths also pooled
accepts more rows overall (6,292 against 2,482) and yet accepts **zero** dark hits,
because as section 2 showed, one pool assigns every non-CDS peptide the same median q of
0.957 regardless of length. More acceptances, none of them the ones that matter.

Neither extreme is what ships. Running the same 25 runs through `ecdf_fdr` as it now
stands, merge rule included:

| Cohort | Scope | Strata chosen | Valid % of all rows | Min q | Accepted q ≤ 0.01 | of which non-CDS |
| --- | --- | --- | --- | --- | --- | --- |
| plasma | per run | 1 | 57.7 | 0.122 | 0 | 0 |
| plasma | cohort pooled | 1 | 75.7 | 0.023 | 0 | 0 |
| MPNST | per run | 1 or 2 | 79.2 | 0.008 | 598 | 0 |
| MPNST | cohort pooled | 4 | 61.2 | 0.00098 | 3,619 | **581** |

`Valid %` counts `calibration_valid` rows against **every** row, decoys included, which is
what the replay harness reported and is why both tables can be compared line for line.
Decoy rows are never `calibration_valid` — q is defined over targets only — so the same
quantity over target rows alone is a different and larger number. On the shipped rule:
plasma 66.8% per run and 87.7% cohort pooled, MPNST 100% per run and 77.3% cohort pooled.
Neither denominator is more correct; check which one a report means before comparing it to
anything.

The MPNST pair is the instructive one. Per run, every target row is calibrated and only
598 are accepted; cohort pooled, fewer rows are calibrated and 3,619 are accepted. Being
calibrated and clearing a cutoff are different achievements, and section 9 explains why
they can move in opposite directions.

The last row is the combination the two changes were built for, and it beats both fixed
extremes on the number that matters: **581** non-CDS PSMs at q ≤ 0.01, against 242 with 33
strata and 0 with one pool. It gets there by keeping the four length strata the evidence
supports and pooling the seven MPNST runs that make four strata affordable. Its minimum q
of 0.00098 is the first value in this document below 0.001, which is section 9's
arithmetic working in the other direction: 3,715 decoys behind the 8-mer stratum put its
floor at $\ln(1/0.05)/3715 = 0.0008$.

Plasma still accepts nothing at q ≤ 0.01. That is not a failure of the rule. Plasma's
single merged stratum reaches a minimum q of 0.023 pooled across the cohort, still above
the 0.01 cutoff, because 3,210 decoys is what 18 plasma runs produced. The rule took
plasma from 0% of rows calibrated to 75.7%; the cutoff is now the binding constraint
rather than the stratification, and section 9 says what it would take to move it.

**The catch, stated prominently: a cohort-pooled q-value describes the cohort, not any
single sample.** It controls the false discovery rate over the pooled set of rows. It
makes no statement about the FDR within one run. "This peptide is accepted at 1% FDR in
this patient" is not a claim a cohort-pooled q-value supports, and the difference is
scientific rather than technical: the pooled analysis answers "which peptides does this
cohort contain", the per-sample analysis answers "which peptides does this sample
contain". Report which one produced any q-value you publish.

The cohort path is [`kaleidoscope/cohort_fdr.py`](../kaleidoscope/cohort_fdr.py), entered
through `calibrate_cohort(run_dirs, q_cutoff=...)` or `run_cohort_fdr(run_dirs, out_dir,
q_cutoff=...)`, and driven from the command line by `kaleidoscope cohort-fdr` with
repeated `--run-dir` options or a `--manifest` file listing one completed run directory
per line. It reads each run's `psm_results.parquet`, refuses the set unless every run is
comparable, concatenates the calibration-eligible rows, and calls `ecdf_fdr` **once** over
the pooled frame. It contains no calibration arithmetic of its own, so it inherits the
stratification rule above automatically.

Its output keeps both answers side by side rather than replacing one with the other: the
per-sample values under a `sample_` prefix and the pooled values under a `cohort_` prefix,
with a `sample` column naming the run. There is deliberately no plain `Q` column in the
cohort output, because a plain `Q` is exactly what a reader would misattribute.

One scope limit. Cohort pooling applies to the genomic calibration pool only. A run may
also carry AIRR (antibody repertoire) rows, whose null is that one donor's own repertoire
with the residues shuffled. Pooling one donor's shuffled repertoire with another's is not
a null for either donor, so those rows keep their per-sample values, get an empty cohort
q-value, and carry `cohort_calibration_reason = "airr_null_is_per_donor"`. They are
labelled, never dropped.

## 9. The floor arithmetic, because it bites

The pipeline bounds the null tail with the exact one-sided Clopper-Pearson limit at
`NULL_TAIL_ALPHA = 0.05` rather than estimating it. When no decoy in a stratum reaches a
given score, that bound reduces to the rule of three: with `n` decoys and zero
exceedances, the tail is bounded by $\ln(1/\alpha)/n$.

That is a hard floor on the q-value a stratum can produce. With the minimum stratum size
`CALIBRATION_DECOYS_MIN = 100`, the smallest possible q is
$\ln(1/0.05)/100 = 2.996/100 = 0.030$.

| Pooled decoys in the stratum | Smallest attainable q |
| --- | --- |
| 100 | 0.030 |
| 150 | 0.020 |
| 300 | 0.00999 |
| 1,000 | 0.0030 |

The practical consequence: a `--q-cutoff` of 0.01 is **unreachable** in a stratum holding
only 100 decoys. Not merely hard — arithmetically impossible, and the run will accept
nothing there no matter how good the matches are. Reaching q ≤ 0.01 requires at least 300
decoys in the stratum (299 decoys give 0.01002, just over the line; 300 give 0.00999, just
under).

This is why the two changes in this document compound. Merging indistinguishable lengths
and pooling a cohort both do the same thing — put more decoys behind each stratum — and
that is what moves a stratum's floor from 0.030 down to where a 1% cutoff means something.
It is also why "no accepted hits" in a report should be read as a possible sample-size
statement before it is read as a biological one: check `calibration_n_decoys` against this
table first.

The gates are fail-closed on purpose. This pipeline previously published q-values four
orders of magnitude finer than its data could resolve. A stratum that reports nothing is
the gate working.

## Reproducing the measurements

The replay harness is `.context/dark/splitzero/experiment.py`. It crosses sample scope ×
length handling × score-sign splitting over the 25 runs in `.context/dark/runs/`, calling
the shipped `ecdf_fdr` for every cell rather than reimplementing it, and it **asserted that
the per-run, per-length configuration reproduced the shipped `accepted` column** before
varying anything. That assertion is what licenses the first section 8 table and the
section 7 rejection. It expresses "one pool" by giving every row a constant-length
sequence and the score-sign split through the `UniqueGenome` column, which are the two
inputs `_prepare_result` reads, so it needs no private API.

Past tense on purpose: those numbers were taken before the merge rule landed. Re-running
the harness today fails its own assertion, because `ecdf_fdr` now merges and its "keep the
lengths" cell is no longer the configuration that produced the runs on disk. The failure
is the assertion doing its job. To reproduce the first section 8 table, replay against
`ecdf_fdr` at the commit before the merge rule.

The second section 8 table and the section 6 "what the rule actually produces" table come
from the current code: they call `ecdf_fdr` over the same 25 runs with the merge rule
active, restricted to the calibration-eligible rows (`competition_state` in `target` or
`decoy`), and read the strata back off `calibration_length_stratum`.

The section 6 statistics are computed on the pooled decoy rows of each cohort, restricted
to length groups holding at least 30 decoys. That threshold is not tuned: any value from
30 through 66 selects exactly the same groups in both cohorts (plasma lengths 8-9, MPNST
lengths 8-16) and yields identical statistics. Dropping it to 20 pulls in plasma's
25-decoy length-10 group, whose DKW radius alone is 0.366 — a group that cannot inform
anything.

Three things relevant to this document were **not** measured and should not be assumed.
No cohort other than `plasma` and `mpnst` was examined, so the merge verdicts here are
these two cohorts' verdicts and not a general claim about plasma or tumour proteomes. The
score-sign split was rejected against the fixed length schemes, not re-tested on top of
the merge rule. And nothing here measures whether the 581 dark MPNST PSMs are biologically
real; they are PSMs that survive a calibrated 1% FDR threshold, which is a statistical
statement and not a validation.
