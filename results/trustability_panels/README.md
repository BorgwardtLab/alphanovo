# The trustability figure

`trustability_figure.py` draws every tile of `trustability_figure.pdf` and assembles the page.
The tables it reads are committed beside it, so the figure re-renders without cluster access:

```bash
uv run python results/trustability_panels/trustability_figure.py
```

## Regenerating the tables

Each table is written by one script, and every path a script read is recorded in the receipt
it writes beside the table. Steps 4 and 6 import the spectrum slicer of `alphadia-validate`
from `/fs/home/lebedev/alphadia-validate/notebooks`, which needs the `alphadia` package (not a
project dependency: `uv pip install "alphadia[stable]"` into the environment first, plus `mono`
for Thermo `.raw` files); everything else reads from `/fs/pool/pool-mann-projects/Lebedev/dark`.

```bash
cd results/trustability_panels
# 1  b-e: sweep the DIA-NN q-value threshold over the searched panels of one generation
#    (default --panel-prefix screened, the contaminant-screened build).
uv run python panel_bcde_calibration.py
# 2  h, j: MPNST retention time, CV and the ranked exemplar candidates.
uv run python panel_hj_rt_cv.py
# 3  f, mirror: DDA spectrum against library prediction for the top exemplar of step 2.
uv run python panel_f_mirror.py
# 4  i: XIC-integrated fragment intensities of every accepted MPNST precursor from the raw DIA.
#    prep and merge run anywhere; slice runs one part per job on SLURM.
uv run python panel_i_fragment_agreement.py prep
uv run python panel_i_fragment_agreement.py slice --part 0 --n-parts 6   # ... --part 5
uv run python panel_i_fragment_agreement.py merge
# 5  g: sequence coverage from the slices of step 4.
uv run python panel_g_sequence_coverage.py
# 6  f, ppm and XIC: the exemplar's fragments in its DIA run.
uv run python panel_f_dia_evidence.py --cohort panel_f --sequence AESPLKPSW --charge 2 \
  --report /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/diann_search/DIA_results/report.parquet \
  --raw /fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DIA/raw/20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_1_C8.raw
```

| Script | Writes | Panels |
| --- | --- | --- |
| `panel_bcde_calibration.py` | `panel_bcde_calibration.csv` | b–e |
| `panel_hj_rt_cv.py` | `panel_h_rt.csv.gz`, `panel_j_cv.csv.gz`, `panel_f_exemplar_candidates.csv` | h, j |
| `panel_f_mirror.py` | `panel_f_mirror.csv` | f |
| `panel_i_fragment_agreement.py` | `panel_i_fragment_agreement.csv.gz`, `dia_agreement_work/` (not committed) | i |
| `panel_g_sequence_coverage.py` | `panel_g_sequence_coverage.csv.gz` | g |
| `panel_f_dia_evidence.py` | `panel_f_dia_fragments.csv`, `panel_f_dia_xic.csv` | f |

## Caption

**Entrapment shows that the reported FDR is not enough for de novo-extended searches; a
per-peptide PEP filter brings the error rate under control, and the retained novel HLA-I
peptides carry canonical-grade evidence.** **a**, Entrapment appends peptides that cannot be in
the sample alongside the candidates, in equal number, and lets the search engine rank both
without seeing the label. Every entrapment peptide accepted above the FDR threshold is a
provably wrong identification, and since false matches fall on candidates as often as on
entrapment peptides, each caught one stands for one equally wrong candidate; that count over
everything accepted is the estimated FDP (combined estimator of Wen et al., r = 1). **b**,**c**,
Applied to DIA-NN searches of nine two-species panels, with de novo predictions of one species
appended to the search of another and entrapped either by score-matched predictions of a third
species (foreign) or by a paired shuffle of each appended peptide (shuffled), the q-value DIA-NN
reports does not by itself establish control for the appended peptides: at a 1% threshold the
combined estimate is 1.28% for foreign entrapment and 0.89% for shuffled, above and at the
diagonal, and by the criterion of Wen et al. both arms are inconclusive. **d**,**e**, Requiring
in addition a per-peptide PEP of at most 1%, fixed whatever the threshold, is the acceptance
rule of this pipeline for novel peptides. It keeps 88% of the appended discoveries accepted at
1% and holds the estimated FDP at 0.48% (foreign) and 0.12% (shuffled) at every threshold: the
extension is under control, with a margin below the nominal 1%. **f**, What a retained novel
peptide looks like in the data: AESPLKPSW (2+), a non-canonical ORF of FNDC3B in MPNST HLA-I
immunopeptidomes, with its DDA spectrum matching the library prediction, every library fragment
within a few ppm at the DIA apex, and co-eluting fragment traces in the DIA run. **g**–**j**,
The rest of the retained novel peptides in that cohort (23 runs, four cell lines with and
without IFN) look like the canonical ones accepted under the same rule: sequence coverage by
observed fragments has the same median (88%), with fewer novel peptides fully covered (26%
against 35%); observed retention time follows the uncalibrated library prediction equally well
(r = 0.95 against 0.97); DIA-observed and predicted fragment intensities agree equally
(median r 0.82 against 0.80); and quantification across repeat injections is nearly as precise
(median CV 20% against 16%).

## Entrapment method, against Wen et al.

Panels b–e use the estimators of Wen et al. (Nature Methods 22, 1454–1463, 2025) as
implemented in `alphanovo/utils/entrapment.py`: the lower bound (their equation 2), the
combined upper bound (equation 1) and the paired upper bound (equation 4). Where this analysis
departs from that paper, it does so as follows.

**Deliberate**: entrapment peptides are screened for mass-equivalent near-variants of the
target side, and only peptides of at least 9 residues enter, because the application cohorts
are HLA-I.

**Peptide-level counting of a precursor-level tool.** Wen et al. report DIA-NN at the
precursor level, because its q-value is a per-run precursor quantity. This analysis counts one
discovery per appended peptide, since the search space is extended with peptide records. The
direction is conservative: at a 1% threshold the combined estimate is 1.28% per peptide against
1.13% per precursor for foreign entrapment, and 0.89% against 0.75% for shuffled.

**The estimate is conditional on the appended subspace.** The searched database is the
reference proteome plus the appended candidate peptides plus the entrapment peptides. Both
counts are restricted to appended and entrapment discoveries, discoveries whose protein
assignment also contains a reference protein are dropped, and `r` is the entrapment-to-appended
record ratio, which the panels set to 1. The reported quantity is therefore the error rate
among the appended discoveries, not the FDP among all of the tool's discoveries at that
threshold: read globally, `r` would be the entrapment-to-(reference + appended) ratio and the
combined estimate would be far larger. The equal-chance assumption this relies on is the
within-appended one, that a false match is as likely to land on an appended candidate as on its
entrapment counterpart, which the shuffled pairing and the score-matched foreign draw are built
to satisfy. Dropping reference-assigned discoveries and normalising I to L both remove more
from the appended side than from the entrapment side, so both are conservative.

**The paired estimator ranks by PEP.** Equation 4 counts entrapment discoveries against their
paired target by the score that defines the discovery set. DIA-NN's reported q-values tie
heavily on their grid, which would silently collapse the "entrapment outranks its pair" term,
so the ranking uses the best PEP per peptide instead.

**Panels d and e evaluate a filtered output, not the tool's own.** Acceptance there is the
reported q-value at most the plotted threshold *and* PEP at most 1%, fixed at every threshold.
That is this pipeline's acceptance rule, not the one DIA-NN controls, which is also why the
curves are flat above a 0.35% threshold: the accepted set stops growing.

**Averaging.** Every curve is the mean over the nine panels of one entrapment kind, so it is a
mean of ratios across nine different target species rather than repeated draws of one
experiment. Pooling the counts instead gives a lower number at the 1% threshold (foreign 1.06%
against 1.28%, shuffled 0.72% against 0.89%), and single panels range from 0.33% to 2.79%.

**What the panels do and do not license.** By the taxonomy of Wen et al. figure 1b, an upper
bound above y = x is inconclusive, and only a lower bound above y = x shows failure. At a 1%
threshold the foreign arm's combined estimate (1.28%) is above the diagonal with its lower bound
(0.64%) below, so it is inconclusive. The shuffled arm's combined estimate (0.89%) is marginally
below the diagonal at 1% but crosses above it at thresholds under about 0.1%, so it hugs the
line rather than clearing it. Neither arm is therefore presented as showing that the reported
q-value controls the error among appended peptides; that claim is made only for the PEP-filtered
acceptance rule of panels d and e.

**In agreement with the paper**: the target and entrapment labels are hidden from the search,
which sees one FASTA and runs once; shuffled entrapment fixes the C-terminal residue and
rejects any shuffle matching a target or an earlier entrapment, retrying and then dropping the
peptide; foreign entrapment removes peptides matching a target peptide; `r = 1` keeps the
design close to the intended application, and the factor `1 + 1/r = 2` is the whole gap between
the lower-bound and combined curves; each panel is a single run, which is the granularity at
which DIA-NN's precursor q-value is defined.
