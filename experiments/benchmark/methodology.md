# Evaluation methods

The independently configured reference table declares the complete population.
Formatted predictions align by spectrum identity; omitted predictions become
abstentions. Duplicate or extra identities and invalid references stop scoring.
Model-specific parsing happens in the baselines repository. Scoring uses reference
residue masses and the existing `mass_aa_match_count` and `mass_peptide_match`
functions in `alphanovo.utils.metrics`.

## Matching and denominators

Novor alignment requires cumulative mass differences below 0.5 Da and aligned
residue differences below 0.1 Da. A peptide matches when reference and prediction
have equal nonzero residue counts and all residues match. Terminal deltas fold
into the adjacent residue. Mass agreement does not establish exact modification
chemistry or experimental site localization.

Total-mass interfaces return a peptide's precursor m/z, including water and
charge contributions; scalar calls use the batch arithmetic. Residue-mass
interfaces return one value per residue for alignment, folding terminal shifts
into adjacent residues and retaining unresolved positions as NaN.

For N labelled spectra, E emitted predictions, C matched peptide-spectrum
matches and A matched residues:

```text
Peptide recall    = C / N
Peptide precision = C / E
AA recall         = A / reference residues
AA precision      = A / predicted residues
```

Abstentions remain recall misses. Invalid emitted residues remain precision
errors; resolved residues can still receive partial amino-acid credit. A
nonempty cohort with no emissions has precision one and recall zero. Native
confidence ranks precision/recall curves without gating raw accuracy. Missing
confidence is distinct from a low native score.

## Uncertainty and aggregation

Primary estimates are spectrum-weighted. Paired backbone-cluster bootstrap draws
use the same multiplicities for every model. Reference cluster identities use
the original peptide sequence, retaining N/Q before mass-equivalent
canonicalization and collapsing I/L. The configured default is 5,000 replicates,
seed 42 and 95% percentile intervals.

Explicit pooled groups combine spectra before calculating rates. Macro
summaries average the same declared species or strata for every model and are
separate endpoints. Overlapping PTM strata share backbone draws. A spectrum can
contribute to several strata, so summed stratum populations do not count unique
spectra. Degenerate and unavailable intervals retain their reason; percentile
bounds are not clipped to contain the point estimate.

HLA accuracy uses the declared labelled cohort. Motifs and search-recovery panels
also consume independently exported inference-population membership and prepared
binder/core annotations. Motif comparisons describe these conditioned populations.

## Reuse

Reuse native predictions when inference inputs and settings still apply. After
reference or formatting changes, export standardized inputs again, rescore,
recalculate uncertainty and refresh figures. The analysis stage saves scores,
bootstrap products and precision curves under one configured output root.
Rendering reads those saved values and settings; layout-only changes do not
recalculate uncertainty. Paths are explicitly configured and trusted; validation checks spectrum
identity, chemistry, populations and statistical consistency rather than file
authenticity.
