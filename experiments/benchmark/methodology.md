# Evaluation methods

The independently configured reference table declares the complete population
after [PSM selection](preparation.md#psm-selection). Scoring aligns formatted
predictions to these references by `(dataset, species, input_file, input_entry_id)`.
Duplicate or extra entry predictions and invalid references stop scoring.

The baselines repository formats each model's predictions with the residue
masses supplied by that model. Benchmark scoring and model evaluation use the
same mass-matching functions in `alphanovo.utils.mass_metrics`. Benchmarks
report raw peptide and amino-acid precision and recall, plus curves ranked by
native confidence.

## AlphaNovo inference

The benchmark preset uses ten beams per direction, disables mass constraints
during beam search (`model.use_constraints=false`) and uses the precursor
isolation window for matching. The minimum peak intensity is zero. The preset saves candidate
CSVs with reference metrics and prediction annotation disabled. Formatting
decodes the candidates with the checkpoint vocabulary and selects rank 0 from
the twenty candidates returned for each reference PSM.

Decodes are reproducible bit for bit on the same kind of GPU node, but not
across GPU models or node types. Floating-point differences between them can
reorder near-tied beams, which changes some candidates, their beam scores and
their confidence-head probabilities. Compare AlphaNovo decodes only when they
ran on the same kind of GPU node.

## Matching and denominators

Novor alignment requires cumulative mass differences below 0.5 Da and aligned
residue differences below 0.1 Da. A peptide matches when reference and prediction
have equal nonzero residue counts and all residues match. Terminal deltas fold
into the adjacent residue. Mass agreement does not establish exact modification
chemistry or experimental site localization.

Precursor calculations use the float32 token-mass tensor on the input device,
including water and charge contributions; scalar calls use the batch arithmetic.
The tensor derives from the precise `idx_to_mass` mapping. Residue-mass scoring
uses that precise mapping directly, folds terminal shifts into adjacent residues,
and retains misplaced terminal tokens as NaN. Mask tokens are filtered. Empty or
framing-only emissions return empty residue lists. Terminal-only emissions
return one NaN. Reference residue masses remain float64 AlphaBase calculations
independent of the model vocabulary.

All public token-mass methods ignore tokens after the first EOS. Without EOS,
they use every supplied token. A single peptide uses a batch of one for residue
mass conversion.

For N retained reference PSMs, E emitted predictions counted once per retained
PSM, C matched PSMs and A matched residues:

```text
Peptide recall    = C / N
Peptide precision = C / E
AA recall         = A / reference residues
AA precision      = A / predicted residues
```

Missing predictions and explicit abstentions count as recall misses. Predictions
with unresolved residues count toward precision denominators. Resolved prefixes can
receive partial amino-acid credit before a NaN residue makes subsequent
cumulative masses unresolved.
For a nonempty reference population with no emissions, raw precision is one
and recall is zero. Both are undefined for an empty reference population.
Bootstrap samples with no emissions have undefined precision. Predictions
with missing confidence still contribute to raw accuracy.

Figure 2a reports the number of accepted PSMs at ≤5% pseudo-FDR for each model
and benchmark regime. `MassRecallAtFDR.find_recall_at_fdr` ranks nonempty
predictions by decreasing finite native score and evaluates cumulative peptide
mass precision after each complete group of tied scores. It selects the lowest
cutoff with precision of at least 95%. The count includes every prediction at
or above that cutoff, including incorrect predictions and repeated peptides.
If no cutoff qualifies, the count is zero. The error fraction is empirical for
the cohort used to fit the cutoff. Precision intervals hold that cutoff fixed.

## Uncertainty and aggregation

Primary estimates are PSM-weighted. Paired backbone-cluster bootstrap draws
use the same multiplicities for every model. Reference cluster identities use
the original peptide sequence, retaining N/Q before mass-equivalent
canonicalization and collapsing I/L. The configured default is 5,000 replicates,
seed 42 and 95% percentile intervals.

Each PSM belongs to its reference backbone. Two labels on the same acquisition
can therefore receive different bootstrap weights. Unique acquisition spectra
are counted separately from PSM entries. Precision-curve intervals use the
existing species-stratified entry bootstrap, conditional on the prepared entries.

Explicit pooled groups combine PSMs before calculating rates. Macro
summaries average the same declared species or strata for every model and are
separate endpoints. Overlapping PTM strata share backbone draws. A spectrum can
contribute to several strata, so summed stratum populations do not count unique
spectra. Degenerate and unavailable intervals retain their reason; percentile
bounds are not clipped to contain the point estimate.

HLA scoring aligns predictions against the full labelled cohort before
selecting the held-out PSMs. Recovery counts distinct reference backbones with
at least one correct same-spectrum match in the displayed length bins. Motifs
pair reference peptides and top-beam predictions by prepared entry using
allele-specific binder annotations for HLA-I and binding cores for HLA-II.

## Reuse

Reuse native predictions when inference inputs and settings still apply. After
reference or formatting changes, export standardized inputs again, rescore,
recalculate uncertainty and refresh figures. Analysis reads the scored PSMs
and writes bootstrap estimates and precision curves.
Figure 2 uses the saved curves and bootstrap intervals. Its accepted-PSM
counts and the supplementary all-threshold curves use the scored PSMs.
