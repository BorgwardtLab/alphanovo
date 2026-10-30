# Evaluation methods

The independently configured reference table declares the complete population.
Formatted predictions align by `(dataset, species, input_file, input_entry_id)`;
omitted predictions become abstentions. Duplicate or extra entry predictions and
invalid references stop scoring. Preparation deduplicates exact PSMs within each
dataset/species by acquisition identity and parsed peptide annotations, retaining
the first occurrence. Distinct labels for one spectrum remain separate entries,
each with its own prediction. Scoring never deduplicates or selects references.
Model-specific parsing happens in the baselines repository. Formatted predictions must supply exact producer `pred_masses`; annotation-only predictions are rejected. Benchmark scoring
and model evaluation share `alphanovo.utils.mass_metrics`. Its mass-only
interface accepts paired sequences of residue-mass sequences with equal batch
lengths, including known masses absent from AlphaNovo's vocabulary:

- `mass_match_counts` returns per-spectrum target, predicted and matched residue
  counts, plus target, emitted and matched peptide counts.
- `mass_precision_recall` computes amino-acid and peptide precision/recall.
- `precision_recall_from_counts` reduces summed or weighted counts, including
  TorchMetrics states on their metric device.

The model metric classes convert tokens with `Alphabet.get_residue_masses_batch` before
calling this core. Benchmarks report raw peptide and amino-acid precision/recall
and ordinary precision–recall curves. Recall-at-FDR is not computed or exported.
Training metrics and other scientific FDR workflows retain their existing interfaces.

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
and retains unknown or misplaced tokens as NaN. Empty or framing-only emissions
return empty residue lists; terminal-only emissions return one NaN. Reference
residue masses remain float64 AlphaBase calculations independent of the model
vocabulary.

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

Abstentions remain recall misses. A native AlphaNovo prediction containing
`<unk>` before EOS is discarded in full before special-token stripping or mass
conversion. The formatter retains its source identity, native tokens and score,
marks `discarded_unk`, and reports the discarded count for each affected file.
Its reference remains a recall miss; the prediction contributes neither a
peptide nor residues to precision denominators and receives no partial credit.
Other unresolved annotations remain emitted precision errors; resolved prefixes
can receive partial amino-acid credit before a NaN residue makes subsequent
cumulative masses unresolved. Precision is one when
nothing is emitted. Recall is zero for a nonempty reference denominator with no
matches, and NaN for an empty reference denominator. Native
confidence ranks precision/recall curves without gating raw accuracy. Missing
confidence is distinct from a low native score.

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

HLA accuracy uses the same alignment and match counts on the declared labelled cohort. Full and held-out counts are saved before rendering; held-out selection follows validation against the complete cohort. Motifs and search-recovery panels
also consume independently exported inference-population membership and prepared
binder/core annotations. Motif comparisons describe these conditioned populations.

## Reuse

Reuse native predictions when inference inputs and settings still apply. After
reference or formatting changes, export standardized inputs again, rescore,
recalculate uncertainty and refresh figures. The analysis stage saves scores,
bootstrap products and precision curves under one configured output root.
Rendering reads those saved values and settings; layout-only changes do not
recalculate uncertainty. Paths are explicitly configured and trusted; validation checks benchmark-entry
identity, chemistry, populations and statistical consistency rather than file
authenticity.
