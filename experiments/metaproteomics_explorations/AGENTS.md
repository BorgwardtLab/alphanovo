# Figure 5 metaproteome workflow

`README.md` introduces the analysis and its commands. This file records the rules the code
implements, so changes keep the manuscript numbers reproducible.

## Configuration and stage records

`metaproteome.yaml` holds input paths, the prediction selection (`selection`), the held-out folds
(`folds`), the discovery filters (`discovery`), the supplementary spectrum example
(`validation.example`) and compute limits. FragPipe search settings
come from `config/dda_search.yaml`, which the search stage composes on top of FragPipe's
`Default.workflow`. Configured paths and stage outputs are trusted: stages whose outputs later
stages locate write a `COMPLETE.json` with those paths, and stage order is enforced
by the `afterok` chain that `submit` queues through `submit_stages`, not by re-reading or re-validating
earlier outputs. Stage outputs are written once. The shared Figure 5 data folder holds
`source_inputs/`, the reference-only searches in `searches/` and the run at the Figure 5 predicted
error in `predicted_error_0.05/` (`paths.output_dir`), which links those searches through `reference_searches`.
Before rerunning a stage, move its previous outputs into `archive/<date>_<label>/`.

## Candidates

Predictions come from run 1009357 with its confidence head. The score cutoff comes from the
calibrated score, the confidence head's probability that a prediction is right (user, 2026-12-03,
replacing the pseudo-FDR cutoff of 2026-11-10 and the fixed cutoff of 2026-12-02). For each
acquisition separately, `alphanovo.cli.candidate_selection` accepts the top predictions from the
highest calibrated score down while their mean predicted error, 1 − calibrated score, stays at or
below `selection.predicted_error`; Figure 5 uses 0.05 (user, 2026-12-03). Predictions outside their
isolation window are not removed separately (user, 2026-12-03). Selection reads no reference-search
matches, so an accepted prediction that disagrees with the reference-only search of its spectrum is
kept (user, 2026-12-03). Because cutoffs are per acquisition, every discovery set is the union of its
acquisitions and no held-out injection informs a cutoff used to build the candidates it tests. Only
the top prediction of each spectrum is considered.

An accepted prediction is eligible with length ≥ `selection.min_length` and at least
`selection.min_resolved` residues outside ambiguity bags. Repeated predictions stay separate when
checking whether a candidate has any reference explanation. Confidence is cut in this one place; the
discovery filter applies no score threshold of its own.

Discovery uses the shared `extend_fasta` filter: exact I/L-equivalent substrings, ambiguity bags
with resolved ends, and mass-equivalent alternatives with up to two substitutions, including
D→N/E→Q reversions, carbamidomethyl read as a glycine at the N-terminus or beside K or H, and
alternatives involving carbamidomethylated cysteine. An N-terminal pyroglutamate prediction also
matches the reference spelled with the other residue that forms it. A matching prediction counts
as reference only when one of its predicted modification forms can be placed on the reference
spelling it matches (user, 2026-12-03, PR #358). A candidate is excluded when any of its
predictions counts as reference under these rules.

## Searches and counting

AN− searches `references.microbial`, `references.human` and `references.contaminant`; AN+ also
searches the retained candidates. MSFragger digests reference proteins and appended candidates
with the same rule, so a candidate with internal cleavage sites is searched as its pieces. The
pooled AN+ search also contains the shuffled entrapment controls; the held-out and all-12
searches do not (user, 2026-12-03).

- A PSM is credited to AlphaNovo only when every target protein it maps to is an appended entry;
  otherwise it is credited to the reference. Decoy-only rows are excluded, not credited. Peptides
  MSFragger digests from appended entries keep this credit; they are not screened against the
  references again.
- In the pooled AN+ search, a PSM without a reference protein is an entrapment hit when every
  target protein is a control (`a|entrap_`), and shared when it maps to both a candidate and a
  control. Credit is resolved per I/L-normalized peptide: a peptide whose non-reference rows name
  both candidates and controls is shared. Shared hits count for neither side, and entrapment and
  shared hits leave every Figure 5 count: yields, taxonomy, composition and catalogue omissions
  (user, 2026-12-03).
- Each scan counts once: when a scan is accepted at several charges, the row with the higher
  reported `Probability` is kept (the earlier report row on ties). Credit is assigned after this
  choice, so a scan won by a control is not handed to a weaker candidate row.
- An I/L-normalized peptide of the expanded pooled search counts as reference when any of its
  accepted PSMs is credited to the reference, and as AlphaNovo only when none is. The pooled
  cohort, taxonomy, species and food counts and the catalogue-omission population follow this
  reference precedence.
- Accepted target PSMs require reported `Probability >= 0.99`; FragPipe writes it as one minus the
  Percolator PEP. Peptide-report membership also requires a qualifying PSM.
- Peptides are counted as unique peptides, distinct sequences after I/L normalization
  (`peptides` in the tables), with no further merging of mass-equivalent sequences (user,
  2026-11-11). A unique peptide is AlphaNovo-only when none of its rows is credited to the
  reference in the search being counted.
- Unique peptides and PSMs are reported separately.

## Held-out recovery

Each fold searches its four held-out technical injections with candidates from the other eight,
and again with candidates from all twelve. Yield is the number of AlphaNovo-only unique peptides
with eight-injection candidates divided by the number with twelve-injection candidates. Candidate
recovery counts every discovery candidate in the denominator; a candidate is recovered when an
accepted PSM of the expanded held-out search carries its I/L-normalized sequence or one
mass-equivalent replacement of it, and only candidates the digestion keeps whole can be
recovered. Technical injections are not biological replicates.

Reference reproducibility uses the accepted PSMs of the single pooled reference-only search
(`pooled_standard`). For each fold, split those PSMs by run and count distinct I/L-normalized
peptides in the held-out injections and in the discovery injections. Divide the number present
in both sets by the number present in the held-out set.

## Taxonomy and catalogue omissions

Taxonomy maps each I/L-normalized peptide accepted in the expanded pooled search. Its queries are
the peptide, its alternatives with one mass-equivalent replacement, its carbamidomethylated-cysteine
alternatives and the residue bags of its fragment-annotated PSMs; these are matched against
UniRef100, UHGP-90, the human proteome and cRAP. Taxonomy and held-out recovery use
one mass-equivalent replacement; discovery uses two (`discovery.mass_equiv_max_substitutions`).
The lowest common ancestor covers every UniRef100 cluster TaxID the queries hit, after following
`merged.dmp`. A peptide with a bag too short to search, or with a deleted or unplaceable TaxID,
keeps an `incomplete_*` status and no taxon, and is counted in the supplementary mapping summary. Genus composition counts accepted AN+ PSMs
with named-genus assignments, divided by each acquisition's total of such PSMs. A catalogue
omission is a peptide that occurs in UHGP-100, is absent from every searched reference, and whose
UHGP-90 representative lacks it. Absence from the searched references is read from the taxonomy
stage's exact-sequence scan of UHGP-90, the human proteome and cRAP, so validation runs after taxonomy. The supplementary example spectrum is annotated with alphabase
b/y fragments at the expanded search's fragment tolerance.

## Outputs

Under `paths.output_dir`: `search_inputs/` and `searches/`, `inputs/` (per-acquisition cutoffs under
`candidate_selection/`, eligible predictions, cohort and folds), `sequence_preparation/` (discovery
filtering), `reporting/summary/` (search yields and `entrapment.json`),
`taxonomy/`, `validation/{reinjection,pooled}/` (recovery and catalogue omissions) and
`artwork/{main,supplement,taxonomy_wheel}/`. Temporary files go under `scratch_root`.

## Shuffled entrapment

Entrapment is measured in the pooled AN+ search itself, not in a separate search (user,
2026-12-03). The prepare stage pairs the pooled candidates, including partially resolved
backbones, with shuffled controls and writes them into the pooled AN+ database. Candidates
without a control stay in the search unpaired, outside the entrapment panel. The report stage
counts complete candidate/control sequences of 9–30 residues; digestion products do not enter the
entrapment estimates. Estimates come from the search's own Philosopher reports at 1% FDR, with and
without the `Probability >= 0.99` cutoff; there is no FDR sweep and no calibration plot (user,
2026-12-03). Every paired candidate counted at the cutoff must also be an AlphaNovo-only peptide
of the pooled AN+ peptide report; the report stage fails otherwise.

Every shuffled control must be incompatible with its parent's ambiguity pattern
and every other proposed sequence and ambiguity pattern, across all scores and
beams of all input predictions. Do not restrict this exclusion to eligible or
retained candidates. Patterns without a searchable anchor must still be checked.

Use one shuffle routine for every figure: `build_shuffled_pairs` in
`alphanovo/entrapment/panels.py`, with the draws that produced the Figure 3
controls. It draws one random shuffle per candidate per pass and gives up on a
candidate after 20 rejected shuffles, recording it under
`dropped_unshufflable_targets`. Do not add extra retries, exhaustive
enumeration or named exclusion lists for one experiment (user, 2026-11-10).
An unpaired candidate's sequences and bags still exclude matching controls.

Interleave each candidate and shuffled entrapment in the FASTA. In the search
database, order each appended group as candidate, entrapment, candidate's reversed
search decoy, entrapment's reversed search decoy, omitting only the decoys excluded
by the shared decoy builder. Preserve the reference entries and their decoys.
