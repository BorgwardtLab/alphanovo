# Kaleidoscope: personalized-genome proteogenomic mapping

Maps AlphaNovo peptide predictions from any sample type—including HLA immunopeptidomics, plasma, and
tissue proteomics—to exact per-sample genomic origins. It searches unchanged reference sequence,
local REF/ALT combinations, and splice-aware transcripts, then performs one
spectrum-level candidate competition with pool-specific empirical FDR estimators.

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

Flow diagram: [`docs/kaleidoscope_pipeline.html`](../../docs/kaleidoscope_pipeline.html).

## Relationship to Peptide-PRISM

Kaleidoscope is a reimplementation of the Peptide-PRISM workflow, not a wrapper or drop-in CLI
replacement. It retains the scientific core—personalized-genome peptide search, mass-equivalent
matching, local variant-DAG branching, and a CDS-anchored ECDF mixture model—while making candidate
competition, finite-null correction, every search path, and its provenance explicit.

| aspect | Peptide-PRISM workflow | Kaleidoscope |
|---|---|---|
| Execution | GEDI/Java Prism with a prebuilt Ensembl `.oml` genome index and `-var` overlay | Python package reading FASTA, GTF, and Mutect2 VCF inputs directly |
| Search space | Reference genome plus local REF/ALT branches in GEDI's indexed six-frame search | Reference genome plus bounded local REF/ALT branches in six-frame genome and splice-aware transcript searches |
| Variant scope | Small-variant VCF overlay | Sequence-resolved SNVs, MNVs, indels, and delins |
| Genotype model | Every record branches independently to REF and ALT | The same local REF/ALT branching; genotype and phase are intentionally ignored |
| FDR | CDS-anchored ECDF mixture model from `ecdf_fdr.R` | One rank-zero observation per spectrum; conservative CDS-anchored genomic mixture calibration plus separate finite-null-corrected expected-FDR calibration against repeated AIRR null repertoires |
| AIRR | No integrated AIRR track in the tracked workflow | Optional productive IGH/IGK/IGL assignment searched with the genomic peptide patterns and calibrated against composition-preserving shuffled repertoires |
| Outputs | GEDI/Prism search outputs consumed by downstream workflow scripts | Spectrum-level competition results, full Q-free target provenance, spectrum-to-mapping links, candidate/category tables, and raw before/after counts |
| Plotting | Tracked workflow includes downstream figure generation | Mapping and counts only; downstream analysis owns plots |

Both systems preserve the unchanged reference and enumerate nearby REF/ALT combinations independently.
Kaleidoscope bounds each branch to the nucleotide span capable of producing one queried peptide,
then merges identical full peptide realizations with their exact variant and genomic provenance.

## Run

Run one sample:

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --mutect2-vcf /path/to/variants.vcf \
  --variant-preparation /path/to/preparation.json \
  --variant-sample sample-a \
  --ig-airr /path/to/sample/airr.tsv \
  --bag-min-seed 6 \
  --out-dir /path/to/results/sample
```

The predictions CSV must contain the complete rank-zero score population for every spectrum that
could pass the configured length filter. Inference writes a sibling
`<predictions>.complete.json` sidecar that binds the CSV digest and row/spectrum counts; Kaleidoscope
refuses to calibrate a partial, debug-limited, interrupted, or subsequently modified export.


### Fragment-derived bags and search tuning

AlphaNovo inference with `inference.save_speclib=true` adds `sequence_with_bags` and
`fragment_resolved_sequence` to the predictions CSV. During export, every configured
single-substitution mass-equivalent peptide receives its own theoretical b/y ladder. Candidates must
first fit the configured precursor m/z or isolation window after charge and isotope correction. A
cleavage is supported only when its complementary b/y pair matches observed peaks at 20 ppm. One
uniquely best-covered complete ladder selects that realization; ties remain bracketed bags. Modified
residues stay fixed as anchors, and substitutions touching them are not generated.

Kaleidoscope treats those brackets as authoritative. Every source `Sequence` is searched exactly
after I/L canonicalization. Inside bracketed elements of `Pattern`, the shared mass-equivalence table
enumerates every supported exact residue-mass substitution, including single-residue, 1↔2, and 2↔2
equivalences such as I↔L, N↔GG, and Q↔AG, plus residue reordering. Resolved anchors never expand.
Without a `sequence_with_bags` column, `Pattern` equals `Sequence`, so no non-I/L mass alternatives
are searched.

`--bag-min-seed` controls only the additional genome-order search for bracketed patterns. Source
sequences and each spectrum's selected fragment realization remain searchable exactly below the
threshold. Values below 3 are rejected. Use 3 for the broadest supported bag search; the default 6
is the production setting.

When one `Pattern` is associated with multiple de novo sequences, Kaleidoscope searches all of them
and retains scores by `(Pattern, Sequence)`. `provenance.parquet` records both `query_sequence` and
`match_mode`: `resolved_sequence` for the source-sequence path, `bag_resolved` for the
fragment-pattern path, or `both` when both paths establish the same biological row.

When duplicate PSMs share `(Pattern, Sequence)`, exact fragment-realization hits remain scoped to
the spectrum that supplied that realization; seeded bag hits remain compatible with every PSM
carrying the same authoritative pattern.

Each run records the effective threshold and matcher counts in `mapping_summary.csv`.
`run_manifest.json` binds the input file identities, peptide-length bounds, and full search contract.

## Legacy prediction certification

The tracked plasma and MPNST run manifests point to completion-certified copies under
`results/kaleidoscope_certified_predictions/`, never directly to legacy prediction exports. Create
those copies first from the included three-column manifests (`source_csv`, `spectrum_hdf`,
`out_dir`):

```bash
mkdir -p logs
sbatch --array=1-18%4 \
  --export=ALL,MANIFEST=experiments/kaleidoscope/plasma_prediction_certification_manifest.tsv \
  experiments/kaleidoscope/certify_predictions.sbatch
sbatch --array=1-8%4 \
  --export=ALL,MANIFEST=experiments/kaleidoscope/mpnst_prediction_certification_manifest.tsv \
  experiments/kaleidoscope/certify_predictions.sbatch
```

Certification requires one finite rank-zero prediction for every unique spectrum identifier in the
paired HDF. Prediction-only rows are accepted only when their sequence remains unsupported after the
runtime normalization used for search (trim, uppercase, and `L` to `I`) and the same supported-residue
check; lowercase or whitespace-padded supported peptides therefore fail certification as searchable.
Accepted unsupported rows remain in the completeness-bound score export, are excluded from every
search, and are reported as `unsupported_sequence_psms`.

The source `_predictions.csv` and `.hdf` names must normalize to the same acquisition stem.
Source/output aliases and output directories containing either source fail before any write.
Certification reads and hashes each source from one stable snapshot, stages the CSV, completion
sidecar, and versioned audit together in a fresh sibling directory, then atomically publishes one
managed directory generation. Audit paths always name the stable public output, never staging.


## Small-variant input contract

Kaleidoscope maps sequence-resolved SNVs, MNVs, insertions, deletions, and delins. A variant-enabled
run requires both the published `variants.vcf` and its `preparation.json` marker; raw or normalized
VCFs without that completion marker are rejected. Omitting all three variant manifest fields selects
reference-only mapping.

Prepare variants with a five-column TSV:

```text
variant_sample	somatic_vcf	germline_candidate_vcf	output_vcf	summary_json
s01	/path/to/s01.somatic.vcf	-	results/kaleidoscope_variant_preparations/s01/variants.vcf	results/kaleidoscope_variant_preparations/s01/preparation.json
```

Then submit one task per data row:

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/variant_preparation.tsv,REF_FASTA=/path/to/reference.fasta \
  experiments/kaleidoscope/prepare_combined_vcfs.sbatch
```

Preparation validates sample identity, terminal file completeness, reference alleles, literal `PASS`
status, normalization, literal ALT alleles, and source-content stability. Records on contigs absent
from the selected reference are counted and excluded; a REF mismatch on a represented contig fails
the generation. Optional tumor-only germline-like calls are retained only under the versioned depth,
allele-balance, strand, mapping-quality, read-position, and tandem-repeat contract; they are labeled
`germline_candidate`, not confirmed germline. The output VCF and audit JSON are published as one
generation, and the marker binds every source and output by SHA-256 and size. Genotypes and phase are
not used during mapping: every nearby record branches independently to REF and ALT. The tracked
plasma preparation manifest uses the complete upstream Mutect2 files, not the incomplete legacy
Prism-normalization artifacts.

## Cohort execution

The run manifest has seven tab-separated columns in this exact order: `sample`, `predictions`,
`mutect2_vcf`, `ig_airr`, `donor`, `variant_preparation`, and `variant_sample`. Variant-enabled rows
must point `mutect2_vcf` at the prepared public VCF, identify its public marker, and supply the exact
variant-source sample identity. Use `-` for all three variant fields on a reference-only row and for
an omitted AIRR track.

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/kaleidoscope/run.sbatch
```

The tracked plasma and MPNST run manifests are paired with corresponding
`*_prediction_certification_manifest.tsv` and `*_variant_preparation_manifest.tsv` files. Run both
preflight stages before mapping; a missing or mismatched marker fails closed.

## Recalibrate completed searches

Completed generations that already contain all 1,000 fixed AIRR-null replicates can adopt the current
sparse-null estimator without rerunning reference, variant, transcript, or AIRR searches:

```bash
uv run kaleidoscope recalibrate --out-dir results/kaleidoscope/Ind1
```

The command verifies every bound artifact, recalculates genomic and AIRR statistical fields from the
stored raw PSM and null scores, rebuilds acceptance-dependent summaries, and atomically publishes a
new generation. It fails rather than infer missing evidence when an older generation did not run the
complete fixed null.


## Per-sample outputs

| file | contents |
|---|---|
| `airr_null_scores.parquet` | every spectrum match from every searched AIRR null replicate, keyed by replicate and spectrum; an empty table is valid evidence of zero accidental matches when a complete fixed null was searched |
| `psm_results.parquet` | authoritative one-row-per-rank-zero-spectrum statistical result: raw source score, composite candidate-set identity, target/decoy/collision state, calibration pool and validity, PSM Q-value, acceptance, preferred reporting origin, compatible origin set, and mapping multiplicities |
| `psm_mappings.parquet` | links each spectrum candidate set to every compatible target `mapping_id`; these rows carry no Q-value because a mapping is not an independent FDR observation |
| `provenance.parquet` | complete Q-free target mapping table, one row per distinct pattern × query sequence × realization × locus. Stable `mapping_id` and `physical_locus_id` distinguish evidence representations from biological coordinates; `segments` stores exact 0-based half-open intervals, including splice junctions and zero-width insertion events |
| `peptide_candidates.csv` | descriptive peptide-level handoff: spectrum count, maximum raw score, mapped/accepted flags, preferred and compatible origins, precursor/fragment origin evidence, and ambiguity flags. Statistical confidence remains exclusively spectrum-level and is not copied here |
| `mapping_summary.csv` | input, rank-zero, mapped, collision, calibration-valid, and accepted PSM counts; target-mapping and spectrum-link counts; applied `q_cutoff`; bag-search diagnostics; and AIRR null source, eligibility, fixed-replicate, per-length target/match, tested-length, and zero-match diagnostics |
| `run_manifest.json` | cryptographic input identities, peptide-length bounds, exact source/bracket search semantics, genomic and AIRR null policies, effective `bag_min_seed`, matcher/null summary counts, and SHA-256/size identities for every published artifact |
| `category_summary.csv` | accepted spectrum-to-mapping rows per category × `variant_supported` |
| `category_split.csv` | accepted spectra and peptides per preferred category, including `variant_compatible` (at least one selected-origin realization needs a called variant) and `variant_dependent` (every selected-origin realization needs one) counts |


Each run is written to an immutable generation directory and exposed through one atomically replaced
`--out-dir` symlink only after every file and `run_manifest.json` are complete. Supported cohort
readers hold a shared lease on one generation, so concurrent publication cannot mix or delete files
beneath an active read.

## Cohort origin attribution

`cohort_attribution.py` reads each sample's authoritative accepted rows from
`psm_results.parquet` and writes cohort-level tables without reconstructing acceptance from
locus-level provenance:
```bash
# Plasma: includes reference-only Ind4.
uv run python experiments/kaleidoscope/cohort_attribution.py \
  --results-root /path/to/current_kaleidoscope_results \
  --manifest experiments/kaleidoscope/plasma_wgs_airr_manifest.tsv \
  --out-dir results/kaleidoscope_paired_attribution

# MPNST: includes reference-only D1 and D2.
uv run python experiments/kaleidoscope/cohort_attribution.py \
  --results-root /path/to/current_kaleidoscope_results \
  --manifest experiments/kaleidoscope/mpnst_manifest.tsv \
  --out-dir results/kaleidoscope_mpnst_attribution
```

The results root must come from the current CLI contract. Runs lacking bound source inputs or current
search semantics must be rerun before cohort attribution.

Attribution validates every manifest input against its completed run and requires identical
reference, annotation, peptide-length, bag-search, Q-threshold, and statistical-control contracts.
For AIRR targets, attribution also recomputes every calibration diagnostic, PEP, Q-value, and
acceptance decision from the bound raw PSM scores and `airr_null_scores.parquet`; stale or otherwise
non-reproducible statistical fields fail closed.
Small-variant assay availability is sample-specific, so variant-enabled and reference-only runs may
be analyzed together. AIRR attribution still requires complete AIRR coverage and an explicit
`donor` manifest column; technical samples from one donor may share a donor ID.

`sample_origin_status.csv` contains accepted-spectrum counts by sample, preferred origin, and
evidence status. Non-IG records from a reference-only run are always
`Genomic variant status unavailable`; absence of a variant assay is never evidence of reference
compatibility. For variant-assayed runs, genomic statuses describe only the selected-origin
realization set: `Genomic reference-compatible` when none requires a called variant,
`Genomic mixed reference/variant` when only some require one, and
`Genomic variant-dependent (unphased)` when all require one. These labels are not cross-donor
genomic privacy claims: Kaleidoscope does not test one donor's peptide against every other donor's
genome, and the variant search intentionally ignores genotype and phase.

IG status is cohort-relative and repertoire-based. Every accepted IG peptide is searched against
every bound donor AIRR repertoire, including donors whose run is reference-only for small variants.
Repertoire presence is not inferred only from MS detections. A compatible realization in exactly
one distinct donor repertoire is `IG repertoire-unique`; occurrence in at least two is
`IG repertoire-shared`.
`ig_peptide_prevalence.csv` reports assayed-donor prevalence, distinct MS-detected donors, and
whether an accepted source mapping spans the annotated AIRR junction.
`attribution_manifest.json` records bound inputs, per-sample small-variant assay availability,
contracts, included samples, definitions, totals, and SHA-256/size identities for both cohort
tables. The tracked plasma and MPNST input manifests are `plasma_wgs_airr_manifest.tsv` and
`mpnst_manifest.tsv`, respectively. Plasma Ind4 and MPNST D1/D2 are reference-only for small
variants and remain included; Ind4's bound AIRR repertoire contributes to the plasma prevalence
denominator and scan.

## Raw counts before and after FDR

Kaleidoscope emits mapping data and counts only; plotting belongs in downstream analysis code.
`psm_results.parquet` is the authoritative statistical table. It contains exactly one row for every
rank-zero spectrum with a supported peptide sequence inside the configured length bounds and is the
only output carrying PSM Q-values and acceptance.
`provenance.parquet` remains the complete target-location table and is intentionally Q-free.

`mapping_summary.csv` reports the raw counts used to compare stages:

- input, rank-zero, unsupported-sequence, and length-valid prediction rows;
- mapped, target, decoy, collision, and unmapped spectrum competitions;
- calibration-valid and accepted PSMs and unique peptides;
- distinct target mappings, physical loci, and spectrum-to-mapping links.

Counts are per sample. The `q_cutoff` is recorded with the statistical-control rows, while
`run_manifest.json` records the full score, competition, calibration-pool, and acceptance contract.

## Allele paths and coordinates

Kaleidoscope searches unchanged reference sequence plus every locally reachable REF/ALT combination.
Variants branch only within the nucleotide span capable of producing one queried peptide; this
retains mixed paths such as REF/ALT and ALT/REF without constructing exponential whole-genome
haplotypes. `allele_path=alternate` means the matched codons overlap at least one called variant.
Unchanged local branches deduplicate with the full reference path.

`segments` is the authoritative locus representation: a compact JSON list of
`{"chrom": ..., "start": ..., "end": ...}` intervals using 0-based, half-open coordinates. Spliced
hits retain one segment per exon; inserted small-variant sequence is represented by a zero-width
interval at its reference event position. The scalar `chrom`, `start`, and `end` columns are a
bounding summary for simple consumers and must not be interpreted as one contiguous interval when
`segments` has multiple entries.

## FDR / decoy model

Genomic decoys reverse (not reverse-complement) each complete reference path and each bounded local
small-variant path. Windowed workers search consistent slices of the full reference decoy, so
results do not depend on window size. Spliced transcript targets have separate reversed-transcript
decoys. AIRR calibration does not use one deterministic reverse. It first canonicalizes I/L and
deduplicates matcher-identical source sequences, then each null replicate emits one unique,
target-disjoint permutation per canonical source while preserving sequence length and canonical
residue composition. When a peptide length is testable, the run fails loudly if any composition
class cannot supply an equal-cardinality target-disjoint null set.

Only the retained rank-zero AlphaNovo prediction for a spectrum enters calibration. Its finite source
score is used unchanged, including negative values. All compatible mass/bag realizations form one
candidate set: the spectrum contributes one target, decoy, collision, or unmapped observation, never
one observation per realization or locus. Target/decoy collisions are retained diagnostically and
rejected.

Pool routing follows biological precedence while preserving every compatible origin in provenance:
a CDS-compatible target uses genomic calibration; otherwise an AIRR-compatible target uses AIRR
calibration, including AIRR + dark-genome candidates. CDS + AIRR therefore uses the genomic null.
Any target with a compatible decoy is a no-call.

The genomic pool uses the CDS-anchored ECDF mixture estimator independently at each peptide length.
It requires at least 100 targets and 100 genomic decoys and never borrows a neighboring length.
The AIRR pool compares target score tails with spectrum matches from exactly 1,000 independent
shuffled repertoires whenever the sample has at least one AIRR target. Every target-containing
peptide length is calibrated independently, including lengths with only one target or zero observed
null matches. Replicates with zero matches remain in the denominator.

At each target-score threshold, AIRR expected false discoveries are
`(pooled null tail matches + 1) / 1,000`; division by the number of target discoveries and a
cumulative minimum over thresholds yields the Q-value. The finite-null correction means a zero-match
length supplies strong but never perfect evidence: one discovery with zero null matches has
`Q=0.001`, while 100 discoveries have `Q=0.00001`. Target/null AUC and rank-test values remain
diagnostics rather than acceptance gates.

Both estimators produce strictly positive Q-values. Non-identifiable genomic fits, missing or
incomplete fixed AIRR nulls, and collisions produce `Q=NA`, `calibration_valid=false`, and no
accepted calls; malformed or non-finite inputs fail the run. Acceptance is `Q <= q_cutoff`; there is
no second post-calibration score gate.

**`min_len` defaults to 8** for prediction filtering; translation and window overlap cover the
shortest and longest realizations allowed by the authoritative patterns. I/L is canonicalized
globally. All generated exact mass-equivalent substitutions apply only within bracketed bags.

## Optional AIRR assignment

Pass a sample AIRR repertoire directly to the normal run:

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --mutect2-vcf /path/to/variants.vcf \
  --variant-preparation /path/to/preparation.json \
  --variant-sample sample-a \
  --ig-airr /path/to/sample/airr.tsv \
  --ig-min-len 9 \
  --out-dir /path/to/results/sample
```

Kaleidoscope searches selected productive IGH/IGK/IGL `sequence_alignment_aa` records with the same
source-exact and bracket-authoritative matcher used for genomic sequences. AIRR targets enter a
separate spectrum-level calibration pool backed by the repeated composition-preserving null
described above; AIRR null matches are never pooled with genomic decoys. `--ig-min-len` defaults to
9, selects source predictions at that threshold, and filters target and shuffled-null hits by
realized sequence length after search, including length-changing bag realizations. No control
individuals or target-specific-clone model is used.

For mixed-origin candidates, CDS takes precedence over AIRR, and AIRR takes precedence over dark
genomic annotations. Every compatible origin remains in provenance and mapping links even when it
does not determine the calibration pool. Without `--ig-airr`, the AIRR track is absent and
assignment reduces to `CDS → dark category`.

The AIRR TSV contract requires `productive`, `sequence_alignment_aa`, `locus`, `v_call`, `j_call`,
one of `sequence_id`/`rearrangement_id`, and one of `junction_aa`/`cdr3_aa`. Version 2 selection gives
each excluded row exactly one counter. Unproductive, non-IG, empty/stop-containing,
annotation-incomplete, or junction-inconsistent rows are excluded first; an otherwise eligible row
whose available ID values are all blank increments `excluded_missing_record_id`. Counts and the
retained-record total are written to `mapping_summary.csv` and `run_manifest.json`. Retained records
must have non-empty V/J calls, a junction annotation that occurs exactly once in the aligned
amino-acid sequence, and a unique non-empty record ID.

The resolved AIRR path is opened once, hashed before parsing, and rehashed from the same descriptor
afterward. A device, inode, size, modification-time, or digest change fails the input, as does a
missing terminal newline, malformed field count, duplicate non-empty retained record ID, or
inconsistent V/J locus. These fields define a stable biological rearrangement locus; record labels
remain source provenance rather than locus identity.
