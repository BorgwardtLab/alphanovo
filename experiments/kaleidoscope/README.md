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

## Co-author audit orientation

This README is the audit handoff for the current Kaleidoscope implementation. The primary
statistical object is a **spectrum-level target/decoy competition**, not a genomic locus, peptide,
or search realization. The AIRR branch uses the sparse expected-FDR estimator defined formally
below. The genomic branch uses a separate uncertainty-gated ECDF mixture estimator. Neither pool
borrows evidence from the other.

For an efficient audit, read in this order:

1. the terminology and pipeline summary in this section;
2. [FDR / decoy model](#fdr--decoy-model), especially the formal AIRR equations and assumptions;
3. [Per-sample outputs](#per-sample-outputs) for the persisted evidence;
4. the implementation and test files in the map below;
5. the read-only recomputation recipe under the FDR section.

### Authoritative locations on the current Hyde system

Define the repository root once:

```bash
export REPO=/fs/gpfs41/lv11/fileset01/pool/pool-hartout/Documents/Git/alphanovo/worktrees/feat/custom_prism
cd "$REPO"
```

The paths below describe the current 18-donor plasma run. `$REPO` paths are local working artifacts
and are intentionally not versioned unless they are source, configuration, or small fixtures.
`run_manifest.json` is authoritative if a public symlink is republished or an upstream path moves.

| object | current location |
|---|---|
| Repository worktree | `$REPO` |
| Python package | `$REPO/kaleidoscope/` |
| CLI registration | `$REPO/pyproject.toml` (`kaleidoscope = kaleidoscope.cli:main`) |
| Pipeline documentation | `$REPO/experiments/kaleidoscope/README.md` |
| Interactive flow diagram | `$REPO/docs/kaleidoscope_pipeline.html` |
| Plasma run manifest | `$REPO/experiments/kaleidoscope/plasma_wgs_airr_manifest.tsv` |
| Reference FASTA | `/fs/gpfs41/lv11/fileset01/pool/pool-hartout/alphanovo/tools/genome/homo_sapiens.110.fasta` |
| Ensembl GTF | `/fs/gpfs41/lv11/fileset01/pool/pool-hartout/alphanovo/tools/genome/homo_sapiens.110.gtf` |
| Certified prediction roots | `$REPO/results/kaleidoscope_certified_predictions/plasma/Ind1` through `Ind18` |
| Raw spectrum HDF root | `/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Kathrin/Projects/09_Alphanovo/20260302_Lab_cohort/02_raw_data/DDA/hdf/` |
| Prepared variant roots | `$REPO/results/kaleidoscope_variant_preparations/s01` through `s18`; `s04` is intentionally absent |
| Upstream tumor-only Mutect2 root | `/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/MaxZ/WGS/WGS_cohort/` |
| AIRR repertoire root, physical path | `/fs/gpfs41/lv12/fileset02/pool/pool-mann-projects/Johannes/Plasma_BCR/P1045_BCR_TCR/igblast/` |
| AIRR repertoire root, manifest alias | `/fs/pool/pool-mann-projects/Johannes/Plasma_BCR/P1045_BCR_TCR/igblast/` |
| Public per-donor results | `$REPO/results/kaleidoscope/Ind1` through `Ind18` |
| Public cohort attribution | `$REPO/results/kaleidoscope_paired_attribution` |
| Focused tests | `$REPO/tests/kaleidoscope/` |
| Local scheduler logs | `$REPO/logs/` |

Each public result is a symlink to an immutable sibling generation. Resolve the exact generation
used in an audit rather than copying a UUID from this document:

```bash
readlink -f "$REPO/results/kaleidoscope/Ind1"
readlink -f "$REPO/results/kaleidoscope_paired_attribution"
```

For example, the current Ind1 `run_manifest.json` binds a 48,115-spectrum certified prediction
table, the FASTA and GTF above, prepared `s01` variants, and
`.../igblast/sample_S01/airr.tsv` by path, byte size, modification time, and SHA-256. The tracked
plasma manifest records all 18 sample-specific paths; Ind4 is reference-only for small variants but
still has an AIRR assay.

### Implementation map

| concern | implementation | primary tests |
|---|---|---|
| CLI, input certification, fixed-null execution, manifests, atomic publication, and no-search recalibration | `kaleidoscope/cli.py` | `tests/kaleidoscope/test_cli.py` |
| One-row-per-spectrum candidate competition and pool routing | `kaleidoscope/competition.py` | `tests/kaleidoscope/test_competition.py` |
| Genomic ECDF mixture and AIRR repeated-null estimators | `kaleidoscope/fdr.py` | `tests/kaleidoscope/test_fdr.py` |
| AIRR row selection, target search, and composition-preserving null repertoires | `kaleidoscope/ig.py` | `tests/kaleidoscope/test_ig.py` |
| Genomic/transcript search and deterministic worker merge | `kaleidoscope/search.py`, `kaleidoscope/parallel.py` | `tests/kaleidoscope/test_search.py`, `tests/kaleidoscope/test_parallel.py` |
| Local REF/ALT path enumeration | `kaleidoscope/variant_paths.py`, `kaleidoscope/variants.py` | `tests/kaleidoscope/test_variant_paths.py`, `tests/kaleidoscope/test_variants.py` |
| Coordinate and locus provenance | `kaleidoscope/coordinate_map.py`, `kaleidoscope/annotate.py`, `kaleidoscope/deliverables.py` | `tests/kaleidoscope/test_coordinate_map.py`, `tests/kaleidoscope/test_annotate.py`, `tests/kaleidoscope/test_deliverables.py` |
| I/L normalization and general 1↔2 and 2↔2 residue-mass equivalences | `alphanovo/utils/mass_equivalent.py`, `alphanovo/utils/anchor_bag_matcher.py` | `tests/unit/test_mass_equivalent.py`, `tests/test_anchor_bag_matcher.py` |
| Cross-donor repertoire attribution and independent statistical recomputation | `experiments/kaleidoscope/cohort_attribution.py` | `tests/kaleidoscope/test_cohort_attribution.py` |
| Cohort launch and input manifests | `experiments/kaleidoscope/run.sbatch`, `experiments/kaleidoscope/*.tsv` | manifest and CLI contract tests above |

Stable function names are better audit anchors than line numbers:

- `build_competition_table` and `calibrate_competition_table` in `competition.py`;
- `ecdf_fdr` and `empirical_replicate_fdr` in `fdr.py`;
- `build_airr_null_plan` and `airr_null_sequences` in `ig.py`;
- `_build_airr_null_scores`, `run_pipeline`, and `recalibrate_generation` in `cli.py`;
- `_validate_airr_null_scores` and `load_accepted_origin_records` in
  `cohort_attribution.py`.

### Terminology and statistical objects

| term | exact meaning here |
|---|---|
| **Spectrum** | One acquired tandem mass spectrum. `spec_idx` is its stable integer identifier within one prediction export. |
| **PSM** | Peptide-spectrum match. Kaleidoscope uses one rank-zero AlphaNovo prediction per eligible `spec_idx`; it does not turn every locus or realization into another PSM. |
| **Rank zero** | The top retained AlphaNovo beam for a spectrum. The complete rank-zero population is certified before calibration. |
| **Raw score** | AlphaNovo's finite `score`, copied to `Score` and `fdr_score` without clipping or a post-Q score threshold. It is a ranking score, not assumed to be a calibrated probability. |
| **`Sequence`** | The rank-zero de novo peptide after trimming, uppercasing, and I/L canonicalization. |
| **`FragmentSequence`** | The spectrum-selected exact realization inferred from complementary fragment evidence; it defaults to `Sequence` when absent. |
| **`Pattern`** | The authoritative sequence-with-bags representation. Brackets denote residues whose multiset is supported but whose order or mass-equivalent realization is unresolved. |
| **Bag** | One bracketed unresolved element in `Pattern`, for example `[IPT]`. A bag is not an independent statistical observation. |
| **I/L canonicalization** | Leucine is represented as isoleucine because ordinary MS/MS does not distinguish their equal residue masses. |
| **Mass-equivalent substitution** | A 1↔2 or 2↔2 residue-fragment replacement differing by less than 0.02 Da, generated from standard amino-acid masses. The run permits at most one such substitution across a full peptide and only inside authoritative bags. |
| **Realization** | One exact peptide string supported by a source-sequence, selected-fragment, or bag-order search path. Multiple realizations may belong to one spectrum's composite candidate set. |
| **Target** | A compatible realization found in a forward genomic, transcript, variant, or AIRR search space. |
| **Decoy** | A compatible realization found in a null search space: reversed genomic/transcript sequence for the genomic pool, or a shuffled target-disjoint repertoire for the AIRR pool. |
| **Candidate set** | Every compatible target and decoy realization for one spectrum. Its stable hash is `candidate_set_id`. |
| **Competition state** | Exactly one of `unmapped`, `target`, `decoy`, `target_decoy_collision`, or `cross_pool_decoy` for each `spec_idx`. Both collision states are no-calls. |
| **Calibration pool** | `genomic` or `airr`. A CDS-compatible target routes to genomic calibration; otherwise an AIRR-compatible target routes to AIRR calibration. |
| **Annotation** | Preferred biological category used by the genomic mixture, such as `CDS`, `intronic`, or `IG`; all compatible categories remain in provenance. |
| **AIRR** | Adaptive Immune Receptor Repertoire tabular format. This pipeline retains productive IGH/IGK/IGL amino-acid rearrangements with consistent junction and V/J annotations. |
| **Canonical AIRR source** | One distinct full AIRR amino-acid sequence after I/L canonicalization. Duplicate matcher-identical source records do not increase null cardinality. |
| **Null replicate** | One deterministic pseudorandom, equal-cardinality, target-disjoint AIRR repertoire generated from seed 12,345 and a zero-based replicate number. |
| **Tested length** | A peptide length containing at least one AIRR target spectrum. Each tested length is calibrated independently. |
| **Null match** | One eligible spectrum whose candidate pattern matches at least one sequence in one AIRR null replicate. At most one null-score row is retained per `(null_replicate, spec_idx)`. |
| **Q-value** | The minimum estimated FDR among score thresholds at which this spectrum would be accepted. Q applies to the spectrum-level competition, not each locus. |
| **PEP** | A local ±0.05-score-window expected false fraction. It is a diagnostic field and is not the acceptance criterion. |
| **`calibration_valid`** | Whether all evidence and estimator-specific validity checks succeeded. Invalid rows retain `Q=NA`. |
| **Accepted** | Exactly `competition_state == "target"`, `calibration_valid`, and `Q <= q_cutoff`; the current plasma contract uses `q_cutoff=0.01`. |
| **Provenance row** | One Q-free target mapping at a distinct pattern × query sequence × realization × locus grain. It inherits no claim of locus-level FDR. |
| **`mapping_id`** | Stable identity of one provenance representation. |
| **`physical_locus_id`** | Stable identity of the underlying biological coordinate path, allowing multiple evidence representations to share one locus. |
| **Managed generation** | An immutable output directory exposed through an atomically replaced public symlink. Reader and publisher locks prevent mixed-generation reads and premature deletion. |

### Pipeline in one pass

1. Verify that the prediction CSV is a complete, immutable rank-zero score population.
2. Normalize supported sequences, build exact source/fragment queries and authoritative bag patterns.
3. Search reference six-frame sequence, local REF/ALT paths, splice-aware transcripts, and optional
   productive AIRR records; retain every compatible target locus and realization.
4. Search genomic/transcript decoys and, when AIRR targets exist, 1,000 AIRR null repertoires.
5. Collapse all compatible evidence to one competition row per `spec_idx`.
6. Route that row to exactly one calibration pool.
7. Compute pool- and length-specific diagnostics, PEP, Q, validity, and acceptance.
8. Keep statistical results in `psm_results.parquet`; link accepted spectra to complete Q-free
   provenance rather than broadcasting Q to loci.
9. Publish all artifacts and their identities as one immutable generation.
10. Recompute and validate each donor's AIRR statistics before cohort repertoire attribution.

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

### Formal statistical definitions

#### Genomic pool

The genomic estimator is implemented by `ecdf_fdr` in `kaleidoscope/fdr.py`. It operates
independently at each peptide length. CDS target scores, CDS decoy scores, and all genomic decoy
scores define target and null reference ECDFs. A length group is invalid unless it has at least 100
CDS targets, 100 pooled decoys, at least one CDS decoy, more CDS targets than CDS decoys, and
statistically distinguishable target and decoy reference components.

For each biological annotation, the observed ECDF is fit by least squares to

$$
F_{\mathrm{observed}}(x)
\approx
\pi F_{\mathrm{target}}(x) + (1-\pi)F_{\mathrm{decoy}}(x).
$$

Here, $\pi$ is the fitted target-component fraction, not a peptide probability. Family-wise
Bonferroni-Dvoretzky-Kiefer-Wolfowitz bounds are evaluated on every observed score. The estimator
uses the resulting conservative lower bound $\pi_{\mathrm{lower}}$ to scale the empirical decoy
tail, adds one finite-decoy count, and computes monotone Q-values. A non-identifiable reference,
mixture misfit, or failed uncertainty check leaves the entire affected annotation group invalid.

#### AIRR sparse repeated-null pool

The AIRR estimator is implemented by `empirical_replicate_fdr` in `kaleidoscope/fdr.py`. Define:

- $R=1000$: the fixed number of complete null-repertoire searches;
- $\ell$: one peptide length;
- $S_\ell=\{s_1,\ldots,s_{n_\ell}\}$: raw AlphaNovo scores of AIRR target spectra of length $\ell$;
- $Z_\ell$: all stored null-match scores of length $\ell$, pooled across the $R$ replicates;
- $t$: an observed target-score threshold, with larger scores treated as better;
- $D_\ell(t)=\sum_{s\in S_\ell}\mathbf{1}[s\geq t]$: target discoveries at threshold $t$;
- $K_\ell(t)=\sum_{z\in Z_\ell}\mathbf{1}[z\geq t]$: pooled null matches at threshold $t$.

The estimated number of false target discoveries is

$$
\widehat V_\ell(t)=\frac{K_\ell(t)+1}{R}.
$$

The `+1` is applied once to the pooled tail count at each threshold, not once per replicate. The
estimated tail FDR is

$$
\widehat{\operatorname{FDR}}_\ell(t)
=
\min\left(1,\frac{\widehat V_\ell(t)}{D_\ell(t)}\right).
$$

For a target spectrum with score $s_i$, the code reports

$$
q_i
=
\min_{\substack{t\in S_\ell\\t\leq s_i}}
\widehat{\operatorname{FDR}}_\ell(t).
$$

The implementation uses inclusive `>=` tails, so tied scores enter the same numerator and
denominator. The cumulative minimum is evaluated in ascending score order. This is why Q cannot
increase when moving to a higher-scoring target.

The field named `PEP` is a local analogue, not a fitted posterior probability. With
$\epsilon=0.05$, let $D^\epsilon_\ell(s_i)$ and $K^\epsilon_\ell(s_i)$ count target and null scores
inside the inclusive window $[s_i-\epsilon,s_i+\epsilon]$. Then

$$
\widehat{\operatorname{PEP}}_i
=
\min\left(
1,
\frac{K^\epsilon_\ell(s_i)+1}
{R\,D^\epsilon_\ell(s_i)}
\right).
$$

`PEP`, target/null AUC, Mann-Whitney p-value, component separation, `pi`, and `pi_lower` are
diagnostics in the AIRR branch. Acceptance uses Q only. Within each peptide-length group, `pi` is
`1 - total_null_matches / (R * n_targets)` and `pi_lower` uses one additional null match; despite
the field name, that AIRR `pi_lower` is not a confidence-bound construction.

If $K_\ell(t)=0$, the estimated false-discovery count is $1/1000$, not zero. Consequently:

- one target discovery at that threshold has Q at most 0.001;
- 100 target discoveries at that threshold have Q at most 0.00001.

The old policy required at least 100 observed null matches per length. That gate treated rare
long-peptide null matches as missing evidence and generated `Q=NA`. The current policy instead
requires complete search evidence: all 1,000 replicates, including their zero-match outcomes. A
length with zero stored rows is valid only because the run manifest certifies that every replicate
completed.

### AIRR null construction and eligible population

The null is generated from full selected AIRR source sequences, not by shuffling each queried
peptide:

1. retain productive IGH/IGK/IGL records with supported amino acids, a unique record ID, consistent
   junction annotation, and matching V/J locus calls;
2. canonicalize I/L and deduplicate full source sequences;
3. group sources by exact canonical residue multiset, which also fixes full-sequence length;
4. for replicate $r$, initialize NumPy's generator with `SeedSequence([12345, r])`;
5. sample the same number of unique permutations as source sequences in every composition group;
6. reject every permutation present in the canonical target source set;
7. fail the run if a composition group cannot supply an equal-cardinality, target-disjoint set.

The null search population is fixed before calibration. It contains length-eligible spectrum
predictions that have neither a compatible decoy realization nor a CDS target realization.
`airr_null_scores.parquet` retains no more than one matched row per `(null_replicate, spec_idx)`.
The row carries that spectrum's fixed raw score. Replicates and spectra that do not match are absent
from the table but remain represented by the certified replicate and eligible-spectrum counts in
`run_manifest.json`.

### Assumptions and questions for mathematical audit

The implementation enforces its data contract, but the scientific adequacy of the estimator still
depends on assumptions. These are the main questions for a co-author audit:

1. **Null relevance.** Is a target-disjoint permutation of each full AIRR sequence, conditional on
   its length and residue multiset, an exchangeable model for accidental peptide matches? It does
   not preserve V/J motifs, local k-mer structure, junction biology, or repertoire-generation
   probabilities.
2. **Replicate interpretation.** Replicates use distinct deterministic RNG streams, but they
   sample from the same finite permutation spaces and may reuse a null sequence in different
   replicates. Is treating the pooled match count divided by $R$ as an expected false-discovery
   count appropriate?
3. **Finite-null correction.** The estimator uses $(K+1)/R$, not a binomial, Poisson, bootstrap, or
   conformal upper confidence bound and not the permutation-p-value form $(K+1)/(R+1)$. The result is
   intentionally an expected-FDR estimate, not a 95% guarantee. Is that estimand sufficient for the
   intended claim?
4. **Spectrum opportunity.** The null numerator comes from all fixed eligible spectra, whereas the
   target denominator contains AIRR target spectra. Does that search-opportunity definition match
   the desired false-assignment mechanism?
5. **Score validity.** Raw AlphaNovo score is assumed to rank true and accidental AIRR matches
   comparably within a peptide length. It is not independently calibrated as a probability.
6. **Length stratification.** Every target-containing length is calibrated independently, with no
   borrowing across lengths. Controlling every stratum at the same threshold gives a weighted
   expected-FDR interpretation only if the per-stratum estimates are valid.
7. **Selection and multiplicity.** Search realizations and loci are collapsed before calibration,
   so each spectrum contributes once. Confirm that target/decoy collision no-calls and CDS-first
   routing remove all paths by which a favorable realization could be selected after seeing its
   score.
8. **Zero-match evidence.** With 1,000 replicates, zero observed matches can still yield very small
   Q-values when many targets are present. Is the `+1` correction sufficiently conservative for the
   long-peptide strata and the intended publication language?
9. **External calibration.** The current result should be checked with held-out or entrapment data
   before interpreting nominal Q as empirical FDP. Internal null self-consistency alone cannot
   demonstrate real-world calibration.
10. **Scope of a call.** Q controls the spectrum-level competition under the chosen estimator. It
    does not identify one correct peptide sequence among unresolved isobars, one correct genomic
    locus, or one causal variant.

Additional biological non-claims matter when interpreting the cohort:

- an accepted IG spectrum is not proof that the peptide is antibody-derived rather than merely
  sequence-compatible with the assayed repertoire;
- `IG repertoire-unique` means observed in exactly one of the 18 assayed repertoire files, not
  universally donor-private;
- the tumor-only Mutect2 input is an unphased allele opportunity set, not a phased personal genome;
- Ind4 has no small-variant assay, so absence of variant evidence cannot be interpreted as reference
  compatibility.

### Current sparse-null result snapshot

These values were recomputed from the current local generation manifests and Parquet tables. They
are an audit snapshot, not committed test fixtures.

- 18 of 18 donors record statistical-control contract version 9.
- Every donor records all 1,000 fixed null replicates.
- 20,670 of 20,670 AIRR target spectra are accepted under the recorded 0.01 Q cutoff.
- The observed Q range is $2.5641\times10^{-6}$ to $1.0\times10^{-3}$.
- Every donor has zero-match peptide lengths: between 9 and 17 such lengths per donor.

| sample | AIRR targets | accepted | maximum Q | zero-match lengths |
|---|---:|---:|---:|---:|
| Ind1 | 1,200 | 1,200 | 0.001000 | 14 |
| Ind2 | 1,048 | 1,048 | 0.001000 | 10 |
| Ind3 | 1,437 | 1,437 | 0.000333 | 10 |
| Ind4 | 1,198 | 1,198 | 0.001000 | 13 |
| Ind5 | 887 | 887 | 0.001000 | 13 |
| Ind6 | 1,248 | 1,248 | 0.000367 | 9 |
| Ind7 | 1,137 | 1,137 | 0.001000 | 10 |
| Ind8 | 783 | 783 | 0.000333 | 10 |
| Ind9 | 936 | 936 | 0.001000 | 12 |
| Ind10 | 1,447 | 1,447 | 0.001000 | 17 |
| Ind11 | 1,459 | 1,459 | 0.001000 | 12 |
| Ind12 | 1,052 | 1,052 | 0.001000 | 13 |
| Ind13 | 965 | 965 | 0.000500 | 10 |
| Ind14 | 1,036 | 1,036 | 0.001000 | 12 |
| Ind15 | 1,063 | 1,063 | 0.000500 | 12 |
| Ind16 | 1,405 | 1,405 | 0.001000 | 12 |
| Ind17 | 1,042 | 1,042 | 0.001000 | 14 |
| Ind18 | 1,327 | 1,327 | 0.001000 | 13 |

The rebuilt cohort attribution contains 20,670 accepted spectra: 20,102 labeled
`IG repertoire-shared` and 568 labeled `IG repertoire-unique`. It contains 4,544 distinct accepted
AIRR peptide sequences: 4,064 occur in more than one assayed donor repertoire, 480 occur in exactly
one, and 734 occur in all 18. Spectrum counts and distinct-peptide counts are different denominators.

The fact that every AIRR target is accepted is a result of this estimator and dataset, not an
independent validation of those calls. It is therefore a central audit outcome rather than a reason
to skip entrapment or held-out calibration.

### Read-only reproduction

Resolve and record the exact immutable generation first:

```bash
cd "$REPO"
git rev-parse HEAD
readlink -f results/kaleidoscope/Ind1
```

The following recomputes Ind1 AIRR Q and PEP columns directly from the persisted raw target scores
and null-match table without publishing a new generation:

```bash
uv run python - <<'PY'
import os
from pathlib import Path

import numpy as np
import pandas as pd

from kaleidoscope.competition import AIRR_NULL_REPLICATES
from kaleidoscope.fdr import empirical_replicate_fdr

repo = Path(os.environ["REPO"])
root = repo / "results/kaleidoscope/Ind1"
psms = pd.read_parquet(root / "psm_results.parquet")
null_scores = pd.read_parquet(root / "airr_null_scores.parquet")
targets = psms.loc[
    psms["competition_state"].eq("target")
    & psms["calibration_pool"].eq("airr")
].copy()

recomputed = empirical_replicate_fdr(
    targets,
    null_scores,
    AIRR_NULL_REPLICATES,
)
assert recomputed["spec_idx"].tolist() == targets["spec_idx"].tolist()
np.testing.assert_allclose(recomputed["Q"], targets["Q"], rtol=0, atol=1e-15)
np.testing.assert_allclose(recomputed["PEP"], targets["PEP"], rtol=0, atol=1e-15)
print(
    {
        "targets": len(targets),
        "accepted": int(targets["accepted"].sum()),
        "q_min": float(recomputed["Q"].min()),
        "q_max": float(recomputed["Q"].max()),
    }
)
PY
```

Expected Ind1 output is 1,200 targets, 1,200 accepted, and maximum Q 0.001. To audit artifact
lineage, inspect `results/kaleidoscope/Ind1/run_manifest.json`: `inputs` binds every source identity,
`search` records matcher semantics and length bounds, `search_summary.airr_null` records source,
eligibility, replicate, target, and match counts, `statistical_control` states the estimator, and
`outputs` binds every published artifact by SHA-256 and byte size.

Run the focused executable specifications with:

```bash
uv run pytest -q \
  tests/kaleidoscope/test_fdr.py \
  tests/kaleidoscope/test_competition.py \
  tests/kaleidoscope/test_ig.py \
  tests/kaleidoscope/test_cli.py \
  tests/kaleidoscope/test_cohort_attribution.py
uv run ruff check kaleidoscope tests/kaleidoscope experiments/kaleidoscope
uv run ty check
```

`kaleidoscope recalibrate` is intentionally absent from this read-only recipe: invoking it on a
public donor path verifies the source generation and then atomically publishes a new generation.
Use it only when replacing the canonical output is intended.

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
