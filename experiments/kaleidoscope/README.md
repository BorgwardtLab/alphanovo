# Kaleidoscope: map peptide predictions to possible origins

Kaleidoscope starts with AlphaNovo's best peptide prediction for each mass spectrum. It asks where
that sequence could come from in one sample. It can search:

- the reference genome in all six reading frames;
- annotated transcripts and splice junctions;
- optional small variants from that sample; and
- an optional productive immunoglobulin repertoire in AIRR tabular format.

The output keeps every compatible location. A sequence match means that an origin is possible. It
does not prove that the peptide came from that origin. Confidence is calculated once per spectrum,
not once per location.

Package: `kaleidoscope/`. Command: `kaleidoscope run`.

Kaleidoscope implements the scientific search used by Peptide-PRISM, but it is not a wrapper around
Peptide-PRISM. It reads FASTA genome sequences, GTF gene annotations, Mutect2 VCF variant calls, and
AIRR repertoire tables directly. It supports single- and multi-nucleotide substitutions,
insertions, deletions, and replacements whose sequence can be written explicitly. Structural
variants are not supported.

## What one run does

1. Check that the prediction CSV and spectrum HDF describe the same complete acquisition.
2. Search the genome, transcripts, optional variants, and optional antibody repertoire.
3. Put every explanation for one spectrum into one target-versus-decoy competition.
4. Estimate confidence separately for genomic and antibody-repertoire matches.
5. Write the spectrum results and all compatible origins into one complete result directory.

## Run one sample

```bash
kaleidoscope run \
  --sample sample-a \
  --predictions /path/to/predictions.csv \
  --spectrum-hdf /path/to/spectra.hdf \
  --ref-fasta /path/to/reference.fasta \
  --gtf /path/to/annotation.gtf \
  --somatic-vcf /path/to/sample-a.somatic.vcf \
  --germline-candidate-vcf /path/to/sample-a.tumor-only.vcf \
  --variant-sample sample-a \
  --ig-airr /path/to/sample/airr.tsv \
  --bag-min-seed 6 \
  --window-size 375000 \
  --out-dir /path/to/results/sample-a
```

Leave out all variant options for a reference-only search. A variant search requires
`--variant-sample`. Kaleidoscope does not use genotypes or phase, so nearby records can contribute
reference and alternative paths independently.

A run first writes to a private temporary directory. It publishes the result only after every stage
finishes. A failed run can be submitted again at the same path. A completed result must not be
changed; give a rerun a new output path.

### Input rules

- The prediction CSV needs its sibling `.provenance.json` file. `scripts/inference.py` writes this
  file. It records the checkpoint, score settings, source HDF, and inference code that produced the
  CSV. Kaleidoscope stops if the provenance is missing, the source changed, a spectrum is missing,
  identifiers are duplicated, or a score is not finite.
- `sequence_with_bags` is the sequence to search when that column is present. `I` and `L` are treated
  as equivalent. Exact mass-equivalent substitutions and residue reorderings expand only inside a
  bracketed bag. Residues outside a bag stay fixed.
- `--bag-min-seed` affects only the fast genome-order search for bags. The default is 6 and values
  below 3 are rejected. The source sequence and fragment-resolved sequences remain searchable even
  when their seed is shorter.
- Somatic variants must have the literal VCF filter `PASS`. Optional tumour-only variants are
  filtered with the recorded depth and quality rules. They are labelled `germline_candidate`, not
  confirmed germline.
- AIRR input keeps productive, consistently annotated IGH, IGK, and IGL amino-acid rearrangements.
  Every source record needs a unique identifier. `--ig-min-len` defaults to 9.

Variant combinations are considered only within the nucleotide span that could make one searched
peptide. Output loci use `segments`: zero-based, half-open intervals that keep splice junctions and
zero-width insertion positions explicit.

## Run a cohort

The tab-separated manifest has these columns:

```text
sample  predictions  spectrum_hdf  somatic_vcf  germline_candidate_vcf  ig_airr  donor  variant_sample
```

Use `-` for an optional input that is absent. Submit one independent sample per array task:

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/kaleidoscope/run.sbatch
```

Set SLURM resources when submitting the job rather than editing the launcher. Samples share no
runtime state.

Cohort calibration checks how each prediction file was made. Runs cannot be pooled when they used
different checkpoint contents, score settings, or inference implementations.

## How confidence is calculated

The statistical unit is one **spectrum**. Kaleidoscope uses that spectrum's top AlphaNovo score
without changing it. All compatible sequences and locations form one candidate set with one of five
outcomes:

- `unmapped`: no sequence matched;
- `target`: at least one reportable sequence matched;
- `decoy`: only a deliberately wrong search sequence matched;
- `target_decoy_collision`: target and decoy evidence tied; or
- `cross_pool_decoy`: evidence crossed the genomic and AIRR control pools.

The last two outcomes are no-calls. They cannot be accepted.

A coding-sequence (`CDS`) target uses genomic calibration. Otherwise, an AIRR-compatible target uses
AIRR calibration. Any remaining genomic target uses the genomic pool under its non-CDS annotation.
The result still keeps every compatible origin, even when one pool decides the spectrum's q-value.

### Genomic matches

Genomic decoys come from reversed genome and transcript search axes. They pass through the same
search code as targets. The calibration uses known coding regions as its reference class.

Wrong-match scores depend on peptide length. The pipeline therefore starts with one group per
length, then joins neighbouring lengths when their decoy score distributions are too similar to
resolve with the available data. A group needs at least 100 targets and 100 pooled decoys. It must
also pass separation and uncertainty checks. A group that fails a check gets no q-value (`Q=NA`)
rather than an over-precise value.

See [`docs/fdr_stratification.md`](../../docs/fdr_stratification.md) for the reason, measurements, and
q-value limits behind this rule.

### Antibody-repertoire matches

AIRR calibration uses 1,000 deterministic shuffled copies of that donor's source repertoire. Each
copy preserves sequence length and residue composition, and none can reproduce a real target.
Peptide lengths are calibrated separately, including lengths with zero shuffled matches.

The false-match count is an upper 95% Poisson bound, not the raw average number of shuffled matches.
With zero matches in 1,000 null searches, the upper expected count is 2.9957/1,000 rather than zero.
This prevents a small null sample from reporting impossible certainty.

A spectrum is accepted only when it is a target, its calibration is valid, and its q-value is at or
below the requested cutoff. The q-value belongs to the spectrum-level competition. It is never
copied onto individual locations.

### What an accepted result means

- A q-value controls the reported spectrum group. It does not prove one biological origin.
- A cohort q-value describes the pooled cohort, not one patient.
- An AIRR-compatible peptide is not proof that an antibody produced it.
- `IG repertoire-unique` means unique among the repertoires tested in this cohort.
- Variant paths are possible unphased alleles, not reconstructed phased genomes.
- Nominal q-values still need held-out, entrapment, or orthogonal validation before they are treated
  as measured false-discovery proportions.

## Outputs

| File | What it contains |
|---|---|
| `psm_results.parquet` | One authoritative row per spectrum: competition, calibration, q-value, and acceptance. |
| `psm_mappings.parquet` | Links from each spectrum candidate set to target `mapping_id` values. It has no q-values. |
| `provenance.parquet` | Every target sequence and location, including `segments`, `mapping_id`, and `physical_locus_id`. |
| `airr_null_scores.parquet` | Matches from the AIRR null searches. A complete empty table is valid evidence. |
| `peptide_candidates.csv` | A peptide-level summary with no statistical confidence claim. |
| `mapping_summary.csv` | Counts for inputs, mapping, competition, calibration, acceptance, bag search, and AIRR nulls. |
| `category_summary.csv`, `category_split.csv` | Accepted counts by biological category and variant evidence. |

Every Parquet file stores the same `kaleidoscope.run_contract`. This record binds the result to its
inputs, effective settings, statistical rules, and expected file list. Cohort tools compare the
record with the files on disk. They reject a truncated or hand-edited directory instead of reading
it as a smaller valid result.

## Cohort origin attribution

```bash
uv run kaleidoscope cohort-attribution \
  --results-root /path/to/results \
  --manifest /path/to/samples.tsv \
  --out-dir /path/to/cohort-attribution
```

Repeat `--exclude-sample` to leave out a manifest row.

Attribution checks every sample result, recomputes AIRR statistics from the target and null scores,
and writes:

- `sample_origin_status.csv`: accepted spectra by sample, preferred origin, and evidence status;
- `ig_peptide_prevalence.csv`: repertoire prevalence and the number of donors with MS evidence; and
- `cohort_origin_records.parquet`: accepted source records and the attribution contract.

A reference-only sample can remain in a cohort. If it has no variant assay, the output says that
variant evidence is unavailable. It does not call the sample reference-compatible.

## Observed check of the dark MPNST calls

The reviewed current MPNST cohort output accepted 95 non-CDS spectra representing 54 distinct
peptides. The separate [`spectral_agreement`](spectral_agreement/) experiment predicts b/y fragment
intensities and compares them with the observed spectrum. For each accepted dark peptide identity,
it scores the highest-confidence accepted spectrum and samples one accepted CDS peptide identity
with the same length and precursor charge. The summary checks that every chosen spectrum is itself
an accepted cohort call in its reported group.

| Group | Peptides | 25th percentile | Median cosine | 75th percentile | Median matched fragments |
|---|---:|---:|---:|---:|---:|
| non-CDS | 54 | 0.845 | 0.917 | 0.952 | 14 |
| matched CDS control | 54 | 0.845 | 0.906 | 0.946 | 13 |

The dark distribution was not shifted below the coding control. All dark representatives had at
least nine matched fragments. The median difference was +0.011; its bootstrap 95% interval was
-0.035 to +0.034. This supports comparable sequence-spectrum agreement. It does not prove that
dark peptides are better, choose one biological origin, or provide an independent FDR estimate.

The experiment is not imported by the production package. Its scorer uses a Python 3.11 PEP 723
environment because AlphaPeptDeep requires NumPy 1.x; the summary and plot use the repository
environment. Submit it from the repository root:

```bash
mkdir -p logs
COHORT_RESULTS=/path/to/cohort_psm_results.parquet \
MANIFEST=/path/to/cohort-manifest.tsv \
OUT=/path/to/spectral-agreement \
  sbatch experiments/kaleidoscope/spectral_agreement/run.sbatch
```

It writes `spectral_agreement.tsv`, `validation_summary.json`, and PNG/PDF distribution plots. The
plasma cohort had no accepted non-CDS spectra, so there was no dark set to validate. The reviewed
MPNST scores, plots, logs, and summary are stored at
`/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/dark-cosine-validation/`.

## Code and checks

| Concern | Main code |
|---|---|
| Commands | `kaleidoscope/cli.py` |
| Pipeline stages | `kaleidoscope/pipeline.py` |
| Input identities and run request | `kaleidoscope/run_contract.py` |
| Complete result publication | `kaleidoscope/result_io.py` |
| Competition and confidence | `kaleidoscope/competition.py`, `kaleidoscope/fdr.py` |
| Genome, transcript, variant, and AIRR search | `kaleidoscope/search.py`, `kaleidoscope/variant_paths.py`, `kaleidoscope/ig.py` |
| Parallel work | `kaleidoscope/work_units.py`, `kaleidoscope/parallel.py` |
| Locations and summaries | `kaleidoscope/deliverables.py`, `kaleidoscope/reporting.py` |
| Completed-run validation | `kaleidoscope/cohort_validation.py` |
| Cohort attribution | `kaleidoscope/cohort_attribution.py` |
| Cohort recalibration | `kaleidoscope/cohort_fdr.py` |
| Spectrum-level validation | `experiments/kaleidoscope/spectral_agreement/` |

Focused checks:

```bash
uv run pytest -q tests/kaleidoscope
uv run ruff check kaleidoscope tests/kaleidoscope experiments/kaleidoscope
uv run ty check
```
