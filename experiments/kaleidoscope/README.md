# Kaleidoscope: personalized-genome proteogenomic mapping

Kaleidoscope maps rank-zero AlphaNovo peptide predictions to exact per-sample genomic, transcript,
variant, and optional AIRR origins. It retains complete locus provenance while calibrating confidence
once per spectrum.

Package: `kaleidoscope/`. CLI: `kaleidoscope run`.

Kaleidoscope reimplements the scientific core of Peptide-PRISM; it is not a wrapper or drop-in CLI
replacement. It reads FASTA, GTF, and Mutect2 VCF inputs directly, supports sequence-resolved
SNVs, MNVs, indels, and delins, and makes candidate competition and run provenance explicit.

## Pipeline

1. Validate one finite rank-zero prediction per spectrum in the paired HDF.
2. Search the reference six-frame genome, splice-aware transcripts, local REF/ALT paths, and an
   optional productive IGH/IGK/IGL repertoire.
3. Collapse every compatible realization and locus into one target/decoy competition per spectrum.
4. Calibrate genomic and AIRR candidates in separate peptide-length-specific pools.
5. Publish spectrum-level statistics and Q-free mapping provenance into one result directory.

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

Omit all variant options for reference-only mapping. A variant-enabled run requires
`--variant-sample`; genotypes and phase are intentionally ignored, so nearby records branch
independently to REF and ALT.

The run snapshots every input, searches one sample with a local fork pool, writes the result to a
private sibling directory, and atomically publishes the complete result. Published directories are
immutable: resubmit a failed sample at the same path, but give every completed rerun a new path.

### Input and search contracts

- The prediction CSV, its sibling `.provenance.json` file, and spectrum HDF must describe the same
  acquisition and complete rank-zero population. `scripts/inference.py` writes the provenance file,
  binding the CSV to its checkpoint, score-generation configuration, source HDF, and generator
  implementation. Missing provenance, duplicate identifiers, missing searchable spectra,
  non-finite scores, and changed sources fail the run.
- `sequence_with_bags` is authoritative when present. I/L is canonicalized globally; exact
  mass-equivalent substitutions and residue reorderings expand only bracketed bags. Resolved anchors
  never expand.
- `--bag-min-seed` controls only seeded genome-order search for bags. The production default is 6;
  values below 3 are rejected. Exact source and fragment-resolved sequences remain searchable below
  the threshold.
- Somatic calls must be literal `PASS`. Optional tumor-only calls are filtered under the recorded
  depth and quality contract and labeled `germline_candidate`, not confirmed germline.
- AIRR input retains productive, consistently annotated IGH/IGK/IGL amino-acid rearrangements with
  unique record IDs. `--ig-min-len` defaults to 9.

Local variant branching is bounded to the nucleotide span that can produce one queried peptide.
The authoritative locus field is `segments`: 0-based, half-open intervals that preserve splice
junctions and zero-width insertion events.

## Cohort execution

The tab-separated manifest columns are:

```text
sample  predictions  spectrum_hdf  somatic_vcf  germline_candidate_vcf  ig_airr  donor  variant_sample
```

Use `-` for omitted optional inputs. Submit one sample per array task:

```bash
mkdir -p logs
sbatch --array=1-N%4 \
  --export=ALL,MANIFEST=/path/to/samples.tsv,REF_FASTA=/path/to/reference.fasta,GTF=/path/to/annotation.gtf,OUT_ROOT=/path/to/results \
  experiments/kaleidoscope/run.sbatch
```

Override SLURM resources at submission rather than editing the launcher. Samples are independent and
share no runtime state.


Cohort calibration also compares prediction-generation identity. Runs produced by different
checkpoint contents, score-generation settings, or inference implementations cannot be pooled.

## Statistical model

The statistical unit is the **spectrum**, not a peptide, realization, or locus. The retained
rank-zero AlphaNovo score is used unchanged. All compatible realizations form one candidate set with
one state: `unmapped`, `target`, `decoy`, `target_decoy_collision`, or `cross_pool_decoy`.
Collisions are no-calls.

Pool routing is deterministic:

1. A CDS-compatible target uses genomic calibration.
2. Otherwise, an AIRR-compatible target uses AIRR calibration.
3. Otherwise, a genomic target uses genomic calibration under its non-CDS annotation.

Every compatible origin remains in Q-free provenance regardless of which pool wins.

### Genomic pool

Genomic decoys come from the same translated search axes after their nucleotide sequence is
reversed; transcript targets use transcript-derived reversed axes. `ecdf_fdr` fits a CDS-anchored
target/decoy ECDF mixture, merging adjacent peptide lengths whose decoy score distributions cannot
be distinguished at their measured resolution. A resulting group requires at least 100 targets
and 100 pooled decoys and passes identifiability and uncertainty checks; failed groups retain
`Q=NA`.

### AIRR pool

Each of 1,000 deterministic null replicates contains equal-cardinality, target-disjoint permutations
of canonical AIRR source sequences, preserving full-sequence length and residue composition. Every
target-containing peptide length is calibrated independently, including zero-match lengths.

For threshold \(t\), let \(D(t)\) be target discoveries and \(K(t)\) be matches pooled across
\(R=1000\) complete null searches. The expected number of false discoveries is bounded with a
one-sided 95% Poisson limit:

$$
\widehat V_{\mathrm{upper}}(t)=
\frac{\operatorname{gammaincinv}(K(t)+1,\,0.95)}{R},
\qquad
\widehat{\operatorname{FDR}}(t)=
\min\left(1,\frac{\widehat V_{\mathrm{upper}}(t)}{D(t)}\right).
$$

Q is the cumulative minimum over score thresholds. The upper bound keeps Q strictly positive:
with zero observed null matches it is \(2.9957/1000\), not zero or \(1/1000\). `PEP` is a local
score-window diagnostic and is not the acceptance criterion.

A spectrum is accepted only when its state is `target`, calibration is valid, and
`Q <= q_cutoff`. Q applies only to the spectrum-level competition and is never copied to loci.

Interpretation limits:

- nominal Q still needs held-out or entrapment validation before it is treated as empirical FDP;
- an AIRR-compatible peptide is not proof of antibody origin;
- `IG repertoire-unique` means unique among the assayed cohort repertoires, not universally private;
- variant paths are unphased allele opportunities, not phased personal genomes.

## Outputs

| file | purpose |
|---|---|
| `psm_results.parquet` | Authoritative one-row-per-spectrum competition, calibration, Q, and acceptance table. |
| `psm_mappings.parquet` | Spectrum candidate-set to target-`mapping_id` links; deliberately Q-free. |
| `provenance.parquet` | Complete target realizations and loci, including `segments`, `mapping_id`, and `physical_locus_id`. |
| `airr_null_scores.parquet` | AIRR null-replicate spectrum matches used for calibration; an empty complete table is valid evidence. |
| `peptide_candidates.csv` | Descriptive peptide-level handoff without statistical confidence claims. |
| `mapping_summary.csv` | Input, mapping, competition, calibration, acceptance, bag-search, and AIRR-null counts. |
| `category_summary.csv`, `category_split.csv` | Accepted counts by biological category and variant evidence. |

Every Parquet file embeds the same `kaleidoscope.run_contract`, binding source identities, effective
parameters, statistical semantics, and the final artifact inventory. Cohort attribution checks that
inventory against the files on disk, so a truncated or hand-edited directory fails loudly instead of
being read as a smaller result.

## Cohort origin attribution

```bash
uv run kaleidoscope cohort-attribution \
  --results-root /path/to/results \
  --manifest /path/to/samples.tsv \
  --out-dir /path/to/cohort-attribution
```

Repeat `--exclude-sample` to drop manifest rows from the cohort.

Attribution validates each sample contract, recomputes AIRR statistics from raw target and null
scores, and writes:

- `sample_origin_status.csv`: accepted spectra by sample, preferred origin, and evidence status;
- `ig_peptide_prevalence.csv`: repertoire prevalence and MS-detected donor counts;
- `cohort_origin_records.parquet`: accepted source records plus the attribution contract.

Reference-only samples may remain in the cohort, but lack of a variant assay is reported as
unavailable rather than reference-compatible.

## Implementation and checks

| concern | implementation |
|---|---|
| Typer adapters | `kaleidoscope/cli.py` |
| Pipeline orchestration and stages | `kaleidoscope/pipeline.py` |
| Run request, input identities, and RUN artifact constants | `kaleidoscope/run_contract.py` |
| Embedded result contracts and atomic publication | `kaleidoscope/result_io.py` |
| Competition and calibration | `kaleidoscope/competition.py`, `kaleidoscope/fdr.py` |
| Genome, transcript, variant, and AIRR search | `kaleidoscope/search.py`, `kaleidoscope/variant_paths.py`, `kaleidoscope/ig.py` |
| Work-unit planning and parallel execution | `kaleidoscope/work_units.py`, `kaleidoscope/parallel.py` |
| Provenance, mapping identities, and descriptive summaries | `kaleidoscope/deliverables.py`, `kaleidoscope/reporting.py` |
| Completed-run and manifest validation | `kaleidoscope/cohort_validation.py` |
| Cohort attribution | `kaleidoscope/cohort_attribution.py` |
| Cohort recalibration | `kaleidoscope/cohort_fdr.py` |

Focused executable specifications:

```bash
uv run pytest -q tests/kaleidoscope
uv run ruff check kaleidoscope tests/kaleidoscope experiments/kaleidoscope
uv run ty check
```
