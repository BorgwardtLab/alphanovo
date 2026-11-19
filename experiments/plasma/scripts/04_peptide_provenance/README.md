# Plasma source attribution and framework analysis

The cascade assigns accepted DIA peptides in order to canonical proteins, other reference-compatible sequences, NCBI proteins, donor B-cell receptor sequences, partial NCBI or UniRef90 alignments, and inferred framework matches. Direct repertoire matching also retains the donor, read count and coordinates for every match, including peptides already assigned by an earlier stage.

## Prepare the repertoire references

The reference builders read the 18 donors’ annotated AIRR tables. For each donor they write a FASTA of translated reads, a FASTA of aligned V(D)J proteins, and the corresponding record tables. The second job extracts pairs of framework sequences flanking a CDR in the same aligned read.

```bash
scripts=experiments/plasma/scripts
AIRR=$PWD/output/plasma/airr
PAIRS=$PWD/output/plasma/airr_framework_pairs.tsv
sequences=$(sbatch --parsable "$scripts/03_airr_references/build_airr_fastas.sbatch" \
    /fs/pool/pool-mann-borgwardt/alphanovo/plasma/data/airr_tables "$AIRR")
sbatch --dependency="afterok:$sequences" "$scripts/03_airr_references/build_framework_pairs.sbatch" \
    "$AIRR/sequence_alignment_aa" "$PAIRS"
```

The paper used a fixed set of human NCBI framework reference domains. The configuration points to their accession map and four numbered domain files. To rebuild those inputs from the reference FASTA and the September DIA report and peptide projections used to select those reference domains, run `match_ncbi.sbatch`, split the matched sequences, then submit the four numbering shards. Use the resulting `workflow.ncbi_coverage` directory when composing the analysis.

```bash
mkdir -p output/ncbi_coverage/logs
ncbi=$(sbatch --parsable "$scripts/05_ig_annotation/match_ncbi.sbatch")
shards=$(sbatch --parsable -p p.hpcl94c -c 1 --mem=4G -t 01:00:00 --dependency="afterok:$ncbi" \
    --wrap="uv run python $scripts/05_ig_annotation/partition_ncbi_numbering.py --input-dir output/ncbi_coverage")
sbatch --dependency="afterok:$shards" "$scripts/05_ig_annotation/number_ncbi.sbatch"
```

## Assign sources in a new DIA search

Use the DDA and DIA output roots from the [search commands](../02_dia_search/README.md). The resolved configuration links the shuffled report to the searched FASTA and the selected predictions from each acquisition. The projection uses every selected prediction without applying another score threshold. For rebuilt AIRR references, compose the configuration with their paths.

```bash
export CONFIG="$PLASMA_DIA_ROOT/config.yaml"
export ANALYSIS="$PLASMA_DIA_ROOT/analysis"
export INPUTS="$ANALYSIS/figure_inputs"
uv run python scripts/dia_search.py +plasma=dia_pseudo_fdr --cfg job --resolve \
    "bcr.fasta.sequence_alignment_aa=$AIRR/sequence_alignment_aa" "bcr.fasta.sequence_aa=$AIRR/sequence_aa" \
    "workflow.framework_pairs=$PAIRS" > "$CONFIG"
bash "$scripts/04_peptide_provenance/submit_provenance.sh" "$CONFIG" "$ANALYSIS/logs"
```

To use the existing donor references, use the config composed during the search. The launcher submits canonical projection, donor matching and the cascade with completion dependencies. The MMseqs stage uses complete original predictions and accepts ungapped I/L-equivalent alignments at 95% identity and 90% query coverage. The remaining peptides enter framework inference with their coherent sets of resolved residues and symbolic sequence bags.

The final assignments are in `$ANALYSIS/cascade/peptide_provenance.tsv`. The MMseqs stage writes the accepted alignments and query-to-peptide map under `$ANALYSIS/cascade/mmseqs`. To replay the stage from a completed search of the same predictions, set `provenance.mmseqs_accepted_hits` to its `accepted_hits.tsv.gz` when composing the config. The stage links the supplied table into the same output location. The November paper search’s table is `dia_per_acquisition_20261117/analysis/mmseqs_cache/searches/e185adaa93a4fa5cb443622bd23ea6f6a5597ecc568ff398ae1682695c98183d/accepted_hits.tsv.gz` under `roots.paper_searches`.

For the manuscript’s terminal-residue counts, run

```bash
stage="$ANALYSIS/cascade/mmseqs"
uv run python "$scripts/04_peptide_provenance/summarize_partial_alignments.py" \
    "$stage" "$stage/accepted_hits.tsv.gz" "$ANALYSIS/partial_alignments.tsv"
```

## Number the own-donor matches and calculate the shuffled null

Run ANARCII on a GPU allocation after donor matching completes. The reported coordinates use the matched donor protein as the origin.

```bash
uv run python "$scripts/05_ig_annotation/match_and_number_airr.py" number \
    --matching-dir "$ANALYSIS/airr/matching" --output-dir "$ANALYSIS/airr/numbering"
```

After the cascade completes, prepare own-donor framework pairs and match the observed peptides. Each replicate shuffles query residues while holding the peptides’ coherent support masks, bag positions, framework pair identities and donor labels fixed. All 200 replicates contribute to the reported means and empirical intervals. Run the first two commands on a CPU allocation.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
null="$scripts/04_peptide_provenance/framework_null.py"
uv run python "$null" prepare --config-path "$CONFIG" --workers 8
uv run python "$null" run --config-path "$CONFIG" --observed --start 0 --stop 0 --workers 8
export null
replicates=$(sbatch --parsable -p p.hpcl94c -c 8 --mem=32G -t 03:00:00 --array=0-19%10 \
    --wrap='uv run python "$null" run --config-path "$CONFIG" --start "$((10 * SLURM_ARRAY_TASK_ID))" --stop "$((10 * (SLURM_ARRAY_TASK_ID + 1)))" --workers 8')
sbatch -p p.hpcl94c -c 1 --mem=4G -t 00:30:00 --dependency="afterok:$replicates" \
    --wrap='uv run python "$null" summarize --config-path "$CONFIG"'
```

## Prepare the figure inputs and redraw

The reference-only and expanded reports provide search yields. The expanded report and cascade provide accepted-hit PEP distributions. Run these commands on a CPU allocation after the cascade completes.

```bash
figures="$scripts/06_paper_figures"
reports="$PLASMA_DIA_ROOT/search"
ref="$reports/uniprot_contaminants/search_LabCohort_Neat_diann/report.parquet"
expanded="$reports/uniprot_contaminants_an_shuffled/search_LabCohort_Neat_diann/report.parquet"
uv run python "$figures/prepare_search_yield.py" --reference-report "$ref" --extended-report "$expanded" \
    --project LabCohort_Neat --cascade-manifest "$ANALYSIS/cascade/manifest.json" --output-dir "$INPUTS/search_yield"
uv run python "$figures/prepare_pep_distribution.py" --report "$expanded" \
    --cascade-manifest "$ANALYSIS/cascade/manifest.json" --output-dir "$INPUTS/pep_distribution"
export LIBRARY="$reports/uniprot_contaminants_an_shuffled/speclib.tsv"
```

Prepare the [median-PEP spectrum and chromatograms](../06_paper_figures/cdr_example/README.md) under `$INPUTS`. Once numbering, the null, the shuffled-control counts and the selected spectra are complete, run the redraw with the same resolved configuration. It reads the new analysis, including its donor assignments and framework rates.

```bash
uv run python "$figures/redraw_paper.py" --config-path "$CONFIG" --output-dir "$ANALYSIS/paper_redraw"
```

The [archived redraw](../../README.md#redraw-the-paper-results) reads the deposited November figure inputs.
