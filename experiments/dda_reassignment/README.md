# DDA spectrum reassignment

Compare accepted assignments of reference-only and AlphaNovo-extended DDA searches by acquisition and native scan number for Fig. 4 plasma, Fig. 5 gut metaproteome and Fig. 6 MPNST. A sequence switch requires an accepted match in both searches with a different I/L-normalized sequence. An AlphaNovo-only assignment maps exclusively to appended target proteins. Switches to AlphaNovo-only peptides are classified as deamidation-only, mass-equivalent or PTM-isobaric, or distinct sequences.

[config.yaml](config.yaml) gives the search reports and native scan inventories. Fig. 4 reads the shared plasma reference, currently checkpoint 1009357; Figs. 5 and 6 use checkpoint 861759. `primary` acceptance requires reported Probability ≥0.99 in the Philosopher-filtered target reports. `philosopher_only` drops that threshold for plasma and MPNST; the Fig. 5 observations contain only the primary set.

## Matched MPNST searches

Fig. 6 evaluated its candidates in DIA, so the comparison uses matched DDA searches of its eight DDA acquisitions. Prepare the reference and extended target/decoy databases in a fresh output directory, then submit the two searches to Hyde. Each job stages the mzMLs in private node-local scratch.

```bash
uv run python -m experiments.dda_reassignment.mpnst prepare
sbatch --job-name=dda_reassignment_mpnst_reference experiments/dda_reassignment/mpnst.sbatch reference
sbatch --job-name=dda_reassignment_mpnst_extended experiments/dda_reassignment/mpnst.sbatch extended
```

Both arms use the Fig. 6 historical search workflow and the configured FragPipe 22 installation. The extended database adds the Fig. 6 candidates and their whole-sequence reversals for nonspecific HLA digestion.

## Comparison

Run from the project root once both searches have completed. The command writes cohort counts and rates to `output/dda_reassignment/summary.tsv`.

```bash
uv run python -m experiments.dda_reassignment.analyze
```
