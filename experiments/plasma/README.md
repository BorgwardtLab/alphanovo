# Plasma antibody peptides

The plasma workflow uses paired DDA and DIA acquisitions from 18 donors. AlphaNovo predicts peptides from the DDA spectra. A cohort DIA search measures the peptides, then source attribution compares them with protein databases and sequenced B-cell receptor repertoires. The outputs are Figure 4, the private-peptide sharing and framework-null figures, the plasma manuscript tables and the seven Supplementary Data 1 TSVs.

Run commands from the repository root. Install the analysis and figure dependencies with `uv sync --locked --extra dev --extra figures --extra plasma`.

Each plasma workflow profile declares its Hydra primary config in `search_config`. Analysis commands accept either the profile or a resolved YAML saved with overrides. To use the paper analysis profile directly, run

```bash
uv run python -m experiments.plasma.stages --config experiments/plasma/analysis.yaml --from-stage projection --through-stage cascade
```

## Shared reference

The current cohort run lives in one shared, undated reference, `PLASMA_ROOT` (by default `/fs/pool/pool-mann-borgwardt/alphanovo/plasma`): `dda/` holds the reference searches and the per-acquisition selection, `dia/` the DIA searches, shuffled controls and `fdp/`, and `dia/analysis/` the attribution, framework null and figure inputs. The search and analysis profiles (`dda_selection`, `dia_entrapment`) write there by default, so a new checkpoint updates the reference in place. Most stages refuse existing outputs and the framework null reuses existing shuffles, so first move the previous `dda/` and `dia/` into `archive/<date>_<checkpoint>/`. To keep the reference unchanged, export `PLASMA_DDA_ROOT` and `PLASMA_DIA_ROOT` to a new directory before running the [search commands](dia_search/README.md). Dated directories under `data/` are earlier generations.

Figures and Supplementary Data 1 read the run root of the profile they are drawn with. On a CPU allocation, redraw the reference into a new output directory; pass `--config-path` with a resolved `dia_entrapment` configuration to redraw another run.

```bash
uv run python -m experiments.plasma.figures.redraw_paper \
    --output-dir output/plasma/paper_redraw
```

The redraw writes the assembled Figure 4 under `figure4/`, both supplementary figures and the framework-rate LaTeX annotation under `figure_data/supplementary/`, and the seven TSVs under `supp_data_1/`. The rate annotation and null plot belong together in the manuscript.

The `analysis` profile reads the searched FASTAs and selected predictions from the cohort run roots, `PLASMA_DDA_ROOT` and `PLASMA_DIA_ROOT` (by default `dda/` and `dia/` of the shared reference). To repeat source attribution with it, place the search report and FDP table under its run root as `report/report.parquet` and `fdp/fdp.tsv`.

## Generate the predictions

Checkpoint 1009357 uses its stored token order and residue masses. Its encoder uses precursor-complement peak coordinates, and its decoder uses theoretical N- and C-terminal fragment coordinates. The preset preserves the recorded `model.decode_direction=c_to_n` setting. Inference runs both directional decoders and merges their candidates by score. It uses isolation-window matching, ten beams and twenty returned candidates per spectrum.

To run one acquisition on a GPU allocation, supply its DDA HDF to the shared inference entry point. The HDF must contain the measured isolation windows.

```bash
export PLASMA_DDA_HDF=/fs/pool/pool-mann-projects/Lebedev/plasma_unconstrained_window_20261112/hdf_isowin
export PLASMA_PREDICTIONS="$PWD/output/plasma/predictions"
acquisition=20260301_OA3_Eno03_22p4min_KaKo_SA_Plasma_DDA_Neat_Ind1_A1
uv run python scripts/inference.py +plasma=inference "inference.peak_path=$PLASMA_DDA_HDF/$acquisition.hdf"
```

For the whole cohort, the launcher defaults to the recorded input directory and submits one inference task per file through the shared search launcher. `PLASMA_CHECKPOINT` selects another checkpoint; point `PLASMA_PREDICTIONS` at its predictions for the search commands. Resource overrides can be passed to the launcher.

```bash
uv run python scripts/dia_search.py +plasma=analysis workflow.from_stage=inference workflow.only_stage=inference \
    paths.output_dir=output/plasma
```

## Reproduce the analyses

1. **Select candidates and search the DIA cohort.** Start with the saved predictions or set `PLASMA_PREDICTIONS` to the freshly generated CSV directory. Select each acquisition's top predictions by calibrated score at a mean predicted error of 5%, and remove those that accepted reference DDA peptide-spectrum matches contradict. All twenty candidates participate in shuffled-control screening. The reference, AlphaNovo-expanded and pooled BCR searches supply the yield table and first-pass comparisons. [Search commands](dia_search/README.md)
2. **Assign sources and match donors.** Prepare the donor AIRR reference and CDR-flanking framework sequences, project accepted DIA peptides onto the original predictions, and match them to reference proteins, NCBI/UniRef90 and the donor repertoires. The framework null shuffles query residues across 200 replicates against each donor’s AIRR pairs and the shared NCBI pairs. The resulting support rates, alignments and donor matches supply the paper tables and figures. [Analysis configuration](analysis.yaml) · [Attribution and framework analysis](provenance/README.md)
3. **Extract the illustrated observation.** The `figure_inputs` stage collects up to 24 Direct IG observations nearest the median PEP that have an unmodified precursor, an own-donor prediction and a displayable CDR alignment, each with a mini DIA-NN report. In the [trustability raw-data environment](../trustability/README.md) (Python 3.11, the pinned alphadia-validate checkout on `PYTHONPATH` and the .NET variables listed there), run `uv run --no-project --python 3.11 --with-requirements experiments/trustability/raw_requirements.txt python -m experiments.plasma.figures.extract_cdr_example "$PLASMA_ROOT/dia/analysis/figure_inputs/selected_evidence"`. It extracts each candidate and illustrates the one whose chromatogram peaks inside the retention window, whose fragment mass errors stay within 10 ppm and whose fragment intensities correlate best with the prediction; `candidate_evidence.tsv` records the ranking. The mirror uses integrated fragment intensities and the mass errors come from each fragment's chromatographic apex.
4. **Count DDA ladders.** Compute residue and shifted-control ladders from the mzML files of the DDA acquisitions, then join the accepted PSM reports of the reference and extended DDA searches by acquisition and scan. These are the searches of the spectrum reassignment comparison, written by `dda_selection` with candidates selected at a mean predicted error of 5%. The table reports minimum lengths of five, six and seven peaks. Run the ladder module's `count` command with the scan table and the `reference` and `extended` directories under `PLASMA_DDA_ROOT`. It reads every accepted PSM report beneath each, pooled or per acquisition. [DDA selection and searches](dda_selection.py), [ladder measurement and counts](dda_search/measure_fragment_ladders.py)

## Locate the manuscript numbers

- The plasma column of the screening table comes from `selection/fasta_stats.json`. `target/entrapment_sets.json` gives the subsequent library exclusions, pairings and modification-form counts. `plasma_entrapment_counts.tsv` gives the observed AlphaNovo targets and controls with their eligible denominator.
- The `peptidoforms` command of `dia_search/shuffled_entrapment.py` gives the search-space shares. `search_yield_counts.tsv` gives the reference and expanded DIA peptide and observation counts, with the peptides observed only as reference forms outside the reference digestion counted apart. The pooled BCR comparison writes `comparison.tsv`, including the first-pass peptides omitted from the empirical library. The ladder `count` command writes the five-, six- and seven-peak DDA table.
- `peptide_results.tsv` and `donor_evidence.tsv` give peptide assignments and donor overlap. `data_summary.json` beside them gives the source multiplicities quoted in the supplement. The partial-alignment summary reports the number of NCBI and UniRef90 matches missing one terminal residue. [Attribution commands](provenance/README.md)
- The first ten data rows of `framework_sequences.tsv` are the ranked framework table. `framework_library_by_donor.tsv` supplies the donor library table. `framework_match_rates.tsv` supplies the observed rates, shuffled means and intervals used in the framework figure and its annotation.

## Rebuild the MMseqs reference

Source attribution uses the configured MMseqs index of UniRef90 and human NCBI proteins. To rebuild it, run the recorded commands on a 128-CPU allocation, then set `workflow.mmseqs_database` to the new `target` prefix when composing the analysis. The header prefixes identify each alignment’s source in the plasma results.

```bash
set -eu
plasma=/fs/pool/pool-mann-borgwardt/alphanovo/plasma
mmseqs="$plasma/results/combined_provenance_20260910T051100Z/tools/mmseqs/bin/mmseqs"
reference="$PWD/output/plasma/mmseqs_reference"
mkdir -p "$reference"
LC_ALL=C sed 's/^>/>uniref90|/' /fs/pool/pool-mlsb/uniref/uniref90.fasta > "$reference/combined.fasta"
LC_ALL=C sed 's/^>/>ncbi|/' "$plasma/references/human_ncbi_protein.fasta" >> "$reference/combined.fasta"
"$mmseqs" createdb "$reference/combined.fasta" "$reference/target" --threads 128 --createdb-mode 0 --shuffle 1 --write-lookup 0
"$mmseqs" createindex "$reference/target" "/scratch/$USER/plasma-index-$SLURM_JOB_ID" --threads 128 --split-memory-limit 112G -s 7.5 --search-type 1
```
