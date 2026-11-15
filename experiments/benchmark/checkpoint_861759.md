# Checkpoint 861759 figure reproduction

This recipe renders the compact main benchmark figure, the regime-curve
supplement and both Nine Species composites from the completed November 12–13
campaign. It uses saved scores and binding results; inference is already complete.
Generated PDFs have editable text and PNGs use the shared 300 dpi setting.

## Inputs

The retained campaign is `outputs/benchmark/checkpoint_861759/` in the
`feat/benchmark-suite` checkout on Hyde. These large artifacts are not stored in
Git. Make them available at that location in a fresh checkout, or select their
location with `CAMPAIGN_ROOT` and edit the two paths in the Nine Species JSON.
Keep these inputs together:

| Artifact under the campaign root | Purpose |
| --- | --- |
| `figures/species_hla/cache/base_figure_data.zip` | Main panel data, saved curve intervals, HLA accuracy, recovery and motifs |
| `scored/species/psm/` | Native-score PSM tables for the main pseudo-FDR counts and supplementary curves |
| `scored/nine_species/` | Full and strict Nine Species scores, curves and bootstrap products |
| `supplements/config/models.yaml` | Nine Species model registry |

For upstream preparation and scoring, retain `prepared/`, `formatted/`,
`native/`, `config/` and `supplements/config/` from this campaign. The HLA
references are Misha's
`/fs/pool/pool-mann-projects/Lebedev/immunopeptidomics/benchmarking/hla_pxd6939_paper_rebuild_20261112/prepared/{hla1,hla2}/`.
The selected full and held-out references are recorded in
`resume/november12_populations.json`. HLA-I has 615,133 full and 49,444 held-out
reference PSMs; HLA-II has 484,857 full and 66,139 held-out reference PSMs.

The main species comparison has 73,877 reference PSMs from 73,852 unique spectra
after exact-PSM deduplication. Nine Species has 779,879 full reference PSMs and
7,169 strict held-out reference PSMs. Both Nine Species populations use the same
native predictions. Preserve the reference chemistry and saved mass-match flags.

## Render

Run from the repository root with the locked environment (`uv sync --locked
--extra dev`). The shared figure styling requires Arimo, including its bold
weight. Use a fresh output directory to retain the reviewed artifacts:

```bash
export CAMPAIGN_ROOT="$PWD/outputs/benchmark/checkpoint_861759"
export FIGURE_OUTPUT_ROOT="$CAMPAIGN_ROOT/reproduced_figures"
export BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/species"

uv run --no-sync python -m experiments.benchmark.compositing.render_benchmark \
  --pseudo-fdr 0.05 \
  --figure-data "$CAMPAIGN_ROOT/figures/species_hla/cache/base_figure_data.zip" \
  --output-dir "$FIGURE_OUTPUT_ROOT/species_hla"

uv run --no-sync python -m experiments.benchmark.compositing.render_regime_curves \
  --figure-data "$CAMPAIGN_ROOT/figures/species_hla/cache/base_figure_data.zip" \
  --psm-root "$CAMPAIGN_ROOT/scored/species" \
  --output-dir "$FIGURE_OUTPUT_ROOT/supplementary"

uv run --no-sync python -m experiments.benchmark.nine_species_composite \
  --config experiments/benchmark/config/checkpoint_861759_nine_species.json \
  --output-dir "$FIGURE_OUTPUT_ROOT/nine_species"
```

The [Nine Species configuration](config/checkpoint_861759_nine_species.json)
resolves paths relative to its own directory. Copy and edit it when the retained
campaign lives elsewhere. Rendering reads existing bootstrap products and fails
if required populations or models are missing.

The main figure uses `MassRecallAtFDR.find_recall_at_fdr`, shared with
`alphanovo.cli.pseudo_fdr`. It selects the last complete score tie with cumulative
mass precision at least 95%. Bars count all PSMs passing that inclusive cutoff,
including incorrect predictions; the discovery CLI's later label-disagreement
filter is not part of this benchmark. Count selection uses finite scores and
nonempty predictions. The separate regime curves include infinite scores and
every distinct score threshold. Main precision intervals use 5,000 paired
reference-backbone bootstrap draws, seed 42, conditional on the selected cutoff.

The main PDF remains 510.236 × 336.005 pt. Both Nine Species exports use the
manuscript's 508.24 × 480.88 pt canvas. The renderer centers the artwork without
scaling axes, fonts or strokes; no TeX padding step is needed. Model labels sit
below the axes. The full composite corresponds to manuscript Supplementary
Figure S5; the strict composite and regime curves are separate exports.

## Outputs and verification

Each stem below has a `.pdf` and `.png` under `FIGURE_OUTPUT_ROOT`:

- `species_hla/benchmark_composite`
- `supplementary/regime_curves`
- `nine_species/nine_species_composite_leaked`
- `nine_species/nine_species_composite_deleaked`

Compare `species_hla/statistics.csv` and `score_intervals.csv` with the retained
main outputs. AlphaNovo's retained PSM counts are 17,189 for pooled nontryptic,
4,723 for phospho-enriched and 7,841 for tryptic benchmarks. Compare the
supplementary curve tables and Nine Species `peptide_bar_statistics.csv` with
their retained equivalents. Review PDF and PNG text, markers, labels and canvas
bounds visually. PDF metadata timestamps need not match.

These commands only write the selected output directory. They do not copy files
to the manuscript or shared figure directory. PTM and training-proximity panels
are outside this recipe; their pending inputs have not been substituted.

## Producing inference

Checkpoint:
`/fs/pool/pool-mann-borgwardt/alphanovo/checkpoints/861759/model-epoch07-step091472-peprecall0.5983.ckpt`.
The resolved HLA settings are retained in
`resume/inference/69/.hydra/config.yaml`. The campaign used both decoders with
10 beams per decoder, 20 pooled returned candidates and rank 0 for scoring.
`model.decode_direction=c_to_n` is the default direction, not a restriction to
one decoder. Prediction was constrained with `use_constraints=false`, precursor
window matching, isotope errors `[0, 1]`, minimum peptide length 6, maximum length
100 and temperature 1. Preprocessing used minimum intensity 0, 800 peaks, m/z
50–2500, precursor removal tolerance 2 and maximum charge 10. Batch size was 32,
precision `bf16-mixed`, and `varlen=false`. Annotation and spectral-library
export were disabled; all candidate ranks 0–19 were validated. The
[benchmark inference preset](run_alphanovo.yaml) retains the annotation-off
behavior without changing the saved candidates.
