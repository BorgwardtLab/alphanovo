# Paper benchmark figures

Render Figure 2, the regime-curve and score-density supplements and both Nine Species composites
from the checkpoint 1009357 benchmark scores.

## Inputs

The shared suite holds the species scores under `scored/species/` and the HLA
references, scores, predictions and binding annotations selected by
`config/hla.json`. Nine Species uses the suite's
`config/nine_species/figure.json` for the full and strict held-out populations.
See the [suite README](/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite/README.md).

## Render

Start in the AlphaNovo checkout with the locked environment and the Arimo font
installed. The HLA cohorts record paths relative to the suite root, so the
Figure 2 command loads the renderer from the checkout and resolves its inputs
from the suite. All four commands write to the specified output directories.

```bash
export CAMPAIGN_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/benchmark_suite
export FIGURE_OUTPUT_ROOT="$PWD/outputs/benchmark_report/reproduced_figures"
export BENCHMARK_SUITE_ROOT="$CAMPAIGN_ROOT/scored/species"
export BENCHMARK_CONFIG_ROOT="$PWD/experiments/benchmark/config"
export HLA_CAMPAIGN_CONFIG="$CAMPAIGN_ROOT/config/hla.json"

uv run --no-sync python - --refresh-data --pseudo-fdr 0.05 \
  --output-dir "$FIGURE_OUTPUT_ROOT/species_hla" <<'PY'
import os
from experiments.benchmark.compositing.render_benchmark import app

os.chdir(os.environ["CAMPAIGN_ROOT"])
app()
PY

uv run --no-sync python -m experiments.benchmark.compositing.render_regime_curves \
  --figure-data "$FIGURE_OUTPUT_ROOT/species_hla/cache/base_figure_data.zip" \
  --psm-root "$BENCHMARK_SUITE_ROOT" \
  --output-dir "$FIGURE_OUTPUT_ROOT/supplementary"

uv run --no-sync python -m experiments.benchmark.compositing.render_score_densities \
  --before AlphaNovo --after AlphaNovo-head \
  --psm-root "$BENCHMARK_SUITE_ROOT" \
  --output-dir "$FIGURE_OUTPUT_ROOT/score_densities"

uv run --no-sync python -m experiments.benchmark.nine_species_composite \
  --config "$CAMPAIGN_ROOT/config/nine_species/figure.json" \
  --output-dir "$FIGURE_OUTPUT_ROOT/nine_species"
```

## Outputs and verification

Each renderer writes an editable PDF and a PNG preview. Figure 2 saves its
accepted PSM counts in `statistics.csv` and the score bounds for nonempty
selections in `score_intervals.csv`. The selection rule is defined in the
[evaluation methods](methodology.md#matching-and-denominators).
The score-density supplement saves its separation and acceptance counts in
`score_densities/score_densities.csv` and the plotted calibration points in
`score_densities/calibration_bins.csv` and `score_densities/calibration_zoom_bins.csv`.

Compare the regime curves in `supplementary/plotted_curves.csv` and the full
and held-out estimates in `nine_species/peptide_bar_statistics.csv` with the
corresponding suite tables by benchmark population and model.

## Producing inference

The suite retains `inputs/checkpoint/model-epoch07-step115000-peprecall0.6207-shared-mass-basis.ckpt`.
The PTM and Nine Species candidates come from [`run_alphanovo.yaml`](run_alphanovo.yaml)
with `model.decode_direction=c_to_n model.varlen=false`; the suite README records the
source of the species and held-out HLA candidates. For the decoder settings and
candidate selection, see [AlphaNovo inference](methodology.md#alphanovo-inference).
