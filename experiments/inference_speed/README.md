# Inference speed

Compares AlphaNovo with the benchmark competitors on peptide recall against end-to-end
throughput (spectra/s) for the four held-out `five_deleaked` species, all timed on one GPU type.
Each configuration is timed across batch sizes and shown at its fastest batch. Competitors keep
their benchmark decoding settings, so their recall is the scored benchmark value. AlphaNovo appears
once per beam width K, with lower axes that resolve its recall differences; K = 10 is the benchmark
setting, and other widths are scored from their own decode of the species. Throughput is
differential: the spectrum difference between a small and a large nested subset divided by the
difference in wall time, so fixed costs such as model loading cancel.

`speed_recall_frontier.py` renders one panel per species with the Pareto frontier of throughput
and recall. It reads `plot_data.csv` from the shared reference, whose README documents the timing
protocol and keeps the measurement code:

```bash
uv run python -m experiments.inference_speed.speed_recall_frontier
```

Output defaults to `results/inference_speed/`. Pass
`--out-dir /fs/pool/pool-mann-borgwardt/alphanovo/benchmark_runtime/speed_frontier/figures`
to update the shared reference.
