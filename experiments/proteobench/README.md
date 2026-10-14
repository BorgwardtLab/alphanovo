# ProteoBench DDA-HCD comparison

This adds official ProteoBench export, scoring and comparison figures to the
[benchmark workflow](../benchmark/README.md). Use its existing preparation,
native AlphaNovo runner and saved alphabet contract. Inputs must retain the
official spectrum IDs, including scan zero; other benchmark cells are different
populations. Keep artifacts under ignored `outputs/proteobench/`.

Export every native prediction CSV using the alphabet that produced its token IDs:

```bash
uv run --no-sync python -m experiments.proteobench.dda adapt \
  --predictions PREDICTIONS.csv --alphabet-contract ALPHABET.json \
  --output outputs/proteobench/predictions/dda_custom.csv
```

Repeat `--predictions` for additional files. The adapter selects beam zero,
preserves peptide confidence and exports initial pyro-Q as `[UNIMOD:385]-Q`,
matching the official reference. Its prefix and Q share the original Q-token
confidence. Internal pyro-Q, pyro-E and already-prefixed forms remain unchanged.
Standalone C-terminal annotations retain their chemistry without adding a
position absent from the official amino-acid tokenizer. The shared benchmark
scorer already treats equivalent pyro-Q spellings identically.

Score against the official ground truth and species peptide sets from the
[ProteoBench DDA-HCD resource](https://proteobench.cubimed.rub.de/denovo_DDA_HCD),
placed under `outputs/proteobench/inputs/dda/`:

```bash
git clone https://github.com/Proteobench/ProteoBench.git outputs/proteobench/references/ProteoBench
git -C outputs/proteobench/references/ProteoBench checkout --detach cdbbe5506b1a23206a043ea36d88de08963233fd
uv run --no-sync --with ./outputs/proteobench/references/ProteoBench \
  python -m experiments.proteobench.dda score \
  --custom-csv outputs/proteobench/predictions/dda_custom.csv \
  --inputs outputs/proteobench/inputs/dda \
  --source outputs/proteobench/references/ProteoBench \
  --output outputs/proteobench/results/dda
```

Native scoring retains the full reference denominator, including missing
predictions. Recall uses all reference spectra; precision uses reported
predictions. AUC integrates native precision against coverage before display
downsampling. The scorer writes peptide/amino-acid mass and exact metrics,
species results and the native intermediate table.

Render the public comparison from its pinned submissions and one AlphaNovo result:

```bash
git clone https://github.com/Proteobot/Results_denovo_lfq_DDA_HCD.git outputs/proteobench/references/comparison_dda
git -C outputs/proteobench/references/comparison_dda checkout --detach 6d6e1dab90293ebe37d57880968e16d929c16687
uv run --no-sync python -m experiments.proteobench.plots \
  --root outputs/proteobench --output outputs/proteobench/results/comparison
```

`--metrics` selects an AlphaNovo metrics JSON relative to `--root` or absolute.
For the saved run, use `--metrics results/dda_pyro_normalized/metrics.json`;
`results/dda/` holds its historical uncorrected result. Preserve both artifacts.
Corrected recall is 77.1120% across 779,879 spectra, with native AUC 0.940354.
The plots include a combined comparison, standalone panels and legend, editable
PDF/SVG exports, a CSV and input hashes. Use a fresh output directory.

Public submissions retain their original training, decoding and scoring settings.
Checkpoint training overlap is unverified, so this comparison does not establish
held-out generalization. Results remain local; this workflow does not submit to
the public leaderboard.
