# Ablation figures

Compare peptide recall across training variants and inference settings. Recall
is the fraction of all evaluated spectra whose top candidate matches the
reference peptide by residue mass with a score of at least zero, the same
measure as each evaluation's `validation.json`.

[labels.py](../labels.py) lists the compared rows: the training variants with
the `holdouts` profile and the baseline's inference profiles. Single-decoder
rows rank one decoder's candidates from the `joint_beams_20` run, which keeps
all 20 beams of both decoders. A row enters a dataset's column once its
evaluation has written `validation.json`; missing rows are logged.

Run from the repository root after completing [inference](../inference/README.md):

```bash
study_root=/dais/fs/scratch/phih/alphanovo/ablations/baseline1009357
uv run --no-sync python -m experiments.ablations.figures.plot recall \
  --study-root "$study_root" --output "$study_root/figures/intervals.csv"
uv run --no-sync python -m experiments.ablations.figures.plot render \
  --intervals "$study_root/figures/intervals.csv" --output-root "$study_root/figures"
```

`render` writes `forest.pdf`, with one column per dataset and a broken x-axis
when rows such as MassIVE-KB training fall far below the rest, and
`beam_curve.pdf`, recall against beams per decoder.

The 95% percentile intervals resample I/L-normalized reference backbones with
replacement, sharing draws across the rows of a dataset. They describe
evaluation-sample uncertainty for fixed checkpoints; training-seed variability
is not estimated.
