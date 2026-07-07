# Metaproteomics figures

## OXA-48 / OXA-162 mirror plots

`oxa_mirror_plots.py` generates experimental-vs-predicted MS2 mirror plots for
β-lactamase (OXA-48 / OXA-162) peptides recovered by AlphaNovo de novo sequencing
on the janko carbapenemase DDA samples.

- **Experimental spectra** — AlphaNovo speclib HDFs.
- **Predicted spectra** — AlphaPeptDeep (analysis-only dependency).
- **Plotting** — `alphanovo.utils.spectrum_mirror` (reusable, predictor-agnostic).

`peptdeep` pins `numpy<2` and therefore conflicts with the main alphanovo
environment; run the script from a **dedicated** environment that has `peptdeep`,
`matplotlib`, and this repo importable, e.g.:

```bash
uv venv --python 3.11 .venv_peptdeep
uv pip install --python .venv_peptdeep/bin/python peptdeep matplotlib
PYTHONPATH=. .venv_peptdeep/bin/python figures/metaproteomics/oxa_mirror_plots.py
```

The reusable plotting module (`alphanovo.utils.spectrum_mirror`) has no such
constraint — it depends only on numpy/pandas/h5py/matplotlib. The PNGs in `plots/`
are the committed outputs.

Outputs land in `plots/`. `janko_oxa_samples.tsv` maps plate wells to their
carbapenemase and AlphaNovo prediction CSV.

**Key result:** for the OXA-162 sample (A12) the spectrum matches `AQLVTWLK`
(spectral angle 0.90) far better than the de novo `AQLVTWMK` call (0.39), indicating
the L→M is a de novo mis-call rather than a real OXA-162 variant residue. OXA-48
confirmation peptides (e.g. `TEPTLNTAIPGDPR`) mirror cleanly against peptdeep.
