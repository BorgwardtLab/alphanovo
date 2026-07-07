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

**Mirror plots (`oxa_mirror_plots.py`)** are a *consistency* check — experimental vs
peptdeep for the called sequence. Useful, but they do not by themselves localize a
variant, because they never test the competing residue. Example: for A12 the spectrum
matches `AQLVTWLK` (spectral angle 0.90) far better than the de novo `AQLVTWMK` (0.39),
flagging that L→M as a de novo mis-call.

## Single-residue variant localization

`oxa_variant_localization.py` is the *discriminating* test behind the manuscript's
OXA-48/OXA-162 variant call. On one spectrum it compares the called sequence to the
alternative-residue hypothesis and scores only the fragment ions that **span** the
variant position (their masses differ by Thr−Ala = 30 Da). It is mass-based
(`alphanovo.utils.spectrum_mirror.localize_variant` / `theoretical_by_ions`), so it
needs **no peptdeep** and runs in the main alphanovo environment:

```bash
python figures/metaproteomics/oxa_variant_localization.py
```

**Key result:** the OXA-162 spectrum (A12 / MMC-K-0266, `TGYSARIEPK`) localizes to
**Ala** — 12 variant-spanning ions match the Ala masses at ~1 ppm vs 2 for Thr — and
the OXA-48 spectrum (C12 / MMC-K-0051, `AKTGYSTRIEPK`) localizes to Thr. These are the
exact peptides the manuscript cites (0.963 and 0.992), verified against our inference.
