# Mirror plots

`scripts/mirror_plot.py` draws measured fragment intensities above the corresponding AlphaPeptDeep prediction.
It uses the same mirror and sequence coverage panels as the paper figures. Run the script from a clone of
the repository with [uv](https://docs.astral.sh/uv/).

## Individual DDA spectra

Use the `spectra.tsv` report from `alphanovo discover`. Supply the exact unmodified sequence as AlphaNovo spelled
it in `peptide_prediction_detokenized`. Each retained spectrum gets its own plot.

```bash
uv run --python 3.12 --locked scripts/mirror_plot.py results/unknown/spectra.tsv \
  --sequence RLATVLPGLEV --instrument QE --nce 27 --output-dir figures/ebv
```

Run this from the same directory as discovery so the prediction paths resolve. The script reads the HDF file
in the `spectra/` folder beside each prediction CSV. It uses `source_file` and `spec_idx` to retrieve a single
Thermo scan or Bruker precursor. Compressed prediction tables work with the same HDF layout.

The report stores the prediction, charge and spectrum ID. Supply the instrument and the normalized collision
energy used for intensity prediction. A Bruker collision energy in eV has different units from model NCE.

The mirror aligns both halves at theoretical m/z and scales each to its tallest displayed peak. The upper
half shows only matched peaks. The DDA output includes an editable PDF, an SVG and two tables. The
`_fragments.csv` table lists the measured `apex_mz` and error for each match, and the `_peaks.csv` table
contains every recorded peak. The receipt lists predictions outside the first and last measured peaks and
the fraction of total intensity accounted for by the matches, counting each matched m/z once.

## PRM and DIA

For Thermo raw files the script selects MS2 scans by isolation window and draws three panels:

- the measured fragment intensities above the predicted ones, each scaled to its own maximum;
- the mass error of each fragment in its most intense scan;
- the fragment chromatograms.

```bash
uv run --python 3.12 --locked scripts/mirror_plot.py run.raw targets.csv \
  --instrument Exploris --observed-label PRM --output-dir outputs/my_peptides
```

uv installs the versions in `scripts/mirror_plot.py.lock` into a separate environment; `uv sync` is not needed. The
first run also downloads the AlphaPeptDeep models and, on macOS and Linux without a .NET 8 runtime, Microsoft's
runtime, which Thermo's file reader requires.

`targets.csv` lists one peptide per row:

```csv
sequence,mods,mod_sites,charge,rt_start_min,rt_stop_min
DRVYIHPF,,,2,30.4,31.0
GILFVGSGVSGGEEGAR,Label:13C(6)15N(4)@R,17,2,41.2,41.9
YICDNQDTISSK,Carbamidomethyl@C;Label:13C(6)15N(2)@K,3;12,2,22.5,23.1
```

- `rt_start_min` and `rt_stop_min` are the peak boundaries in minutes, for example from Skyline.
- `mods` uses alphabase names and `mod_sites` the residue positions, both separated by `;`. Residues count from 1, and
  0 is the N terminus. No modification is assumed, so alkylated cysteines must be listed.

`--instrument` selects the prediction for the instrument type and can change it considerably. The collision energy comes
from the raw file unless `--nce` sets it. `--help` lists the other options.

### PRM and DIA output

Files are numbered by target row, such as `001_DRVYIHPF_2`:

- `.pdf`: the figure, with editable text;
- `_fragments.csv`: measured and predicted intensity and mass error of every fragment;
- `_xic.csv`: the chromatograms;
- `receipt.json`: the AlphaNovo commit, package versions, checksums of the raw file and prediction model, and the
  settings and result of every target.

## Reading the plots

Targets without a matching scan or fragment are logged, recorded in the receipt with the reason, and make the script exit
with an error after the others are drawn.

The figure shows singly and doubly charged b and y ions with a predicted intensity above 1% of the highest. A predicted
fragment that was not measured stays in the lower half and counts as zero in the Pearson correlation. Fragments outside
the recorded m/z range are left out. Peak labels cover singly charged fragments and are omitted where they would overlap
the label of a taller peak; the chromatogram legend lists every measured fragment.

## Cite

Cite AlphaNovo with the commit in `receipt.json`, and AlphaPeptDeep for the predictions:

- Lebedev, M., Hartout, P. et al. Revealing the hidden proteome with AlphaNovo. bioRxiv (2026).
  https://doi.org/10.64898/2026.12.17.774742
- Zeng, W.-F. et al. AlphaPeptDeep: a modular deep learning framework to predict peptide properties for proteomics.
  Nat. Commun. 13, 7238 (2022). https://doi.org/10.1038/s41467-022-34904-3
