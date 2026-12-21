# Mirror plots

`scripts/mirror_plot.py` compares measured peptides in a Thermo raw file with their AlphaPeptDeep predictions. It selects
MS2 scans by isolation window, so it reads targeted (PRM) and DIA runs. For each peptide it draws three panels:

- the measured fragment intensities above the predicted ones, each scaled to its own maximum;
- the mass error of each fragment in its most intense scan;
- the fragment chromatograms.

## Run

The script needs a clone of the repository and [uv](https://docs.astral.sh/uv/):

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

## Output

Files are numbered by target row, such as `001_DRVYIHPF_2`:

- `.pdf`: the figure, with editable text;
- `_fragments.csv`: measured and predicted intensity and mass error of every fragment;
- `_xic.csv`: the chromatograms;
- `receipt.json`: the AlphaNovo commit, package versions, checksums of the raw file and prediction model, and the
  settings and result of every target.

Targets without a matching scan or fragment are logged, recorded in the receipt with the reason, and make the script exit
with an error after the others are drawn.

The figure shows singly and doubly charged b and y ions with a predicted intensity above 1% of the highest. A predicted
fragment that was not measured stays in the lower half and counts as zero in the Pearson correlation. Fragments outside
the recorded m/z range are left out. Peak labels cover singly charged fragments and are omitted where they would overlap
the label of a taller peak; the chromatogram legend names every measured fragment.

## Cite

Cite AlphaNovo with the commit in `receipt.json`, and AlphaPeptDeep for the predictions:

- Lebedev, M., Hartout, P. et al. Revealing the hidden proteome with AlphaNovo. bioRxiv (2026).
  https://doi.org/10.64898/2026.12.17.774742
- Zeng, W.-F. et al. AlphaPeptDeep: a modular deep learning framework to predict peptide properties for proteomics.
  Nat. Commun. 13, 7238 (2022). https://doi.org/10.1038/s41467-022-34904-3
