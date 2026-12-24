# Manuscript Figure 3

`trustability_figure.py` renders Figure 3 in
`manuscripts/nature_biotech/build/sn-article.pdf`. Panel f uses DIA evidence.
Tables and figures are stored on the shared filesystem. Run from the repository root:

```bash
uv run --frozen --extra dev --extra analysis python -m experiments.trustability.trustability_figure
```

Install missing Arimo fonts from
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/inputs/fonts/` through the system font
manager.

Every script in this directory reads `figures.yaml` from this directory; `--config`
selects another file. Its `mpnst` section holds the MPNST search inputs, the Figure 6
`mpnst_detections.csv` that defines the population, the evidence, table and
exemplar directories, and the selection settings, including the panel f exemplar. Its `figure3` section holds the renderer's inputs, output directory and
per-peptide filter. `figure_layouts.yaml` holds the page size, column and row
dimensions, letter rows, fragment label offsets, chromatogram legend and the panel j
axis maximum; panel a's diagram dimensions stay in `trustability_figure.py`. Each script
loads the configuration with Hydra's compose, which takes `figure_layouts.yaml` from the
configuration file's directory, so a copy kept elsewhere needs a copy of that file beside
it. Relative paths resolve from the repository root.

As configured, the renderer reads `panel_bcde_calibration.csv` and `panel_bcde_intervals.csv`
from the ignored `results/entrapment/pseudo_fdr_intact/`, which the DIA sweep writes from the
existing searches:

```bash
uv run --frozen python -m experiments.entrapment.panel_bcde_calibration --panel-prefix pseudo_fdr_intact --out-dir results/entrapment/pseudo_fdr_intact
```

It reads the panel g–j tables from `mpnst.outputs.tables` in `figures.yaml` and the
panel f exemplar from its `exemplar/` subdirectory.
It writes `trustability_figure.pdf` and `trustability_figure.png` to `results/trustability/`.
With `--intervals` it writes `trustability_figure_ci95.pdf` and `.png` and shades, in panels
b–e, the within-search bootstrap interval of the mean over the nine searches at each q-value
cutoff. The band describes how precisely these nine searches estimate their mean FDP, not how
FDP varies across other target species. `alphanovo/entrapment/intervals.py` describes the
resampling; searches without entrapment discoveries add no variability, so the shuffled,
PEP-filtered band understates the uncertainty of its mean.
Generated CSVs, receipts and figures are excluded from Git.
The renderer uses `alphanovo.utils.figures.figure.apply_panel_style` and the shared
fragment drawing in `alphanovo.utils.figures.spectra`, matching Figure 6. It retains
the panel arrangement and measures text and legends to fit the page. Outputs retain
editable Arimo text and are checked for canvas overflow and text sizes.

The panel j table groups I/L-equivalent **modified** sequences at each charge, keeps
the lowest-PEP row per run, and requires three distinct runs within the same
cell-line/IFNg condition. A copy of `figures.yaml` with other `mpnst` output directories
keeps separate evidence and tables without replacing shared inputs; the renderer's
`figure3` inputs follow it.

## Data and access

Source data are under `/fs/pool/pool-mann-projects/Lebedev/dark/`:

- `JBMR/`: the 18 `pseudo_fdr_intact_*` search reports and their 18 entrapment receipts.
- `HumanP1/mpnst_beam10_window_bags/`: the MPNST report, spectral library and extension manifest.
- `HumanP1/DIA/raw/`: the 23 MPNST DIA raw files.
- `fig6_mpnst/updates/20261024_pr287_review/tables/mpnst_detections.csv`: the Figure 6
  population table of the MPNST search above.
- `fig6_mpnst/updates/20261024_pr287_review/inputs/figure3/`: the DIA evidence that `prep`,
  `slice` and `merge` recorded, which `tables.py` reads.

## Regenerate the tables

From the repository root:

```bash
uv run --frozen python -m experiments.entrapment.panel_bcde_calibration
uv run --frozen python -m experiments.trustability.panel_i_fragment_agreement prep
```

`prep`, `slice` and `merge` write the DIA evidence to the `mpnst` work directory, which as
configured holds the evidence recorded for the manuscript; `tables.py` writes the panel g–j
tables and `dia_evidence.py exemplar` the panel f files to the directories above.
Raw slicing requires Python 3.11, the dependencies pinned in `raw_requirements.txt`,
AlphaPeptDeep's standard pretrained models, and the `notebooks/src` slicer from
GeorgWa/alphadia-validate at revision
`a36f0fc15f777165229b241faa527d2e335b8f68`:

```bash
git clone --no-checkout https://github.com/GeorgWa/alphadia-validate.git data/alphadia-validate
git -C data/alphadia-validate fetch origin a36f0fc15f777165229b241faa527d2e335b8f68
git -C data/alphadia-validate checkout a36f0fc15f777165229b241faa527d2e335b8f68
export PYTHONPATH="$PWD/data/alphadia-validate/notebooks"
export DOTNET_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8
export PYTHONNET_RUNTIME=coreclr
export ALPHARAW_DOTNET_RUNTIME=coreclr
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 --array=0-22%4 \
  --wrap='uv run --no-project --python 3.11 --with-requirements experiments/trustability/raw_requirements.txt python -m experiments.trustability.dia_evidence slice --part "$SLURM_ARRAY_TASK_ID" --n-parts 23'
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 \
  --wrap='uv run --no-project --python 3.11 --with-requirements experiments/trustability/raw_requirements.txt python -m experiments.trustability.dia_evidence exemplar'
```

Use a short writable temporary directory for Python multiprocessing's Unix sockets.
`DOTNET_ROOT` points to the shared .NET installation. Prediction runs in the
main process to avoid a Thermo runtime hang during worker shutdown.
After the jobs finish:

```bash
uv run --frozen python -m experiments.trustability.panel_i_fragment_agreement merge
uv run --frozen python -m experiments.trustability.tables
uv run --frozen --extra dev --extra analysis python -m experiments.trustability.trustability_figure
```

The slicer uses 30 ppm, predicted fragment intensity >0.01 and b/y ions; the precursor
is evaluated in its best-PEP run. Panel f uses the FSETRTGTY 2+ exemplar
in its best-PEP run, `20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_2_C10`.

## Populations and summaries

Panels b–e use the `pseudo_fdr_intact_*` cross-species searches, which search the appended
peptides intact: nine foreign and nine shuffled panels.
`experiments/entrapment/panel_bcde_calibration.py` counts distinct I/L-equivalent peptides of
length 9–30, excludes reference-shared assignments, and writes per-panel FDP estimates. `experiments/entrapment/calibration.py` averages those estimates across panels
when drawing the curves.
After length filtering, foreign entrapment ratios range from 0.959 to 1.083 and
shuffled ratios are one. The paired estimator ranks by PEP. Panels d/e additionally
require PEP ≤0.01 at every q-value threshold. At q≤0.01 the mean combined FDP is
1.42% for foreign and 0.58% for shuffled entrapment. With the PEP filter these means
are 0.56% and 0.06%, respectively. Across both arms the filter retains 48,341 of
53,166 accepted target peptides counted across searches (90.92%).

`experiments/entrapment/intact.py` runs these searches under `dark/JBMR/`; the entrapment
README lists its commands.

Panels f–j use the Figure 6 MPNST search
`dark/HumanP1/mpnst_beam10_window_bags/`.
Acceptance requires PEP ≤0.01 and stripped length ≥9; q-value is unrestricted.
The configured `mpnst_detections.csv` defines the canonical and noncanonical populations
after I/L normalization. Source matches and peptides outside the matrix are excluded. The noncanonical population
contains 771 peptides, including 60 reference-resolved predictions. `tables.py` stops and
lists the missing selections when the recorded evidence lacks a selected precursor.

| Panel | Function |
| --- | --- |
| g, bond coverage | `panel_g_sequence_coverage.coverage_table` |
| h, RT | `panel_hj_rt_cv.retention_time_table` |
| i, fragment correlation | `panel_i_fragment_agreement.fragment_agreement_table` |
| j, repeat-injection CV | `panel_hj_rt_cv.cv_table` |

Panel h uses median observed RT across accepted runs, compared with the library prediction
for the best-PEP spelling. Panels g/i use the best-PEP run. Panel i correlates every
fragment of a precursor's spectral-library entry with its measured intensity, so g, h and i
share one population. The slicer extracts its own AlphaPeptDeep prediction above 1% relative
intensity and keeps fragments with positive area, so a library fragment absent from the
extraction counts as zero whether it had no signal or was not extracted. Panel j
requires three positive quantities per precursor and well.

Panel f reads `panel_f_dia_fragments.csv`, `panel_f_dia_xic.csv` and
`panel_f_dia_evidence_receipt.json`, all written by `dia_evidence.py exemplar`.
Its mirror compares normalized XIC-integrated DIA fragment intensities with the
AlphaPeptDeep predictions used for that extraction (r=0.9900). The mass-error strip,
co-elution plots and PEP refer to the same DIA identification of the unassigned peptide
FSETRTGTY.

## Verification

The mirror, fragment mass errors and chromatograms use the same recorded DIA extraction.
Compare regenerated scientific tables with the approved inputs before reviewing styling.
Figure 3, Figure 6 and the DDA supplement are checked for readable labels, aligned plots and page overflow.
