# Manuscript Figure 3

`trustability_figure.py` renders Figure 3 in
`manuscripts/nature_biotech/build/sn-article.pdf`. Panel f uses DIA evidence.
Tables and figures are stored on the shared filesystem. Run from the repository root:

```bash
uv run --frozen --extra dev --extra dark-immunopeptidome python -m experiments.trustability.trustability_figure
```

Install missing Arimo fonts from
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/inputs/fonts/` through the system font
manager.

Every script in this directory reads `figures.yaml` from this directory; `--config`
selects another file. Its `mpnst` section holds the MPNST search inputs, the Figure 6
configuration whose `mpnst_detections.csv` defines the population, the evidence, table and
exemplar directories, and the selection settings, including the panel f exemplar. Its `figure3` section holds the renderer's inputs, output directory and
per-peptide filter. `figure_layouts.yaml` holds the page size, column and row
dimensions, letter rows, fragment label offsets, chromatogram legend and the panel j
axis maximum; panel a's diagram dimensions stay in `trustability_figure.py`. Relative
paths resolve from the configuration file's directory, so a copy kept elsewhere sets
`layout:` to the absolute path of this directory's `figure_layouts.yaml`.

As configured, the renderer reads `panel_bcde_calibration.csv` from
`/fs/pool/pool-mann-projects/Lebedev/entrapment/analysis/intact_screened/`, the panel g–j tables from
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/updates/20261027_figure3/` and the
panel f exemplar from its `exemplar/` subdirectory.
It writes `trustability_figure.pdf` and `trustability_figure.png` to `results/trustability/`.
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

- `JBMR/`: 18 screened search reports and their 18 entrapment receipts.
- `HumanP1/mpnst_beam10_window_bags/`: the MPNST report, spectral library and extension manifest.
- `HumanP1/DIA/raw/`: the 23 MPNST DIA raw files.
- `fig6_mpnst/updates/20261024_pr287_review/tables/mpnst_detections.csv`: the Figure 6
  population table that the configured Figure 6 run wrote.
- `fig6_mpnst/updates/20261024_pr287_review/inputs/figure3/`: the DIA evidence that `prep`,
  `slice` and `merge` recorded, which `tables.py` reads.

These 69 inputs are listed in `inputs.sha256`:

```bash
sha256sum --check experiments/trustability/inputs.sha256
```

`setfacl -R -m g:b_borgwardt:rwx` was applied to these files and verified.
Their parent directories within `Lebedev` also grant `b_borgwardt:rwx`.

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
uv run --frozen --extra dev --extra dark-immunopeptidome python -m experiments.trustability.trustability_figure
```

The slicer uses 30 ppm, predicted fragment intensity >0.01 and b/y ions; the precursor
is evaluated in its best-PEP run. Panel f uses the FSETRTGTY 2+ exemplar
in run `20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_2_C10`.

## Populations and summaries

Panels b–e use the `intact_screened_*` cross-species searches, which search the appended
candidates and entrapments undigested in their AlphaNovo-predicted forms: nine foreign and nine
shuffled panels. `experiments/entrapment/panel_bcde_calibration.py` counts distinct I/L-equivalent
peptides of length ≥9, excludes reference-shared assignments, and writes per-panel FDP
estimates. `experiments/entrapment/calibration.py` averages those estimates across panels
when drawing the curves.
Foreign entrapment ratios are measured after filtering (0.952–1.067); shuffled ratios are
one. The paired estimator ranks by PEP. Panels d/e additionally require PEP ≤0.01 at
every q-value threshold. At q≤0.01 the combined estimates are 1.12%/0.76% before and
0.48%/0.07% after that filter, with 89.64% pooled retention.

`experiments.entrapment.workflow` writes new searches under
`/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR`. The calibration curves use the
`intact_screened_*` reports under `dark/JBMR/<species>/`.

Panels f–j use the Figure 6 MPNST search
`dark/HumanP1/mpnst_beam10_window_bags/`.
Acceptance requires PEP <0.01 and stripped length ≥9; q-value is unrestricted.
The `mpnst_detections.csv` of the Figure 6 configuration defines the canonical and
noncanonical populations after I/L normalization, so the panels follow a Figure 6 rerun;
source matches and peptides outside the matrix are excluded. The noncanonical population
contains 771 peptides, including 60 reference-resolved predictions. `tables.py` stops and
lists the missing selections when the recorded evidence lacks a selected precursor.

| Panel | Function | Noncanonical | Canonical |
| --- | --- | --- | --- |
| g, bond coverage | `panel_g_sequence_coverage.coverage_table` | 832 precursors; median 88% | 30,589; median 88% |
| h, RT | `panel_hj_rt_cv.retention_time_table` | 832 precursors; r=0.960 | 30,589; r=0.967 |
| i, fragment correlation | `panel_i_fragment_agreement.fragment_agreement_table` | 832 precursors; median r=0.83 | 30,585; median r=0.76 |
| j, repeat-injection CV | `panel_hj_rt_cv.cv_table` | 770 precursor–well groups; median 20% | 28,798; median 19% |

Panel h uses median observed RT across accepted runs, compared with the library prediction
for the best-PEP spelling. Panels g/i use the best-PEP run. Panel i requires at least four
shared fragments, excluding four canonical precursors from the g/h population. Panel j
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
