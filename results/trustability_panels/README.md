# Manuscript Figure 3

`trustability_figure.py` renders the figure in
`manuscripts/nature_biotech/build/sn-article.pdf` (page 7, captured 2026-09-14).
The panel tables are committed beside the renderer. From the repository root:

```bash
uv run --frozen --extra dev --with pymupdf==1.28.2 python results/trustability_panels/trustability_figure.py
```

Install the Arimo fonts from
`/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure/fonts/` through the system font
manager if Arimo is not already installed. DejaVu Sans is supplied by Matplotlib.

The outputs are `results/trustability_panels/trustability_figure.pdf` and
`results/trustability_panels/trustability_figure.png`; `--out-dir` changes their directory.
The renderer preserves the article's layout, fonts and PDF placement. It draws every
panel from its tables without importing the manuscript or an archived figure.

## Data and access

The input snapshots, raw-reader code and runtime are in
`/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure/`:

- `tables/`: copies of the committed panel tables and receipts.
- `mpnst_detections.csv`: the Figure 6 population, including reference-resolved predictions.
- `dia_agreement_work/`: accepted precursors, search report, predicted grids and all 23 raw slices.
- `alphadia_validate/`: the required `notebooks/src` modules from
  MannLabs/alphadia-validate revision `a36f0fc15f777165229b241faa527d2e335b8f68`.
- `peptdeep/pretrained_models/` and `dotnet/`: prediction weights and the Thermo reader runtime.
- `article.pdf` and `figure.pdf`: the captured article and its Figure 3 artwork.

The upstream reports, spectral library, extension manifest, DDA predictions and DIA raw
files are copied under `/fs/pool/pool-mann-borgwardt/Lebedev/dark/`. Every required file is
listed in `inputs.sha256`, including the shared snapshots:

```bash
sha256sum --check results/trustability_panels/inputs.sha256
```

`setfacl -R -m g:b_borgwardt:rwx` was applied to these inputs. Their parent directories
also grant `b_borgwardt:rwx`; effective access was checked with `getfacl`.

## Regenerate the tables

```bash
D=results/trustability_panels
S=/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure
uv run --frozen python "$D/panel_bcde_calibration.py"
uv run --frozen python "$D/panel_hj_rt_cv.py"
uv run --frozen python "$D/panel_i_fragment_agreement.py" prep
cp "$S"/dia_agreement_work/observed_part_*.parquet "$D/dia_agreement_work/"
uv run --frozen python "$D/panel_i_fragment_agreement.py" merge
uv run --frozen python "$D/panel_g_sequence_coverage.py"
uv run --frozen python "$D/panel_f_mirror.py"
```

`prep` regenerates the accepted precursor list and library predictions from the shared
report and detection matrix. The copy above reuses the archived raw slices. To regenerate
those slices and panel f's DIA traces from raw files, use the separate Python 3.11
environment pinned in `raw_requirements.txt`. From the repository root, after `prep`:

```bash
export TMPDIR=/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure/tmp
export PYTHONPATH=/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure/alphadia_validate
export DOTNET_ROOT=/fs/pool/pool-mann-borgwardt/Lebedev/trustability_figure/dotnet
export PYTHONNET_RUNTIME=coreclr
export ALPHARAW_DOTNET_RUNTIME=coreclr
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 --array=0-22%4 \
  --wrap='uv run --no-project --python 3.11 --with-requirements results/trustability_panels/raw_requirements.txt python results/trustability_panels/dia_evidence.py slice --part "$SLURM_ARRAY_TASK_ID" --n-parts 23'
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 \
  --wrap='uv run --no-project --python 3.11 --with-requirements results/trustability_panels/raw_requirements.txt python results/trustability_panels/dia_evidence.py exemplar'
```

Use a short temporary-directory path: Python multiprocessing uses Unix sockets with a
limited path length. After the jobs finish, rerun `merge` and `panel_g_sequence_coverage.py`,
then render the figure. Prediction runs in the main process to avoid a Thermo runtime
hang during worker shutdown.
The slicer uses 30 ppm, predicted fragment intensity >0.01 and
b/y ions; the precursor is evaluated in its best-PEP run. Panel f retains the manuscript's
AESPIKPSW 2+ exemplar in run `20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_2_C7`.

## Populations and summaries

Panels b–e retain the archived `screened_*` JBMR searches: nine foreign and nine shuffled
panels. `panel_bcde_calibration.py` counts distinct I/L-equivalent peptides of length ≥9,
excludes reference-shared assignments, and averages panel-specific FDP estimates.
Foreign entrapment ratios are measured after filtering (0.954–1.067); shuffled ratios are
one. The paired estimator ranks by PEP. Panels d/e additionally require PEP ≤0.01 at
every q-value threshold. At q≤0.01 the combined estimates are 1.28%/0.89% before and
0.48%/0.12% after that filter, with 88.03% pooled retention. Regenerating these curves
reads the archived reports; launching `experiments.jbmr_entrapment.workflow` creates a
new experiment and does not reproduce those searches.

Panels f–j use the Figure 6 MPNST search
`dark/HumanP1/mpnst_beam10_window_bags/`, replacing the older HumanP1 search.
Acceptance is PEP <0.01 and stripped length ≥9, with no additional q-value cut.
`mpnst_detections.csv` defines canonical and additional populations after I/L normalization;
source matches and peptides outside the matrix are excluded. The additional population
contains 825 peptides, including 60 reference-resolved predictions.

| Panel | Producer | Additional | Canonical |
| --- | --- | --- | --- |
| g, bond coverage | `panel_g_sequence_coverage.py` | 889 precursors; median 88% | 30,589; median 88% |
| h, RT | `panel_hj_rt_cv.py` | 889 precursors; r=0.960 | 30,589; r=0.967 |
| i, fragment correlation | `panel_i_fragment_agreement.py` | 889 precursors; median r=0.83 | 30,585; median r=0.76 |
| j, repeat-injection CV | `panel_hj_rt_cv.py` | 874 precursor–well groups; median 21% | 29,283; median 20% |

Panel h uses median observed RT across accepted runs, compared with the library prediction
for the best-PEP spelling. Panels g/i use the best-PEP run. Panel i requires at least four
shared fragments, excluding four canonical precursors from the g/h population. Panel j
requires three positive quantities per precursor and well. These details qualify the
article caption's collective description of g–i as 889/30,589 precursors in their best run.

Panel f's mirror compares the selected DDA spectrum with the search library (r=0.634);
its mass-error and co-elution plots come from the DIA raw file. The article identifies
AESPIKPSW as a novel peptide; the older AESPLKPSW/FNDC3B annotation is not retained.

## Verification

The regenerated PDF matched the captured Figure 3 with zero differing pixels at 300
and 600 dpi, both before and after the article's pdfLaTeX inclusion step. The regenerated
calibration, RT, CV, coverage, fragment-correlation, mirror and DIA exemplar tables matched
exactly. All 23 raw DIA slices also matched the archived values exactly (429,105 fragment
measurements). The focused entrapment, mass-equivalence and DIA-report tests passed (19 tests).
