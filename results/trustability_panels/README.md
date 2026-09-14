# Manuscript Figure 3

`trustability_figure.py` renders the figure in
`manuscripts/nature_biotech/build/sn-article.pdf` (page 7, captured 2026-09-14).
The panel tables and figure are stored on the shared filesystem. From the repository root:

```bash
uv run --frozen --extra dev --with pymupdf==1.28.2 python results/trustability_panels/trustability_figure.py
```

Install the Arimo fonts from
`/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/inputs/fonts/` through the system font
manager if Arimo is not already installed. DejaVu Sans is supplied by Matplotlib.

The renderer reads `panel_bcde_calibration.csv` from
`/fs/pool/pool-mann-projects/Lebedev/entrapment/analysis/` and the MPNST panel tables
and mirror receipt from `/fs/pool/pool-mann-projects/Lebedev/dark/fig6_mpnst/outputs/`.
`--calibration` selects a different calibration CSV; `--mpnst-dir` selects the MPNST tables.
It writes `trustability_figure.pdf` and `trustability_figure.png` to
`/fs/pool/pool-mann-projects/Lebedev/entrapment/figures/`; `--out-dir` changes that directory.
Generated CSVs, receipts and figures are excluded from Git.
The renderer preserves the article's layout, fonts and PDF placement. It draws every
panel from its tables without importing the manuscript or an archived figure.

## Data and access

The producers retain the existing source locations under `/fs/pool/pool-mann-projects/Lebedev/dark/`:

- `JBMR/`: 18 screened search reports and their 18 entrapment receipts.
- `HumanP1/mpnst_beam10_window_bags/`: the MPNST report, spectral library and extension manifest.
- `HumanP1/DDA/raw/joint_bidir_eval/inf_unconstrained_window_beam10/`: the C7 DDA prediction HDF.
- `HumanP1/DIA/raw/`: the 23 MPNST DIA raw files.
- `fig6_mpnst/outputs/mpnst_detections.csv`: the Figure 6 population table.

These 64 scientific inputs are listed in `inputs.sha256`:

```bash
sha256sum --check results/trustability_panels/inputs.sha256
```

`setfacl -R -m g:b_borgwardt:rwx` was applied to these existing files and the ACLs
were checked. Their parent directories within `Lebedev` also grant `b_borgwardt:rwx`.

## Regenerate the tables

From the repository root:

```bash
D=results/trustability_panels
uv run --frozen python "$D/panel_bcde_calibration.py"
uv run --frozen python "$D/panel_hj_rt_cv.py"
uv run --frozen python "$D/panel_i_fragment_agreement.py" prep
uv run --frozen python "$D/panel_f_mirror.py"
```

`prep` writes intermediate tables to the ignored `data/trustability_panels/dia_agreement_work/` directory.
The panel producers write to the shared directories above; each accepts `--out-dir`.
Raw slicing uses Python 3.11 with the dependencies pinned in `raw_requirements.txt`
and AlphaPeptDeep's standard pretrained models. It also needs the `notebooks/src`
slicer from MannLabs/alphadia-validate at revision
`a36f0fc15f777165229b241faa527d2e335b8f68`:

```bash
git clone --no-checkout https://github.com/MannLabs/alphadia-validate.git data/alphadia-validate
git -C data/alphadia-validate checkout a36f0fc15f777165229b241faa527d2e335b8f68
export PYTHONPATH="$PWD/data/alphadia-validate/notebooks"
export DOTNET_ROOT=/fs/pool/pool-mann-borgwardt/alphanovo/tools/dotnet8
export PYTHONNET_RUNTIME=coreclr
export ALPHARAW_DOTNET_RUNTIME=coreclr
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 --array=0-22%4 \
  --wrap='uv run --no-project --python 3.11 --with-requirements results/trustability_panels/raw_requirements.txt python results/trustability_panels/dia_evidence.py slice --part "$SLURM_ARRAY_TASK_ID" --n-parts 23'
sbatch --partition=p.hpcl8 --cpus-per-task=8 --mem=24G --time=00:45:00 \
  --wrap='uv run --no-project --python 3.11 --with-requirements results/trustability_panels/raw_requirements.txt python results/trustability_panels/dia_evidence.py exemplar'
```

Use a short writable temporary directory for Python multiprocessing's Unix sockets.
The .NET runtime above is the existing shared installation. Prediction runs in the
main process to avoid a Thermo runtime hang during worker shutdown.
After the jobs finish:

```bash
uv run --frozen python "$D/panel_i_fragment_agreement.py" merge
uv run --frozen python "$D/panel_g_sequence_coverage.py"
uv run --frozen --extra dev --with pymupdf==1.28.2 python "$D/trustability_figure.py"
```

The slicer uses 30 ppm, predicted fragment intensity >0.01 and b/y ions; the precursor
is evaluated in its best-PEP run. Panel f retains the manuscript's AESPIKPSW 2+ exemplar
in run `20251126_OA3_Eno03_16p3min_MW_DIA_HumanP1_2_C7`.

## Populations and summaries

Panels b–e retain the archived `screened_*` JBMR searches: nine foreign and nine shuffled
panels. `panel_bcde_calibration.py` counts distinct I/L-equivalent peptides of length ≥9,
excludes reference-shared assignments, and averages panel-specific FDP estimates.
Foreign entrapment ratios are measured after filtering (0.954–1.067); shuffled ratios are
one. The paired estimator ranks by PEP. Panels d/e additionally require PEP ≤0.01 at
every q-value threshold. At q≤0.01 the combined estimates are 1.28%/0.89% before and
0.48%/0.12% after that filter, with 88.03% pooled retention. Regenerating these curves
reads the archived reports in their existing location. The independent
`experiments.jbmr_entrapment.workflow` writes new experiments under
`/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR`; those searches are separate from
the archived manuscript calibration.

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
measurements). The entrapment workflow, mass-equivalence and DIA-report checks passed (41 tests),
including separate source and output roots.
