# JBMR cross-species entrapment

Measures the false discovery proportion of a de novo FASTA extension. One species'
predictions are appended to another species' proteome, and every identification landing on
an appended foreign peptide is counted as an error. FDP is measured; DIA-NN's `Q.Value` is
an estimate, and the two differ because a set-level average hides a tail of individually
weak identifications.

## What counts as novel

A prediction is novel only if neither the reference FASTA nor the contaminant databases can
explain it. The panel build attributes a prediction to the reference or a contaminant when it
matches exactly, through an anchor bag, or through up to **two composed mass-equivalent
substitutions** — equal-mass rewritings such as N against GG, and one-directional deamidation
reversions (a predicted `D` may be a deamidated `N`, which is mass-identical). Attribution
*raises* measured FDP, because safe target-side members leave the denominator; the resulting
number is the FDP of the genuinely novel remainder rather than of a set padded with known
peptidoforms. Contaminant screening at build keeps physically present material — protease
autolysis products, keratins, bovine serum proteins — out of both panel sides, where it would
otherwise absorb its spectra and be counted as false discovery.

## Inputs

| Input | Provisioning |
| --- | --- |
| Reference proteomes | `bash experiments/entrapment/fetch_proteomes.sh <dir>` downloads all eleven from UniProt by proteome accession. Accessions and the record counts at capture are in `contaminants/proteomes.tsv`; UniProt releases change the counts. |
| Contaminant databases | `contaminants/crap_ccp.fasta` and `contaminants/haogroup_universal.fasta`, committed here and screened against at panel build. `haogroup_universal` explains most contaminant matches — including the Achromobacter Lys-C whose autolysis products dominate unscreened panels; cRAP alone is close to a subset of it. |
| Predictions | Per-species `*_predictions.csv` under `<jbmr-root>/<species>/tryptic/predictions/`. The existing default is `/fs/pool/pool-mann-projects/Lebedev/dark/JBMR`; these source files stay in place. |
| Spectra | Per-species DIA raw paths selected from the single `config/dia_search/dataset/jbmr.yaml` profile. Existing prediction CSVs make the HDF inputs unnecessary for this rerun. |

The entrapment workflow has its own output root:
`/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR`. `--jbmr-root` selects prediction
inputs; `--output-root` selects where new panel FASTAs, spectral libraries, searches,
logs and FDP reports are written. Reference proteomes and raw spectra retain their
existing locations. The workflow uses the general FASTA-extension and DIA-search code.

## Running it

From the repository root, the default command is fire-and-forget:

```bash
uv run python -m experiments.entrapment.workflow run
```

The command immediately submits a CPU coordinator and writes
`<output-root>/entrapment_launch.json` with its job ID. The coordinator:

1. builds nine foreign panels and nine shuffled controls with two composed
   mass-equivalent substitutions;
2. validates every receipt, FASTA, panel source, raw file, executable, and search configuration;
3. submits the independent `speclib -> search -> analysis` chains; and
4. submits one final job with an `afterok` dependency on every analysis job.

The final job writes `entrapment_fdp_stack.csv` under the output root. Its job ID and the
complete search job graph are recorded in `entrapment_submissions.json`. DIA-NN receives a valid C
locale from the shared runner, so no shell environment setup is required.

Shuffled controls are enabled by default; pass `--no-include-shuffled` for a foreign-only
generation. The default generation never reuses an existing directory or receipt. For another independent
generation, pass a new `--panel-prefix`. After inspecting a failed or interrupted search chain,
restart only incomplete stages and regenerate the result tables with:

```bash
uv run python -m experiments.entrapment.workflow resubmit-incomplete
```

To provision a different proteome directory, run
`bash experiments/entrapment/fetch_proteomes.sh <output-dir>` and pass
that directory with `--proteome-dir`; the cluster experiment paths in the default profile need
no overrides.

## Reading the result

`fdp_report` uses the combined estimator from equation 1 of Wen et al.,
*Nature Methods* 22, 1454--1463 (2025), doi:10.1038/s41592-025-02719-x:
`N_E (1 + 1/r) / (N_T + N_E)`. This is an estimated upper bound on FDP in
the combined target and entrapment discovery list. The uncorrected entrapment
fraction is only a lower bound and cannot establish successful FDR control.

`fdp_report.py` reports three stages: the panel as built, then the contaminant screen —
a residual check, since the build already screens against the same databases — then the
accept-list. The accept-list keeps an identification only when `Q.Value <= 0.01`
**and** `PEP <= 0.01`. `PEP` is per-identification where `Q.Value` is a set-level average,
so the accept-list bounds each accepted identification's own error probability rather than
the average over the list.

D_radiodurans shares predictions with its acquisition batch-mate G_tundricola that neither
proteome contains. It also shows a high rate of unresolved `<unk>` residues in its predictions,
so its FDP is an upper bound on material that may be physically present in the sample.

## DDA entrapment of the FragPipe workflow

`dda.py` searches the same panels with MSFragger, Percolator and Philosopher on the DDA run each
target's candidates were predicted from, using the metaproteome searches' workflow with
ProteinProphet off and PSM, ion and peptide FDR filtering. Philosopher's filter is rerun at
every level of a fixed FDR grid, and the same estimators are read per level, with the
per-peptide filter at Percolator probability ≥ 0.99 standing in for PEP ≤ 0.01.

```bash
uv run python -m experiments.entrapment.dda prepare --cluster hpcl10 --panel-prefix screened
uv run python -m experiments.entrapment.dda analyze --panel-prefix screened
uv run python -m experiments.entrapment.dda panels
```

`prepare` reads the archived `screened_*` panels from `--panel-root` (the existing JBMR
input root by default). To search a newly built generation, pass its output root as
`--panel-root` to `prepare`, and its prefix as `--panel-prefix` to both `prepare` and
`analyze`. Use the same `--output-root` for `prepare`, `analyze`, and `panels`.

`prepare` writes `<output-root>/<target>/dda_<prefix>_<donor>/` with the panel FASTA and
receipt, the mzML symlink, the FragPipe workflow, manifest and sbatch script, and submits the
job through the cluster's login node; the run directory reproduces the search on its own.
`analyze` writes `dda_qsweep.csv` under the output root, and `panels` renders the four
calibration tiles in the Figure 3b-e style through `experiments/entrapment/calibration.py`.

## Shared estimators and calibration plots

`estimators.py` contains the shared FDP estimators, hit classification, and panel scoring
used by the DIA and DDA analyses. `calibration.py` draws their calibration tiles.
The archived manuscript DIA sweep runs from the repository root with:

```bash
uv run python -m experiments.entrapment.panel_bcde_calibration
```

This reads the archived panels and writes `panel_bcde_calibration.csv` to the configured
`--out-dir`; it does not submit searches.
