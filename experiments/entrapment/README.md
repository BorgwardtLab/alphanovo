# Cross-species entrapment

Measures the false discovery proportion (FDP) of a de novo FASTA extension by appending one
species' predictions to another species' proteome. Identifications of appended foreign
peptides count as errors. The analysis compares entrapment FDP estimates with DIA-NN's
`Q.Value`.

## What counts as novel

A prediction is novel only if neither the reference FASTA nor the contaminant databases can
explain it. The panel build attributes a prediction to the reference or a contaminant when it
matches exactly, through an anchor bag, or through up to **two composed mass-equivalent
substitutions**. These include equal-mass rewritings such as N against GG and one-directional
deamidation reversions (a predicted `D` may be a deamidated `N`, which is mass-identical).
Removing explained target predictions reduces the denominator and raises FDP for the novel
remainder. Contaminant screening removes protease autolysis products, keratins and bovine
serum proteins from both panel sides so their spectra do not count as false discoveries.

## Inputs

| Input | Provisioning |
| --- | --- |
| Reference proteomes | `bash experiments/entrapment/fetch_proteomes.sh <dir>` downloads all eleven from UniProt by proteome accession. `contaminants/proteomes.tsv` records accessions and counts for the captured release. |
| Contaminant databases | `contaminants/crap_ccp.fasta` and `contaminants/haogroup_universal.fasta`, screened at panel build. `haogroup_universal` explains most contaminant matches, including Achromobacter Lys-C autolysis products. |
| Predictions | Per-species `*_predictions.csv` under `<prediction-root>/<species>/tryptic/predictions/`. Default root: `/fs/pool/pool-mann-projects/Lebedev/dark/JBMR`. |
| Spectra | Per-species DIA raw paths from `config/dia_search/dataset/cross_species.yaml`. The workflow uses prediction CSVs and requires no HDF inputs. |

`paths.yaml` lists the default storage and tool locations of every command in this directory.
The default output root is `/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR`.
`--prediction-root` selects prediction inputs; `--output-root` selects where panel FASTAs,
spectral libraries, searches, logs and FDP reports are written. The workflow uses the
general FASTA-extension and DIA-search code.

## Candidate selection

Candidates are each target species' AlphaNovo predictions at a 5% pseudo-FDR, as in the Figure 5
metaproteome. `selection.py label` searches the species' DDA run against its proteome and the
contaminant FASTAs with the DDA search defaults, then runs `alphanovo.cli.pseudo_fdr`. The score
cutoff is the lowest score at which at least 95% of the predictions for spectra identified by the
search agree with the identified peptide, and predictions above it that disagree are dropped.
`selection.py export` writes the kept prediction rows, which the panel build reads:

```bash
uv run python -m experiments.entrapment.selection label
uv run python -m experiments.entrapment.selection export
```

Both commands write to `<species>/pseudo_fdr_selection/` under
`/fs/pool/pool-mann-projects/Lebedev/dark/JBMR/`. Foreign entrapment peptides are drawn from the
donor's predictions at or above the target's cutoff and matched to the target's score histogram in
40 bins between that cutoff and 1.

## Running it

Run from the repository root:

```bash
uv run python -m experiments.entrapment.dia run
```

The command immediately submits a CPU coordinator and writes
`<output-root>/entrapment_launch.json` with its job ID. The coordinator:

1. builds nine foreign panels and nine shuffled controls with two composed
   mass-equivalent substitutions;
2. checks peptide-set counts, shuffled pairs, entrapment ratios and required search inputs;
3. submits the independent `speclib -> search -> analysis` chains; and
4. submits one final job with an `afterok` dependency on every analysis job.

The final job writes `entrapment_fdp_stack.csv` under the output root. Its job ID and the
complete search job graph are recorded in `entrapment_submissions.json`. DIA-NN receives a valid C
locale from the shared runner, so no shell environment setup is required.

Configured input paths and generated panels are trusted. The workflow records
their paths and filtering settings without hashing or rechecking their origin.

Shuffled controls are enabled by default; pass `--no-include-shuffled` for foreign panels
only. Each generation requires unused panel directories and receipts. Pass a new
`--panel-prefix` for another generation. After inspecting a failed or interrupted search
chain, restart incomplete stages and regenerate the result tables with:

```bash
uv run python -m experiments.entrapment.dia resubmit-incomplete
```

To use a different proteome directory, run
`bash experiments/entrapment/fetch_proteomes.sh <output-dir>` and pass
that directory with `--proteome-dir`.

## Appended entries in the DIA and DDA searches

The DIA and DDA entrapment searches handle the appended candidates and entrapment sequences
differently, because each is run the way the application searches of its acquisition type are
run.

The DIA workflow generates its own spectral library and puts the raw AlphaNovo predictions in
it: the appended sequences intact, in the modified forms AlphaNovo predicted. The MPNST and
plasma libraries also add appended peptides intact. Without the restriction to predicted forms,
the library's modification rules would treat each intact appended peptide as a protein
N-terminus and give every one an acetylated form, whether or not AlphaNovo predicted it.

In DDA the search engine derives the peptides from the FASTA, and MSFragger digests every entry
with one enzyme rule. Keeping the appended entries intact would need substantial changes to the
search engine or to the workflow as a whole. The Figure 5 metaproteome search (PR #320)
therefore runs stock FragPipe, which digests appended entries like proteins and applies its
variable modifications to them, and the DDA entrapment uses the same database construction,
decoys and settings. A candidate with internal K or R is thus searched whole in DIA and as its
tryptic pieces in DDA.

## Intact reruns for the manuscript

`dia.py build` submits one job that builds and validates the `pseudo_fdr_screened_*` panels
under `/fs/pool/pool-mann-projects/Lebedev/dark/JBMR/` without searching them. `intact.py` copies
the receipt and FASTA files of each into a `pseudo_fdr_intact_*` directory beside it, so the
candidates, entrapment sequences and ratio are unchanged, and searches the appended peptides
intact in the modified forms AlphaNovo predicted for them. Pass one `--species` per target
species of `dia.PAIRS`:

```bash
uv run python -m experiments.entrapment.dia build
uv run python -m experiments.entrapment.intact prepare --species E_coli ...
uv run python -m experiments.entrapment.intact submit --species E_coli ...
```

`prepare` reads the prediction files recorded in the panel receipt and writes the forms predicted at
or above the target's score cutoff to `appended_forms.tsv`. `DIANN_KNOWN_UNIMOD` lists the modifications DIA-NN 2.3.2 recognises in a
library without `unimod.obo` in its installation folder, found by loading a library containing each
accession the panels' predictions use. Forms with any other modification are left out, and
sequences left without a form are removed from the panel, together with their shuffle partner,
before the ratio is recalculated.

`submit` runs library generation, the DIA-NN search and the FDP report of each panel. The search
reports precursors up to q-value 0.1, so the calibration sweep extends past 1%.
Figure 3b-e and the DDA supplement use these panels.

## Reading the result

`fdp_report` uses the combined estimator from equation 1 of Wen et al.,
*Nature Methods* 22, 1454--1463 (2025), doi:10.1038/s41592-025-02719-x:
`N_E (1 + 1/r) / (N_T + N_E)`. This is an estimated upper bound on FDP in
the combined target and entrapment discovery list. The uncorrected entrapment
fraction is only a lower bound and cannot establish successful FDR control.

`fdp_report.py` reports three stages: the built panel, a residual contaminant screen against
the build databases, and the accept-list. The accept-list requires `Q.Value <= 0.01`
**and** `PEP <= 0.01`. `PEP` estimates each identification's error probability;
`Q.Value` estimates the FDR of the accepted set.

D_radiodurans shares predictions with G_tundricola from the same acquisition batch that neither
proteome contains. It also shows a high rate of unresolved `<unk>` residues in its predictions,
so its FDP is an upper bound on material that may be physically present in the sample.

## DDA entrapment of the FragPipe workflow

`dda.py` searches the `pseudo_fdr_intact_*` panels with MSFragger, Percolator and Philosopher on
the DDA run each target's candidates were predicted from, with ProteinProphet off and PSM, ion
and peptide FDR filtering. Philosopher's filter is rerun at every level of a fixed FDR grid. Each
level uses the shared FDP estimators and a per-peptide cutoff of Percolator probability ≥ 0.99
(PEP ≤ 0.01).

```bash
uv run python -m experiments.entrapment.intact prepare-dda --species E_coli ...
uv run python -m experiments.entrapment.dda analyze
uv run python -m experiments.entrapment.dda panels
```

`prepare-dda` writes one run directory per panel,
`/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/pseudo_fdr_dda/<target>/dda_pseudo_fdr_intact_<donor>/`,
and submits its search through the cluster's login node. The search runs on the panel's protein
FASTA, so appended entries are digested like proteins and are not restricted to their predicted
forms. Reference decoys reverse each protein; decoys of appended entries reverse each sequence
except its C-terminal residue, and appended decoys equal to an appended target after I/L
normalization are dropped.

`dda._write_workflow` writes the FragPipe 22.0 `Default.workflow` with the settings of the
metaproteome searches: strict trypsin, fixed carbamidomethylation, one missed cleavage, 7–30
residues and at most one variable modification, methionine oxidation. Protein N-terminal
acetylation and N-terminal methionine clipping, both of which the DIA library includes, are off.
Each run directory contains the panel FASTA and receipt, the target+decoy database, the mzML
symlink, the workflow, manifest and sbatch script, so the search reproduces from the directory
alone.

`analyze` and `panels` default to the runs under
`/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/pseudo_fdr_dda/` and count
only panel members of at most `build.SEARCHABLE_MAX_LENGTH` residues, the length limit of both
searches, as the DIA calibration does. `analyze` writes
`dda_qsweep.csv` under the output root, and `panels` renders the four calibration tiles through
`experiments/entrapment/calibration.py`, using the shared Figure 6 style and measured layout.
The drawing command defaults to the ignored `results/entrapment_dda/`; use `--out-dir` to
choose another destination.

## Shared estimators and calibration plots

The reusable parts live in the `alphanovo/entrapment/` package: `panels.py` builds foreign and
shuffled panels, `controls.py` builds shuffled controls for an existing candidate set,
`estimators.py` holds the FDP estimators, hit classification and panel scoring used by the DIA
and DDA analyses, and `accepted_psms.py` reads accepted FragPipe matches. This directory keeps the
configured paths and the entry points. `calibration.py` draws the calibration tiles.
The manuscript DIA sweep of Figure 3b-e runs from the repository root with:

```bash
uv run python -m experiments.entrapment.panel_bcde_calibration
```

This reads the `pseudo_fdr_intact_*` searches that `intact.py` ran under
`/fs/pool/pool-mann-projects/Lebedev/dark/JBMR/`, counts peptides of at most
`build.SEARCHABLE_MAX_LENGTH` residues, and writes `panel_bcde_calibration.csv` to
`/fs/pool/pool-mann-projects/Lebedev/entrapment/analysis/pseudo_fdr_intact/`; it does not
submit searches. The supplementary retention figure plots that table's combined FDP against
the retained additional targets:

```bash
uv run python -m experiments.entrapment.retention_figure
```

It writes `fdp_retention_combined` and `fdp_retention_full_sweep` to the ignored
`results/entrapment_retention/`; use `--out-dir` to choose another destination.
