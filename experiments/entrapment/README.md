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
| Predictions | Per-species `*_predictions.csv` under `<prediction-root>/<species>/tryptic/predictions/`, and the `alphanovo.cli.candidate_selection` output of each target species under `<prediction-root>/<species>/selection/`. Default root: `/fs/pool/pool-mann-projects/Lebedev/dark/JBMR`. |
| Spectra | Per-species DIA raw paths from `experiments/dia_search/dataset/cross_species.yaml`. The workflow uses prediction CSVs and requires no HDF inputs. |

`paths.yaml` lists the default storage and tool locations of every command in this directory.
The default output root is `/fs/pool/pool-mann-projects/Lebedev/entrapment/JBMR`.
`--prediction-root` selects prediction inputs; `--output-root` selects where panel FASTAs,
spectral libraries, searches, logs and FDP reports are written. The workflow uses the
general FASTA-extension and DIA-search code.

## Running it

Run from the repository root:

```bash
uv run python -m experiments.entrapment.dia run
```

The command immediately submits a CPU coordinator. The coordinator:

1. builds nine foreign panels and nine shuffled controls with two composed
   mass-equivalent substitutions;
2. checks peptide-set counts, shuffled pairs, entrapment ratios and required search inputs;
3. submits the independent `speclib -> search -> analysis` chains; and
4. submits one final job with an `afterok` dependency on every analysis job.

The final job writes `entrapment_fdp_stack.csv` under the output root. Each panel directory
records its chain's job IDs in `dia_search_submission.json`. DIA-NN receives a valid C
locale from the shared runner, so no shell environment setup is required.

Configured input paths and generated panels are trusted. The workflow records
their paths and filtering settings without hashing or rechecking their origin.

Shuffled controls are enabled by default; pass `--no-include-shuffled` for foreign panels
only. Each generation requires unused panel directories and an unused result table. Pass a new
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

The panels of the intact reruns take each target's candidates from its `candidate_selection`
output, the top-beam predictions whose calibrated scores pass the cutoff of the configured
predicted error. A foreign panel draws its entrapment sequences from the donor's top-beam
predictions at or above the target's cutoff, written to `entrap_predictions.csv` in the panel,
and matches the target's calibrated-score histogram. Each panel also writes
`extended.reference_forms.tsv`, the modified forms of the reference peptides the target's
predictions explain, which the DIA library adds to the reference proteins. The shuffled panel
pairs each reference spelling of 7 to 30 residues with a shuffle in the same pass as its
candidates. A shuffle of a sequence that starts with Q or E keeps that residue first, so an
N-terminal pyro-Glu form moves with it. Build the screened panels of a prediction root with:

```bash
uv run python -m experiments.entrapment.dia build --panel-root <prediction-root>
```

`intact.py` copies the receipt and FASTA files of each `screened_*` panel into an
`intact_screened_*` directory beside it under `/fs/pool/pool-mann-projects/Lebedev/dark/JBMR/`,
so the candidates, entrapment sequences and ratio are unchanged, and searches the appended
peptides intact in the modified forms AlphaNovo predicted for them. Pass one `--species` per
target species of `workflow.PAIRS`:

```bash
uv run python -m experiments.entrapment.intact prepare --species E_coli ...
uv run python -m experiments.entrapment.intact submit --species E_coli ...
```

`prepare` reads the prediction files recorded in the panel receipt and writes the forms to
`appended_forms.tsv`. In the shuffled panel it also writes `reference_form_pairs.tsv`, each
reference form beside its control with every modification moved with its residue, adds the
control forms to `appended_forms.tsv` and appends the controls as `entrap_reference_form`
entries to `extended_dia.fasta`, the FASTA the DIA search reads. The DDA search reads
`extended.fasta`, without these controls. The library names modifications by UniMod accession and the search declares
each accession with its AlphaBase mass, so a form is searchable when AlphaBase assigns every one of
its modifications an accession. Forms with a modification that has none are left out with a
warning, and sequences left without a form are removed from the panel, together with their shuffle
partner, before the ratio is recalculated.

`submit` runs library generation, the DIA-NN search and the FDP report of each panel. The search
reports precursors up to q-value 0.1, so the calibration sweep extends past 1%.
`fdp_report reference-forms --panel-root <prediction-root> --out-csv <csv>` estimates the FDP of
the reference forms outside the tryptic digest from their controls in each shuffled panel.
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

`dda.py` searches the `intact_screened_*` panels with MSFragger, Percolator and Philosopher on
the DDA run each target's candidates were predicted from, with ProteinProphet off and PSM, ion
and peptide FDR filtering. Philosopher's filter is rerun at every level of a fixed FDR grid. Each
level uses the shared FDP estimators and a per-peptide cutoff of Percolator probability ≥ 0.99
(PEP ≤ 0.01).

```bash
uv run python -m experiments.entrapment.intact prepare-dda --species E_coli ...
uv run python -m experiments.entrapment.dda analyze
uv run python -m experiments.entrapment.dda panels
```

`prepare-dda` creates one run directory per panel,
`/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/routes/vanilla_pseudo_dia/<target>/dda_intact_screened_<donor>/`,
and submits `dda.search_panel` there on `--cpu-partition`. The search is the shared DDA search of
`config/dda_search.yaml` (`docs/dda_search_workflow.md`) on the target's DDA run from the
`cross_species` profile. It runs on the panel's protein FASTA, so appended entries are digested
like proteins and are not restricted to their predicted forms. Strict trypsin, fixed
carbamidomethylation, one missed cleavage, 7–30 residues and at most one variable modification,
methionine oxidation, are the settings of the metaproteome searches. Protein N-terminal
acetylation and N-terminal methionine clipping, both of which the DIA library includes, are off.
The search inputs go to `search_inputs/` and the FragPipe output to `search/`. Philosopher's
filter sweep writes `sweep/`, beside the panel receipt `entrapment_sets.json`.

`analyze` defaults to the runs under
`/fs/pool/pool-mann-borgwardt/alphanovo/entrapment_intact/routes/vanilla_pseudo_dia/` and counts
only panel members of at most `alphanovo.entrapment.panels.SEARCHABLE_MAX_LENGTH` residues, the length limit of both
searches, as the DIA calibration does. `analyze` writes `dda_qsweep.csv` and the
within-search intervals `dda_intervals.csv` to the ignored `results/entrapment_dda/`, and
`panels` renders the four calibration tiles from there through
`experiments/entrapment/calibration.py`, using the shared Figure 6 style and measured layout.
`panels --intervals` shades the intervals and writes `entrapment_dda_ci95.pdf`. Both commands
take `--out-dir` to choose another directory.

## Shared estimators and calibration plots

The reusable parts live in the `alphanovo/entrapment/` package: `panels.py` builds foreign and
shuffled panels, `controls.py` builds shuffled controls for an existing candidate set,
`estimators.py` holds the FDP estimators, hit classification and panel scoring used by the DIA
and DDA analyses, and `accepted_psms.py` reads accepted FragPipe matches. This directory keeps the
configured paths and the entry points. `calibration.py` draws the calibration tiles.
`shuffled_entrapment.py` adds shuffled controls of the appended peptides and of the reference forms
to an already searched FASTA and scores the DIA-NN report against them, with the acceptance limits
of `accepted_report.py`. The plasma and Figure 6 MPNST searches run it. `forms.py` reads the
predicted and reference modification forms and moves them into shuffled controls for both
`shuffled_entrapment.py` and `intact.py`.
The manuscript DIA sweep of Figure 3b-e runs from the repository root with:

```bash
uv run python -m experiments.entrapment.panel_bcde_calibration
```

This reads the `intact_screened_*` searches that `intact.py` ran under
`/fs/pool/pool-mann-projects/Lebedev/dark/JBMR/`, counts peptides of at most
`alphanovo.entrapment.panels.SEARCHABLE_MAX_LENGTH` residues, and writes `panel_bcde_calibration.csv`
and `panel_bcde_intervals.csv` to the ignored `results/entrapment/intact_screened/`; it does not
submit searches. The interval table holds within-search bootstrap intervals of the mean
estimate over the nine panels of each arm (`alphanovo/entrapment/intervals.py`).
`--panel-prefix` and `--out-dir` select another panel generation and destination. The supplementary retention figure plots that table's combined FDP against
the retained additional targets:

```bash
uv run python -m experiments.entrapment.retention_figure
```

It writes `fdp_retention_combined` and `fdp_retention_full_sweep` to the ignored
`results/entrapment_retention/`; use `--out-dir` to choose another destination.

## What the accepted additional identifications are

Entrapment sequences do not share the fragments of any peptide in the sample, so they cannot
detect a de novo candidate that is a misread of a real peptide and is identified through that
peptide's signal. Two modules characterize the accepted candidates of the intact panels directly:

```bash
python -m experiments.entrapment.nonreference_neighbours classify --output <dir>/neighbours --control-sample 2000
python -m experiments.entrapment.nonreference_evidence same-mass --output <dir>/same_mass --species <species>
python -m experiments.entrapment.nonreference_evidence swissprot --classified <dir>/neighbours \
  --fasta uniprot_sprot.fasta.gz --output <dir>/swissprot/matches.tsv
python -m experiments.entrapment.nonreference_evidence summary --classified <dir>/neighbours \
  --same-mass-dir <dir>/same_mass --swissprot-table <dir>/swissprot/matches.tsv --output <dir>/summary
```

`classify` assigns every candidate, control and foreign entrapment to its nearest neighbour in
the target proteome, the other panel proteomes and the contaminant databases. `same-mass`
compares each accepted candidate and its paired shuffled control with the reference peptide
forms of the same precursor mass and reports the largest share of b and y ion masses; the paired
controls give the chance rate. `--extra-proteome` adds another panel proteome to a second
reference set, used for the rabbit run, which contains chicken peptides. `summary` writes
per-peptide and per-species tables and the candidates of each search that occur in another panel
proteome, including the foreign panel's donor. The manuscript's tables are in
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/entrapment_nonreference`.
