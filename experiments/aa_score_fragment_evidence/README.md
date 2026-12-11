# Per-residue confidence against fragment evidence

Tests what the confidence head's per-residue probability (`aa_scores`) follows: whether the
fragments that delimit a residue are present in the spectrum, and how often a low value marks
a wrong residue. The figures are exploratory.

## Terms

- **Site** k: the cleavage between residues k and k + 1, counted from the N terminus. Residue r
  is flanked by sites r − 1 and r; the first and last residue have one site each.
- **Site intensity**: summed matched intensity of the site's fragments as a fraction of the
  spectrum's total intensity. Matching is the shared annotation (`annotate_predictions`: a, b,
  c, x, y and z ions, water and ammonia losses of b and y, c−H and z+H, at fragment charges 1
  and 2 within 20 ppm). Columns ending in `_by` count b and y ions without losses only. A site
  is covered when its intensity is above zero.
- **Support class**: covered flanking sites out of the sites a residue has (`2 of 2`, `1 of 1`).
- **Head residue probability**: the head's `aa_scores` for the residue.
- **Decoder token probability**: the teacher-forced probability of the residue under the
  decoder that generated the candidate, the comparator for the head.
- **Ablation offset**: position of a residue relative to the site whose matched peaks were
  removed; −1 and +1 are the two residues next to the site.
- **Gap**: a run of residues between two covered sites (or a terminus). Its ambiguity is the
  number of ordered residue sequences whose mass fits the gap's mass within `--gap-tolerance`.
- **Tag**: a run of consecutive residues that all score above a threshold.
- **Anchor** and **error block**: a wrong candidate that matches the precursor and its reference
  share prefix masses at anchors, and suffix masses where their full masses differ; the residues
  between two anchors that differ form an error block (swap, reordering, mass-equal
  substitution, or unanchored between the last prefix and the first suffix anchor). Only the
  block's internal sites tell the candidate from the reference.
- **Edit**: a mass-preserving change of a right first candidate (adjacent swap, isobaric
  substitution such as N and GG, or a phosphate moved to another S, T or Y). The edited
  candidate replaces the first candidate in the list and the list is scored again.

Fragment support is measured on the predicted sequence. Correctness labels come from
`candidate_labels` against the reference with the tolerances the head was fitted on and
exist only for spectra with a reference. Candidates in which unconstrained decoding emitted the
training-only `<mask>` token have no peptide to annotate; they are left out and counted in the
log.

## Data

`config.yaml` names the checkpoint, the spectra and the references. The spectra are the
Fig. 2 inputs of the four species (`chunks_guess`, which carry the isolation windows the
decoder reads); references come from the benchmark suite's prepared species references and
are joined to spectra by source file and input position. Decoding follows the benchmark:
unconstrained beam search, 10 beams per decoder, 20 returned candidates, window precursor
matching and C-to-N decoding. Decoding depends on the GPU type; the launch commands below use
H100 GPUs.

The checkpoint holds the head fitted on all five calibration folds without the
test peptides of the same accession. The calibration split is a holdout of the build that
trained the model, so the species' laboratory is part of both the model's training and the
head's fit (`/fs/pool/pool-mann-projects/Lebedev/jelinek_confidence_heads_20261201/journal.md`).

## Entry points

`residue_table.py` decodes one spectra name, scores every candidate with the head and writes
`candidates.parquet` and `residues.parquet`. `peak_ablation.py` samples spectra with a right
first candidate, removes the model-visible peaks matched at one site at a time, or as many
unmatched peaks, and rescores the fixed candidate lists (`ablation.parquet`).
`peak_ablation.py` also removes only the site's b or y ions, or both, and scales the site's
model input intensities (after the square-root and L2 normalisation, without renormalising) by
0.1, 0.25, 0.5 and 2; each edit has a control of as many unmatched peaks. `candidate_edits.py`
edits the same sampled candidates and, for swaps, also the spectrum: ions of the swapped order
added, moved there (`flip`), or as many peaks of the same intensities at uniformly drawn m/z.
An edited candidate keeps the decode score of the decoded one; the `*_rescored` columns give
it the decode score its generating decoder assigns instead. Some edited candidates are already
lower in the list (`edit_in_list`); the figures split on it. `reference_residues.py` annotates
the reference peptides like the candidates (`reference_residues.parquet`) for the error
blocks. `baseline_residues.py` reads other models' native per-residue scores from the
benchmark suite, joins them by the spectrum's position in the original labelled input and
labels them like AlphaNovo's (`baseline_residues.parquet`); it fails if reversing a model's
scores separates right from wrong residues better than as read. AdaNovo and ModaNovo write
their scores in C-to-N decoding order and are flipped; an N-terminal modification's own score
is multiplied into the first residue's, as Casanovo does. AdaNovo and ModaNovo, built on
Casanovo 4, average each residue's score with the peptide score before writing it, so their
residue scores carry peptide-level information. RNoVA and InstaNovo+ are not included: RNoVA's
per-residue values are not probabilities and InstaNovo+ refines InstaNovo's output without
per-residue scores of its own.
`predicted_fragments.py` predicts the b and y intensities of every first candidate with the
public AlphaPeptDeep MS2 model at each spectrum's stored collision energy. AlphaPeptDeep's
instrument setting is not recorded with the spectra; `Lumos` and `QE` are its two Orbitrap
groups. It runs in its own environment. `figures.py`
renders the figures of every configured name. `score_densities` follows the peptide-level
score density figure: right and wrong residues of labelled first candidates per score bin for the
decoder and the head, and their calibration in ten score bins of
equal width and again for scores from 0.9 in bins of 0.01, in one column per digest regime (`regimes` in `config.yaml`). The 95% intervals of its counts and calibration
shares resample whole spectra within each species 1,000 times, because residues of one spectrum
share its errors. Outputs default to
`results/aa_score_fragment_evidence/`. The completed run, tables and figures, is kept in
`/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/aa_score_fragment_evidence/`; set
`output_dir` in `config.yaml` to that path to render figures from it or to update it.

```bash
sbatch --partition=p.hpcl91 --gres=gpu:h100:1 --cpus-per-task=16 --mem=96G --time=02:00:00 \
  --array=0-3%4 --output=results/aa_score_fragment_evidence/slurm/%A_%a.out \
  --wrap='set -euo pipefail; names=(Chromera_Velia N_crassa Oryzias_latipes Phaeodactylum_tricornutum);
    name=${names[$SLURM_ARRAY_TASK_ID]};
    uv run python -m experiments.aa_score_fragment_evidence.residue_table "$name" --annotation-workers 16;
    uv run python -m experiments.aa_score_fragment_evidence.peak_ablation "$name" --annotation-workers 16;
    uv run python -m experiments.aa_score_fragment_evidence.candidate_edits "$name" --annotation-workers 16;
    uv run python -m experiments.aa_score_fragment_evidence.reference_residues "$name" --annotation-workers 16'
sbatch --partition=p.hpcl94c --cpus-per-task=4 --mem=48G --time=01:00:00 --array=0-3%4 \
  --output=results/aa_score_fragment_evidence/slurm/baselines_%A_%a.out \
  --wrap='names=(Chromera_Velia N_crassa Oryzias_latipes Phaeodactylum_tricornutum);
    uv run python -m experiments.aa_score_fragment_evidence.baseline_residues "${names[$SLURM_ARRAY_TASK_ID]}"'
sbatch --partition=p.hpcl94c --cpus-per-task=8 --mem=32G --time=01:00:00 --array=0-3%4 \
  --output=results/aa_score_fragment_evidence/slurm/peptdeep_%A_%a.out \
  --wrap='names=(Chromera_Velia N_crassa Oryzias_latipes Phaeodactylum_tricornutum);
    uv run --script experiments/aa_score_fragment_evidence/predicted_fragments.py \
      "${names[$SLURM_ARRAY_TASK_ID]}" --instrument Lumos --threads 16'
sbatch --partition=p.hpcl94c --cpus-per-task=4 --mem=64G --time=00:30:00 \
  --output=results/aa_score_fragment_evidence/slurm/figures_%j.out \
  --wrap='uv run python -m experiments.aa_score_fragment_evidence.figures'
```

`figures.py --ions by` counts b and y ions only, `--all-candidates` uses every scored
candidate, `--flank sum` adds the two flanking sites in the intensity figure and
`--peptdeep-instrument` chooses the AlphaPeptDeep prediction. `--gap-tolerance` and
`--gap-resolution` set the mass tolerance and grid of the gap sequence count (unmodified
residues, I and L counted once), and `--anchor-tolerance` the prefix-mass tolerance of the
error blocks. `candidate_edits.py --isobaric-tolerance` sets which residues and pairs count
as isobaric.

Phosphate moves are labelled against the decoded candidate, which is right at the peptide level;
the reference's phosphosite is a PSM-level assignment, not a localisation.

The AlphaPeptDeep comparison asks whether a residue without b or y ions at either flanking site
scores lower when AlphaPeptDeep expects strong ions there. Expectation and score both depend on
the residue's position, so the within-candidate correlation is also given after removing the
mean of each relative-position bin. A fragment outside the acquired m/z range counts as absent.
The training data replace synthetic backbones with PeptDeep predictions
(`docs/dataset_pipeline.md`), so agreement with AlphaPeptDeep is partly expected.

The two examples follow stated rules at `--example-quantile` (default 0.9), so they show a
clear rather than a typical effect. The ablation example is the sampled spectrum of 10 to 14
residues at that quantile of the mean decrease of the residues next to a removed site. The
annotated spectrum is the right first candidate of 8 to 16 residues, with two adjacent
residues without a covered site, at that quantile of the mean score of covered minus
uncovered residues.
