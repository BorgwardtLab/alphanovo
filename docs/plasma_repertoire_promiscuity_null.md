# Repertoire promiscuity null

Methods note for the plasma personal-proteome figure. It covers one control: the background rate at
which a donor's antibody repertoire explains a peptide that it has no reason to explain.

## The question

The IG origin says a peptide is antibody protein because some donor's repertoire spells it. A
repertoire is a few million variations on a few dozen V and J frameworks, so that statement is only
worth something if a peptide of the same length and composition does not land in a repertoire
routinely. Two rates matter, and they fail in opposite directions:

- the **match rate**, how often a peptide lands in at least one repertoire. A high null match rate
  means the IG origin itself is chance.
- the **promiscuity rate**, how often a peptide that landed anywhere landed in more than one donor.
  A high rate means the origin may hold while *donor-specific* does not, and donor-specific is what
  the private-IG claim rests on.

## Method

Every peptide accepted at 1% run-level FDR is redrawn as ten scrambles of its own residues, so each
decoy preserves the length and amino-acid composition of the peptide it came from and differs only
in residue order, which is the part a repertoire match reads. A scramble that spells a real queried
peptide is discarded, because scoring an observation as a decoy would flatter the null.

Both arms are then asked the same question against the same 18 repertoire FASTAs: one Aho-Corasick
automaton over both arms, one linear scan per repertoire. A replicate therefore costs another search
string rather than another pass over a gigabyte of protein, which is what makes the measurement
affordable at ten replicates.

Rates are reported per resolved length, and the arms are compared within a length. Both rates rise
steeply as peptides get shorter, since a shorter string has more places to land, so one pooled
number would hide the effect the length floor exists to control.

Both arms are matched by exact substring on the I/L-collapsed repertoire, not by the full matching
relation. A scramble carries no anchor-bag pattern and no modified spelling, so those two layers
have nothing to ask of it; running them on the observed arm alone would compare a wide relation
against a narrow one. The measured rate is the exact layer's, and the two wider layers can only
raise both arms.

## Result

Cohort of 18 donors, joint-bidirectional predictions, 49,824 queried peptides and 498,214 decoys,
seed 12345.

| Resolved residues | Peptides | Match rate | Promiscuous, of matched | Mean donors when matched | Decoys | Decoys matched | Null match rate | Observed / null |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 611 | 24.9% | 89% | 10.1 | 6,097 | 103 | 1.6894% | 15x |
| 8 | 1,775 | 36.6% | 89% | 9.9 | 17,741 | 70 | 0.3946% | 93x |
| **9** | **3,524** | **37.7%** | **87%** | **9.4** | **35,236** | **21** | **0.0596%** | **632x** |
| 10 | 3,262 | 18.6% | 84% | 8.3 | 32,620 | 1 | 0.0031% | 6,080x |
| 11 | 5,044 | 28.9% | 85% | 8.9 | 50,440 | 0 | 0% | no decoy hit |
| 12 | 4,450 | 18.4% | 81% | 8.0 | 44,500 | 0 | 0% | no decoy hit |
| 13 | 4,983 | 15.4% | 76% | 7.7 | 49,830 | 0 | 0% | no decoy hit |
| 14 and over | 26,175 | 8.7% | 83% | 9.2 | 261,750 | 0 | 0% | no decoy hit |

Pooled over the analysed population, peptides resolving nine residues or more: 7,266 of 47,438
peptides match a repertoire (15.3%) against 22 of 474,376 decoys (0.0046%), a ratio of about 3,300.
Of the matched peptides, 83.3% are carried by more than one donor.

## What it supports, and what it does not

The null match rate is what sets the analysis floor of nine resolved residues. It is the shortest
length at which a scramble essentially stops landing: 1.69% at seven residues, 0.39% at eight,
0.060% at nine, and no decoy hit at all above ten. Eight is 6.6 times looser than nine and seven is
28 times looser, so the floor is read off this curve rather than assumed.

The promiscuity rate is why the figure quotes the private wedge rather than the IG wedge. A matched
peptide is typically carried by nine of the 18 repertoires, which is what germline framework
sequence looks like; only a peptide carried by exactly one donor says anything about that donor.

Three limits are worth stating in the paper.

- The control bounds coincidence, not misreading. A scramble tests whether residues in that
  composition land in a repertoire by chance; it cannot test whether the spectrum was sequenced
  correctly in the first place.
- The observed arm here (15.3% at the floor) is not the IG origin share of the figure (18.7%). The
  origin assignment takes the reference proteome first and asks all three matching layers, so it is
  a different and wider question than this control's exact layer.
- The rate is a population property, not a per-peptide confidence. It says how often the procedure
  returns a repertoire match for a peptide with no reason to have one; it does not rank the
  individual matches.

## Reproducing it

```bash
sbatch experiments/plasma/run_ig_promiscuity_null.sbatch
```

The launcher carries this run's cohort, repertoire manifest, predictions, replicate count and seed,
and refuses to overwrite an existing output directory. `REPLICATES=` and `SEED=` override the null's
two knobs; `COHORT=`, `PREDICTIONS=` and `OUT_DIR=` point it at another population. The measurement
itself is `experiments/plasma/ig_promiscuity_null.py`, which the launcher calls:

```bash
uv run --frozen python experiments/plasma/ig_promiscuity_null.py run --help
```

`promiscuity_by_length.tsv` carries the curve above and `promiscuity_summary.json` the pooled rates,
the replicate count and the seed. The run behind this note took 1 min 49 s on eight CPUs. A copy of
the table sits beside this note as `plasma_repertoire_promiscuity_null.tsv`.
