# Confidence head

The decode ranks candidates by their score, the geometric mean of their token probabilities lowered by 1.0 outside the
precursor window. The confidence head states the probability that a candidate is the peptide of its spectrum. It reads only
what the decode already returns, so nothing passes through the model a second time:

- the score and whether the candidate fits the precursor,
- the token probabilities of the candidate: mean and lowest log-probability, the second and third weakest token, the
  share of tokens below 0.5, 0.9 and 0.99, and the summed log-probability, also as a share among the candidates,
- the candidate list: rank, whether a lower-ranked candidate with other residue masses exists, and the score gap to it,
- the precursor error at the nearest allowed isotope, that isotope, and the number of residues.

A small network on these features adds to the score on the log-odds scale. The head leaves the order of the candidates
unchanged and writes its probability to the `head_confidence` column of the predictions.

## Fit

Decode labelled spectra with `scripts/inference.py` and fit the head on the predictions it writes:

```bash
uv run python -m alphanovo.cli.confidence_head predictions/*_predictions.csv --output confidence_head.pt
```

The head describes the four best candidates of every spectrum (`--n-candidates`). A candidate counts as right when every
residue has the mass of the reference's within 0.001 Da. A fifth of the peptides, chosen by hash, selects the epoch.

## Inference

```bash
uv run python scripts/inference.py ... inference.confidence_head=confidence_head.pt
```

Decode with the settings the head was fitted on. The head refuses a decode that returns another number of candidates per
spectrum. It cannot check the number of beams or the precursor match mode, which also change its features. Candidates
behind the fitted ones get no confidence.
