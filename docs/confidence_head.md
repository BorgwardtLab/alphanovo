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

Decode labelled spectra with `scripts/inference.py ... inference.compute_metrics=true`, which writes the labels to the
`truth` column, and fit the head on the predictions:

```bash
uv run python -m alphanovo.cli.confidence_head predictions/*_predictions.csv --output confidence_head.pt
```

A decode with fewer beams returns fewer candidates, which changes the features of the candidate list. One head therefore
learns from the candidate list of every spectrum cut to its first one, two, three and four candidates (`--n-candidates`).
A candidate counts as right when every residue has the mass of the reference's within 0.001 Da. A fifth of the
peptides, chosen by hash, selects the epoch.

## Inference

```bash
uv run python scripts/inference.py ... inference.confidence_head=confidence_head.pt
```

The head reads the best four candidates of a decode, or all of them when the decode returns fewer, so one fitted head
scores decodes with any number of beams. A decode that returns a single candidate leaves the head no candidate list to
compare, and the head then separates right from wrong candidates less well than on four. Candidates behind the fourth get
no confidence. Decode with the precursor match mode
the head was fitted on, because the head cannot check it and it changes the score.
