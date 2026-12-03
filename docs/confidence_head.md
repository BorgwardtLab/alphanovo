# Confidence head

The confidence head estimates the probability that a decoded peptide is correct. It is a small network fitted after
training on labelled spectra and stored in the model checkpoint.

## How it works

After the decode, both decoders read the best candidates of each spectrum (up to 20) once more. The head combines what
the decoders report about each residue with candidate-level evidence, such as the decode score, the precursor mass error
and how the candidate compares with the other candidates of its spectrum. It writes two outputs:

- `calibrated_score`: the probability that the candidate is the peptide of its spectrum. The decode score stays in
  `uncalibrated_score`.
- `aa_scores`: the probability that each residue is correct, in place of the decoder's token probabilities.

The head does not reorder candidates. Candidates behind the 20th get no confidence.

## Fit

Fit the head after training. `scripts/fit_confidence_head.py` decodes labelled spectra with the inference settings
(`config/inference.yaml`), fits the head and writes a copy of the checkpoint with the head added or replaced. Part of the
peptides is held out to report a validation loss. The fit keeps the decoder states of all candidates in memory, so its
memory grows with the number of labelled spectra.

```bash
uv run python scripts/fit_confidence_head.py \
    inference.model.checkpoint=model.ckpt \
    confidence_head.spectra=labelled_spectra.hdf \
    confidence_head.output=model_with_head.ckpt \
    data.dataset_type=in_memory
```

For an Arrow data set, use `data.dataset_type=streaming inference.sort_by_precursor_mass=false`. The fit settings are in
`config/confidence_head/default.yaml`.

## Inference

Inference runs the head whenever the checkpoint holds one. Without a head, predictions have no `calibrated_score` column
and `aa_scores` holds the decoder's token probabilities. Decode with the settings the head was fitted on, because the
precursor match mode changes the scores the head reads.
