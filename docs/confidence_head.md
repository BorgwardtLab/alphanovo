# Confidence head

The decode ranks candidates by their score, the geometric mean of their token probabilities lowered by 1.0 outside the
precursor window. The confidence head states the probability that a candidate is the peptide of its spectrum. After the
decode, the best candidates of every spectrum pass once more through both decoders with teacher forcing
(`AlphaNovo.decode_with_evidence`), so every token carries what both decoders make of it:

- the hidden state of each decoder at the position that predicts the token,
- the probability each decoder gives the token and the entropy of each decoder's prediction,
- the token itself.

Every candidate is also described by a few numbers:

- the score and whether the candidate fits the precursor,
- the mean and lowest log-probability under each decoder,
- the token probabilities of the decoder that generated the candidate: the second and third weakest token, the share of
  tokens below 0.5, 0.9 and 0.99, the summed log-probability, also as a share among the candidates, and the mean and
  largest entropy,
- the candidate list: rank, whether a lower-ranked candidate with other residue masses exists, and the score gap to it,
- the precursor error at the nearest allowed isotope, that isotope, and the number of residues.

A small network averages the token descriptions over the residues, reads them together with the position after the last
residue, where both decoders have read the whole candidate, and with the candidate's numbers. Its output adds to the score
on the log-odds scale. A second network states whether each residue is right, and its loss shapes the token descriptions
during the fit. The head leaves the order of the candidates unchanged and writes its probability to the `head_confidence`
column of the predictions. The `aa_scores` column then holds the second network's probability that each residue is right,
0.0 at the CLS and EOS tokens and at padding, in place of the decoder's token probabilities, and an empty list for the
candidates the head does not describe.

## Fit

A trained checkpoint gets its head before it is used for inference: train, fit the head, infer.
`scripts/fit_confidence_head.py` decodes labelled spectra, a spectrum library (HDF) or an Arrow data set, with the
settings of `scripts/inference.py` (`config/inference_settings.yaml`), fits the head on the result and writes the
checkpoint with the head added. A head the checkpoint already holds is replaced. The data settings are those of
inference: `data.dataset_type=in_memory` for a spectrum library, and `data.dataset_type=streaming` with
`inference.sort_by_precursor_mass=false` for an Arrow data set.

```bash
uv run python scripts/fit_confidence_head.py \
    inference.model.checkpoint=model.ckpt \
    confidence_head.spectra=labelled_spectra.hdf \
    confidence_head.output=model_with_head.ckpt \
    data.dataset_type=in_memory
```

Feature-extraction, labeling, and optimization hyperparameters live in `config/confidence_head/default.yaml`
(overridable via `confidence_head.features.*`, `confidence_head.labels.*`, and `confidence_head.training.*`).

A decode with fewer beams returns fewer candidates, which changes the numbers of the candidate list. One head therefore
learns from the candidate list of every spectrum cut to its first 1, 2, ..., 20 candidates (`confidence_head.n_candidates`). A list of
k candidates gives the fit k rows, one per candidate, and each row weighs 1/k in the loss, so the short lists weigh as
much as the long ones, which hold most rows. A candidate counts as right when every residue has the mass of the reference's within 0.001 Da. A fifth of the peptides,
chosen by hash, stays out of the fit and reports its loss. The fit keeps the decoder states of every token of every
described candidate in memory, without padding, so its memory grows with the number of labelled spectra.

## Inference

The head reads the decoder states, so it belongs to the checkpoint it was fitted on and is stored in it, under
`confidence_head.` in the state dict (with its feature settings under `alphanovo_confidence_head_feature_config` so
inference reproduces the fit-time features automatically). Inference runs the head whenever the checkpoint holds one. A checkpoint without a
head decodes without the `head_confidence` column, with the decoder's token probabilities in `aa_scores`. Decode with the
decoding the head was fitted on, because the precursor match mode changes the score. The head describes the best 20 candidates of a
decode, or all of them when the decode returns fewer, so one fitted head scores decodes with any number of beams.
Candidates behind the 20th get no confidence. A decode that returns a single candidate leaves the head no candidate list
to compare, and the head then separates right from wrong candidates less well than on a longer list. The second pass reads
the described candidates of a spectrum in one call per decoder (`PeptideDecoder.forward_candidates`), against the
spectrum's encoder keys and values projected once, as cached decoding does. It adds to the decoding time in proportion
to the number of described candidates.
