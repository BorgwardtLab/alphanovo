# From raw files to a database search

AlphaNovo sequences data-dependent (DDA) runs. It cannot sequence DIA runs, but DIA runs can be searched against the
database it extends: sequence DDA runs of the same kind of sample, then search the DIA runs in step 3.

The three steps run on one computer. The [DIA](dia_search_workflow.md) and [DDA](dda_search_workflow.md) workflows
submit the same steps to a SLURM cluster, with their own spectral library and decoys. In a clone of the repository, put
`uv run` in front of the commands.

## 1. Sequence the DDA runs

```bash
alphanovo-inference \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=data/dda_runs \
  inference.output_path=outputs/study
```

`inference.peak_path` is a Thermo raw, mzML or MGF file or a directory of them. The
[README](../README.md#quick-start) shows how to download the checkpoint, and [Inference](inference.md) describes the
prediction table.

## 2. Add the novel peptides to the reference

```bash
alphanovo extend-fasta \
  --predictions outputs/study/dda_runs_predictions.csv \
  --fasta reference.fasta \
  --fasta contaminants.fasta \
  --output-fasta outputs/study/extended.fasta \
  --score-min 0.9
```

`--score-min` is the lowest `calibrated_score`, the probability that a prediction is right, a peptide needs to be
added. A peptide is left out when a reference protein explains it: the protein contains the same sequence, with I and L
counted as equal, or one of equal mass that the spectrum cannot tell apart. By default this includes carbamidomethyl on
the N-terminus, lysine or histidine, which looks like an extra glycine; add `--no-carbamidomethyl-amines` for samples
that were not alkylated.

| File | Content |
| --- | --- |
| `extended.fasta` | The references, then one entry `>a\|alphanovo_1\|alphanovo_1` per novel peptide |
| `extended.extend_manifest.json` | For each added entry, the predicted sequences behind it |
| `extended.reference_forms.tsv` | Predictions that a reference protein explains, in the reference spelling |
| `extended.extend_fasta.log` | How many predictions passed each filter |

## 3. Search with the extended FASTA

- **DIA-NN:** add `extended.fasta` with **Add FASTA** and predict a library from it with the mode **Prediction from
  FASTA**, then search the runs with that library. DIA-NN makes its own decoys. See the
  [DIA-NN documentation](https://github.com/vdemichev/DiaNN).
- **FragPipe:** select `extended.fasta` with **Browse** on the **Database** tab, then click **Add decoys**. See the
  [FragPipe tutorial](https://fragpipe.nesvilab.org/docs/tutorial_fragpipe.html).

Both programs digest the added peptides like proteins. A peptide with an internal K or R stays whole only if the search
allows enough missed cleavages, and HLA peptides need a non-specific digest.

## Read the result

A peptide that the report assigns only to `alphanovo_N` entries is a novel candidate. To find its spectra, look the
entry up in `extended.extend_manifest.json` and filter `peptide_prediction_detokenized_unmodified` in the prediction
table by its `predicted_sequences`; `source_file` and `spec_idx` name the spectrum.

The false discovery rate of a search covers all its identifications together. Added peptides are a small part of them,
and their own error rate can be higher.
