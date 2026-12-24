# AlphaNovo

<p align="center">
  <img src="https://huggingface.co/MannLabs/alphanovo/resolve/main/assets/alphanovo_overview.gif" width="480"
       alt="AlphaNovo reads peptides from mass spectra, adds those the reference cannot explain to the database, and confirms them with established search engines">
</p>

## Introduction

AlphaNovo is a discovery engine that couples de novo sequencing to database search and expands the database with
peptides that the reference cannot explain. It works in three phases. First, it sequences each spectrum with a
transformer-based model. Second, it selectively adds novel peptides to the search database. Third, this expanded
search space is used within established search engines to identify and quantify those peptides.

The sequencing model has a shared spectrum encoder and two decoders, one that writes the peptide from the N terminus
and one from the C terminus. Beam search merges the candidates of both, and a confidence head gives each candidate a
probability of being correct.

## Installation

AlphaNovo runs on Python 3.13 or later. For inference, install it from PyPI:

```bash
pip install alphanovo
```

Training, evaluation, the search workflows and the analyses run from a clone of the repository, installed with
[uv](https://docs.astral.sh/uv/), which also provides Python 3.13:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/MannLabs/alphanovo.git && cd alphanovo
uv sync
```

`uv sync` installs the dependency versions pinned in `uv.lock`, among them PyTorch 2.10 on Linux and PyTorch 2.15 on
macOS. A fresh installation takes about two minutes. The figure and analysis code also needs
`uv sync --extra figures`. In a clone, put `uv run` in front of `hf` and
`alphanovo-inference` below; the demo file is already in `demo/`.

On an NVIDIA GPU, `uv sync --extra flash` adds flash-attn, which inference uses for faster attention when it is
installed. Training requires it.

## Inference

### Quick start

Download the model weights (1.1 GB) from [Hugging Face](https://huggingface.co/MannLabs/alphanovo) and the
1,000 [demo spectra](https://github.com/MannLabs/alphanovo/blob/main/demo/README.md), then sequence them:

```bash
hf download MannLabs/alphanovo alphanovo.ckpt --local-dir checkpoints
curl -LO https://github.com/MannLabs/alphanovo/raw/main/demo/Apis-mellifera.hdf
alphanovo-inference \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=Apis-mellifera.hdf \
  inference.output_path=outputs/demo \
  model.varlen=false loaders.val_batch_size=32
```

The run writes `outputs/demo/Apis-mellifera_predictions.csv` with four candidates per spectrum, 4,000 rows in total.
`peptide_prediction_detokenized` is the predicted sequence, `calibrated_score` the probability from the confidence
head, and `beam_rank` orders the candidates of a spectrum, with 0 for the best. The best candidate of the first
spectrum (`spec_idx` 23) is `TQHHELYK` with a score of about 0.985.

The run takes five to six minutes on eight cores of an Intel Xeon Silver 4116 and about two minutes on one NVIDIA L40S
GPU, of which 18 seconds are decoding. On whole acquisitions and with the default two beams per decoder, AlphaNovo
sequences 788 spectra per second on one NVIDIA H100 GPU and 140 spectra per second on an Apple M5 Max.

### Your own data

`inference.peak_path` takes a Thermo raw, mzML or MGF file, or a directory of them, with no conversion step. With
the weights downloaded from [Hugging Face](https://huggingface.co/MannLabs/alphanovo) as in the quick start, replace
`data/run.raw` with your file:

```bash
alphanovo-inference \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=data/run.raw \
  inference.output_path=outputs/run
```

Raw files need neither Mono nor a separate converter: if no .NET 8 runtime is installed, the first run downloads
Microsoft's runtime to `~/.cache/alphanovo/dotnet`, or to `.dotnet/` in a clone. An MGF file has no isolation
windows and needs `inference.precursor_match_mode=ppm`.

Going deeper:

- [Inference](https://github.com/MannLabs/alphanovo/blob/main/docs/inference.md) describes all settings, the output columns, how raw files are read and the
  conversion options.
- `model.n_beams` and `model.num_return_sequences` set the beams per decoder and the candidates kept per spectrum
  (2 and 4 by default).
- [Precursor matching](https://github.com/MannLabs/alphanovo/blob/main/docs/precursor_matching.md) explains `inference.precursor_match_mode`.
- Inference picks its batch size, precision and attention for the machine it runs on;
  [hardware settings](https://github.com/MannLabs/alphanovo/blob/main/docs/inference.md#hardware-settings) explains the rule and how to override it.

### Database search extension

The search workflows decode the spectra, append the predicted peptides to a reference FASTA and search the extended
database, with DIA-NN for DIA runs and FragPipe for DDA runs. They submit their stages to SLURM. See the
[DIA workflow](https://github.com/MannLabs/alphanovo/blob/main/docs/dia_search_workflow.md) and the [DDA workflow](https://github.com/MannLabs/alphanovo/blob/main/docs/dda_search_workflow.md).

## Evaluation

`scripts/evaluate_per_file.py` decodes labelled HDF files and writes one row of metrics per file:

```bash
uv run python scripts/evaluate_per_file.py \
  --checkpoint checkpoints/alphanovo.ckpt \
  --peak-dir demo \
  --output-csv outputs/demo/per_file_metrics.csv \
  --override model.varlen=false --override loaders.val_batch_size=32
```

On the demo file, the column `test/mass_precision_recall_pep_recall` reads 0.862 on an NVIDIA L40S GPU and 0.859 on
the CPU. It is the share of spectra whose best candidate matches the labelled peptide residue by residue, where
residues of equal mass such as I and L count as the same.

The analyses of the manuscript have their own instructions:

- [Plasma antibody peptides](https://github.com/MannLabs/alphanovo/blob/main/experiments/plasma/README.md)
- [Gut metaproteomics](https://github.com/MannLabs/alphanovo/blob/main/experiments/metaproteomics_explorations/README.md)
- [Noncanonical HLA class I peptides](https://github.com/MannLabs/alphanovo/blob/main/experiments/dark_immunopeptidome/README.md)
- [Cross-species entrapment](https://github.com/MannLabs/alphanovo/blob/main/experiments/entrapment/README.md)
- [Inference speed](https://github.com/MannLabs/alphanovo/blob/main/experiments/inference_speed/README.md)

## Training

`scripts/train.py` trains the model from the settings in [`config/train.yaml`](https://github.com/MannLabs/alphanovo/blob/main/config/train.yaml):

```bash
uv run python scripts/train.py
```

For faster training on NVIDIA GPUs, use `uv run --extra flash python scripts/train.py training.fast_cuda=true`.
This requires the default 512-wide SwiGLU model, BF16 mixed precision, packed FlashAttention and right-padded
labels. Use the locked PyTorch and Triton versions. The fused operations support first-order gradients.
Muon replays its fixed operations in a CUDA graph. During fitting, the training process skips PyTorch's
sentinel fills for uninitialized memory and restores the setting on exit.

Both decoders and all losses stay active. The decoder skips padded feed-forward rows in batches with at
least 4,096 live positions and 40% padding. Only logits at valid positions are meaningful during training.
Validation uses the standard model operations. Muon uses private PyTorch helpers. Rerun the
[training](https://github.com/MannLabs/alphanovo/blob/main/tests/unit/test_multi_objective.py) and
[optimizer](https://github.com/MannLabs/alphanovo/blob/main/tests/unit/test_optimizers.py) comparisons when changing
GPU architecture or library versions.

The [dataset pipeline](https://github.com/MannLabs/alphanovo/blob/main/docs/dataset_pipeline.md) describes how the training data are built, and
[`config/hydra/launcher/`](https://github.com/MannLabs/alphanovo/blob/main/config/hydra/launcher/README.md) contains the SLURM launchers. A trained checkpoint gets its
[confidence head](https://github.com/MannLabs/alphanovo/blob/main/docs/confidence_head.md) before inference.

## Contributing

[Development](https://github.com/MannLabs/alphanovo/blob/main/docs/development.md) covers the development install, tests, debugging and cluster notes. We run
AlphaNovo on SUSE Linux Enterprise Server 15 SP7 (x86-64) with NVIDIA GPUs and on Macs with Apple silicon, and the
test suite runs on Ubuntu with Python 3.13 in GitHub Actions.

## License

The code and the model weights are released under the [Apache License, version 2.0](https://github.com/MannLabs/alphanovo/blob/main/LICENSE). The demo spectra are
licensed under CC BY 4.0, see [`demo/README.md`](https://github.com/MannLabs/alphanovo/blob/main/demo/README.md).

## Cite

If you use AlphaNovo, please cite the preprint:

Lebedev, M., Hartout, P. et al. Revealing the hidden proteome with AlphaNovo. bioRxiv (2026). https://doi.org/10.64898/2026.12.17.774742
