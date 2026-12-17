# AlphaNovo

## Introduction

AlphaNovo is a discovery engine that couples de novo sequencing to database search and expands the database with
peptides that the reference cannot explain. It works in three phases. First, it sequences each spectrum with a
transformer-based model. Second, it selectively adds novel peptides to the search database. Third, this expanded
search space is used within established search engines to identify and quantify those peptides.

The sequencing model has a shared spectrum encoder and two decoders, one that writes the peptide from the N terminus
and one from the C terminus. Beam search merges the candidates of both, and a confidence head gives each candidate a
probability of being correct.

## Installation

AlphaNovo is installed with [uv](https://docs.astral.sh/uv/), which also provides Python 3.13:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/MannLabs/alphanovo.git && cd alphanovo
uv sync
```

`uv sync` installs the dependency versions pinned in `uv.lock`, among them PyTorch 2.10 on Linux and PyTorch 2.15 on
macOS. A fresh installation takes about two minutes.

On an NVIDIA GPU, `uv sync --extra flash` adds flash-attn for the default attention (`model.varlen=true`). Without
flash-attn, pass `model.varlen=false`.

## Inference

### Quick start

Download the model weights (1.1 GB) from [Hugging Face](https://huggingface.co/MannLabs/alphanovo) and sequence the
1,000 spectra of [`demo/Apis-mellifera.hdf`](demo/README.md):

```bash
uv run hf download MannLabs/alphanovo alphanovo.ckpt --local-dir checkpoints
uv run python scripts/inference.py \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=demo/Apis-mellifera.hdf \
  inference.output_path=outputs/demo \
  data.dataset_type=in_memory \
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

AlphaNovo reads spectra from HDF files, so an mzML or MGF file is converted first. These commands convert the mzML
file of the test suite and sequence it. Replace the path and the name `small` with your file:

```bash
uv run python -m alphanovo.utils.converters.mzml_to_speclib \
  tests/test_data/conversion/small.mzML --output spectra/ --mode spectra-only
uv run python scripts/inference.py \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=spectra/small.hdf \
  inference.output_path=outputs/small \
  data.dataset_type=in_memory \
  model.varlen=false loaders.val_batch_size=32
```

An MGF file has no isolation windows, so its commands use `mgf_to_speclib` and the ppm precursor match:

```bash
uv run python -m alphanovo.utils.converters.mgf_to_speclib \
  tests/test_data/conversion/small.mgf --output spectra/ --mode spectra-only
uv run python scripts/inference.py \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=spectra/small.hdf \
  inference.output_path=outputs/small \
  data.dataset_type=in_memory \
  model.varlen=false loaders.val_batch_size=32 \
  inference.precursor_match_mode=ppm
```

Going deeper:

- [Inference](docs/inference.md) describes all settings, the output columns and the conversion options.
- `model.n_beams` and `model.num_return_sequences` set the beams per decoder and the candidates kept per spectrum
  (2 and 4 by default).
- [Precursor matching](docs/precursor_matching.md) explains `inference.precursor_match_mode`.
- `hardware=<preset>` selects the batch size for a GPU type from [`config/hardware/`](config/hardware/).

### Database search extension

The search workflows decode the spectra, append the predicted peptides to a reference FASTA and search the extended
database, with DIA-NN for DIA runs and FragPipe for DDA runs. They submit their stages to SLURM. See the
[DIA workflow](docs/dia_search_workflow.md) and the [DDA workflow](docs/dda_search_workflow.md).

## Evaluation

`scripts/evaluate_per_file.py` decodes labelled HDF files and writes one row of metrics per file:

```bash
uv run python scripts/evaluate_per_file.py \
  --checkpoint checkpoints/alphanovo.ckpt \
  --peak-dir demo \
  --output-csv outputs/demo/per_file_metrics.csv \
  --override data.dataset_type=in_memory \
  --override model.varlen=false --override loaders.val_batch_size=32
```

On the demo file, the column `test/mass_precision_recall_pep_recall` reads 0.862 on an NVIDIA L40S GPU and 0.859 on
the CPU. It is the share of spectra whose best candidate matches the labelled peptide residue by residue, where
residues of equal mass such as I and L count as the same.

The analyses of the manuscript have their own instructions:

- [Plasma antibody peptides](experiments/plasma/README.md)
- [Gut metaproteomics](experiments/metaproteomics_explorations/README.md)
- [Noncanonical HLA class I peptides](experiments/dark_immunopeptidome/README.md)
- [Cross-species entrapment](experiments/entrapment/README.md)
- [Inference speed](experiments/inference_speed/README.md)

## Training

`scripts/train.py` trains the model from the settings in [`config/train.yaml`](config/train.yaml):

```bash
uv run python scripts/train.py
```

The [dataset pipeline](docs/dataset_pipeline.md) describes how the training data are built, and
[`config/hydra/launcher/`](config/hydra/launcher/README.md) contains the SLURM launchers. A trained checkpoint gets its
[confidence head](docs/confidence_head.md) before inference.

## Contributing

[Development](docs/development.md) covers the development install, tests, debugging and cluster notes. We run
AlphaNovo on SUSE Linux Enterprise Server 15 SP7 (x86-64) with NVIDIA GPUs and on Macs with Apple silicon, and the
test suite runs on Ubuntu with Python 3.13 in GitHub Actions.

## License

The code and the model weights are released under the [Apache License, version 2.0](LICENSE). The demo spectra are
licensed under CC BY 4.0, see [`demo/README.md`](demo/README.md).

## Cite

A manuscript describing AlphaNovo is in preparation. Citation details will be added here when it is available.
