# alphanovo

## Database searches

DIA and DDA searches share inference, FASTA extension and per-stage SLURM
configuration. DIA generates a spectral library and searches with DIA-NN; DDA
uses stock FragPipe with the same digestion of added AlphaNovo entries.
See the [DDA workflow](docs/dda_search_workflow.md) for configuration and commands.

The plasma application includes checkpoint inference, the paired DDA/DIA searches, and the analysis behind Figure 4 and its supplementary results. [Plasma workflow](experiments/plasma/README.md)

## Benchmark

The [benchmark guide](experiments/benchmark/README.md) describes the PTM, species, and HLA
comparisons, metric definitions, commands, and output files.

## Development - to get started

Here're the instructions for getting this project to run for now:

### Option 1: Using uv (Recommended)

1. Install `uv` if you haven't already:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

2. Clone the repo and change the directory:
```bash
git clone https://github.com/MannLabs/alphanovo.git && cd alphanovo
```

3. Create and activate a virtual environment with Python 3.13 (the project requires 3.13 or newer):
```bash
uv venv --python 3.13
source .venv/bin/activate
```

4. Install the dependencies:
```bash
uv sync --extra dev && pre-commit install
```
This installs the package and adds hooks to avoid committing dirty code.

### Final setup steps (for both options)

4. Create a directory for the data that Georg provided and copy the files there:
```bash
ln -s /fs/pool/pool-mann-borgwardt/alphapeptseq ./data
```

5. To try out the script you can just run the following command:
```bash
python scripts/running.py
```

6. To compute metrics on labelled HDFs, one row per file, run:
```bash
uv run python scripts/evaluate_per_file.py \
  --checkpoint outputs/checkpoints/model.ckpt \
  --peak-dir data/evaluation \
  --output-csv outputs/evaluation/per_file_metrics.csv
```
`scripts/inference.py` writes the predictions, as described in the inference notes below.

Inference defaults to `hardware=h100`. Pass `hardware=<card>` to select the
inference batch size, precision and attention settings for your GPU. For example,
`hardware=rtx5000 loaders.val_batch_size=16` selects the RTX 5000 preset and
overrides its inference batch size. Use `hardware=debug` for small inference
batches. A selected `loaders=<option>` takes precedence over the preset's batch
size. Training batch sizes come from `config/train.yaml`, so pass
`loaders.train_batch_size` and `loaders.val_batch_size` to train on a smaller card.
On a Mac, pass `hardware=mac`. It turns off varlen attention, which needs flash-attn
and so an NVIDIA GPU, and its batch of 32 fits an 8 GB Mac; with 16 GB or more, pass
`loaders.val_batch_size=64`. See the [hardware presets](config/hardware/). Runs that
land on the CPU use float32 (`32-true`) whatever the preset says, with a warning,
because half-precision autocast is much slower there.

### Inference notes

AlphaNovo inference defaults to unconstrained beam search
(`model.use_constraints=false`) with `inference.precursor_match_mode=window`,
2 beams per decode direction (`model.n_beams=2`) and the 4 highest-scoring
candidates per spectrum (`model.num_return_sequences=4`). Beam
search runs without AlphaNovo's logits processors, and a candidate whose mass falls
outside the per-spectrum isolation window receives a confidence penalty of 1.0.
Window mode requires complete `isolation_window_target_mz`,
`isolation_window_lower_offset`, and `isolation_window_upper_offset` values for
every spectrum; missing or invalid rows are preserved as `NaN` during conversion and
rejected only when AlphaNovo window-mode inference uses them. For input without
isolation windows, set `inference.precursor_match_mode=ppm`, which matches predicted
precursor mass within `inference.precursor_mass_tol` and does not require
isolation-window metadata. Set `model.use_constraints=true` to constrain beam search
to the selected precursor bounds. Training keeps `ppm` and `use_constraints=true`
through `config/train.yaml`.

See [Precursor matching](docs/precursor_matching.md) for guidance on choosing
between isolation-window and ppm precursor matching during inference.

Autoregressive inference caches peptide history per beam and encoder projections
per spectrum. Set `model.use_kv_cache=false` for full-prefix recomputation.
`inference.deterministic=true` requests deterministic PyTorch algorithms.
Inference defaults to `false`. Training uses `training.deterministic`.

In-memory prediction batches spectra of similar neutral precursor mass and peak
count (`inference.sort_by_precursor_mass=true`): spectra in increasing mass are
split into groups of eight batches, each ordered by number of peaks, which keeps
padding low. Export writes predictions in input order and restores each
candidate's original `source_file`, `spec_idx` and beam rank. Changing the padded
peak width can change floating-point scores. Set the option to `false` to process
spectra in file order, including the order of random draws when sampling.

AlphaNovo checkpoints contain one shared spectrum encoder and two direction-specific
peptide decoders. Training evaluates the encoder once per batch and optimizes the
mean of the N-to-C and C-to-N decoder losses. Validation and testing decode
both directions and report N-to-C, C-to-N, and fused metrics. Inference decodes
both directions and merges their candidate pools: beam decoding returns the
`num_return_sequences` highest-scoring candidates across both directions
(`num_return_sequences` may be at most `2 * n_beams`), and greedy decoding
returns the single higher-scoring direction's prediction. Ties
select N-to-C. `model.decode_direction` selects which directional validation loss
is also logged under the existing `val/valid_greedy_loss` name; outputs and
ground truth are always returned in canonical N-to-C order. Set
`training.gradient_cosine_interval` to a positive step interval
to log the exact cosine similarity between the two decoder losses' shared-encoder
parameter gradients, or `null` to disable this diagnostic. Legacy single-decoder
checkpoints are not compatible with the joint architecture.

The standard training entry point trains the joint model. A saved joint checkpoint
loads directly through the regular inference entry point; training-only auxiliary
weights are skipped while all encoder and decoder weights remain strict:

```bash
uv run python scripts/inference.py \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  inference.peak_path=data/evaluation.hdf \
  inference.output_path=outputs/inference \
  data.dataset_type=in_memory
```

The run writes `<name>_predictions.csv` with one row per predicted peptide;
beam search yields several candidates per spectrum, ranked by `beam_rank`. `source_file` and
`spec_idx` identify the spectrum as the converter stored them, `sequence_with_bags` marks
residues whose order the fragments do not resolve, and `pif`, `sequence_coverage`,
`sequence_gini`, `normalized_count` and `mass_accuracy` describe how well the candidate's
fragments explain the spectrum. `inference.save_speclib=true` additionally writes
`<name>.hdf`, an alphabase SpecLibFlat holding the candidate spectra with dense fragment
matrices. AlphaNovo uses AlphaBase to calculate theoretical fragments once per
unique sequence, modification pattern and precursor charge. It matches observed
peaks within 20 ppm and retains the last
matching peak per dense cell. CSV annotation computes the precursor metrics
directly. HDF export retains the same matches and their dense matrices.
Annotation uses one CPU thread by default. Set `inference.annotation_workers` to process
independent peptidoforms concurrently, up to the CPUs available to the process.
After decoding, predictions are converted to table rows, annotated and written to the CSV and
HDF in blocks of `inference.export_block_spectra` spectra, so memory holds the prediction
lists and annotated spectra of one block at a time. The CSV does not depend on the block size.
The HDF holds the same candidates and fragments; its rows are sorted by spectrum identity and
score within each block, and blocks follow the order of the loaded spectra. The log reports each
finished block and the spectra remaining, so an interrupted run shows how far both files got.
All observed peaks and available source metadata are preserved in the export.
Annotation and export retain AlphaNovo's restriction to peptides of 1–50
residues. For a single residue, alphabase returns NaN for sequence coverage and
normalized count because there are no cleavage sites.

A checkpoint gets its confidence head between training and inference: train, fit the head,
infer. `scripts/fit_confidence_head.py` decodes labelled spectra with the inference settings and writes the
checkpoint with the head added. Inference then runs the head whenever the checkpoint holds one and writes its
probability to `calibrated_score`. The decoder's own score is `uncalibrated_score`. See [the confidence head](docs/confidence_head.md).

```bash
uv run python scripts/fit_confidence_head.py \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  confidence_head.spectra=data/labelled.hdf \
  confidence_head.output=outputs/checkpoints/model_with_head.ckpt \
  data.dataset_type=in_memory
```

For one metrics row per input file, use `scripts/evaluate_per_file.py`.

## Spectrum conversion

Convert between MGF/mzML, HDF spectral libraries, and Arrow datasets:

```bash
uv run python -m alphanovo.utils.converters.mgf_to_speclib input.mgf --output output/
uv run python -m alphanovo.utils.converters.mzml_to_speclib input.mzML --output output/ --mode spectra-only
uv run python -m alphanovo.utils.converters.speclib_to_mgf input.hdf output.mgf
uv run python scripts/preprocessing/convert_hdf_arrow.py hdf-to-arrow --input input.hdf --output output/
uv run python scripts/preprocessing/convert_hdf_arrow.py arrow-to-hdf --input output/validation --output output.hdf
```

Every converter accepts `--mode labeled` (the default) and `--mode spectra-only`.
Labeled conversion preserves valid labels, including chemistry outside the training
alphabet. Missing labels remain absent; invalid supplied labels fail the affected file
before replacing its output. Spectra-only conversion discards all labels without
parsing them; MGF output omits `SEQ`, while HDF/Arrow output has empty label
columns and `nAA=0`.

HDF and Arrow files store the precursor m/z reported by the acquisition as
`precursor_mz_observed`. Model inputs, MGF export and prediction export read only that
column. They and the HDF/Arrow converters reject files without it. `precursor_mz` is reserved for the m/z of a
search-engine PSM.
Spectra-only conversion also removes protein/gene assignments, peptide hashes,
fragment-match metrics, candidate scores and bag annotations. HDF saving generates
new hashes from the empty labels. Acquisition metadata and spectrum provenance are
preserved.
Labeled MGF exports use ProForma with UniMod IDs, such as `M[UNIMOD:35]`.
Annotations without an accession use signed mass deltas, such as `M[+15.995]`.
See [the dataset pipeline](docs/dataset_pipeline.md).

Prediction loading ignores stored peptide labels and their lengths. Supervised
evaluation requires a known peptide that the model alphabet can encode.

## Debugging

For debugging the training process, you can use the following command:
 `python scripts/running.py '+debug=debug'`

`config/debug/debug.yaml` only overrides the necessary parameters to reduce the
training time and keep the debugging process as fast as possible.

We recommend running the debugging process in an interactive slurm session, e.g.
for raven GPU partition(a100):
```bash
srun --cpus-per-task=18 --mem=10G --gres=gpu:a100:1 --job-name=interactive --time=23:30:00 --pty /bin/bash  -i
```
for mpib `hyde` partition (H100):
```bash
srun -p p.hpcl94g --cpus-per-task=10 --mem-per-cpu=4G --gres=gpu:h100:1 --job-name=interactive --time 10-00:00:00 --pty /bin/bash  -i
```
for mpib `p.hpcl93` partition (L40S):
```bash
srun -p p.hpcl93 --cpus-per-task=10 --mem-per-cpu=4G --gres=gpu:1 --job-name=interactive --time 10-00:00:00 --pty /bin/bash  -i
```

Note: the job should be called `interactive` for [this reason](https://lightning.ai/docs/fabric/2.4.0/guide/multi_node/slurm.html#interactive-mode).

## Experiments

Similarly for ablations and experiments, you can use the following command **in a login node**:
```bash
python scripts/running.py '+experiment/dec_rev=dec_rev' model.reverse=true hydra/launcher=slurm_raven_a100_gpu1 --multirun
```

Select a queue preset from [`config/hydra/launcher`](config/hydra/launcher/README.md).
Use overrides for GPU types, node counts, and experiment resources.
```yaml
  - override /hydra/launcher: slurm_raven_a100_gpu1
```

Paths are also filesystem/cluster dependent, you can override them in the config file, see `config/data`.
```yaml
  - override /data: raven_massivekb_subset (can be changed to mpib_massivekb_subset)
```
