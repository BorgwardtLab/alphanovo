# Inference

The [README](../README.md#inference) shows the quick start. This page describes the hardware settings, the decoding
settings, the output files and spectrum conversion.

`alphanovo-inference` is the command of a pip installation; in a clone of the repository, run it as
`uv run alphanovo-inference`.

## Hardware settings

Inference picks its batch size, precision and attention for the machine it runs on
(`hardware=auto`), and logs the choice. NVIDIA GPUs get 16 spectra per GiB of memory, up
to 512, counting only the GPUs in `compute.devices`, and bfloat16 from Ampere on and
float16 before. Macs get batch 96, which fits an 8 GB Mac, and the CPU gets batch 32 in
float32. These batches are for 2 beams per direction; with more beams, the batch shrinks
by the square root of the ratio. Varlen attention (`model.varlen=auto`) is on only where
flash-attn is installed and the GPU is Ampere or newer. A GPU that the installed PyTorch
has no kernels for, such as a Pascal card under the CUDA 12.8 build, stops the run with an
error that names it; pass `compute.accelerator=cpu` to run on the CPU instead.

Inference decodes on one GPU, also when several are visible. `compute.devices=2` decodes on
two GPUs with one worker each. The predictions of some spectra change with the number of
workers and with the batch size. Inside a SLURM job with one task or without a task count,
AlphaNovo starts the workers. With one SLURM task per GPU, started through `srun` in a job
with `--ntasks-per-node`, SLURM starts them. `compute.devices` then has to equal the tasks
per node, and every task has to see all of these GPUs.

Values you pass win: for example, `loaders.val_batch_size=64` sets the batch, and
`hardware=debug` gives small inference batches. A selected `loaders=<option>` takes
precedence over the automatic batch size. Training batch sizes come from
`config/train.yaml`, so pass `loaders.train_batch_size` and `loaders.val_batch_size` to
train on a smaller card.

## Decoding settings and output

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

See [Precursor matching](precursor_matching.md) for guidance on choosing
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
is also published under the existing `val/valid_greedy_loss` name; outputs and
ground truth are always returned in canonical N-to-C order. Set
`training.gradient_cosine_interval` to a positive step interval
to log the exact cosine similarity between the two decoder losses' shared-encoder
parameter gradients, or `null` to disable this diagnostic. Legacy single-decoder
checkpoints are not compatible with the joint architecture.

The standard training entry point trains the joint model. A saved joint checkpoint
loads directly through the regular inference entry point; training-only auxiliary
weights are skipped while all encoder and decoder weights remain strict:

```bash
alphanovo-inference \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  inference.peak_path=data/evaluation.hdf \
  inference.output_path=outputs/inference
```

The input is read into memory. An Arrow data set streams instead, with `data.dataset_type=streaming inference.sort_by_precursor_mass=false`.

You can also pass a Thermo raw file, a Bruker timsTOF `.d` folder, an mzML or MGF file, or a directory of them. You
don't need to convert them first:

```bash
alphanovo-inference \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  inference.peak_path=data/run.raw \
  inference.output_path=outputs/inference
```

AlphaNovo saves the spectra to `<output_path>/spectra/<file name>.hdf` and reuses that file in later runs, until the source
file changes. With `inference.mgf_spec_idx_by_position=true` the spectra go to
`<output_path>/spectra/by_position/<file name>.hdf`. If a directory contains the same run in two formats, remove one of them.

Thermo and Bruker runs have to be DDA. AlphaNovo stops with an error if it finds DIA or targeted scans. MGF files don't
include isolation windows, so add `inference.precursor_match_mode=ppm` when you use them.

Reading Thermo files requires the .NET 8 runtime. If you don't have it, the first run downloads it from Microsoft to
`~/.cache/alphanovo/dotnet`, or to `.dotnet/` in a clone. To use another installation, set `DOTNET_ROOT`. The spectra are
the same as in an mzML file written by ThermoRawFileParser.

AlphaNovo calculates the m/z of timsTOF data from the calibration stored in the `.d` folder, so it reads them on any
computer. If a folder stores a kind of calibration that AlphaNovo doesn't support, it stops with an error. Convert such
folders to mzML with ProteoWizard.

A timsTOF instrument can fragment a precursor several times. AlphaNovo adds these scans up, so you get one spectrum
per precursor. As with the other formats, AlphaNovo skips spectra whose precursor charge the instrument didn't record.

AlphaNovo reads Thermo and Bruker files through [alpharaw](https://github.com/MannLabs/alpharaw). For Thermo files it
uses Thermo's library, which has its own
[license](https://github.com/thermofisherlsms/RawFileReader/blob/main/License.doc).

Spectra without peaks are skipped when a Thermo raw file, a Bruker `.d` folder, an mzML file or an MGF file is first
read, and spectra without a precursor charge in every run; the log gives both numbers. If no spectrum of the Thermo raw,
Bruker `.d`, mzML, MGF or HDF input has a charge, the run stops. A file in which every spectrum is without peaks is
left out with a warning, and the run stops if no file is left.
The last line of the log gives the number of sequenced spectra, how many have a best candidate with a `calibrated_score` of at
least 0.9, and the path of the predictions.

The run writes `<name>_predictions.csv` with one row per predicted peptide;
beam search yields several candidates per spectrum, ranked by `beam_rank`. `source_file` and
`spec_idx` identify the spectrum as the converter stored them. For MGF input `spec_idx` is the
value of `SCANS`, or of `TITLE` in a spectrum without `SCANS`, when that value consists of digits or
contains `Index=<digits>`, and the zero-based position in the file otherwise, and `source_file` is the
`SOURCE_FILE` of the spectrum when it has one. `inference.mgf_spec_idx_by_position=true` takes the
position, which also counts skipped spectra, as `spec_idx` and the name of the MGF file as `source_file`
for every spectrum. `sequence_with_bags` marks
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
probability to `calibrated_score`. The decoder's own score is `uncalibrated_score`. See [the confidence head](confidence_head.md).

```bash
uv run python scripts/fit_confidence_head.py \
  inference.model.checkpoint=outputs/checkpoints/model.ckpt \
  confidence_head.spectra=data/labelled.hdf \
  confidence_head.output=outputs/checkpoints/model_with_head.ckpt
```

For one metrics row per input file, use `scripts/evaluate_per_file.py`.

## Spectrum conversion

You don't need this for inference. To build training or evaluation datasets, convert between raw/`.d`/MGF/mzML, HDF
spectral libraries, and Arrow datasets:

```bash
uv run python -m alphanovo.utils.converters.mgf_to_speclib input.mgf --output output/
uv run python -m alphanovo.utils.converters.mzml_to_speclib input.mzML --output output/ --mode spectra-only
uv run python -m alphanovo.utils.converters.raw_to_speclib input.raw --output output/
uv run python -m alphanovo.utils.converters.bruker_to_speclib input.d --output output/
uv run python -m alphanovo.utils.converters.speclib_to_mgf input.hdf output.mgf
uv run python scripts/preprocessing/convert_hdf_arrow.py hdf-to-arrow --input input.hdf --output output/
uv run python scripts/preprocessing/convert_hdf_arrow.py arrow-to-hdf --input output/validation --output output.hdf
```

Every converter accepts `--mode labeled` (the default) and `--mode spectra-only`.
Labeled conversion preserves valid labels, including chemistry outside the training
alphabet. Missing labels remain absent; invalid supplied labels fail the affected file
before replacing its output. Spectra-only conversion discards all labels without
parsing them; MGF output omits `SEQ`, while HDF/Arrow output has empty label
columns and `nAA=0`. When reading raw, mzML or MGF files, labeled conversion stops at spectra
without peaks, and spectra-only conversion skips them with a warning.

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
See [the dataset pipeline](dataset_pipeline.md).

Prediction loading ignores stored peptide labels and their lengths. Supervised
evaluation requires a known peptide that the model alphabet can encode.
