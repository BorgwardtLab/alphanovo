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

### What did my FASTA miss?

Compare a DDA run with the primary UniProt human proteome.

```bash
alphanovo discover sample.raw --human
```

AlphaNovo uses `checkpoints/alphanovo.ckpt` if present and otherwise downloads and caches the model
from [Hugging Face](https://huggingface.co/MannLabs/alphanovo). You can select other weights with `--checkpoint`.
The first run also downloads about 177 MB of reference data and builds a local index (about 1.4 GB).
`discover` writes its results to `discovery/`, and your spectra and peptides stay on your machine.

[Try AlphaNovo in Colab](https://colab.research.google.com/github/MannLabs/alphanovo/blob/fd7403ab0b615054fdbeab315ff8f45b59d9241b/demo/AlphaNovo.ipynb) and choose **Runtime → Run all**.
The [notebook](demo/AlphaNovo.ipynb) installs AlphaNovo and sequences three spectra from a muscle biopsy.
You can also supply your own file. The notebook then uses saved reports to identify a cell line from a single
Thermo run and find a tau splice form in astronaut muscle.

For your own reference, replace `--human` with `--fasta lab.fasta`. You can also start from existing
predictions (`.csv` or `.csv.gz`) and compare them with a previous search.

```bash
alphanovo discover run_predictions.csv.gz --fasta lab.fasta --search filtered_msms.txt --output review
```

Prediction files skip inference and the model download. If the output directory already contains results, `discover` leaves them intact.
When it finds matching predictions, it prints a command to reuse them in a fresh directory.

Pass multiple acquisitions together to pool rank-zero predictions at a mean predicted error target of 5%
(`--predicted-error 0.05`). This model estimate is distinct from a measured false discovery rate.
Errors can concentrate among reference misses. The pooled target does not apply to that subset.
Repeat `--fasta` for several reference files. Use `--search` to flag peptide overlap with a prior search across the cohort.
You can supply filtered results as CSV or tab-separated `.tsv` or `.txt`, optionally gzipped, with the unmodified
peptide in a `sequence` or `Sequence` column. You can also pass MaxQuant's `peptides.txt` directly. AlphaNovo then
excludes rows marked `+` in the `Reverse` column and keeps target peptides, including contaminants.
`in_search` refers to the predicted backbone, so a match to a different reference sequence does not change it.

Before searching additional libraries, `discover` checks whether the primary FASTA can explain each
prediction using the same rules as `extend_fasta`. For example, `EDEHGFISR` can come from `QDEHGFISR`
after deamidation of its first residue, and oxidized phenylalanine has the same mass as tyrosine.
The check also considers N-terminal pyroglutamate, carbamidomethylation and mass-equivalent residue
combinations. It allows up to two substitutions and keeps the predicted modifications at compatible
sites. Keep `sequence_with_bags` when you export predictions, because it identifies stretches where the fragment
ions leave the residue order ambiguous. A reordered sequence must accommodate an observed modification
pattern to count as a match, and without this column the check skips residue-order ambiguities.

When an alternative fits any observed form, the backbone has the status `reference_alternative`.
Its spectra stay in the report, but it contributes no candidates, proteins or species to the additional
library results. The modification columns describe how the reference could explain the prediction.
An unresolved sequence with only unsearchable ambiguity patterns has the status `unresolved_bags`.
The six-residue minimum applies to the additional libraries, so shorter peptides can still match the
reference directly or through an alternative reading.

Join the reports on `peptide`, the unmodified backbone with I and L treated as equivalent.

| Report | What it shows |
|---|---|
| `peptides.tsv` | One row per backbone. `spectra` counts accepted spectra and `n_acquisitions` counts distinct source files. `best_sequence` preserves the model’s unmodified spelling from the highest-scoring spectrum. |
| `spectra.tsv` | Each accepted spectrum, including `prec_mz` and `prec_charge` when supplied. Match `best_source_file` and `best_spec_idx` to `source_file` and `spec_idx` here. Ties use the first spectrum in this table. |
| `reference_matches.tsv` | Every direct match in the supplied FASTAs. Each row retains the FASTA path, accession, gene when annotated by `GN=`, and full header. |
| `reference_alternatives.tsv` | The original prediction and each compatible `reference_peptide`, protein, `mods` and `mod_sites`. Sites are one-based with 0 for the N-terminus and −1 for the C-terminus. A residue rearrangement can have empty modification fields. |
| `matches.tsv` | Every placement in the additional collections for peptides of six or more residues left after the reference checks. `matched_sequence` preserves the protein spelling. `start` is one-based. |

For Humsavar hits, `matches.tsv` lists the `variant_id`, `protein_change`, one-based `variant_site` and
`rsid` when available. `reference_peptide` is the corresponding sequence in the parent Swiss-Prot protein.
Join `reference_key` to `peptides.tsv` on `peptide` to check whether the reference form was also observed.
For observed forms, `reference_matches.tsv` shows which supplied FASTAs contain the backbone.

`sources.tsv` ranks organisms or unlabelled FASTAs by distinct peptide count, breaking ties by the count of peptides
exclusive to each source among the searched collections.
The `catalogues` column of `peptides.tsv` lists every catalogue a peptide matched. Curated canonical proteins come
first, then unreviewed proteins, contaminants, substitutions, antibodies and Ribo-seq ORFs. Local FASTAs follow alphabetically.
Repeat `--rank` to move catalogues to the front, for example `--rank nuORFdb --rank "GENCODE Ribo-seq ORFs"`.
`indexes.json` records the order used.
`candidates.fasta` contains distinct matching protein sequences for follow-up. Coverage varies across species.
A hit can suggest a source, isoform or substitution, but cannot establish it. Validate candidates independently
before claiming discoveries from a search on the same spectra.

The default index combines [Swiss-Prot and its annotated splice isoforms](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/),
the [human reference and additional proteins](https://www.uniprot.org/proteomes/UP000005640),
[Humsavar](https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/variants/humsavar.txt)
single substitutions spanning the queried site, and the cRAP and Hao contaminant lists.
`indexes.json` records the reference checksums, pooled score cutoff, snapshots and, when inference runs,
the model checksum. Built-in reference paths are relative to the collection cache.
UniProt data are provided by the UniProt Consortium under CC BY 4.0.

```bash
alphanovo db list
alphanovo db update
alphanovo db install antibodies
alphanovo db install noncanonical
alphanovo discover run_predictions.csv --fasta lab.fasta --index default --index antibodies --output plasma
alphanovo index build --fasta reagents.fasta --fasta cotton.fasta.gz --output lab-index
alphanovo discover run_predictions.csv --fasta lab.fasta --index lab-index --output offline
```

Collections are cached in `$XDG_CACHE_HOME/alphanovo/references` (by default `~/.cache/alphanovo/references`).
Before launching parallel runs, install the collection once with `alphanovo db install`.
Updates retain earlier versions. Each `--index` selects a collection name or an existing directory,
replacing the implicit default. A local directory works offline. The optional antibody collection filters
human [NCBI Protein](https://www.ncbi.nlm.nih.gov/protein/) records by title and annotation.
The optional noncanonical collection contains ORFs with ribosome profiling evidence outside the canonical annotation:
the [GENCODE Phase II Ribo-seq ORFs](https://ftp.ebi.ac.uk/pub/databases/gencode/riboseq_orfs/phase2/)
(comprehensive set, verified against the published MD5SUM) and [nuORFdb v1.2](https://proteomics.broadinstitute.org/nuORFdb/).
For large shared filesystems, `alphanovo db install uniprotkb` downloads Swiss-Prot and TrEMBL and builds a
sharded index. Budget storage requirements accordingly.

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

## Mirror plots

`scripts/mirror_plot.py` compares measured fragment intensities with AlphaPeptDeep predictions. Use an AlphaNovo
discovery report for individual DDA spectra, or a Thermo raw file for PRM and DIA targets. See [Mirror plots](docs/mirror_plot.md).

## Training

`scripts/train.py` trains the model from the settings in [`config/train.yaml`](https://github.com/MannLabs/alphanovo/blob/main/config/train.yaml):

```bash
uv run python scripts/train.py
```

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
