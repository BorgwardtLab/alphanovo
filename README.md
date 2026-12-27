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

AlphaNovo reads Thermo raw files, Bruker timsTOF `.d` folders, mzML and MGF directly, so you don't need to convert
anything. Download the weights from [Hugging Face](https://huggingface.co/MannLabs/alphanovo) as in the quick start and
replace `data/run.raw` with your file, or with a directory of files:

```bash
alphanovo-inference \
  inference.model.checkpoint=checkpoints/alphanovo.ckpt \
  inference.peak_path=data/run.raw \
  inference.output_path=outputs/run
```

Thermo and Bruker runs have to be DDA. If you use MGF files, add `inference.precursor_match_mode=ppm`. The first run on
a Thermo file downloads Microsoft's .NET runtime if you don't have it yet. Every spectrum needs a precursor
charge; spectra without one are skipped. The run ends with the number of spectra it sequenced, how many have a best
candidate with a `calibrated_score` of at least 0.9, and the path of the predictions.

Going deeper:

- [Inference](https://github.com/MannLabs/alphanovo/blob/main/docs/inference.md) describes all settings, the output columns, how raw files are read and the
  conversion options.
- `model.n_beams` and `model.num_return_sequences` set the beams per decoder and the candidates kept per spectrum
  (2 and 4 by default).
- [Precursor matching](https://github.com/MannLabs/alphanovo/blob/main/docs/precursor_matching.md) explains `inference.precursor_match_mode`.
- Inference picks its batch size, precision and attention for the machine it runs on;
  [hardware settings](https://github.com/MannLabs/alphanovo/blob/main/docs/inference.md#hardware-settings) explains the rule and how to override it.

### What did my FASTA miss?

Use `alphanovo discover` with DDA files or existing AlphaNovo prediction CSVs. The lab FASTA stays fixed.
The first run downloads about 177 MB of public reference data and builds a local index (about 1.4 GB).
Peptide sequences and spectra stay on your machine.

```bash
alphanovo discover sample.raw --fasta lab.fasta --checkpoint checkpoints/alphanovo.ckpt
alphanovo discover results/run_predictions.csv --fasta lab.fasta --output review
```

Pass multiple acquisitions together to pool rank-zero predictions at a mean predicted error target of 5%
(`--predicted-error 0.05`). This model estimate is distinct from a measured false discovery rate.
Errors can concentrate among reference misses. The pooled target does not apply to that subset.
Repeat `--fasta` for several reference files. Supply a filtered CSV or TSV with an unmodified `sequence` column
via `--search` to flag peptide overlap with a prior search across the cohort.

Start with `peptides.tsv` and trace predictions to spectra in `spectra.tsv`. Matching ignores modifications
and treats I and L as equivalent. Only missing backbones of at least ten residues enter the external search.
`sources.tsv` ranks organisms or unlabelled FASTAs by distinct peptide count, breaking ties by the count of peptides
exclusive to each source among the searched collections. `matches.tsv` reports all matching annotations and one-based positions.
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
`indexes.json` records the reference checksums, pooled score cutoff and snapshots used. UniProt data are provided by the UniProt Consortium under CC BY 4.0.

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
The optional noncanonical collection holds ORFs with ribosome profiling evidence outside the canonical annotation:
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
