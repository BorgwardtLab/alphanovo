# PXD006939 HLA class II benchmark

This directory retains the PXD006939-II reference/holdout benchmark: complete-input de novo inference,
external-output adaptation, PTM-aware scoring, reference-backbone recovery, and the current Figure 2
length and motif panels. Reference ingestion and frozen cohorts live in
[`../shared/PXD006939/`](../shared/PXD006939/); shared evaluation and input-evidence contracts live in
[`../shared/`](../shared/README.md).

## Reference and inference

The reference is the Chong-2018 reproduction spectral-library HDFs (MSFragger 4.3 / FragPipe 23.1,
1% peptide/ion/PSM FDR). `shared/PXD006939/build_gt.py` preserves authoritative `sequence`, `mods`, and
`mod_sites`; missing or unresolved chemistry is an error, not an unmodified reference label.

`build_hdfs.py` converts mzML MS2 spectra to inference HDFs. `convert.sbatch` delegates complete-input
MGF export to `shared/convert_slice.py`, requiring the frozen cohort JSON in `HLA_COHORT`.
Inference inputs must include every reference-labelled spectrum in the frozen cohort. AlphaNovo uses
`scripts/inference.py`; native prediction decoding requires the saved alphabet contract.

The PXD006939-II launchers are:

- `run_external.sh`: conversion, Casanovo/InstaNovo(+), adaptation and evaluation.
- `run_primenovo.sh [dep_jobid]` and `run_modanovo.sh [dep_jobid]`: inference on existing MGFs,
  adaptation and evaluation.
- `run_rnova.sh [budget_dep_jobid]`: conversion and sharded RNovA inference, adaptation and evaluation.

These drivers no longer accept a dataset argument. Generic inference and RNovA staging helpers remain
available to the retained PXD006939 class-I/II complete-input workflow. Shared
`external_to_predictions.py` normalizes external outputs; `shared.eval_model` scores PTM-aware peptide
and micro-AA precision/recall using the frozen cohort and, for native IDs, `--alphabet-contract`.

Artifacts remain under `$IMMUNO/pxd6939_bench` and `$IMMUNO/external_bench/pxd6939`, where
`IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`. Removing source workflows does not
remove stored predictions, reference tables, or run outputs.

## Current panel and core producers

- `make_pxd6939_length_recall.py`: PTM-aware length recall/precision, reference-backbone recovery,
  top-allele motif mirrors, and the model legend. `--deleaked` selects the strict MetaPTCM v0.8.3
  construction-time holdout.
- `make_pxd6939_hla2_motif_mirror.py`: paired search/de novo motif mirrors using a frozen cohort and
  independent input-spectrum manifest. The predicted nine-residue binding core retains three measured
  flanking residues on each side. Missing predictions, nonbinders, and unusable cores remain counted.
- `materialize_nmii_cores.py`: per-DRB1 NetMHCIIpan %Rank_EL/core regeneration, with `build` and `merge`
  commands; `materialize_nmii_cores.sbatch` uses `drb1_alleles_pxd6939.txt` for its array.

```bash
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores build \
  --allele 'DRB1*11:01' --out-dir "$IMMUNO/pxd6939_bench/nmii_cores" --jobs 8
uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \
  --in-dir "$IMMUNO/pxd6939_bench/nmii_cores" --out "$IMMUNO/pxd6939_bench/nmii_cores.parquet"
```

NetMHCIIpan requires its separately licensed installation (`NETMHCIIPAN_HOME`). Binding support is
DR-only because the file-to-allele mapping lacks DQA1. Motifs are predictor-conditioned plausibility,
not independent correctness evidence. MetaPTCM training contains synthetic HLA-type ligands, so the
benchmark must not be described as naive zero-shot sequencing.
