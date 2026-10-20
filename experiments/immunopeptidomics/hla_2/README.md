# PXD006939 HLA class II benchmark

This directory implements the PXD006939-II reference/holdout benchmark: de novo inference,
external-output adaptation, PTM-aware scoring, reference-backbone recovery, and length and motif
panels for the species/HLA composite. Reference ingestion and frozen cohorts are defined in
[`../shared/PXD006939/`](../shared/PXD006939/); evaluation and input validation are in
[`../shared/`](../shared/README.md).

## Reference and inference

The reference is the Chong-2018 reproduction spectral-library HDFs (MSFragger 4.3 / FragPipe 23.1,
1% peptide/ion/PSM FDR). `shared/PXD006939/build_gt.py` preserves `sequence`, `mods`, and
`mod_sites` and rejects missing or unresolved chemistry.

`build_hdfs.py` converts mzML MS2 spectra to inference HDFs. The `hla/convert` Submitit workflow
delegates complete-input MGF export to `shared/convert_slice.py`, requiring `HDF_DIR`, `MGF_DIR`,
`GT`, `HLA_COHORT` and a positive `HLA_SLICES` count. It builds the array bounds from that count.
Inference inputs must include every reference-labelled spectrum in the frozen cohort. AlphaNovo uses
`scripts/inference.py`; native prediction decoding requires the saved alphabet contract.

Baseline setup and execution are in the
[shared baseline runtime](../../benchmark/README.md#baseline-execution-source).
Run its PXD006939-II launchers from that source root. The workflows
include Casanovo/InstaNovo, PrimeNovo, ModaNovo and sharded RNoVA inference.
AlphaNovo inference runs from this repository. Shared
`external_to_predictions.py` normalizes saved external outputs;
`shared.eval_model` scores PTM-aware peptide and micro-AA precision/recall using
the frozen cohort and, for native IDs, `--alphabet-contract`.

Predictions, reference tables and run outputs are stored under `$IMMUNO/pxd6939_bench` and
`$IMMUNO/external_bench/pxd6939`, where
`IMMUNO=/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics`.

## Panel and core producers

- `make_pxd6939_length_recall.py`: PTM-aware length recall/precision, reference-backbone recovery,
  top-allele motif mirrors, and the model legend. `--deleaked` selects the strict MetaPTCM v0.8.3
  construction-time holdout. Top-allele mirrors use vertical facets so each aligned core and its
  observed flanks retain a full column of width.
- `make_pxd6939_hla2_motif_mirror.py`: paired search/de novo motif mirrors using a frozen cohort and
  independent input-spectrum manifest. The predicted nine-residue binding core retains three measured
  flanking residues on each side. Missing predictions, nonbinders, and unusable cores remain counted.
  Atlases that exceed the journal height limit split into numbered `_stack1`, `_stack2`, … files;
  one `_populations.json` receipt covers every selected allele. Exports retain their authored canvas.
- `materialize_nmii_cores.py`: per-DRB1 NetMHCIIpan %Rank_EL/core regeneration, with `build` and `merge`
  commands; `hla/alleles-ii` uses `drb1_alleles_pxd6939.txt` for its array.

```bash
uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_length_recall --deleaked
uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores build \
  --allele 'DRB1*11:01' --out-dir "$IMMUNO/pxd6939_bench/nmii_cores" --jobs 8
uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \
  --in-dir "$IMMUNO/pxd6939_bench/nmii_cores" --out "$IMMUNO/pxd6939_bench/nmii_cores.parquet"
```

NetMHCIIpan requires its separately licensed installation (`NETMHCIIPAN_HOME`). Binding support is
DR-only because the file-to-allele mapping lacks DQA1. Motifs describe binding-predictor agreement;
independent sequencing validation requires other evidence. MetaPTCM training includes synthetic
HLA-type ligands, so the benchmark measures performance after exposure to that ligand class.

## Scheduled workflows

```bash
uv run python -m alphanovo.cli.submit hla/convert --dry-run
uv run python -m alphanovo.cli.submit hla/alleles-ii
uv run python -m alphanovo.cli.submit hla/merge-ii --dependency ALLELE_ARRAY_ID
```

`hla/finalize` retains Casanovo, InstaNovo, InstaNovo+ and AlphaNovo adaptation/evaluation, with
`WORK`, `GT`, `MGF_DIR`, `ALPHANOVO_PRED` and `ALPHABET_CONTRACT` supplied explicitly through the
environment. `hla/finalize-modanovo` and `hla/finalize-primenovo` require `WORK` and `GT`.
`hla/finalize-rnova-ii` retains raw stage-five RNoVA adaptation and evaluation for PXD006939.
All finalizers accept `-- --cohort PATH` or `COHORT_PATH`; otherwise they use the work directory's
`input_cohort.json`. `hla/reeval` retains the class-II full-reference model subset; `hla/eval`
evaluates the complete registered full/heldout matrix. Resource and input overrides are described
in the [parent workflow guide](../README.md#scheduled-commands).

Motif atlases use constrained layout to measure their title and tick bands. Rows
retain a physical stroke-width clearance without a relative empty grid band.
