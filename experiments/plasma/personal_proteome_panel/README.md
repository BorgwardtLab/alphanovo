# P1044 personal-proteome FASTAs

This directory builds sample-level and merged mutated-protein FASTA databases for the 18 completed P1044 WGS donors. It preserves the lab's VEP and vcf2maf inputs while using the committed pixi environment and the Typer FASTA tools in this directory.

## Run

Create the 18-line sample manifest, then use the shared Submitit launcher:

```bash
export OUT_ROOT="${OUT_ROOT:-$PWD/runs/personal_proteome}"
mkdir -p "$OUT_ROOT"
cp /fs/pool/pool-hartout/alphanovo/wgs/samples.txt "$OUT_ROOT/samples.txt"
uv run --frozen python -m experiments.plasma.personal_proteome_pipeline wgs --output-root "$OUT_ROOT"
```

The `wgs` command submits an 18-donor VEP array, then gates the FASTA build and postprocess jobs with successful-completion dependencies. Submitit owns resources and logs under `$OUT_ROOT/logs`.

Use `wgs --help` to override the manifest, project root, genome, VEP cache, headers, canonical FASTA, pixi, or uv paths.

## Workers

The launcher invokes exactly three plain sequential workers. They contain no scheduler directives or submission logic.

| Worker | Work |
|---|---|
| `01_vep_maf.sh` | One array member: VEP annotation and vcf2maf conversion |
| `02_build_fasta.sh` | Serial MAF-to-FASTA conversion and cohort merge |
| `03_postprocess.sh` | Somatic subset and sample/cohort search databases |

The workers consume Submitit's job environment and the paths injected by `personal_proteome_pipeline.py`. Analysis remains in `vcf_to_fasta.py`, `merge_cohort_fasta.py`, and `vcf2maf_fixed.pl`.

## Outputs

All writes derive from one `OUT_ROOT`:

- `staging/`
- `publications/maf/`
- `publications/fasta/`
- `publications/search_db/`
- `cache/genbank_cache/`
- `samples.txt`

The FASTA converter aborts when an HGVS reference allele disagrees with the fetched transcript. `s04` stays excluded because its upstream MoCaSeq run produced no Mutect2 calls.

Confirm the pinned VEP environment without activating it:

```bash
pixi run --locked --manifest-path experiments/plasma/personal_proteome_panel/pixi.toml vep --help
pixi run --locked --manifest-path experiments/plasma/personal_proteome_panel/pixi.toml perl -v
```
