# pi-HelixNovo (V1) benchmark env

The V2 benchmark is a separate model and runtime; see `../helixnovo2/README.md`.

De novo peptide sequencer. Source: https://github.com/PHOENIXcenter/pi-HelixNovo at pinned V1 commit `21a85120285d9a5d892f5eb610474a77532a2f9e`. From-source: `main.py` imports the vendored `denovo/` and `depthcharge/` packages, so it MUST run from the cloned repo root (the run command changes into it); it is not pip-installed.

Install: `helixnovo` is a named environment in the shared workspace `experiments/benchmark/envs/pixi.toml`; `pixi install --manifest-path experiments/benchmark/envs/pixi.toml -e helixnovo` builds it (python 3.8.16 + torch 1.13.1/cu117 + pytorch-lightning 1.9.3), transcribed verbatim from the repo's `main_env.yaml` pip pins. The `version`/`smoke` tasks (`pixi run --manifest-path experiments/benchmark/envs/pixi.toml -e helixnovo <task>`) just import the core stack and print the torch version.

Weights + source: `bash setup.sh <artifact_root> [checkpoint_destination]`. The setup clones the selected source revision into this environment directory and fails on the wrong commit. It downloads Zenodo record 16735542's MassIVE-KB archive, checks the published byte count for download completeness, safely extracts `ModelWeights/pi-helixnovo_massivekb.ckpt` (the current V1 author recommendation), safely loads only tensor-and-primitive checkpoint data, checks the exact tensor round-trip during sanitization, writes the sanitized checkpoint registered in `models.yaml`, and records source revision and artifact paths in an atomic JSON record under `<artifact_root>`. Ordinary ZIP integrity checks remain; neither the record nor the download-size check authenticates source or checkpoint bytes. The older `MSV000081142-epoch-5-step-800000.ckpt` is tryptic-specific and is not used as a universal benchmark checkpoint.

**Hardware: never run this env on H100.** `torch 1.13.1+cu117` predates Hopper. `torch.cuda.get_gencode_flags()` is `-gencode compute=compute_XX,code=sm_XX` for sm_37/50/60/70/75/80/86 — cubins only, **no `code=compute_XX` PTX entry**, so there is no sm_90 binary and nothing for the driver to JIT from. Legacy H100 logs opened with torch's own warning:

```
NVIDIA H100 PCIe with CUDA capability sm_90 is not compatible with the current PyTorch installation.
```

Run it on **`p.hpcl93` with `--gres=gpu:l40s:1`**. The L40S is sm_89 and the sm_86 cubins are binary-compatible within major version 8, so torch emits no warning there and the model decodes correctly. `reinference.sbatch` checks both the partition and the actual GPU name before model startup. Anything on `p.hpcl91` / `p.hpcl94g` is Hopper and is rejected.

The consequences on H100 are not a clean failure — the results are undefined. Both observed symptoms are one defect, a corrupted element count coming back from the CUB prefix-scan that backs boolean-mask indexing and `nonzero`:

```
  File ".../denovo/model.py", line 758, in greedy_decode
    scores[~decoded, :i, :], _ = self.decoder(
  File ".../depthcharge/components/transformers.py", line 419, in forward
    tokens = torch.nn.utils.rnn.pad_sequence(tokens, batch_first=True)
RuntimeError: received an empty list of sequences
```

`greedy_decode` (lines 754-763) exits on `decoded.all()` but indexes with `~decoded`; the scan behind the mask returned zero selected rows while the exit test said otherwise, so the decoder got an empty batch. `pad_sequence` raises that error only for a zero-length list, and `utils.listify` + `tokenize` are length-preserving, so the selection was provably empty. Rewriting the loop to select once via `nonzero` does not help — it only moves the corruption into view, as an impossible allocation: `memories[remaining, :, :]` is `k × 301 × 512` float32 = `k × 616,448` bytes, and the H100 asked for 616,448.00 GiB, i.e. **k = 1,073,741,824 = 2^30 rows exactly** (599,204.05 and 657,552.30 GiB on the other species, all ≈2^30). A garbage count, not memory pressure — ~50 GB was free.

On supported hardware none of this occurs. The accepted runtime/checkpoint smoke (`5429397_73`) used L40S, the pinned upstream source, and the sanitized recommended MassIVE-KB checkpoint; it emitted 166 rows for 166 spectra with an exact title stream. Full accepted runs use the same contract.

Integrity note: legacy H100 and tryptic-checkpoint outputs are quarantined and are not reusable. Publication status and accepted artifact counts must be regenerated from the completed L40S rerun, not inferred from older files or logs.

Inference (verified, run from repo root): `python main.py --mode=denovo --config=config.yaml --gpu=0 --output={out} --peak_path={mgf} --model={ckpt}`. Native output is a TAB-separated `<out-stem>_denovo.txt` with columns TITLE / Peptide / p. The run_cmd post-converts it to a comma CSV at `{out}` (`title,prediction,log_probs`) so the InstaNovo scorer ingests it (`output_format: csv`, `score_sub: instanovo`, `prediction_column: prediction`).

License: repo `LICENSE` for code; Zenodo artifacts are CC-BY-4.0 (permissive for research, attribute on use). Reminder: InstaNovo / ContraNovo / AdaNovo are NON-permissive — internal use only; pi-HelixNovo is not in that group.

Reuse: this is HelixNovo's OWN py3.8/torch1.13 env. It does NOT share the CTC envs `/fs/pool/pool-mann-borgwardt/alphanovo/envs/piprimenovo_py310` or `/fs/pool/pool-hartout/pixi/ctcbuild` (those serve the ctcdecode-based PiPrimeNovo/RefineNovo).
