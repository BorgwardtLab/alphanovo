# Mac inference speed

Measures and speeds up AlphaNovo decoding on Apple-silicon GPUs (PyTorch MPS) without slowing NVIDIA GPUs.
Throughput is spectra per second of the Lightning prediction loop after warm-up, so model loading and the
first compilation of kernels do not count; every per-batch cost scales linearly with the number of spectra.

- `bench.py quick` decodes one or more speclib HDFs in process, writes `top1.parquet`, `result.json` and,
  with `--labels`, `metrics.csv`. `--reference` reports top-1 agreement with another run, `--order` selects the
  prediction order (`mass_peaks`, the repository's, or `mass` or `peaks` alone) and `--peak-bucket` pads the
  peak axis to a multiple.
- `bench.py frontier` repeats the differential protocol of the shared speed frontier with
  `scripts/inference.py` subprocesses.
- `profile_steps.py` splits `predict_step` into synchronised stage timers; `profile_ops.py` lists host time
  per operator; `kernels_torch.py` and `kernels_mlx.py` time a linear layer and attention at encoder shapes.

```bash
uv run --no-sync python experiments/mac_inference_speed/bench.py quick \
  --checkpoint <ckpt> --peak-path <hdf> --out-dir <dir> --warmup-batches 1 --order mass_peaks \
  --override compute.accelerator=mps --override training.precision=bf16-mixed \
  --override loaders.val_batch_size=128 --override compute.n_workers=0 \
  --override model.n_beams=10 --override model.num_return_sequences=10
uv run --no-sync python -m experiments.mac_inference_speed.profile_steps --checkpoint <ckpt> --peak-path <hdf> \
  --order mass_peaks --batches 12 --override compute.accelerator=mps ...
```

NVIDIA A/B jobs (`ab.sbatch`, `ab3.sbatch`, `ab_labels.sbatch`), their frozen code copies and results are in
`/fs/pool/pool-mann-projects/Lebedev/mac_speed_ab_20261208/`; submit with
`sbatch --partition=p.hpcl20 --gres=gpu:rtx_pro_6000:1 ab3.sbatch <label> 256` on hpcl21 or
`sbatch --partition=p.hpcl93 --gres=gpu:l40s:1 ab3.sbatch <label> 160` on hpcl93.

## Journal

### 2026-12-08: decoding on MPS

**Question.** How fast can run 1009357 decode on an M5 Max (128 GB), which changes carry over to NVIDIA GPUs,
and does MPS give the same predictions?

**Setup.** Run 1009357 (epoch 7, confidence head), unconstrained window decoding (`bench.REFERENCE_DECODING`),
10 beams, 10 returned, bf16-mixed autocast, batch 128 on MPS, 256 on RTX PRO 6000, 160 on L40S. Speed on the
Oryzias_latipes file of the speed-frontier 12,000 subset (4,350 spectra). Labels on the 25 Fig. 2 chunks of
four validation species (73,877 spectra). torch 2.10.0 is the locked version; torch 2.15.0 was installed into
the local environment only. MPS runs that follow each other drift by up to 18% as the laptop heats up, so MPS
comparisons are interleaved where the difference is small.

**MPS predictions.** Top-1 agreement with main on an RTX PRO 6000, 4,350 spectra:

| run | top-1 agreement | mean score |
|---|---|---|
| L40S, main | 0.988 | 0.9433 |
| MPS torch 2.15, branch | 0.986 | 0.9433 |
| MPS torch 2.10, main (906 nested spectra) | 0.980 | 0.9428 |
| MPS torch 2.10, `index_select` into a strided `out` | 0.359 | 0.7931 |

MPS agrees with CUDA as closely as two NVIDIA GPUs agree with each other. torch 2.10 on MPS writes the
`out=` of `index_select` as if it were contiguous, which corrupted the beam reorder of an earlier version of
this branch; the reorder now selects into a new tensor and copies it back, and
`test_reorder_preserves_live_history_and_storage` runs on MPS and fails for the strided `out`.

**Where the time went.** Stage timers (`profile_steps.py`) on torch 2.15, before the changes: the beam
reorder, a `gather` with the beam index expanded to the history shape, took 20.5 of 29 s of generation. Autocast
recast the decoder weights at every step (about 4,000 casts per batch). In precursor-mass order 48% of the
peak slots of a batch are padding. RoPE rotated even and odd elements as strided tensors: 5.6 ms per layer at
128 spectra by 400 peaks, against 0.8 ms for a 512 by 512 linear layer on the same tokens.

**Changes, MPS torch 2.15, 4,350 spectra, single runs in sequence:**

| code | seconds | spectra/s |
|---|---|---|
| main | 192.8 | 22.6 |
| + `index_select` reorder, step weights cast once per generation call | 69.1 | 62.9 |
| + mass groups of 8 batches ordered by peak count (padding 9%) | 55.9 | 77.8 |
| + RoPE as one complex product | 47.4 to 56.1 | 78 to 92 |

RoPE forms interleaved, branch in `mass_peaks` order:

| RoPE | repeat 1 (s) | repeat 2 (s) |
|---|---|---|
| strided even and odd elements (main) | 57.0 | 67.3 |
| products with the pair-swapped vector, bit-identical | 50.2 | 56.7 |
| complex product | 47.4 | 56.1 |

On the locked torch 2.10, main decodes 19.9 spectra/s and the branch 27.8 spectra/s (top-1 agreement 0.991).

**NVIDIA, 4,350 spectra, spectra/s of two interleaved repeats:**

| arm | RTX PRO 6000 | L40S |
|---|---|---|
| main (job v3) | 271 / 269 | 138 / 137 |
| main (job v2) | 275 / 276 | 137 / 136 |
| reorder copy-back, weights cast once (v2) | 273 / 272 | 137 / 138 |
| + `mass_peaks` (v2) | 326 / 327 | 165 / 169 |
| + pair-swap RoPE (v3) | 306 / 308 | 162 / 161 |
| reorder into strided `out` + pair-swap RoPE + `mass_peaks` (v3) | 317 / 339 | 168 / 168 |

RoPE alone, milliseconds per call:

| shape | device | strided | pair swap | complex |
|---|---|---|---|---|
| 128 spectra by 400 peaks | M5 Max | 5.64 | 3.04 | 1.14 |
| | RTX PRO 6000 | 0.84 | 0.92 | 0.36 |
| | L40S | 2.22 | 2.19 | 0.86 |
| 1,280 beams by 1 step | M5 Max | 0.14 | 0.13 | 0.04 |
| | RTX PRO 6000 | 0.067 | 0.078 | 0.040 |
| | L40S | 0.118 | 0.143 | 0.073 |

The pair swap is bit-identical but slower than the strided form at decoding-step shapes on NVIDIA. The complex
product is the fastest form everywhere; its fused multiply-add rounds differently in fp32 and changes 2 in
100,000 bf16 outputs by one unit in the last place.

**Labels, RTX PRO 6000, 73,877 spectra:**

| code | spectra/s | peptide recall | peptide precision | recall at FDR | AUC |
|---|---|---|---|---|---|
| main, mass order | 286 | 0.69850 | 0.69947 | 0.35851 | 0.65671 |
| branch, `mass_peaks` | 456 | 0.69866 | 0.69966 | 0.35906 | 0.65688 |

Top-1 agreement 0.991; every dataset metric moves by less than 0.0006. On MPS (torch 2.15) the branch decodes
the 11,920 Chromera_Velia spectra at 97.7 spectra/s with peptide recall 0.676, and agrees on the top-1
peptide with main on the RTX PRO 6000 for 0.985 of them (CUDA branch against CUDA main: 0.990).

**Did not help.** fp16 instead of bf16 autocast on MPS (58.1 against 63.8 spectra/s). `torch.compile` of RoPE on
MPS (13.5 against 5.6 ms). Batch 64 or 256 instead of 128 on MPS (77.7 and 81.2 against 87.0 spectra/s): larger
batches wait longer for their slowest beam. Ordering by peak count alone (59.0 against 61.6 spectra/s in mass
order). Mass groups of 4 or 16 batches (66.3 and 65.5 against 73.2 spectra/s for 8). Padding the peak axis to
multiples of 64 on torch 2.10. The default two DataLoader workers instead of none on macOS (38.4 against 42.0
spectra/s, before the reorder change). An MLX port would
take weeks; llama.cpp, whisper.cpp and CTranslate2 do not batch beam search over inputs on Apple GPUs.

**What follows.** torch 2.15 on macOS is the largest single factor (branch 27.8 against about 85 spectra/s on
torch 2.10). Batching mass groups by peak count speeds up NVIDIA GPUs by 18 to 59% and needs a decision on the
meaning of `inference.sort_by_precursor_mass`. A reorder into a strided `out` is a further 4 to 7% on NVIDIA,
safe only if MPS requires torch 2.15. Open on MPS: the encoder keys and values are projected again for
candidate re-scoring (about 7% of a batch), and decoding steps are bound by kernel launches.

### 2026-12-08: fewer beams, and memory

**Question.** Does the branch also help at 2 beams with 4 returned (the canonical decode) and at 1 beam with
2 returned (the frontier's K = 1), and how much memory does decoding take?

**Speed.** Spectra/s of two interleaved repeats. NVIDIA: batch 512, the four species of the speed-frontier 24,000
subset. M5 (torch 2.15): batch 128, which beat 256 and 512 at 2/4 (155.9, 152.7, 139.2 spectra/s), the 12,000
subset.

| device | setting | main | branch | top-1 agreement |
|---|---|---|---|---|
| RTX PRO 6000 | 2/4 | 408 / 408 | 812 / 813 | 0.987 |
| RTX PRO 6000 | 1/2 | 450 / 450 | 1045 / 1043 | 0.988 |
| L40S | 2/4 | 208 / 208 | 410 / 410 | 0.986 |
| L40S | 1/2 | 227 / 227 | 509 / 511 | 0.989 |
| M5 Max | 2/4 | 56.5 / 46.2 | 159.4 / 158.3 | 0.987 |
| M5 Max | 1/2 | 82.8 / 77.8 | 199.1 / 197.9 | 0.991 |

Labels at 2/4, RTX PRO 6000, 73,877 spectra: main 416 spectra/s, peptide recall 0.69794, recall at FDR 0.35804;
branch 884 spectra/s, 0.69804 and 0.35785.

**Memory.** On torch 2.10 MPS the memory the driver holds grows by about 1.5 GB per batch while live tensors stay
at 0.5 GiB, so a 12,000-spectrum run of main exhausts a 54 GiB cap after about 28 batches and, uncapped, reached
a 115 GB footprint and filled swap. On torch 2.15 it levels off at 14 GiB over 46,061 spectra (365 batches).
Smallest cap that 40 batches of the branch fit in at batch 128 on torch 2.15: between 5.4 and 8.6 GiB at 10/10,
between 8.6 and 10.8 GiB at 2/4. Peak allocated per batch on an L40S (`torch.cuda.max_memory_allocated`, first 40
batches; maximum reserved in brackets):

| setting | batch | main | branch |
|---|---|---|---|
| 2/4 | 128 | 3.44 GiB (7.50) | 3.49 GiB (6.49) |
| 10/10 | 128 | 7.07 GiB (11.58) | 5.28 GiB (9.66) |
| 2/4 | 512 | 12.22 GiB (23.74) | 12.41 GiB (28.34) |
| 10/10 | 256 | 13.61 GiB (22.77) | 10.05 GiB (20.51) |

**What follows.** torch 2.10 cannot decode large files on MPS at all; torch 2.15 is needed for memory as well as
speed. The branch doubles throughput on NVIDIA at 1 and 2 beams with unchanged recall. The peptide history is
allocated for `max_length` positions (2.25 GiB of the peak at 10 beams and batch 128) and MPS needs two to three
times the memory of CUDA at 2/4.

### 2026-12-08: why MPS needed more memory than CUDA

**Question.** At 2/4 and batch 128, MPS needed a cap of 8.6 to 10.8 GiB while CUDA peaked at 3.5 GiB allocated.
Is the cause the encoder's masked attention, and can it be removed?

**Finding.** It is not attention: SDPA at encoder shapes (128 × 8 heads × 800 peaks, bf16, with or without the
additive mask) grows MPS driver memory by nothing. Live tensors, tracked after every ATen operation, peak at
3.51 GiB on MPS, the same as CUDA's `max_memory_allocated`. The extra is how the MPS allocator places tensors:
every tensor of 512 MiB or more gets its own heap of exactly its size, and smaller ones share 1 GiB heaps. The
decoder cache held each kind of state for all nine layers in one tensor: encoder keys and values of 1.76 GiB at 800
peaks, their size changing with every batch, and a peptide history of 2.24 GiB at 10/10 sized for `max_length`
(102 positions). Neither fits in the 1 GiB heaps the encoder's intermediate tensors (four of 0.39 GiB) leave free,
so one step at 800 peaks held 5.3 GiB of heaps for 3.5 GiB of tensors, and with the peak count varying from batch
to batch the dedicated heaps multiplied. Calling `torch.mps.empty_cache()` after every batch did not help.
Generation used at most 22 history positions (median 15) over 40 batches.

**Change.** One encoder key-value tensor and one history tensor per layer (a fraction of a GiB each, so they go
in the shared heaps), and a history that grows in 32-position blocks instead of being allocated for `max_length`.
The keys and values are copied into a preallocated tensor; `torch.stack` of the two transposed projections was
2.2 times slower on MPS and cost 2 % of throughput at 1/2. Predictions are unchanged: top-1 agreement 1.0000 and
largest score difference 0 against the previous branch on both NVIDIA GPUs, 1.0 on the M5.

**Memory, M5 (torch 2.15, batch 128, 40 batches of the 12,000 subset).**

| setting | code | live peak | smallest cap that fits | heaps held uncapped at batch 35 |
|---|---|---|---|---|
| 2/4 | main (mass order) | 3.46 GiB | 8.6–10.8 GiB | 15.56 GiB |
| 2/4 | branch before | 3.51 GiB | 8.6–10.8 GiB | 7.94 GiB |
| 2/4 | branch after | 2.81 GiB | 4.3–4.8 GiB | 5.60 GiB |
| 10/10 | main (mass order) | 7.09 GiB | 14.0–17.2 GiB | 18.52 GiB |
| 10/10 | branch before | 5.31 GiB | 5.4–8.6 GiB | 12.47 GiB |
| 10/10 | branch after | 3.33 GiB | 4.8–5.4 GiB | 5.63 GiB |

**Memory, L40S** (`torch.cuda.max_memory_allocated`, maximum reserved in brackets, first 40 batches).

| setting | batch | before | after |
|---|---|---|---|
| 2/4 | 128 | 3.49 GiB (6.49) | 2.84 GiB (4.98) |
| 10/10 | 128 | 5.28 GiB (9.66) | 3.32 GiB (5.71) |
| 2/4 | 512 | 12.41 GiB (28.34) | 10.33 GiB (18.96) |
| 10/10 | 256 | 10.05 GiB (20.51) | 6.18 GiB (10.95) |

**Speed, M5** (`profile_steps.py`, 30 batches, two interleaved repeats, spectra/s): 1/2 206/207 → 216/211,
2/4 125/122 → 127/120, 10/10 66/67 → 68/71. Without the profiler's synchronisation (`bench.py quick`, the
4,350 spectra of Oryzias_latipes, interleaved), main → branch before → after: 2/4 61.3 → 154.0 → 159.7 (one run
each); 1/2 89.3 → 178.1/181.5/178.6 → 167.4/171.1/181.1, about 3 % slower after, within run-to-run spread of 8 %
on this machine. Top-1 agreement with main 0.986 at 2/4 and 0.991 at 1/2, identical before and after.

**Speed, NVIDIA** (`ab_pair.sbatch`, 24,000 subset, two interleaved repeats, spectra/s, previous branch → this one):
RTX PRO 6000 1/2 at batch 512 1038 → 1040, 2/4 at 512 809 → 823, 10/10 at 256 427 → 434; L40S 1/2 506 → 509,
2/4 408 → 419, 10/10 232 → 240.

### 2026-12-09: prediction order in the library, and where it saves time

`inference.sort_by_precursor_mass` now batches mass groups of eight batches ordered by peak count
(`InMemoryDataset.prediction_order`); export still writes predictions in input order. M5, 2/4, batch 128,
Oryzias_latipes: 162.8 spectra/s, top-1 agreement with main 0.986.

Stage seconds on an RTX PRO 6000 (`profile_steps.py`, 30 batches of Oryzias_latipes from the 24,000 subset,
torch 2.10, varlen off, two repeats agreed within 1 %):

| setting | order | padding | spectra/s | encoder | cross-attention cache | decoder steps | re-scoring |
|---|---|---|---|---|---|---|---|
| 2/4, batch 512 | mass | 54 % | 480 | 5.15 | 3.86 | 5.37 | 3.27 |
| 2/4, batch 512 | mass groups by peaks | 17 % | 659 | 2.89 | 2.25 | 4.52 | 2.50 |
| 10/10, batch 256 | mass | 53 % | 330 | 4.86 | 3.65 | 8.83 | 4.63 |
| 10/10, batch 256 | mass groups by peaks | 11 % | 425 | 2.43 | 1.87 | 7.73 | 3.67 |

About half of the time saved is in the encoder; the rest is in decoding, whose KV-cache path attends to the
padded encoder output. `model.varlen` packs only the encoder (and the KV-cache path rejects the packed output),
so it could recover at most that half on NVIDIA. It needs flash-attn or torch's own
`torch.nn.attention.varlen.varlen_attn`, whose flash kernel is not implemented for MPS (torch 2.15); jagged nested
tensors fail in SDPA on MPS too.
