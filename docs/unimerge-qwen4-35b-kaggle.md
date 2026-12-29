# Uni-Merge-Qwen4-35B-A3B on Kaggle 2×T4 — proven recipe

Model: `mradermacher/Uni-Merge-Qwen4-35B-A3B-General-10in1-GGUF` (Apache-2.0), a ten-specialist
merge of Qwen4-35B-A3B. Too big for a single free Colab T4 at useful quants; fits Kaggle's
2×T4 (32GB total VRAM) with llama.cpp layer split.

Kernel: [`unimerge_qwen4_35b_kaggle.py`](../unimerge_qwen4_35b_kaggle.py) — push as a private
GPU T4×2 + internet kernel. It probes hardware, gates on CUDA devices, downloads, serves,
and runs a banked deep test (results in `/kaggle/working/results.json`).

## Measured results (2026-12-30, lesteryannes, llama.cpp b13598 cuda-12.8 prebuilt)

| | Q3_K_S (27.82GB) | Q4_K_S (35.21GB) |
|---|---|---|
| Battery (12 exact, thinking off) | 11/12 | **12/12** |
| Coding (3, exec-graded) | 3/3 | 3/3 |
| CJK (4: 繁中/文言/廣東話/翻譯) | 4/4 | 4/4 |
| Tool-call JSON (strict) | pass | pass |
| Needle @18,370 prompt tokens | exact | exact |
| Decode (256 tok, short ctx) | 31.3 tok/s | 36.2 tok/s |
| VRAM per card (ctx 32768) | 8549/8201 MiB | 10957/10223 MiB |
| Load (incl. PLE page-in) | 285s | 305s |
| Download | 132.7s (210 MB/s) | 171.3s (206 MB/s) |

Q4_K_S is the better default: fits with headroom, no speed penalty. A 12-item battery cannot
prove a quant quality delta; it shows fit, cost, and no regression. Untested: vision/mmproj,
MTP, thinking-on, ctx >32k, needle >18k.

Serve flags: `-ngl 99 --split-mode layer -ts 1,1 -c 32768 -fa on --jinja --cache-ram 1024`,
plus the mandatory `--ple` below. Warm-up is mandatory: first prompt eval took 40.5s (PLE page-in).

## Pitfalls (each cost a run)

1. **PLE engram is mandatory.** Qwen4-35B-A3B requires the separate PLE table via `--ple`.
   Single-file quants (e.g. mradermacher) don't carry it; without it every answer degenerates
   to a constant token (`333…`, battery 0/12). Use the Unsloth PLE shard
   `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf`
   (11.52GB, CPU-mapped, ~10987 MiB RAM).
2. **CUDA library path.** On Kaggle, `/usr/local/cuda-13.0/compat` in `LD_LIBRARY_PATH`
   shadows the real driver `libcuda` and `ggml_cuda_init` fails with "unsupported display
   driver / cuda driver combination" — llama.cpp silently falls back to CPU (VRAM 0 MiB,
   ~4 tok/s). Fix: put `/usr/local/nvidia/lib64` first, drop the compat dir, and gate on
   `llama-server --list-devices` showing both T4s **before** downloading the model.
3. **Account gates.** GPU + internet need phone verification (one phone number verifies one
   account). Brand-new accounts get "Your account is too new to run notebooks" on push.
   Queue for T4×2 ranged from instant (06:26 HKT) to ~75–90 min (evening HKT).
4. **Early-abort gates save quota.** Abort on degenerate warm-up output or zero VRAM after
   serve; the failed v2 run cost ~6 min instead of a full battery at CPU speed.
   Total quota for v1–v4 (2 failures + Q3 + Q4): 1h16m of 30h/week.

## Notes

- Thinking disabled for the battery via `chat_template_kwargs: {"enable_thinking": false}`.
- Downloads use 8 parallel HTTP range streams to `/kaggle/temp` (fallback `/tmp`).
- Phase results are banked incrementally to `results.json`, so a session reclaim still
  leaves graded partials.
