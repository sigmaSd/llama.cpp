# llama.cpp, fast on an RX 7600 XT

[llama.cpp](https://github.com/ggml-org/llama.cpp) master plus a few groups of Vulkan and speculative-decoding
commits, tuned on one AMD RX 7600 XT (RDNA3, 16 GB, RADV). Branch `fast` is rebased onto upstream master, so
it is always master plus the groups below. Upstream's own README is [here](../README.md).

| model, server agent workload | master | fast |
|---|---|---|
| Muse Glimmer 1.5 30B Q3_K_XL + DFlash-2 drafter, agent write | 25.2 t/s | 32.2 t/s (+28%) |
| Muse Glimmer 1.5, follow-up write | 23.0 t/s | 29.1 t/s (+27%) |
| Qwen4-35B-A3B IQ3_XXS + MTP, page write | 88.2 t/s | 109.1 t/s (+24%) |
| Qwen4-35B-A3B, agent write | 70.4 t/s | 77.8 t/s (+11%) |

Stale: these numbers and the per-group ones below are from before the 2026-12-22 changes (no fused IQ2/IQ3 expert kernels on RDNA3, Q4_K in
wave32 at 5 columns). In llama-bench those add 4.5% to Qwen4 at 4 tokens and 1.4% to Muse at 5.

Upstream master cd2112da8 against `fast` on it, 2026-12-20. How it was measured and every number:
[benchmarks](../fork/benchmarks.md).

## Groups

Bottom to top. Numbers are llama-bench on the card, each group against the one before it.

**Tools.** Op shapes in the perf logger, env overrides for mat-vec rows and workgroup size. No speed change.

**Vulkan mat-vec.** Larger workgroups for few long rows on RDNA3/4, IQ3_S and IQ3_XXS integer-dot mat-vec for
small batches, IQ3_S with 16 invocations a superblock, Q4_K tiles from a flat 32-bit view, IQ2_XXS, IQ2_XS and
IQ2_S integer-dot mat-vec for small batches.
Muse at a 5-token batch (a draft verify): +23% (60.8 to 74.8 t/s at 2k context). One token: no change. The IQ2
kernels: Muse's GSQ-RCO IQ3_XXS at 5 tokens +14% (70.9 to 80.7 t/s), at 8 tokens +19%.
Upstream: [#34620](https://github.com/ggml-org/llama.cpp/issues/34620), [#34121](https://github.com/ggml-org/llama.cpp/pull/34121) (open PR with IQ2 and IQ3 integer dot), [#34104](https://github.com/ggml-org/llama.cpp/pull/34104), [#35000](https://github.com/ggml-org/llama.cpp/pull/35000) and [#35221](https://github.com/ggml-org/llama.cpp/pull/35221) (open PRs on RDNA3 workgroups).

**Vulkan FA fold.** Coopmat1 flash attention folds the tokens of a small GQA batch into one tile, up to 8 tiles.
Muse at 5 tokens: +1% at 2k context, +3% at 16k. It folds only when the cache has at least 4 KV blocks per split: below that, splitting the cache is faster. Upstream: [#30190](https://github.com/ggml-org/llama.cpp/pull/30190) folds on coopmat1 up to 2 tiles only (enough for 8:1 GQA, not 16:1), and [#35300](https://github.com/ggml-org/llama.cpp/pull/35300) has this group for master.

**Qwen4exp.** Fused hyper-connection mix, HC post with the next norm, delta-net state written in place, the
delta-net prologue and output norm inside the scan shader. Qwen4 decode +11% (55.9 to 62.0 t/s), 4 tokens +10%.
Upstream: [#34187](https://github.com/ggml-org/llama.cpp/issues/34187).

**Spec draft.** The MTP draft head over the most common tokens (`LLAMA_MTP_DRAFT_N=32768`, or a ranked list in
`LLAMA_MTP_DRAFT_VOCAB`: 77.5 against 78.6 t/s, 71.5 with the full head), and
`--spec-draft-p-chain`, which stops a draft once its probability product falls. Upstream: [#31031](https://github.com/ggml-org/llama.cpp/pull/31031).

Found on the way: aligned matmuls of f16 batches with odd strides gave wrong results with coopmat off (`GGML_VK_DISABLE_COOPMAT`, or llvmpipe), reported in [#35299](https://github.com/ggml-org/llama.cpp/pull/35299) and fixed by [#35244](https://github.com/ggml-org/llama.cpp/pull/35244).

## Not here

- The ROCm flash-attention fix for head 256 on RDNA3 is on branch `rocm` ([#34186](https://github.com/ggml-org/llama.cpp/issues/34186)).
- Graph reuse across draft and target was in the old fork. Upstream's [#34011](https://github.com/ggml-org/llama.cpp/pull/34011) and [#34202](https://github.com/ggml-org/llama.cpp/pull/34202) cover most of it, and
  `fast` matches the old fork within noise, so it was not carried over.

## Build

```bash
cmake -B build -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

MIT, like upstream.
