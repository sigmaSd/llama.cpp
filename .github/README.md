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

**Vulkan mat-vec.** Larger workgroups for few long rows on RDNA3/4, our own IQ3_S and IQ3_XXS integer-dot tiles
for small batches, IQ3_S with 16 invocations a superblock, Q4_K tiles from a flat 32-bit view.
Muse at a 5-token batch (a draft verify): 66 t/s with upstream's IQ3 tiles, 78 with these (+18%), at 8 tokens
+25%. One token: no change.
Upstream: [#34620](https://github.com/ggml-org/llama.cpp/issues/34620), [#34104](https://github.com/ggml-org/llama.cpp/pull/34104), [#35000](https://github.com/ggml-org/llama.cpp/pull/35000) and [#35221](https://github.com/ggml-org/llama.cpp/pull/35221) (open PRs on RDNA3 workgroups).

**Vulkan FA fold.** Coopmat1 flash attention folds the tokens of a small GQA batch into one tile, up to 8 tiles.
Muse at 5 tokens: +1% at 2k context, +3% at 16k. It folds only when the cache has at least 4 KV blocks per split: below that, splitting the cache is faster. Upstream: [#30190](https://github.com/ggml-org/llama.cpp/pull/30190) folds on coopmat1 up to 2 tiles only (enough for 8:1 GQA, not 16:1), and [#35300](https://github.com/ggml-org/llama.cpp/pull/35300) has this group for master.

**Qwen4exp.** Fused hyper-connection mix, HC post with the next norm, delta-net state written in place, the
delta-net prologue and output norm inside the scan shader. Qwen4 decode +11% (55.9 to 62.0 t/s), 4 tokens +10%.
Upstream: [#34187](https://github.com/ggml-org/llama.cpp/issues/34187).

**Spec draft.** The MTP draft head over the most common tokens (`LLAMA_MTP_DRAFT_N=32768`, or a ranked list in
`LLAMA_MTP_DRAFT_VOCAB`: 77.5 against 78.6 t/s, 71.5 with the full head), and
`--spec-draft-p-chain`, which stops a draft once its probability product falls. Upstream: [#31031](https://github.com/ggml-org/llama.cpp/pull/31031).

**Vulkan MoE rows.** A `MUL_MAT_ID` kernel for few tokens per expert, one lane per weight row, from
[#35907](https://github.com/ggml-org/llama.cpp/pull/35907) by itsdestin (open PR: q4_K, q5_K, q6_K, on by default
only with shared memory). Here it also covers IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS and IQ2_XXS, and is on by default on
discrete RDNA3. Qwen4 GSQ-RCO IQ3_XXS reading a prompt at ubatch 512: +21 to 30% (about 1050 to 1300 t/s), at 1024
+14%, at 2048 +1 to 8%. Decode: no change. It takes 8-bit activations where these IQ types took f16 before.

Found on the way: aligned matmuls of f16 batches with odd strides gave wrong results with coopmat off (`GGML_VK_DISABLE_COOPMAT`, or llvmpipe), reported in [#35299](https://github.com/ggml-org/llama.cpp/pull/35299) and fixed by [#35244](https://github.com/ggml-org/llama.cpp/pull/35244).

## Landed upstream

- IQ2_XXS, IQ2_XS and IQ2_S integer-dot mat-vec: upstream has its own since [#34121](https://github.com/ggml-org/llama.cpp/pull/34121),
  as fast on dense layers. Ours were 2 to 4% faster on Qwen4's experts at 16 to 48 tokens and did nothing for Muse, so they were dropped.
  The IQ3 ones of that PR are slower on this card than the ones above, which replace them.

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
