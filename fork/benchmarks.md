# Benchmarks

One RX 7600 XT (gfx1102, 16 GB), RADV, Fedora, Linux 7.3. Runs go through `gpu-guard.sh` with nothing else on
the card. Harness, plans and raw results: ~/dev/llm-bench (not public).

## 2026-12-20: upstream master cd2112da8 against `fast` on it

Builds: master `build-master`, after the mat-vec group (0afc1e5df), after the FA fold (bc8c80136), and the whole
stack (5aa732233). `-DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release`.

### llama-bench

`-dev Vulkan1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`, builds interleaved, medians without each run's first sample.

Muse Glimmer 1.5 30B UD-Q3_K_XL, `-p 1,5 -n 0 -d 2048,16384 -r 5`, 2 rounds:

| test | master | + mat-vec | + FA fold | fast |
|---|---|---|---|---|
| 1 token @ 2k | 17.57 | 17.61 | 17.64 | 17.56 |
| 1 token @ 16k | 17.10 | 17.17 | 17.23 | 17.21 |
| 5 tokens @ 2k | 60.77 | 74.75 (+23.0%) | 75.71 (+24.6%) | 75.51 (+24.3%) |
| 5 tokens @ 16k | 57.79 | 71.18 (+23.2%) | 73.05 (+26.4%) | 72.76 (+25.9%) |

Qwen4-35B-A3B GSQ-RCO IQ3_XXS, `-p 4 -n 128 -r 6`, 3 rounds:

| test | master | + FA fold | fast |
|---|---|---|---|
| 4 tokens | 137.8 | 139.4 (+1.2%) | 150.9 (+9.5%) |
| decode | 55.9 | 56.0 (+0.2%) | 62.0 (+11.0%) |

An earlier 2-round Qwen4 run had the mat-vec group at +1% for 4 tokens and 0% for decode, inside the noise.

### Server, llm-bench agent workloads

`-np 1 -c 32768 -ngl 99 -ctk q8_0 -ctv q8_0 -b 2048 -ub 512`, rounds in ABBA order, write t/s.

Muse with the DFlash-2 drafter (Q4_K_M, conv weights q8_0), `--spec-draft-n-max 4`, plan `fork-fast-muse.json`:

| variant | agent write · accepted | follow-up write · accepted |
|---|---|---|
| master A | 25.3 · 0.36 | 23.1 · 0.31 |
| fast A | 32.1 · 0.40 | 29.2 · 0.34 |
| fast B | 32.2 · 0.40 | 28.9 · 0.33 |
| master B | 25.1 · 0.36 | 22.8 · 0.30 |

Acceptance moves too: the integer-dot mat-vecs quantize activations to q8_1, so the drafts and targets see
slightly different numbers than on master.

Qwen4 with MTP depth 3 and ngram-mod, probabilistic draft sampling. `fast` and the old fork with
`LLAMA_MTP_DRAFT_VOCAB` (32k tokens), `GGML_VK_RM_STDQ=2`, `GGML_VK_RM_KQ=4`. The old fork is muse-glimmer
24f69a050 on master 5dbb19175, with its graph reuse. Plan `fork-fast-qwen4.json`:

| variant | page write · accepted | agent write · accepted | follow-up write · accepted |
|---|---|---|---|
| master A | 87.1 · 0.89 | 69.4 · 0.58 | 66.1 · 0.54 |
| fast A | 109.3 · 0.94 | 73.8 · 0.52 | 75.5 · 0.50 |
| old fork A | 112.5 · 0.90 | 80.7 · 0.55 | 77.5 · 0.52 |
| old fork B | 111.1 · 0.90 | 81.5 · 0.55 | 71.8 · 0.45 |
| fast B | 108.8 · 0.94 | 81.8 · 0.59 | 76.6 · 0.51 |
| master B | 89.2 · 0.88 | 71.3 · 0.62 | 64.0 · 0.53 |

Agent numbers follow acceptance, which differs run to run. Page (fixed output) is the steadier one: fast is +24%
on master and 2.5% under the old fork.

### FA fold threshold (2026-12-20, master 80d05b1e6)

Muse Glimmer 1.5, 5 tokens, `FLASH_ATTN_EXT` time per call from `GGML_VK_PERF_LOGGER` (the 13 full-attention layers):

| cache cells | master µs | fold at 2 KV blocks a split | fold at 4 (now) |
|---:|---:|---:|---:|
| 4352 | 101 | 114 | 101 (no fold) |
| 6144 | 133 | 146 | 135 (no fold) |
| 8192 | 180 | | 170 |
| 16384 | 337 | | 268 |

llama-bench pp5 at d2048, 4096 and 16384 moves less than the noise (57.4 → 57.8 t/s at 16k).

### Rows per mat-vec workgroup (2026-12-20)

Muse pp5 at d2048, 2 rounds of 5 reps, `GGML_VK_RM_KQ` 1, 2 (default) and 4: 75.2 to 75.6 t/s with no order. Not worth a shape rule.
Correction (2026-12-22): the integer mat-vecs of a 5-token batch do not read `GGML_VK_RM_KQ`, so this sweep tested nothing there. A real one:
Q4_K at 4 rows (now) 77.7 t/s, 2 rows 78.0, 1 row 75.8, 8 rows 69.9, 4 rows in wave32 78.5 (kept).

## 2026-12-23: `fast` rebased from master 80d05b1e6 to b580dc116

New in master: the density gate for `MUL_MAT_ID` mat-vecs (#27332). Qwen4-35B-A3B IQ3_XXS, `llama-bench -n 0 -r 12`,
q8_0 cache, `GGML_VK_RM_STDQ=2 GGML_VK_RM_KQ=4`, old, new, new, old (means of the two, t/s):

| tokens | 4 | 8 | 9 | 16 | 32 | 48 | 64 |
|---|---|---|---|---|---|---|---|
| before | 155 | 213 | 135 | 205 | 320 | 347 | 425 |
| after | 158 | 217 | 198 | 274 | 354 | 357 | 380 |

(4 after: one run, the other was disturbed.) The gate's limit of 64 is a little high for this card: 64 tokens lose 11%.

llamatop's test, daily flags: Muse unchanged (reads 301, writes 33.5, rewrites 123). Qwen4 rewrites 161 → 162, since
ngram-mod drafts 48 to 64 tokens by default, past the gain. With `--spec-ngram-mod-n-min 12 --spec-ngram-mod-n-max 31`
rewrites are 201 (164 on the old build). Writing, 48 answers of 400 tokens: 80.6 before, 81.1 after, 85.0 after with
the shorter drafts.
