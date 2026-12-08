# Finding 161: TurboQuant (Google) for the KV cache, what it would bring to MTPLX and Splash (desk research and code read only, deferred)

Date: 8 December 2026. Nothing was measured, built or run for this report: no model loaded, no server started. Sources are the paper and blog, community write-ups (read through a fetch tool; the three llama.cpp pages were cut off after about 40,000 characters, the rest of those pages is a summary), and a code read of `~/Dev/MTPLX/repo` (main) and `~/Dev/splash` (1.7.0). Numbers from others are marked as theirs; our own are from findings 37, 38, 139 and 155.

Status: **deferred by Jeroen on 8 December 2026.** The proposal below is kept so it can be picked up without redoing the research.

## Core

- **The headline claims do not carry over.** "6x less memory, 8x faster, zero loss" is 3-bit against 16-bit KV on needle-in-a-haystack, and attention logits against a 32-bit baseline on an H100 (blog). On Apple silicon the community measures slower decode, and K and V at 3 bit breaks Qwen models with 4-bit weights.
- **MTPLX already ships a TurboQuant route**, opt-in and off by default, on the paged cache only. It does not work with the paths production uses (NAX/dsplit attention, compiled verify, segmented KV). We never measured it.
- **Splash already stores KV as INT8** by default. What TurboQuant could add there is small.
- **Where it could pay in MTPLX: as a storage codec for parked conversations** (session bank and SSD cold tier), with live KV left in bf16. That is findings 38 and 155 with a better codec, and the same trigger applies: only once bank space or SSD size is the limit.
- **No official code from Google** was found (paper April 2025, blog 24 March 2026, ICLR 2026).

## 1. What TurboQuant is

From the paper (arXiv 2504.19874) and the Google Research blog.

- Stores each KV vector in 3 to 4 bits per number instead of 16.
- Step 1 (`TurboQuant_mse`): rotate the vector with a random orthogonal matrix, so every coordinate follows the same near-normal distribution, then round each coordinate to a precomputed Lloyd-Max table. The vector norm is stored separately. In practice everyone replaces the dense rotation with a Hadamard transform.
- Step 2 (`TurboQuant_prod`): spend one of the bits on a 1-bit sketch (QJL) of the rounding error, to make inner products unbiased.
- Attention can stay in the rotated space: rotate the query once, rotate the output back once. No per-token rotation at decode.
- Paper claims: quality neutral at 3.5 bits per channel, marginal loss at 2.5 (LongBench, needle-in-a-haystack on Llama-3.1-8B and Ministral-7B). Blog: "up to 8x" for 4-bit against 32-bit keys on an H100, attention logits only.

## 2. What others measured

All numbers in this section are theirs. Most come from the author of the llama.cpp fork `TheTom/llama-cpp-turboquant`; community runs are small.

| Topic | Result | Who |
|---|---|---|
| K against V | Quantizing K costs quality, V is nearly free. KLD on Qwen3.5-9B: K f16 + V q4 0.0025, K q4 + V f16 0.0035, both f16 0.0008 | llama.cpp PR #21038 |
| K and V both 3 bit on Qwen | Perplexity 3,556 on Qwen2.5-7B Q4_K_M (baseline 6.6); +26% on Qwen3-30B-A3B Q4_K_M | TheTom, community |
| K 8 bit + V 3 bit | +2.0% perplexity on Qwen2.5-7B, +2.1% on Llama-3.1-70B, +0.6% on Qwen3-30B-A3B | TheTom, community |
| QJL step | Worse in every reported test: perplexity 6.189 with, 6.176 without; 3-bit top-1 61.2% with, 71.0% without | TheTom, Arclabs |
| Decode speed, Metal | 0.90x to 0.93x of q8 KV on an M5 Max after their kernel fixes; M1 Max at 38K: 3-bit -38%, 4-bit +34% | TheTom, community |
| Decode speed, MLX | 72% of fp16 with K8+V4 on Qwen2.5-7B at 32K, memory -18% | arozanov/turboquant-mlx |
| Real compression | 3-bit 4.6x to 5.2x and 4-bit 3.8x to 3.9x against fp16, norms included | llama.cpp PR #21089 |
| Upstream llama.cpp | Merged the Hadamard rotation before the existing q4/q8 types (PR #21038). The full 3/4-bit types (PR #21089) were closed | llama.cpp |

Other points worth keeping:

- One report of corrupt output with K q8 + V 3-bit on Qwen3.5-122B while speed looked fine. Check output, not only tok/s and perplexity.
- Nobody published tool-call quality or drift over long generations.
- Rapid-MLX uses the same recipe (K int8 after Hadamard, V 4-bit Lloyd-Max) as a storage codec only (finding 155).

## 3. MTPLX: what is there

- `mtplx/turboquant.py` plus `vllm_metal/metal/kernels_v2/turboquant.metal` (from vLLM-Metal, in the tree since 1.0.0). K: asymmetric uniform (q8, q5, q4 or 2 bit) with scale and zero point per group of 32. V: Hadamard (FWHT) plus Lloyd-Max, 3 bit by default. No QJL. Head dims 64 to 512.
- Switches: `MTPLX_VLLM_METAL_PAGED_TURBOQUANT`, `..._K_QUANT` (default `q8_0`), `..._V_QUANT` (default `q3_0`).
- Limits, from the code: paged cache only; needs the external paged ops and falls back to plain paged without them; compiled verify falls back for these entries (`graphbank.py`, test `test_turboquant_paged_entries_still_fall_back`); the NAX/dsplit kernels need bf16 or fp16 K and V. Not verified: whether the paged ops are built on this machine.
- Our own measurements that apply:
  - Live q8/q4 KV was slower everywhere (finding 37, Q4 in [VONDSTEN-QWEN38](VONDSTEN-QWEN38.md), [kv-quantization](2026-09-30-kv-quantization.md)); the quantized kernels were 1.6x to 1.8x slower than bf16 NAX and live KV at 60K shrank only 1.9 GiB.
  - KV is 64 KiB per token on Qwen3.8-27B (16 of 64 layers hold KV), 5.2 GB at 80K (finding 139). A 60K bank entry is 5.6 GB.
  - The bank stayed at 11 of 17.4 GiB in the final-bench workload (finding 38), so memory was not the limit then.

## 4. Splash: what is there

- KV format is chosen once per process: `int8` (default) or `bf16` (`runtime/ops/PagedKv.hpp`). INT8 is symmetric with one fp32 scale per token and KV head; attention computes directly on the codes. 33,280 bytes per token on Qwen3.8-27B against 65,536 for bf16.
- No TurboQuant, no rotation of KV. A Hadamard kernel exists for weights only.
- `dev/benchmarks/kv-formats.md` is the template for adding a format. Contribution rules: issue first for larger changes, no flags, a change removes what it replaces, KL measurement for output changes, at most 2% slower.
- Estimate (ours, not measured): V at 4 bit with K left at 8 bit saves about 25% of KV bytes, roughly 0.6 GB at 80K.

## 5. Proposal (deferred)

**Track 1, MTPLX: codec for parked conversations.** Live KV stays bf16, so the fast kernels and compiled verify are untouched. A bank entry is compressed when parked (Hadamard rotation, K 8 bit, V 4 bit, no QJL) and rebuilt to bf16 on a hit; the SSD cold tier gets the same format. Estimate: about 2.4x including norms and scales, so a 60K entry goes from 5.6 GB to about 2.3 GB. Why it could matter: a cold 22K prefill costs about 56 s on Qwen3.8, so every conversation that stays warm counts. Cost: a restored conversation is no longer bit-identical to one that kept running, so this needs near-tie evidence instead of parity.

- Phase 0, measure only (one round under an hour, through the GPU gate): encode and restore real KV at 20K and 60K in a few variants (K8/V4, K8/V3, with and without rotation). Measure KL on the next tokens, greedy agreement, tool calls, rebuild time and bytes. Fix the go/no-go threshold beforehand.
- Phase 1: codec in the cold tier behind a switch, off by default.
- Phase 2: the same codec for bank entries in memory.
- Phase 3: upstream PR after running it in production.

**Track 2, Splash: one measurement.** Does a Hadamard rotation before the existing INT8 quantization lower KL at equal bytes? If so, open an issue at incoai/splash. V at 4 bit is not worth it there against their 2% speed rule.

**Do not:** the QJL step, K below 8 bit, a live TurboQuant kernel in MTPLX.

**When to pick this up:** the same trigger as findings 38, 155 and 160: the bank ceiling or the SSD quota starts to cost cold prefills. Finding 160 (bf16 tail, quantized sealed blocks) is the live-KV variant of the same idea; decide between the two then.

## Sources

- Paper: [TurboQuant, arXiv 2504.19874](https://arxiv.org/abs/2504.19874)
- Blog: [Google Research, 24 March 2026](https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/)
- llama.cpp: [discussion #20969](https://github.com/ggml-org/llama.cpp/discussions/20969), [PR #21038](https://github.com/ggml-org/llama.cpp/pull/21038), [PR #21089](https://github.com/ggml-org/llama.cpp/pull/21089)
- [TheTom/turboquant_plus](https://github.com/TheTom/turboquant_plus) (README and docs)
- [arozanov/turboquant-mlx](https://github.com/arozanov/turboquant-mlx)
- [InfoQ, April 2026](https://infoq.com/news/2026/04/turboquant-compression-kv-cache)
