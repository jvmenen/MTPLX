# Finding 162: Splash against MTPLX on Qwen3.8-27B, production logs of both periods next to the controlled runs (8 December 2026)

Question from Jeroen: now that the platform has run on Splash for four weeks, which engine is faster on Qwen3.8-27B (request duration, prefill, tokens per second) and what does each use in memory?

Two kinds of data, both on the same machine (M5 Pro, 20 GPU cores, 64 GB):

1. **Controlled runs**, same prompts on both engines, 11 and 12 November (findings 156 and 157). Copied here for one overview; nothing was rerun.
2. **Production logs** of the two periods, computed on 8 December. New in this report.

Marking: all numbers are **measured** by the servers' own logs or by the earlier runs, unless "derived" is stated. Nothing was started or loaded for this report; the Splash status endpoint and the process footprint were read once.

## Outcome

Splash is faster on every speed measure and uses less memory. Prefill and decode differ by a factor 1.1 to 1.4. The larger difference is short requests that arrive during other work: they do not wait on Splash. Edits were not measured in either data set (section 5).

## 1. Controlled, same prompts (11-12 November)

Splash 1.6.1 with `UD-Q4_K_M` and its DFlash2 draft against the MTPLX production body of that date. Sources: [splash](2026-11-08-splash.md) section 11 and [modeltest-splash](2026-11-12-modeltest-splash.md).

| Measure | Splash | MTPLX | Ratio (derived) |
|---|---|---|---|
| Cold prefill, about 28K | 48.7 s (575 tok/s) | 68.3 s (419 tok/s) | 1.4x |
| Cold prefill, about 55K | 118.8 s (465 tok/s) | 163.3 s (357 tok/s) | 1.3x |
| Decode at 28K | 34.5 to 37.6 tok/s | 29.0 tok/s | 1.2x to 1.3x |
| Decode at 55K | 30.3 tok/s | 27.9 tok/s | 1.1x |
| 6 agent turns, cold | 12.9 s | 18.8 and 24.0 s | 1.5x to 1.9x |
| 6 agent turns, warm prefix | 2.7 s | 4.3 to 6.6 s | 1.6x to 2.4x |
| First token, short follow-up turn | 0.35 s | 1.0 to 1.3 s | about 3x |
| Short request during a running generation | 0.18 to 0.22 s | 36.5 to 39.2 s | |
| Short request during a 55K prefill | 4.9 s | 148.4 s | |
| Peak footprint, context up to 6K | 21.6 GiB | 28.6 to 35.4 GiB | 7 to 14 GiB less |

## 2. Production logs

**Data.**

- MTPLX: `~/.mtplx/logs/request-log-8000.jsonl*`, served model `mtplx-qwen38-27b-optimized-speed`, platform traffic only (client label `claude_code`, plus chat titles), 22 October to 12 November. 472 requests, of which 387 agent requests. The production body was rebuilt on v2.12.3 on 9 November ([CARRIED](CARRIED.md)).
- Splash: `<platform>/var/backend-splash.log`, everything on port 8010 from the switch on 12 November 21:14 to 8 December. 6,168 requests, of which 268 agent requests. Splash 1.6.1 at the start, 1.7.7 since about 6 December; upgrades in between were not traced. The log has times without dates; the period comes from the file's creation and modification time.
- Agent request: prompt of at least 10K tokens. On MTPLX that is every `claude_code` request with tools; on Splash 253 of the 268 carry tools.
- Solo: no other request overlapped. On MTPLX 2% of agent requests overlapped, on Splash 23% (Splash runs requests side by side, MTPLX serializes them).
- All numbers are medians (p50) unless stated. Speeds are as each server reports them. Request duration on Splash has a resolution of 1 s (log timestamps).

**The work differs per period.** That limits what the raw numbers say.

| | Splash | MTPLX |
|---|---|---|
| Prompt length, agent requests, p50 / p90 / max | 33.8K / 68.3K / 87.7K | 66.4K / 120.4K / 132.7K |
| Output tokens, p50 / p90 | 320 / 2,331 | 95 / 527 |
| Share of the prompt from cache (weighted) | 89% | 93% |
| Mean new tokens per request | 4,278 | 1,132 |
| Full prefills (under 5% from cache) | 23 | 25 |

So the raw request duration (Splash 14.0 s solo, MTPLX 6.4 s) is not a fair comparison: Splash requests of this period produce three times the output. The table below compares like with like.

**Speed, solo agent requests.**

| Measure | Splash | MTPLX | Ratio (derived) |
|---|---|---|---|
| Prefill, 2K or more new tokens | 442 tok/s (n=81) | 324 tok/s (n=44) | 1.4x |
| Prefill, more than 10K new tokens | 481 tok/s (n=33) | 406 tok/s (n=9) | 1.2x |
| Decode, 64 or more output tokens | 40.6 tok/s (n=181) | 30.9 tok/s (n=296) | 1.3x |
| Decode at context 10K to 30K | 38.3 tok/s (n=61) | 33.6 tok/s (n=40) | 1.1x |
| Decode at context 30K to 60K | 41.7 tok/s (n=94) | 32.4 tok/s (n=88) | 1.3x |
| Decode at context above 60K | 35.8 tok/s (n=26) | 28.9 tok/s (n=168) | 1.2x |
| First token, under 2K new tokens | 0.97 s (n=126) | 1.31 s (n=315) | 1.4x |
| First token, 2K to 10K new tokens | 9.9 s (n=48) | 12.1 s (n=35) | 1.2x |
| First token, more than 10K new tokens | 46.0 s (n=33) | 46.5 s (n=9) | equal (new token counts differ) |

**Request duration on like requests** (solo, warm prefix: under 2K new tokens), by output size:

| Output tokens | Splash | MTPLX |
|---|---|---|
| Under 64 | 1.0 s (n=21) | 2.8 s (n=51) |
| 64 to 256 | 5.0 s (n=53) | 5.2 s (n=198) |
| 256 to 1,024 | 13.0 s (n=27) | 17.1 s (n=64) |
| Above 1,024 | 46.0 s (n=25) | 73.1 s (n=2) |

**Short requests** (prompt under 2K: titles, classifier), solo: first token 0.46 s on Splash (n=3,563) against 1.19 s on MTPLX (n=75).

## 3. Memory in production

- **MTPLX:** MLX peak per agent request p50 35.0 GiB, p90 and maximum 40.0 GiB; 27.9 GiB stays active after a request (p50). Prompts went up to 133K.
- **Splash:** runs with `--max-memory 33G` and stays under it. Peak since the last start (45 hours before reading): 32.1 GiB by its own count, 33 GB footprint peak; 23.5 GiB at the moment of reading. The fixed part is 19.4 GiB (target weights 15.1, draft 1.2, vision 0.9, the rest state and reserves); the remainder is KV and cache, which Splash lets fill up to the limit. The peak therefore says more about the limit than about what the work needs.
- **KV per token:** Splash stores INT8 (32.5 KiB per token for this model), MTPLX bf16 (64 KiB).
- **Idle:** Splash releases the weights after 600 s without a request and restores them in 4.8 s (p50, p90 7.0 s, 262 times). MTPLX was stopped by the platform after 15 minutes idle and then needs a full start.
- Splash logged "growth paused" 203 times: it reached its budget and made room from its cache. These are not errors.

## 4. Limits of this comparison

- **Different periods, different work** (table in section 2): MTPLX prompts were twice as long, Splash requests produce more output and nearly all of them with thinking on (180 of the 181 solo decode samples).
- **Decode depends on content.** Splash accepted 75% of drafted tokens on tool calls and 24 to 25% on free prose (finding 157).
- **Splash changed version** during the period (1.6.1 to 1.7.7); MTPLX changed base once (v2.12.3 on 9 November).
- **Quality is not compared here.** The weights differ (GGUF `UD-Q4_K_M` against MLX 4-bit).
- **Failures are not comparable.** MTPLX logged 19 failed or cancelled agent requests (client cancels included); the Splash log shows 2 `runtime_unavailable` errors and does not mark client cancels.
- **Day counts on the Splash side are approximate** (no dates in the log); only totals are used.

## 5. Not measured: edits

Neither data set isolates edit work (rewriting a file with small changes). MTPLX has context-copy for that; on the September workloads it gave +24 to +28% on an agent edit. Splash had nothing comparable in 1.6.1, but 1.7.0 added a prompt-lookup chain beside the draft tree (`docs/models.md` in the Splash repo), so the earlier assumption that MTPLX wins on edits is open.

Proposed test, not run: the edit prompts of the earlier in-process bench (`agent_edit`, `codeedit` in `~/Dev/MTPLX/lab/multirow-prod/bench.py`) over HTTP on both engines with the harness of [modeltest-splash](2026-11-12-modeltest-splash.md) (`meet.py`, `runall.py`: A B A B, fresh server per run, gate before each), at short context and with a 20K and 50K prefix, platform paused. Measure tok/s, time for the whole edit, and whether the edit applies.

## Reproduce

`~/Dev/MTPLX/lab/splash-vs-mtplx-prod/compare.py` (reads both logs, no model, no server); output of 8 December in `uitvoer-2026-12-08.txt` next to it. Not in the fork.
