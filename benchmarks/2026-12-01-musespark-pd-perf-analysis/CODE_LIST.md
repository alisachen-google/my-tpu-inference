# Muse Spark P/D: our code that is not on main

State of 2026-12-27, against `sgl-project/sglang-torchtpu` main `b502d91fa4`. Covers both prefills (SP+EP and PP8). A commit counts as published if it, or a commit with the same title, is on the fork `alisachen-google/sglang-torchtpu`.

## PP8 draft PRs opened on 2026-12-27

Three drafts target the PP stack in upstream #3020. Eight have dependencies in this fork and target the branch immediately before the change. Each draft distinguishes the size of the opportunity from a measured gain. CPU counts apply to the selected suites on that branch. The combined branch also had eight skips.

| Review | Change | Base branch | Head | CPU tests passed |
|---|---|---|---|---:|
| [Upstream #3172](https://github.com/sgl-project/sglang-torchtpu/pull/3172) | Overlap the first prefill launch with receipt of the oldest host result | `musespark_submission_v3` | `7ae34dbebe` | 74 |
| [Upstream #3173](https://github.com/sgl-project/sglang-torchtpu/pull/3173) | Relay the host result immediately on a buffered pipeline | `musespark_submission_v3` | `21f4c34c19` | 72 |
| [Upstream #3174](https://github.com/sgl-project/sglang-torchtpu/pull/3174) | Wait for the draft KV write before closing the final share | `musespark_submission_v3` | `8323e2df3a` | 103 |
| [Fork #4](https://github.com/alisachen-google/sglang-torchtpu/pull/4) | Re-offer a branch taken back during its push | `muse-main-pd-pp-rt-cov` | `9d3f3e788f` | 115 |
| [Fork #5](https://github.com/alisachen-google/sglang-torchtpu/pull/5) | Vote early on completed transfers after checking page and metadata agreement | `muse-main-pd-pp-mem` | `494b02dfbd` | 135 |
| [Fork #6](https://github.com/alisachen-google/sglang-torchtpu/pull/6) | Only reserve chunk space that requests can use | `muse-main-pd-pp-early-vote` | `a2f13ab3a4` | 149 |
| [Fork #7](https://github.com/alisachen-google/sglang-torchtpu/pull/7) | First-stage overlap on top of immediate relay | `muse-main-pd-pp-relay` | `defa13a64b` | 686 |
| [Fork #8](https://github.com/alisachen-google/sglang-torchtpu/pull/8) | A resume window per 32,768 tokens; the decode's store keeps the windows a turn needs | `muse-main-pd-pp-relay` | `fbe4a497d7` | 431 |
| [Fork #9](https://github.com/alisachen-google/sglang-torchtpu/pull/9) | 32 pushes to decode DRAM in flight, cheaper proposal rounds | `muse-main-pd-pp-resume-points` | `49d53d6e1e` | 243 |
| [Fork #10](https://github.com/alisachen-google/sglang-torchtpu/pull/10) | Publish a recalled prefix in the step that settles it | `muse-main-pd-pp-early-vote` | `4802b6a878` | 296 |
| [Fork #11](https://github.com/alisachen-google/sglang-torchtpu/pull/11) | A deeper loop puts more forwards in the pipeline | `muse-main-pd-pp-relay` | `5ac732a242` | 614 |
| [Fork #12](https://github.com/alisachen-google/sglang-torchtpu/pull/12) | The decode hashes an arriving prompt once, on the array it already is | `muse-main-pd-pp-early-vote` | `e8e5baca74` | 579 |
| [Fork #13](https://github.com/alisachen-google/sglang-torchtpu/pull/13) | Share one completion scan between the decode's transfer polls | `muse-main-pd-pp-early-vote` | `a6ce5fea22` | see the PR |
| [Fork #14](https://github.com/alisachen-google/sglang-torchtpu/pull/14) | Settings for a larger decode store, for hour-long runs (92 GB, 12 pages a window page) | `muse-main-pd-pp-early-vote` | `655b4000fc` | 68 |
| [Fork #15](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | The decode store sizes itself by the host's budget, with more windows by default. **75 GB here is #14's 92 GB** | `muse-main-pd-pp-early-vote` | `4565f59939` | 507 |

Without a draft, for runs that need several changes:

| Branch | Head | What is in it | CPU tests passed |
|---|---|---|---:|
| `muse-main-pd-pp-early-vote-ring` | `21bd3153d3` | early vote + #11 | 612 |
| `muse-main-pd-pp-early-vote-ring-hash` | `c73561cf6d` | early vote + #11 + #12 | 579 |
| **`muse-main-pd-pp-store-ring-hash`** | `6d2547def6` | early vote + #11 + #12 + #15: **the next candidate for AgentX**, launched by [pair1227f.sh](repro/pp-handoff/pair1227f.sh) | 1,448 |

## 1. New draft PRs (2026-12-26)

| PR | What | Commits | Unit tests on the branch | Overlaps open PRs by others |
|---|---|---|---|---|
| [#3155](https://github.com/sgl-project/sglang-torchtpu/pull/3155) | [Fix] mini-lb: SGLANG_TIMEOUT_KEEP_ALIVE sets the router keep-alive timeout | 1 | no unit test |  |
| [#3156](https://github.com/sgl-project/sglang-torchtpu/pull/3156) | [Feat] schedule policy lpf: longest prompt first, with a bound on how long a short prompt is passed | 2 | 66 passed |  |
| [#3157](https://github.com/sgl-project/sglang-torchtpu/pull/3157) | [Perf] [TPU] P/D decode: SGLANG_DECODE_MAX_TRANSFER_REQS counts short and long transfers apart | 10 | 109 passed |  |
| [#3158](https://github.com/sgl-project/sglang-torchtpu/pull/3158) | [Fix] [TPU] KV offload to decode DRAM: the decode keeps the host copy of device-resident prefixes | 2 | new tests pass; 78 failures in the container on main too |  |
| [#3159](https://github.com/sgl-project/sglang-torchtpu/pull/3159) | [Perf] [TPU] muse_megakernel: free the native dense weights an EP megakernel replaced | 1 | **not run** (needs `jax`) |  |
| [#3160](https://github.com/sgl-project/sglang-torchtpu/pull/3160) | [Bench] [TPU] muse_spark agentic: megakernel engines for both P/D roles (MUSE_PD_PREFILL_TP8) | 1 | 13 passed | #3113 (recipe) |
| [#3161](https://github.com/sgl-project/sglang-torchtpu/pull/3161) | [Bench] [TPU] muse_megakernel: stand-alone step-time bench of the decode megakernel | 3 | no unit test |  |
| [#3162](https://github.com/sgl-project/sglang-torchtpu/pull/3162) | [Diag] [TPU] decode-DRAM offload: log what each side of a P/D pair holds | 6 | 23 passed |  |
| [#3163](https://github.com/sgl-project/sglang-torchtpu/pull/3163) | [Perf] [TPU] raiden: land and restore KV on the decode in bounded copies | 4 | 99 passed, 6 skipped | #3112 |
| [#3164](https://github.com/sgl-project/sglang-torchtpu/pull/3164) | [Perf] [TPU] hicache: pipeline stages split the host budget by need | 2 | 12 passed | #3111 (same problem) |
| [#3165](https://github.com/sgl-project/sglang-torchtpu/pull/3165) | [Perf] [TPU] pp: let short turns share the step of a prompt prefilled in chunks | 3 | 77 passed | #3109 |
| [#3166](https://github.com/sgl-project/sglang-torchtpu/pull/3166) | [Perf] [TPU] pp buffered hand-off: each stage reserves only what its hand-off can hold | 1 | 53 passed | #3102 (same reserve) |
| [#3167](https://github.com/sgl-project/sglang-torchtpu/pull/3167) | [Perf] [TPU] hicache write_back: free ahead of allocation, keep resumable windows | 8 | 88 passed, 1 failed (fails on main too) | #3107, #2713, #2435 |
| [#3168](https://github.com/sgl-project/sglang-torchtpu/pull/3168) | [Feat] [TPU] KV offload to decode DRAM: move a windowed draft with the branch | 7 | 198 passed | #2506, #3024 |
| [#3169](https://github.com/sgl-project/sglang-torchtpu/pull/3169) | [Perf] [TPU] Pipeline-prefill KV offload: push and recall policy, transfer page cap, event trace | 18 | 210 passed; base is #2202 | #3023 to #3026, #3105, #2744 |
| [#3170](https://github.com/sgl-project/sglang-torchtpu/pull/3170) | The whole serving tree, for reference, not for merge | 155 + the recipe | `test_pp_chunks.py`: 1 known failure | conflicts with main |

## 2. Earlier open PRs of ours around P/D

| PR | State | What |
|---|---|---|
| [#3126](https://github.com/sgl-project/sglang-torchtpu/pull/3126) | draft | [Perf] [TPU] muse-pp-prefill: Two w2 calls for chunks of 24576 tokens or more |
| [#3116](https://github.com/sgl-project/sglang-torchtpu/pull/3116) | draft | [Perf] [TPU] muse_megakernel: Fixed expert placement for the SP + EP prefill from a table |
| [#2856](https://github.com/sgl-project/sglang-torchtpu/pull/2856) | draft, conflicts | [Diag] [TPU] KV offload to decode DRAM: verification log |
| [#2855](https://github.com/sgl-project/sglang-torchtpu/pull/2855) | draft | [Fix] [TPU] KV offload to decode DRAM: retire a declined tail push at once |
| [#2851](https://github.com/sgl-project/sglang-torchtpu/pull/2851) | draft, conflicts | [Perf] [TPU] hicache: Do not hold a prefill batch for one request's host load (SGLANG_TPU_PREFILL_DEFER_HOST_LOADS) |
| [#2817](https://github.com/sgl-project/sglang-torchtpu/pull/2817) | draft | [Fix] [TPU] hicache: keep the sliding-window slices a boundary still needs |
| [#2816](https://github.com/sgl-project/sglang-torchtpu/pull/2816) | draft | [Fix] [TPU] hicache: Copy ahead device-only SWA slices on backed-up write_back victims |
| [#2815](https://github.com/sgl-project/sglang-torchtpu/pull/2815) | draft | [Perf] [TPU] disaggregation: Preserve write_horizon when unlocking completed KV transfers |
| [#2767](https://github.com/sgl-project/sglang-torchtpu/pull/2767) | draft, conflicts | [Perf] [TPU] hicache: Issue a backup unfenced when no running forward writes its nodes |
| [#2757](https://github.com/sgl-project/sglang-torchtpu/pull/2757) | **open, not a draft**, conflicts | [KV Offloading] [TPU] hicache: Add GCS L3 KV cache backend with a native client |
| [#2716](https://github.com/sgl-project/sglang-torchtpu/pull/2716) | draft | [TPU][PD] Pipeline-prefill KV offload: push only the branches eviction takes next |
| [#2715](https://github.com/sgl-project/sglang-torchtpu/pull/2715) | draft | [TPU][PD] Pipeline-prefill KV offload: a recall reads only the pages past what the stages hold |
| [#2714](https://github.com/sgl-project/sglang-torchtpu/pull/2714) | draft | [TPU][PD] Pipeline-prefill KV offload: a stored branch is the stage's next eviction victim |
| [#2664](https://github.com/sgl-project/sglang-torchtpu/pull/2664) | draft | [Perf] [TPU] muse_megakernel: PP-stage prefill program (prefill/pp) with fused Pallas segments |
| [#2206](https://github.com/sgl-project/sglang-torchtpu/pull/2206) | draft, conflicts | [TPU][PD] KV offload to decode DRAM: warn at start when host duplicate reclaim is skipped under write_back |
| [#2202](https://github.com/sgl-project/sglang-torchtpu/pull/2202) | draft, conflicts | [TPU][PD] KV offload to decode DRAM with a pipeline-parallel prefill |
| [#2052](https://github.com/sgl-project/sglang-torchtpu/pull/2052) | **open, not a draft**, conflicts | [TPU] Push sessions below a hot shared prefix to decode DRAM |
| [#1981](https://github.com/sgl-project/sglang-torchtpu/pull/1981) | draft, conflicts | [TPU P/D] Offload prefill KV to decode DRAM and recall it DRAM to DRAM (full-attention models) |
| [#1789](https://github.com/sgl-project/sglang-torchtpu/pull/1789) | **open, not a draft**, conflicts | [TPU P/D] Decode DRAM as a KV offload extension for the prefill on a p/d pair |
| [#1698](https://github.com/sgl-project/sglang-torchtpu/pull/1698) | draft, conflicts | [PD] Start the SWA transfer window a full window before the page-aligned insert boundary (#1391) |
| [#1696](https://github.com/sgl-project/sglang-torchtpu/pull/1696) | draft, conflicts | [TPU/Raiden] Share the originating failure reason across attention TP/CP ranks |
| [#1393](https://github.com/sgl-project/sglang-torchtpu/pull/1393) | draft, conflicts | [PD][TPU] /health_generate on a decode: 503 when a threshold of its prefill peers keep failing KV transfers |
| [#1392](https://github.com/sgl-project/sglang-torchtpu/pull/1392) | **open, not a draft**, conflicts | [P1][P/D][TPU] /health_generate healthiness check mechanism for P/D disagg readiness |
| [#1390](https://github.com/sgl-project/sglang-torchtpu/pull/1390) | draft, conflicts | [PD][TPU] /health_generate judged per scheduler rank: 503 when a P/D engine holds requests that produce nothing for T seconds (Scheduler version) |
| [#1386](https://github.com/sgl-project/sglang-torchtpu/pull/1386) | draft | [PD] /health_generate on prefill: 503 once KV pushes fail with most decode peers |
| [#1343](https://github.com/sgl-project/sglang-torchtpu/pull/1343) | draft, conflicts | [Docs][K8s] Give the probe templates one endpoint per probe (issue 1276) |
| [#1342](https://github.com/sgl-project/sglang-torchtpu/pull/1342) | draft | [PD] Export the per-peer decode readiness state behind /health_generate to /metrics |
| [#1341](https://github.com/sgl-project/sglang-torchtpu/pull/1341) | draft, conflicts | [Health] Liveness from per-process loop heartbeats in /health (issue 1276) |
| [#1340](https://github.com/sgl-project/sglang-torchtpu/pull/1340) | draft, conflicts | [PD] /health_generate on decode: 503 once KV transfers fail with most prefill peers, probation to recover |
| [#1339](https://github.com/sgl-project/sglang-torchtpu/pull/1339) | draft, conflicts | [PD] Answer /health_generate only by the probe's own request (issue 1276 fix 2) |
| [#1299](https://github.com/sgl-project/sglang-torchtpu/pull/1299) | **open, not a draft**, conflicts | [TPU/PD] Decide --max-queued-requests at the decode door, before any prefill work (#1188 option 2) |
| [#1181](https://github.com/sgl-project/sglang-torchtpu/pull/1181) | **open, not a draft**, conflicts | [P2] [TPU/PD] Keep the chunked-prefill SWA continuation budget above zero (align the TPU chunk cap up; free a transfer-pending request's SWA pages beyond the window) |

## 3. Published only inside #3170 (45 commits)

They need the PP8 prefill stack, or are diagnostics.

- `ded96a5168` [tpu] PP decode-DRAM offload: a stage drops a covered offer without a vote
- `1efa73036b` [tpu] PP decode-DRAM offload: a pull whose reads never started is not timed
- `63d059e1a8` [tpu] PP decode-DRAM offload: a recall's time is estimated from the stage's recent pulls, not from its last one
- `f671554b98` [tpu] PP decode-DRAM offload: the decode keeps the prompts it served on its chips, and only there
- `abc8fe21ce` [measurement only] decode: set the raiden copy size from SGLANG_RAIDEN_DECODE_COPY_MIB without touching sglang_tpu
- `ccba159c74` [tpu] PP decode-DRAM offload: the decode frees a finished request's KV behind a pipeline prefill too
- `09d7285922` Copy-ahead tests: random traffic over the window
- `b002a5986c` Copy-ahead: a window copy holds its victim, not the victim's path
- `bc3d1422e4` Pipeline prefill: size the copy-ahead for the full order
- `35f6e6e8ab` Pipeline prefill: write_back with a copy-ahead window on every stage
- `e309465fc5` [Perf] [TPU] muse_spark: the decode behind a PP8 prefill drafts with the fused DFlash2 kernels
- `d935df1ad5` [Test] [TPU] dflash step kernels: follow the fused kernels on a bf16 draft
- `ebce20c0a2` [Perf] [TPU] dflash_megakernel: run the fused draft kernels on a bf16 draft
- `2833fe5a9d` [tpu] PP decode-DRAM offload: resume a request that leaves a stored branch before its end
- `240c24ee9b` Stage push: the lead is what the chips hold, at most half of the host pool
- `6b4983d2c0` Stage push: the lead is half of the host pool
- `609b6f560c` Stage push: a branch a request took back is a new proposal at the same length
- `db0315fc38` Stage-layout store: a window on its way to a held page is not brought twice
- `54990196d8` Decode DRAM behind a pipeline prefill: hold what the prefill dropped, not a copy of it
- `137f1df334` [Test] [TPU] decode_dram_offload: the stage offerer closes offers over the decode's real request lists
- `c38d400c1d` [Fix] [TPU] pp: the pipeline's compute estimate waits on its slowest chunk, not its last
- `f17798b325` [Fix] [TPU] decode_dram_offload: read the rooms a stage decode owns from its request lists
- `a3fcc9796e` [Fix] [TPU] decode_dram_offload: a stage's announcement names its draft window sidecar
- `48b5b224db` [Fix] [TPU] decode_dram_offload: a later stage takes an empty release consensus
- `1142272b25` [Fix] [TPU] muse_spark: size the caches behind a PP8 prefill to hold a replay's first turns
- `9d58f5006f` [Feat] [TPU] muse_spark: Add a PP8 prefill to the megakernel P/D recipe
- `d82b84a447` [Feat] [TPU] muse_spark: Capture DFlash aux hidden states in the PP prefill stages
- `6ad969169a` [Perf] [TPU] muse_spark P/D decode: draft with the fused DFlash2 step kernels at 4-token verify
- `1cfe8e1b81` [Diag] [TPU] kv free fence: count late-formed forwards only where a loop asks
- `6b020d3644` [Diag] [TPU] kv free fence: count the forwards formed after the previous one finished
- `1e7c11ef1c` [Diag] [TPU] cache wait diag: why a write_back victim was backed up synchronously
- `c012ef1865` [Diag] [TPU] P/D decode: test switch to hold a join while a running request's verify block crosses a page edge (SGLANG_TPU_PD_JOIN_AVOID_PAGE_EDGE)
- `7e10a4aaf7` [Diag] [TPU] P/D decode: test switch to process the previous result before a transferred request joins (SGLANG_TPU_PD_JOIN_NO_OVERLAP)
- `8710bd2010` [Diag] [TPU] test switch: snapshot and hold the host source of non-blocking uploads (SGLANG_TPU_H2D_KEEP=1|sync)
- `66a231a482` [Diag] [TPU] speculative: at batch changes, read the draft's outputs back before the verify step (token and candidate id range, non-finite logits, verify rows)
- `cf3632dc96` [Diag] [TPU] P/D decode: test switch to drain the device before arriving requests are seeded into a busy engine (SGLANG_TPU_PD_DRAIN_BEFORE_ADMIT)
- `218204d7d7` [Diag] [TPU] P/D decode: test switch for the arrival-time uploads of host rows (SGLANG_TPU_PD_SEED_H2D=sync|keep); read the step's device rows back at batch changes (SGLANG_SPEC_STEP_READBACK)
- `e08ef69e95` [Diag] [TPU] speculative: every rank logs each step whose requests changed
- `6d10d42c13` [Diag] [TPU] speculative: the step record also carries each row's verify candidates and draft window slots
- `7ec3011de5` [Diag] [TPU] hicache: the cache-wait line also carries the scheduler's exclusive stage clock
- `f1cdcb908b` [Diag] [TPU] speculative: SGLANG_SPEC_STEP_DIAG keeps the host-side inputs of the last steps and prints them when a step raises
- `188f41840d` [Diag] [TPU] hicache: cache-wait timers count the tokens behind each copy and load-back
- `6bf1d94743` [Diag] [TPU] hicache: cache-wait timers read their switch on first use
- `86de5fd18c` [Diag] [TPU] hicache: install the cache-wait timers after the copy-ahead hooks
- `9a6bf5cb5c` [Diag] [TPU] hicache: recompute, window-drop and cache-wait diagnostics (log-only, default off)

## 4. In our tree, but covered elsewhere: no PR needed

| Commit | What | Covered by |
|---|---|---|
| `ec3d014ba4` | [Perf] [TPU] muse_megakernel: Faster decode TP attention for 4-token verify (cheaper KV refill, SWA fixes) | merged #2748 |
| `b37ca75c95` | [Perf] [TPU] muse_megakernel: paired expert arms and depth-5 expert ring for q4 decode TP | merged #2748 |
| `2721be5c9f` | [Perf] [TPU] muse_megakernel: unpaired y blocks, fp8 QK and pipelined attention tail for q4 decode TP; exact-rows switch | merged #2748 |
| `6d8f56acf2` | [Test] [TPU] muse_megakernel: config test follows the decode plans after the 4-token attention change | merged #2748 |
| `726cd8d8e7` | [Perf] [TPU] muse_megakernel: decode megakernels (TP and EP) without Pallas bounds checks | merged #2748 |
| `74dd5702e1` | [Perf] [TPU] disaggregation: decode admits a transferred request without waiting for the forward in flight | merged #2995, #2555, #2421 |
| `c2d16048f1` | [Perf] [TPU] disaggregation: decode preallocates an arriving request without reading its page indices back | merged #2995, #2555, #2421 |
| `cdc6c546b8` | [Fix] [TPU] KV offload to decode DRAM: the decode offerer reads request lists as requests | main has the same fix |
| `e7338f8131` | [Fix] mem_cache: a static pool's window allocation passes return_host once | main has the same fix |
| `01bb8651c7` | [Perf] [TPU] speculative: SGLANG_TPU_SPEC_DEFER_RELAY_STORES, hand an unchanged block-draft batch its relay without FutureMap stores or gathers | merged #2749 |
| `e4953f1e10` | [Perf] [TPU] speculative: build the RPA verify kv lengths in select_block_step | merged #2749 |
| `30cfa22893` | [Perf] [TPU] speculative: one packed window upload and one fused row/draft-input op per block-draft step | merged #2749 |
| `0b3c3cd96d` | [Perf] [TPU] speculative: skip the per-step sampling-filter reductions on the bsearch path | merged #2749 |
| `a887d58e30` | [Perf] [TPU] speculative: SGLANG_TPU_SPEC_H2D_NONBLOCKING, step row uploads without waiting for the device | merged #2749 |
| `d1a2f56397` | [Fix] [TPU] disagg: a SEQ_ALONG_LANE window pool has no torch-side kv_cache_layout | open #2776 |
| `18d95814ea` | [Perf] [TPU] muse_megakernel: TP8 decode kernel of PR 3020 (d2be160210..00932bd284) | ports of #3020 and #3021 by their author |
| `66c08bdfca` | [Perf] [TPU] muse_megakernel: PR 3020 decode kernel up to 8801f9dbf9, the last commit that passes the numerics test | ports of #3020 and #3021 by their author |
| `f05a598cce` | [Perf] [TPU] muse_megakernel: Fixed expert placement for the SP + EP prefill from a table | our #3116 |
| `c61131c75f` | [TPU][PD] Manual live checks and README for the offload with a pipeline-parallel prefill | our #2202 |
| `fe8b69d044` | [TPU][PD] KV offload to decode DRAM for a pipeline-parallel prefill and a tensor-parallel decode | our #2202 |
| `324a6f7ab7` | [TPU][PD] Decode-side store, workers and Raiden channel for branches pushed by a pipeline prefill | our #2202 |

## 5. On the fork without a PR

| Branch | What |
|---|---|
| `muse-main-pd-pp-rt-cov-takeback` | #3170 + a fix for a push race (a branch taken back during its push was counted as held). Unit tests pass; no recall check or AgentX run yet |
| `muse-main-pd-pp-next` | The pinned tree `ded96a5168` + early close with a decode prefix (junyanxu's #3112, that part) + our draft-write fence `e77de8beb8` + the queue bypass (junyanxu's #3104) + the push-race fix. 555 unit tests pass in the files it touches; both recall checks pass (2026-12-27); early close in AgentX: +2.9% requests/s in one pair (`e-ctl27`, `e-ec27`) |
| `muse-main-pd-pp-mem` | `muse-main-pd-pp-next` + the pruning part of junyanxu's #3106 (`2759857869`): the last PP stage drops 7.70 GiB of draft weights a prefill never runs, which raises the KV pool of all stages. 16 new tests pass, the neighbouring suites fail in the same 35 places as the base; recall check passed on 2026-12-27 (`m-kvc`, `m-kvm`), the pool reads 4,105,472 tokens; AgentX under way |
| `muse-main-pd-pp-early-vote` | `muse-main-pd-pp-mem` + the early vote (`26d83f8364`, test fix `4bdc541b18`): with early close every stage reports its transfer as soon as it has ended, so all stages free the KV about 1.4 s sooner (simulated). Unit tests pass, no new failure in the 164 related test files; recall check and AgentX owed |
| `muse-main-pd-pp-chunk-fit` | `muse-main-pd-pp-early-vote` + `a2f13ab3a4`: the chunk of a long prompt is cut only for requests that memory admits (11% of the launches under load are cut for nobody today). Same test state |
| `muse-main-pd-pp-relay` | `muse-main-pd-pp-chunk-fit` + `327c418677`: a stage passes a result on as soon as it has it, not in its next step (+7.1% launches a second with the real loop on CPU). Holds all three changes; same test state. **The tree of the arms with `c` in `wave1227e.sh`** |
| `muse-main-pd-pp-bypass` | The pinned tree + the queue bypass only; the tree of the nap runs `b-ctl1..4` and `b-byp1..4`: +2.0% requests/s (four pairs) |
| `muse-main-pd-draft-q8` | Fused draft kernels at 8-token verify, up to 5 running requests; the tree of one 1P:3D cap-1 run |
| `muse-main-pd-pp-load-ahead`, `muse-main-pd-pp-cand` | Load-ahead on the PP prefill; recall check passes without exercising it, no AgentX run |
| `muse-main-pd-pp-kernel-1224` | Newer commits of #3010 on the tree; recall check passes, no speed change on 8K steps, no AgentX result logged |
| `muse-main-pd-pp-on-main-1224` | The tree merged with main `b502d91fa4` |
| `muse-main-pd-pp-formdiag` | Measurement only |
| `muse-main-*`, `musespark-pd-*`, `musesub2-*`, `verify/*` | Earlier trees and merge checks |

## 6. Only on the VM (155 commits)

Not published and no PR: rejected experiments, timing probes, and versions from older trees. Logged outcomes of the P/D experiments since 2026-12-12:

| Commits | What | Outcome |
|---|---|---|
| `ec644f948b` `638a6adfc4` `1e78067e4f` `2afa945525` | SP+EP's push and store rules on the PP prefill | -5.3% requests/s in one run; not used |
| `e817fa1bd8` `5d9c70d350` | A stored session is the next to leave the stage | level (-1.0%, one run, together with the race fix of section 5) |
| `0ba3b77281` | Copy-ahead window on the PP decode | rejected: -4% to -10% tok/s per chip in three pairs |
| `9f7ee51b9d` `cbc76940d6` | Eviction takes sessions the decode stores first | rejected: -5.8% requests/s |
| `c9be7577fb`, `713c9a8fdf` | Push places, push cadence | neutral; not adopted |
| `89e51a8a11` `e274c57227` | Coupled window and Full KV eviction | did nothing in its check (0 nodes) |
| `95795e5d2f` `9490ec2c96` `db47889e7e` | Session routing key and decision log in the mini router | used on 2P:3D runs; not in the pinned tree |

The older ones (2026-11-11 to 2026-12-12) were not reviewed one by one for anything still worth keeping.

<details><summary>All commits</summary>

| Date | Commit | What |
|---|---|---|
| 2026-12-22 | `2afa945525` | Stage offload: the store extends the prefill again |
| 2026-12-22 | `0ba3b77281` | PP decode: a copy-ahead window that holds its eviction order |
| 2026-12-22 | `1e78067e4f` | Stage push: a branch offered whole during a push that fails stays on record |
| 2026-12-22 | `638a6adfc4` | Stage push: one trigger, one request leaf and one cap for both prefills |
| 2026-12-22 | `5d9c70d350` | Stage push: next-victim is no longer listed as a follow-up |
| 2026-12-22 | `ec644f948b` | Stage offload: a returning request leaves its branch on the decode |
| 2026-12-22 | `e817fa1bd8` | Stage push: a stored session is the next to leave the stage |
| 2026-12-20 | `c9be7577fb` | [TPU] Decode-DRAM offload: a refused push frees its place while its registration drains |
| 2026-12-20 | `713c9a8fdf` | [TPU] Decode-DRAM offload: the decode acts on pushed sessions every 4 iterations, not 16 |
| 2026-12-20 | `cbc76940d6` | [Diag] [TPU] Decode-DRAM offload stock: tokens evicted from the host, by whether a decode held the path |
| 2026-12-20 | `9f7ee51b9d` | [TPU] Host pressure on a write-back prefill takes the sessions a decode stores before host copies of device KV |
| 2026-12-13 | `b2d84e0bdc` | [Diag] [TPU] KV offload to decode DRAM: count the prefix a decode holds for its own requests |
| 2026-12-13 | `236c79757a` | [Feature] [TPU] KV offload to decode DRAM: whole push after a missing prefix and tail push on a resident prefix by default |
| 2026-12-13 | `697ada06e3` | [Feature] [TPU] KV offload to decode DRAM: a stored push no longer makes the prefill's copy the next eviction victim |
| 2026-12-13 | `a30b2cebc5` | [Feature] [TPU] KV offload to decode DRAM: push a session only once it has been idle |
| 2026-12-12 | `db47889e7e` | [TPU][PD] MiniLB: script that reads the routing decision log |
| 2026-12-12 | `9490ec2c96` | [TPU][PD] MiniLB: routing decision log carries the request id, session, size and time |
| 2026-12-12 | `95795e5d2f` | [TPU][PD] MiniLB: read the routing key from the client's session headers, a sub-agent's from its root |
| 2026-12-12 | `b65bf084d6` | [Feature] [TPU] KV offload to decode DRAM: a decode can accept a tail push on a prefix it holds on its device |
| 2026-12-12 | `2baea506f3` | [Feature] [TPU] KV offload to decode DRAM: a switch to victim-mark the host tier only, and a counter of recalls of recent pushes |
| 2026-12-12 | `2e9518d9da` | [Feature] [TPU] KV offload to decode DRAM: a recall can pull only what the prefill lacks |
| 2026-12-12 | `53cafda96f` | [Feature] [TPU] KV offload to decode DRAM: push the session whole when its tail push finds the prefix missing |
| 2026-12-12 | `89e51a8a11` | [Perf] [TPU] hicache: window host eviction frees the Full KV it leaves without a boundary |
| 2026-12-12 | `e274c57227` | [Diag] [TPU] cache wait diag: window host pool victims and the dead Full KV on host |
| 2026-12-11 | `13f6715031` | [Test] [TPU] hicache: unit tests for the load-back wait diag and load-ahead |
| 2026-12-11 | `aca656b825` | [Perf] [TPU] hicache: SGLANG_TPU_HICACHE_LOAD_AHEAD, load a queued request's host prefix while the forward runs |
| 2026-12-11 | `217106630b` | decode.py: import os for SGLANG_DECODE_MAX_TRANSFER_REQS |
| 2026-12-08 | `a78afdc166` | [TPU] Muse routing histogram: hand aux on as a contiguous copy (a slice's strides recompile the draft-KV writer under fail_on_recompile) |
| 2026-12-08 | `c94380ad64` | [Test] sptp prefill bench: routing histogram through the traced split and the host-side flush, recompiles forbidden |
| 2026-12-08 | `fc062b2ca3` | local: split-cap pass loop carries the weighted sum's outputs instead of the row tiles |
| 2026-12-08 | `c6131288d7` | local: P/D state entries tolerate a window pool without kv_cache_layout (TPU SEQ_ALONG_LANE) |
| 2026-12-08 | `f56e672832` | local: split-cap pass loop, no select over the result buffer in the one-pass case |
| 2026-12-08 | `185806a391` | local: SGLANG_TPU_MUSE_EP_SPLIT_CAP=loop, half-size EP buffers with the fallback as a pass loop (one set of kernels and buffers) |
| 2026-12-08 | `a3de2b175e` | local probe: SGLANG_TPU_MUSE_EP_SPLIT_CAP=small (memory probe, half-size buffers without the fallback) |
| 2026-12-08 | `84047c03d4` | local: DFlash draft KV writer for a SEQ_ALONG_LANE pool, ported from the serving tree (ebf9a0224f) |
| 2026-12-08 | `01840628a4` | local: SGLANG_TPU_MUSE_EP_SPLIT_CAP, half-size EP receive / act / combine buffers with a two-pass fallback inside lax.cond |
| 2026-12-08 | `bf69afb4fa` | local probe: SGLANG_TPU_MUSE_EP_COND_PROBE (the EP MoE inside lax.cond, identical branches) |
| 2026-12-08 | `5da7d4c092` | [Test] sptp prefill bench: routing histogram check and a partly filled 4096-row case |
| 2026-12-08 | `eda6be5260` | [Test] sptp prefill step bench for the serving tree: upstream harness on muse_megakernel_v2 (timing and xprof only; extend batches as [0, 0, n]) |
| 2026-12-08 | `8dd0a12602` | local: JAX 0.10 shims (content of fcecc0632b) on the serving compat branch |
| 2026-12-08 | `4927d771e6` | local bench: device memory counters around the first step (MUSE_BENCH_MEM=1) |
| 2026-12-08 | `aeac5f5113` | local bench: MUSE_BENCH_EP_PLACE=snake moves the expert weights with the placement (exact form of the probe) |
| 2026-12-08 | `6ba506df4c` | local bench: digest only unless MUSE_BENCH_DUMP_NPY=1 |
| 2026-12-08 | `fcecc0632b` | local: JAX 0.10 shims from the PP kernel tree (pallas_export tpu_info fallback, batched_rpa ref memory space) |
| 2026-12-08 | `72eff927fc` | local probe: SGLANG_TPU_MUSE_EP_PLACE_PROBE=snake (timing only, popularity-aware expert placement) |
| 2026-12-08 | `cc399ab7b6` | local bench: per-rank xprof summary printed in the log (MUSE_BENCH_PROFILE_RANKS=all), flag print |
| 2026-12-08 | `fc8f4758cc` | local: serving compat probes for the PR base on the muse-disagg image (CUDA stream guard, linear parallel_group, TPU NVFP4 runner backend, registry override, JAX 0.10 aliases) |
| 2026-12-08 | `294e7e5182` | local probe: fp8 P conversions (f32 cast, integer code) for the timing-only PFP8 probe |
| 2026-12-08 | `26c388a650` | local probes: qkvg tile rows (SGLANG_TPU_MUSE_XAG_SEG) and timing-only no-gather (SGLANG_TPU_MUSE_XAG_PROBE_NOAG) |
| 2026-12-08 | `6a9ee29fff` | local probe: SGLANG_TPU_RPA_ABLATE (timing only: qk, exp, pv8, empty) on global unmasked tiles |
| 2026-12-08 | `1673dbe342` | local probe: SGLANG_TPU_RPA_PV_SWAP (P as the PV matmul's first operand on global full tiles) |
| 2026-12-08 | `c39d23abe1` | local probe: SGLANG_TPU_RPA_PROBE_STD (timing only, standard-orientation global tile) |
| 2026-12-08 | `600ace98ad` | local probes: SGLANG_TPU_RPA_BKV; barrier after the dump |
| 2026-12-08 | `a750369600` | local bench: dump the hidden output after the timed steps |
| 2026-12-08 | `387df8d290` | local bench: release the dumped outputs before timing |
| 2026-12-08 | `e79ba30eba` | local probe: SGLANG_TPU_RPA_KC on global layers only |
| 2026-12-08 | `cb99aeeae2` | local probes: SGLANG_TPU_RPA_ONES_ROWS, SGLANG_TPU_RPA_BQC, block-size print |
| 2026-12-08 | `f49562e98f` | local bench: first-step hidden dump (MUSE_BENCH_DUMP_DIR); RPA probes SGLANG_TPU_RPA_KC and timing-only SGLANG_TPU_RPA_PROBE_PFP8 |
| 2026-12-08 | `2e2bfde3fb` | local test: 2,048-row numerics cases for the SP + EP program |
| 2026-12-08 | `1ba231e68d` | local: SGLANG_TPU_MUSE_SP_SIDE_EFFECTS=0 for runtimes that reject unsharded side-effect custom calls in shard_map |
| 2026-12-08 | `0bfe10f251` | [Debug] Prefill scheduler: sub-spans inside eviction, write-back and reload gates (previous backup wait, pending reload commits, gather, write-back wait, reload slot and forward gate) |
| 2026-12-07 | `7bfb6e4ad2` | [Debug] Prefill scheduler: iteration sub-spans for batch formation (hicache events, bootstrap, chunk, prefix match, admission, load-back, batch build, result sync) |
| 2026-12-07 | `f9bedccfe7` | local: MUSE_PD_PIP launcher hook (packages for this engine's pod) |
| 2026-12-07 | `cd89f603f4` | local: MUSE_PD_PREFILL_MK P/D switch (TP8 megakernel prefill engine, spep or sptp, for a submission-tree TP8 decode) and MUSE_PD_*_JSON hooks |
| 2026-12-07 | `e31a836e92` | local bench: prefill timing cases at 172K/580K and 8192 rows, old-JAX aliases, MUSE_PP_ROUTE_SKEW router-bias knob |
| 2026-12-07 | `1c2a675905` | [Debug] Prefill batch trace: copy to the output mount on a thread of its own, not on the scheduler thread |
| 2026-12-07 | `0b4634bc3d` | [Debug] Pipeline prefill: log the scheduler thread's stack when a loop section lasts 1 s (PPTICK-STALL) |
| 2026-12-07 | `b149d0f90c` | [TPU][PD] First-stage bootstrap: a sender that failed on a later stage is admitted and left to the transfer vote (no raise) |
| 2026-12-07 | `210f4cfe15` | [Debug] Pipeline prefill: per-rank host section timing of each loop iteration (SGLANG_PP_TICK_SECTIONS) |
| 2026-12-07 | `f47b3532a0` | [TPU] prefill/pp v2: window blocks 128:512 (winblk) and batched RPA's guard_new_kv (guardkv); q compute chunk override and block print for probes |
| 2026-12-07 | `ed3d8d3bcc` | [TPU] PP stage program serving: accept f32 / bf16 group-16 expert scales as well as bf16 pairs |
| 2026-12-07 | `a04292d643` | [TPU] PP stage program serving: fp8 expert layers (first and last model layer); bench option for fp8 expert kinds |
| 2026-12-07 | `0e973d892a` | [TPU] PP stage program in the PP8 serving prefill behind SGLANG_TPU_MUSE_PP_STAGE_PROGRAM (experimental): load-time block-256 expert requant, e4m3 dense copies, stage hook |
| 2026-12-07 | `ec97c0ec2e` | [TPU] prefill/pp: scale3d element (3-D expert block scales, same arithmetic), v2 alias, router-bias skew knob; sptp bench cases at the PP bench's contexts and old-JAX aliases |
| 2026-12-07 | `2f21f969df` | [TPU] sglang_tpu/ppstage: vendor the PP-stage prefill program v1 and its kernels from upstream main (not wired into serving) |
| 2026-12-07 | `ae4496f089` | [Debug] gmm_v2: timing probe folding block scales into the weight chunk before one full-K dot (SGLANG_TPU_GMM_WSCALE_PROBE; changes numerics) |
| 2026-12-07 | `27185efd79` | [TPU] gmm_v2: opt-in f32 block partials on the row-scaled path (SGLANG_TPU_GMM_F32_PARTIALS) |
| 2026-12-07 | `2eb81f3fed` | [TPU] gmm_v2: opt-in e4m3 cast of fp4 weight codes before the block dot on the row-scaled path (SGLANG_TPU_GMM_RHS_E4M3_CODES) |
| 2026-12-07 | `230ecbf978` | [Debug] gmm_v2: timing-only ablations of the row-scaled path (SGLANG_TPU_GMM_ABLATE, unset: unchanged) |
| 2026-12-07 | `e5f5415e7a` | [TPU] prefill/pp MoE: scale3d variant (3-D expert block scales) and a router-bias skew knob in the stage bench |
| 2026-12-07 | `e6977f7495` | [TPU] muse_megakernel prefill/pp v1: merge the fused qkvg, post-attention, pool and expert-combine segments behind build_forward(fused=...) |
| 2026-12-07 | `dc751d3719` | [TPU] prefill/pp MoE: tuned expert tiles option; drop the pre-quantized-words and u32-gather variants (measured slower); few-ulp A/B control |
| 2026-12-07 | `d9f9f03cbf` | [TPU] muse_megakernel prefill/pp: MUSE_PP_PA_GROUP knob; xprof segment split script |
| 2026-12-07 | `cb92eef67f` | [TPU] bench_muse_pp_stage --check: upstream tolerances per layer, composition against chained one-layer programs, reference sensitivity; --ab environment syntax |
| 2026-12-07 | `229af0a67f` | [TPU] muse_megakernel prefill/pp qkvg: 2048-column blocks, kv written as e4m3; bench --ab on a second op, --front check against an f64 CPU reference, perturbation control |
| 2026-12-07 | `4db38f5263` | [Debug] RPA ablations qkhalf, pvfp8 |
| 2026-12-07 | `1df188e7f6` | [TPU] muse_megakernel prefill/pp: post-attention segment as Pallas kernels (o gate, o proj + residual + router, pool), selectable; A/B taps in the stage bench |
| 2026-12-07 | `a8af4a8fec` | [TPU] muse_megakernel prefill/pp: fused attention front end (pp/qkvg.py: norm+quant and streamed-weight qkvg dot kernels, q in the RPA layout), bench --variant and --ab |
| 2026-12-07 | `9ae2bc6288` | [Debug] RPA ablation plive |
| 2026-12-07 | `52e3af2c1d` | [TPU] prefill/pp MoE: post-combine Pallas pass and pre-quantized e4m3 rows into the first expert matmul (opt-in), bench A/B |
| 2026-12-07 | `aecd61156f` | [Debug] RPA ablations castsum, nomask, vt1, nostore, pvk96/pvk384 |
| 2026-12-07 | `346239f817` | [TPU] bench_muse_pp_stage: --check against a CPU reference (pp_stage_ref.py) and compare_variants / --ab |
| 2026-12-07 | `31a7bf5a0a` | [Debug] Pipeline prefill: per-tick log and a measurement-only tick delay (SGLANG_PP_TICK_LOG, SGLANG_PP_TICK_DELAY_MS) |
| 2026-12-07 | `3a93e78943` | [Debug] RPA ablation qkhd16 |
| 2026-12-07 | `a8e04d8bcf` | bench_muse_prefill_rpa: output checksum per rank |
| 2026-12-07 | `be2136e1db` | [TPU] muse_megakernel prefill/pp: serving attention option set by default (transposed_tri is 2.5x slower at tp 1) |
| 2026-12-07 | `0aeacb826f` | [Debug] gmm_v2 ablation k<N> |
| 2026-12-07 | `95fb0541c1` | [TPU] muse_megakernel: PP-stage prefill program v0 (prefill/pp) and its stage microbench |
| 2026-12-07 | `0da78a2d83` | [Debug] gmm_v2 ablations: k256, stream on signed words |
| 2026-12-07 | `083b320887` | [Debug] Timing-only ablations of the prefill gmm_v2 tile and of the batched RPA step's DMAs and QK |
| 2026-12-07 | `aa416fa8bf` | [TPU][PD] Pipeline prefill: admit requests on the first stage's bootstrap vote (SGLANG_PP_PD_FIRST_STAGE_BOOTSTRAP) |
| 2026-12-07 | `0648de63ae` | [Debug] Log per-rank bootstrap vote and consensus latency of pipeline prefill requests |
| 2026-12-03 | `9e51beea02` | local: Muse Spark AgentX P/D prefill config (PP8, write-back) overlaid on main |
| 2026-11-24 | `e5aa49bfa2` | local: MUSE_PD_PREFILL_TP8 ships the draft KV (sal draft) instead of hidden rows |
| 2026-11-24 | `599809e9a8` | local: MUSE_PD_PREFILL_TP8 runs the P/D prefill at TP8 with the megakernel on |
| 2026-11-19 | `b936988c10` | [TPU][PD] KV offload to decode DRAM: no request fails because the decode's own prefixes yield |
| 2026-11-19 | `12a73c2d32` | [Router] MiniLB: one prefill and one decode per session, and the session header reaches the engines |
| 2026-11-19 | `8ed0a66b82` | [TPU][PD] README: the pipeline offload fixes as they run on the Muse Spark pairing |
| 2026-11-19 | `389ceec159` | [TPU][PD] Muse Spark AgentX recipe: local overrides of the decode host tier and the prefill write policy |
| 2026-11-18 | `727134abe5` | [TPU][PD] KV offload to decode DRAM: the decode's own prefixes yield to pushed branches in host RAM |
| 2026-11-18 | `e6e2145531` | [TPU][PD] KV offload to decode DRAM: the decode keeps the prefixes of its own requests |
| 2026-11-18 | `63a0652d3f` | [TPU][PD] Pipeline stages: the same push policy as the tensor-parallel pusher |
| 2026-11-18 | `9c60981d3b` | [TPU][PD] KV offload to decode DRAM: push and demote only when the host pool is about to lose a sole copy |
| 2026-11-17 | `bd02a9f1b6` | [TPU] Back ancestors up for a push only when they are the short part of the path |
| 2026-11-17 | `3a995d50da` | [TPU] Hold the push candidate while host room is made for its ancestors |
| 2026-11-16 | `99118811e0` | [TPU][PD] Live check: filler sessions between the first and the second turns |
| 2026-11-16 | `04e89a103b` | [TPU][PD] README: KV offload to decode DRAM with a pipeline-parallel prefill |
| 2026-11-16 | `d4bd5553aa` | [TPU][PD] Manual live checks for the stage offload |
| 2026-11-16 | `1f6d7c2905` | [TPU][PD] Opt-in: move the draft sidecar pools with a pipeline prefill's pushed branches |
| 2026-11-16 | `bcbaa8e6d1` | [TPU][PD] Optional byte check: a recalled page must hold the bytes the stage pushed |
| 2026-11-16 | `6d39767c6f` | [TPU][PD] Wire the KV offload to decode DRAM for a pipeline prefill and a tensor-parallel decode |
| 2026-11-16 | `f8f7b08fd1` | [TPU][PD] Prefill stage operations and workers for the offload under pipeline parallelism |
| 2026-11-16 | `1ca7692045` | [TPU][PD] Raiden channel and host pools for branches pushed stage by stage |
| 2026-11-16 | `35266ec920` | [TPU][PD] Decode workers for branches pushed by a pipeline prefill |
| 2026-11-16 | `06d6fa0637` | [TPU][PD] Stage-layout store and stage agreement for the KV offload to decode DRAM under a pipeline prefill |
| 2026-11-16 | `62d7dcb2fc` | [TPU][PD] Live check: per-turn resume details, answer digests and speculative counters; README: draft opt-in status |
| 2026-11-16 | `7361bf8674` | [TPU][PD] README: the draft opt-in and the byte check |
| 2026-11-16 | `f3a5199a6c` | [TPU][PD] Stage landing: wait for a push's parts by the clock, not by agreement rounds |
| 2026-11-16 | `0700cf5719` | [TPU][PD] Byte check: a manager that cannot hand out block bytes is skipped, not fatal |
| 2026-11-16 | `c3d1609a7d` | [TPU][PD] Optional byte check: a recalled page must hold bytes the stage pushed |
| 2026-11-16 | `79ffce39ba` | [TPU][PD] Stage recall: count why a recall was given up; live check: compare at the same resume boundary only |
| 2026-11-16 | `d4bc52c7a3` | [TPU][PD] Live check: a passkey counts against the warm-cache answer where there is one |
| 2026-11-16 | `f35776b751` | [TPU][PD] Stage store: size windows by whole branches; live check: compare with a warm-cache reference |
| 2026-11-16 | `b2244a8a9d` | [TPU][PD] Refuse speculative decoding in the pipeline pairing too |
| 2026-11-16 | `625e1e50b8` | [TPU][PD] Stage push: the decode's answer decides when a registration went unread |
| 2026-11-16 | `f1b148d3c3` | [TPU][PD] Live check: a burst answer counts only against the same burst from an empty cache |
| 2026-11-16 | `6c90363676` | [TPU][PD] Live check: several bursts and one from an empty cache |
| 2026-11-16 | `c594adbdbb` | [TPU][PD] Stage pools: build without dynamic host staging, or every host read is refused |
| 2026-11-16 | `cab47428d5` | [TPU][PD] Stage counters: no periodic line while nothing was counted |
| 2026-11-16 | `460e2a4248` | [TPU][PD] Stage prefill: read the bootstrap queue when asked, it does not exist yet at attach |
| 2026-11-16 | `accc5c2116` | [TPU][PD] Pair tests: a request that leaves during its recall, a prefix every stage still holds |
| 2026-11-16 | `6a34fc0353` | [TPU][PD] Host pool control ports: one deterministic pair per pipeline stage on a host |
| 2026-11-16 | `0d9563acd7` | [TPU][PD] Drop the vote ledger: the stages vote through the bootstrap lists |
| 2026-11-16 | `6bfe979188` | [TPU][PD] Live check: the second turn continues the first, as a hybrid model's recall needs |
| 2026-11-16 | `e87ec75a6f` | [TPU][PD] Live check of the stage offload through the router: push, recall, passkey integrity |
| 2026-11-16 | `7114bb8242` | [TPU][PD] Pair test: a hybrid branch is pushed and recalled stage by stage with its window |
| 2026-11-16 | `1effe7082f` | [TPU][PD] Pair test of a pipeline prefill against a tensor-parallel decode; accept a draft in that pairing |
| 2026-11-16 | `ed8a902311` | tests: drop three cases that assumed a prefix match refreshes the host LRU order |
| 2026-11-16 | `f5e3a98c4c` | [TPU][PD] Stage ops: resolve unusable offers at once, hash only the coldest leaf |
| 2026-11-16 | `d7eaf6d1e6` | [TPU][PD] Stage agreement and prefill decision cores for the offload under pipeline parallelism |
| 2026-11-16 | `e94fb73775` | [TPU][PD] KV offload to decode DRAM: leave a stored push in its LRU place (experimental, not validated as a gain) |
| 2026-11-16 | `f75834f375` | [TPU][PD] Raiden channel and pools for branches pushed by a pipeline prefill |
| 2026-11-16 | `4745864d2d` | [TPU][PD] Stage-layout store for the KV offload to decode DRAM under a pipeline prefill |
| 2026-11-16 | `d4c6764a42` | [TPU][PD] Cross-stage votes for the KV offload to decode DRAM under pipeline parallelism |
| 2026-11-11 | `83198bc912` | [TPU] Hash recalled pages only when the tree keeps page hashes |

</details>

## 7. Uncommitted edits on the VM

Four old worktrees of the KV offload (issue 2107 and #2052, November): `sglang-2086-2052` (+30/-3), `sglang-2107t` (+64/-87), `sglang-2107v` (+2/-1), `sglang-2107w` (+67/-1). Not used by any Muse Spark run.

## 8. Outside the sglang repo

The cdk job recipe and the launch scripts: see [`recipe/README.md`](recipe/README.md).
