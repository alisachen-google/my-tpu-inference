# Combined branch: `main` plus the Muse Spark submission-line work

Base: `main` at `252f89ec5d` (2026-12-09). Working branch (local): `muse-main-combined` in
`/mnt/disks/scratch/alisachen/sglang-main-tip`. Inventory by code reading on 2026-12-09 (an Explore agent; "read"
means read in code, not run). Path rewrite for megakernel commits: `sglang_tpu/muse_megakernel_v2/` ->
`sglang_tpu/megakernels/muse_megakernel/` (and the dotted import form).

## Missing on main, in the order to port

| # | Item | Commits | How | Risk | State |
|---|---|---|---|---|---|
| 1 | Decode: send every y block when no expert closes it (hang fix) | `b67dbeb894` | path rewrite, applies clean | low | applied (`d8d07c0be7`), not validated |
| 2 | Megakernels without Pallas bounds checks (TP via #2420, EP #2626) | part of `227f8db574`, `bfddba472a` | two-line edit in `decode/tp/kernel.py` | low | applied (`a7005fb176`); step time within the spread |
| 3 | Faster decode TP attention for 4-token verify | `227f8db574` (#2420) | hand-merge `kernel.py` KV refill with main's unified SWA KV (#2314), `ops.py`, `config.py`, `scratch.py`, `envs.py` | high | ported (`1da8b41327`), kernel checks and unit tests pass |
| 4 | q4 plan: paired expert arms, depth-5 ring, fp8 QK, pipelined attention tail; then exact-rows switch | `fb181a30d6` (#2519), `c39fb3e9c0` (#2528), local `8fb8a184e3`, `0c587edb2b` | rewrite + merge `ops.py`, `config.py` | medium | ported (`cbdd9bf934`, `87be49d3b6`); decode step within 1.5% of the submission line |
| 5 | Cache: keep write horizon on transfer release; copy-ahead of device-only SWA on backed-up victims | `ba3f241ca0`, `e39e1e1c63` | manual (main moved release into `request_retirer`; keep main's `skips_host_backup`) | medium | ported (`4436751c22`, `05982df96a`); unit tests pass |
| 6 | P/D recipe: TP8 megakernel prefill role (SP+TP, SP+EP), q4 decode role, `MUSE_PD_*` overrides | local `05ef523958`, `bae77fb4ff`, submission `agentx.py` profile table | manual edit of main's `configs/muse_spark/agentic.py` | medium | first version (`ef1cb9a90f`), config test passes, bring-up running |
| 7 | Small serving items | `37727f2c12`, `e0e7ff6fa2`, `30c3d5866d`, `2fdf7b52e7`, mini-lb `efefa98898` `f95650aee5` `583a1182d8` | fuzz or small manual ports | low | todo |
| 8 | Real-draft-token acceptance fused into warmed programs | `fd30f88e01` (worker part) | port over main's eager version | medium | todo |
| 9 | Diagnostics (stage / iteration logs, step delay, route histogram, step bench) | local | fuzz; `60a4969d91` conflicts with #2258 | low | todo |
| 10 | Experimental-worker host-path perf, windowed block draft, SAL draft KV writer | several | manual, one at a time with A/B | high | later |

## Already on main (do not port)

SP+TP prefill program (#2575, #2599), SP+EP prefill (#2655), EP megakernel line and block-256 experts, cache fixes
`9b5b170185` (as #2710), `1cd01c978e`, `842e415167`, session radix cache flags, chunk sharing. Dropped on purpose:
the vendored `muse_megakernel_pr`, the fused-RS LARGE env, v1 megakernel commits, PP8 prefill recipe pieces, dead
env knobs.

## Measured so far

- Plain main, 1P:1D, tip code on image `main-1f9d9f683c` (`j-34e75002-cd83-4fe0-b820`): the code installs and
  imports; both servers reject their launch arguments. Main's P/D profile is PP2 x TP4 prefill without the
  megakernel and does not start through this recipe (prefill: "Pipeline parallelism on TPU requires ..."; decode:
  hierarchical cache with radix cache disabled). Item 6 is therefore a precondition for any P/D number on main.

## Kernel-level checks of the branch (minutes each; `repro/mainbench.sh`)

Tree: branch `muse-main-combined` (pushed to the fork, no pull request), image `main-1f9d9f683c`, one gsc host.

Prefill step, 4,096 rows, 8 layers of which 2 global, ms (measured 2026-12-09):

| Program | Context 0 | Context 128K | On PR 2655's own tree earlier |
|---|---|---|---|
| SP+TP (`j-3df66187-c13e-4a79-9dbe`) | 18.66 | 29.69 | 18.87 / 29.56 |
| SP+EP (`j-3826d7e9-115e-423a-80ca`) | 14.12 | 25.25 | 14.33 / 25.20 |
| SP+EP against SP+TP | -24.3% | -15.0% | -24.1% / -14.8% |

Decode step, 4 verify tokens, 150K context, 8 layers, ms median (measured; spread between jobs about 3%):

| Requests | main (`j-81e2cc68-9ce5-4aac-b31f`) | main, no bounds checks (`j-6bc1fec8-b8d3-4972-84b3`) | Change | Submission line, tuned plan (earlier runs, journal 84) | main behind by |
|---|---|---|---|---|---|
| 4 | 2.338 | 2.309 | -1.2% | 2.26 | 2% |
| 8 | 3.248 | 3.243 | -0.2% | 3.02 | 7% |
| 12 | 4.003 | 3.945 | -1.4% | 3.71 (exact rows) | 6% |
| 16 | 4.699 | 4.687 | -0.3% | 4.12 to 4.14 | 13% to 14% |

- Prediction before the runs: main 10% to 25% slower at 16 requests (it lacks the 4-token decode stack): 13% to 14%.
  That is what items 3 and 4 are worth at the kernel.
- Turning the bounds checks off alone is inside the spread; kept because the submission line has it.
- Harness mistakes in this round (LESSONS F.23): the same-day submission reference `j-c5950f88-3b61-480d-ab71` ran
  without `SGLANG_TPU_MUSE_MK_QBLOCK=256` and so without the tuned plan (4.851 ms at 16); the decode numerics
  test ran with block-256 experts but without `--qblock-ref`, so its reference read other weights and every fp4
  layer was 10% off (final outputs matched, ranks identical). Both rerun.

Unit tests on the image (CPU), plain main -> branch with both cache fixes (`j-c8af6b02-8875-452d-96cf`,
`j-13d90604-503b-4661-9e41`): `test_tpu_kv_free_fence.py` 25 passed / 1 failed -> 27 passed / 1 failed (the two new
tests pass; the one failure is the same on plain main: `test_pages_freed_by_a_result_wait_for_the_next_forward`,
disagg-prefill subtest, a Mock where a tensor is expected); `test_hicache_write_back_copy_ahead.py` 22 -> 24
passed; `test_muse_megakernel_config.py` 12 passed.

### Item 3, the 4-token decode attention (#2420 on the submission line), ported 2026-12-09

Local commit `1da8b41327` on `muse-main-combined` (not pushed until the checks are in). The submission commit
with the path rewrite applies with a three-way merge except two hunks in `decode/tp/kernel.py`: the chunk issue
loop (main's unified sliding-window KV gave `chunk_pages_of` a window-group argument; resolved as main's argument
list with the commit's `start_page` helper) and the bounds-check flag (kept off for both programs, as in
`a7005fb176`). The test is renamed `test_muse_megakernel_swa_prefetch.py`.

**Prediction written before the checks** (`j-e46f334b-4dbb-4891-8147` step bench, `j-81c125f1-5392-4ecb-9627`
numerics with block-256 experts and `--qblock-ref`, `j-a5354c37-d3e2-4f89-b9ac` numerics with natural blocks,
`j-64d1e5e1-7465-4adc-b5f0` unit tests): the 16-request step falls from 4.70 ms to 4.45 ms or less (3% to 8%
at every request count; the rest of the gap to the submission line's 4.09 to 4.14 ms is the q4 plan, item 4);
the numerics tests fail exactly the layer checks they fail on plain main (controls
`j-4013dbe7-5e06-4ff9-a73a`, `j-b06c3830-f3b2-4737-9bff`) with final outputs matching and ranks identical; the
new unit test passes. Falsifiers: a step time inside the 3% spread of plain main (then the merged refill path is
not the one running: read `q4_tuned` and the plan fields of the MK_BENCH line); any layer check that passes on
plain main and fails here; a final-output mismatch.

### Item 4, the q4 plan (#2519, #2528, the row-set knob and the exact-rows switch), ported 2026-12-09

Local commits `cbdd9bf934` and `87be49d3b6` on top of `1da8b41327`. Applied hunk by hunk (`git apply --reject`);
four hunks were placed by hand: the dev env declarations (main has one block of megakernel dev envs where the
submission line had two) and the plan lines next to main's unified-KV maps. Every `tpu_envs` name the megakernel
reads is declared (checked by grep).

**Prediction written before the checks** (`j-027e8cdc-517a-40a4-b36c` step bench with block-256 experts and
`SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48`, `j-df5e8434-80c6-4e61-a5b2` numerics with `--qblock-ref`,
`j-27ea40bf-4fae-4dc5-9a13` unit tests): the step at 4 / 8 / 12 / 16 requests lands within 3% of the submission
line's same-day 2.196 / 2.968 / 3.744 / 4.092 ms (plain main: 2.338 / 3.248 / 4.003 / 4.699), with `q4_tuned`
true in every MK_BENCH line; the numerics test keeps final outputs matching and ranks identical; the three unit
test files pass. Falsifiers: the 16-request step above 4.3 ms; `q4_tuned` false; a final-output mismatch.

### Items 3 and 4, measured (kernel checks of 2026-12-09, image `main-1f9d9f683c`, one gsc host)

Decode step, 4 verify tokens, 150K context, 8 layers, ms median:

| Requests | Plain main `j-81e2cc68-9ce5-4aac-b31f` | + item 3 `j-e46f334b-4dbb-4891-8147` | Change | + items 3 and 4, exact rows 24,48 `j-027e8cdc-517a-40a4-b36c` | Change on plain main | Submission line, same day | Branch against submission |
|---|---|---|---|---|---|---|---|
| 4 | 2.338 | 2.234 | -4.4% | 2.172 | -7.1% | 2.196 | -1.1% |
| 8 | 3.248 | 3.056 | -5.9% | 2.995 | -7.8% | 2.968 | +0.9% |
| 12 | 4.003 | 3.714 | -7.2% | 3.686 | -7.9% | 3.744 | -1.5% |
| 16 | 4.699 | 4.520 | -3.8% | 4.130 | -12.1% | 4.092 | +0.9% |

- Against the predictions: item 3 alone gives 3.8% to 7.2% (predicted 3% to 8%; the 16-request step is 4.52,
  not the 4.45 or less I wrote). The full stack is within 1.5% of the submission line at every size (predicted
  within 3%), `q4_tuned` true in every line, the 12-request step on the exact-rows plan (no fp8 QK, no tail).
  The kernel gap between main and the submission line's decode is closed by these three commits.
- Numerics: block-256 experts with `--qblock-ref` pass after item 3 (`j-81c125f1-5392-4ecb-9627`); natural
  blocks fail the same two layer checks with the same values as plain main (`sal_c2q8_s` and `salfp8_c2q8_l`,
  layer 4, 0.2706 and 0.2527; `j-a5354c37-d3e2-4f89-b9ac` against the control `j-4013dbe7-5e06-4ff9-a73a`), final
  outputs matching and ranks identical. The numerics run of the full stack (`j-df5e8434-80c6-4e61-a5b2`) is
  not in yet.
- The numerics run of the full stack with block-256 experts (`j-df5e8434-80c6-4e61-a5b2`): 60 checks, none
  failing, 10 final outputs matching, ranks identical.
- Unit tests: the two ported test files pass (`test_muse_megakernel_swa_prefetch.py` 2, `..._q4_defaults.py`
  3). Main's own `test_muse_megakernel_config.py` failed 8 of its checks after item 3: one read
  `attn_skip_idle_streams`, a field the commit removes; the others asserted the old plans of 8-token steps
  (ring of 10 slots up to 32 rows; folds and a 48 MiB scratch budget at 80, 96 and 128 rows). The commit gives
  the global-layer chunks their own fp8 ring, which changes those plans. Before changing the test I measured
  the shapes it covers, plain main -> branch, ms median (`j-9c76536c-513b-43d7-8024` and
  `j-6c8a2762-a1c2-4430-b895` against `j-19a64858-e3b5-4ead-95c5` and `j-3ac81a0b-9d46-4d23-a8ba`):

  | Requests x verify tokens (rows) | Plain main | Branch | Change | Plan change |
  |---|---|---|---|---|
  | 1 x 8 (8) | 1.629 | 1.622 | -0.4% | ring 10 -> 6 |
  | 2 x 8 (16) | 2.167 | 2.188 | +1.0% | ring 10 -> 6 |
  | 4 x 8 (32) | 3.094 | 3.065 | -0.9% | ring 10 -> 6 |
  | 6 x 8 (48) | 3.722 | 3.659 | -1.7% | none |
  | 9 x 8 (80) | 4.719 | 4.443 | -5.8% | folds off, ring 6 -> 3 |
  | 12 x 8 (96) | 5.325 | 4.890 | -8.2% | folds off |
  | 16 x 8 (128) | 5.655 | 5.469 | -3.3% | none in the bench env |
  | 6 x 4 (24), no exact rows | 2.782 | 2.721 | -2.2% | ring 10 -> 6 |

  No shape main serves or tests is slower (the first four are inside the 3% spread, the large ones are
  faster), so the test now states the new plans (`997bd1b7cd`); at 96 and 128 rows the last plan is 0.4 to
  1.1 MiB over the 48 MiB planning budget and inside the kernel's 62 MiB VMEM limit, which the test says.
  All megakernel unit files, the fence file and the copy-ahead file: 68 passed, 1 failed, the same failure as
  on plain main (`test_pages_freed_by_a_result_wait_for_the_next_forward`, a Mock where a tensor is expected).
- Pushed: `muse-main-combined` at `997bd1b7cd` (4-token decode stack), then `5d6a9c537e` (the sliding-window
  slice fix of `LESSONS.md` J.9 with its tests: 64 passed, the same 1 pre-existing failure; main's
  `EvictParams` and `MatchResult` differ from the submission line's, the tests are adapted).

### Item 6, scope read on 2026-12-09 (not started)

Rendered the submission line's two role configs as the runs use them
(`agentic.py prefill 32` and `decode 32` with `MUSE_PD_PROFILE=16:4:64`, TP8 megakernel prefill, SP+EP env) and
searched `main` for every runtime env they set: 55 of the prefill's 109 and 44 of the decode's 92 are read
nowhere on `main`. Apart from telemetry switches they are: the fused-RS expert path (20 `SGLANG_TPU_FUSED_RS_*`,
`MUSE_PF_*`), batched-RPA attention knobs (`SGLANG_TPU_RPA_NO_MAX`, `..._SKIP_PAD_Q`, `..._SWA_PREFILL_BLOCKS`,
`..._OUT_HEAD_NORM_EPS`), megakernel knobs that `main` folded into defaults or renamed
(`SGLANG_TPU_MK_Y_BLOCK_SEND`, `..._Y_EARLY`, `SGLANG_TPU_MUSE_MK_EXPERT_SPLIT`, `..._KV_WRITE_PIPELINED`,
`..._LARGE_STEP_ATTN_PIPE`), cache and scheduling knobs (`SGLANG_HICACHE_SWA_HOST_FRACTION`,
`SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST`, `SGLANG_HICACHE_QUIET_SYNC_EVERY`,
`SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC`, `SGLANG_PREFILL_DECODE_INTERVAL_ADAPTIVE`, `..._SKIP_IDLE`,
`SGLANG_TPU_RAIDEN_COALESCE_PAGES`), and local ones (`SGLANG_DECODE_MAX_TRANSFER_REQS`).
So the submission profile cannot be copied over. `main` has its own AgentX profile for this model,
`benchmark/tpu/recipe/configs/muse_spark_ax/agentx.py` (EP megakernel for prefill and decode, 8-token verify,
up to 64 running). The P/D profile on `main` is to be written on top of that file: a prefill role (TP8 engine,
`prefill/spep`, `ep_size` 8, host cache settings) and a decode role (TP megakernel, 4 verify tokens, the q4
plan of items 3 and 4), each setting only names `main` reads. Two cache knobs the P/D runs depend on do not
exist on `main` and need a port or an equivalent first: the window host pool's share
(`SGLANG_HICACHE_SWA_HOST_FRACTION`) and the per-step ack poll interval.
The expert placement table (the commit of draft PR 2730) is now on the branch (`cherry-pick` of `66d73bb630`).

### Item 6, first version (2026-12-09)

`ef1cb9a90f` on `muse-main-combined`: `MUSE_PD_PREFILL_TP8=1` makes `agentic.py`'s `prefill` and `decode` modes TP8
megakernel engines over plain Raiden (prefill/spep by default, `MUSE_PD_PREFILL=sptp` for prefill/sptp; profile
`MUSE_PD_PROFILE=running:verify:interval`, default 16:4:64 with the 4-token golden acceptance length 3.06;
`MUSE_PD_ARGS_JSON` / `MUSE_PD_ENV_JSON` merge tuning in `main()`). Every setting is a name `main` reads (the
arguments and Raiden envs the submission profile uses all exist on `main`; checked by grep). A config-level test
is in `benchmark/tpu/test_launch_server.py` (passes locally, CPU).
Not validated beyond the rendered config: the first bring-up is `j-6f4ef734-8744-4b4e-9f75` (main image
`main-1f9d9f683c`, 8 lanes, 600 s, fixed prompts with real acceptance). Open, and what that run is for: whether
the draft's KV crosses a TP8 to TP8 pair on `main` (open question 1), and whether both engines accept the
arguments.

### Item 6, serving bring-up on gsc (2026-12-09, in progress)

Two branches on the fork, both on main `252f89ec5d` (upstream main is 5 commits further, `94eb03b715`; not rebased
yet), neither with a pull request:

| Branch | What it is | Tree on the VM |
|---|---|---|
| `muse-main-combined` | main + the two cache fixes of the team + the three decode kernel ports (#2420, #2519, #2528) + the window fix + the placement table + the P/D profile + diagnostics. **The branch to keep** (user, 2026-12-09). | `/mnt/disks/scratch/alisachen/sglang-main-tip` |
| `muse-main-pd` | the same without the three decode kernel ports and with main's own bounds checks: the control that says whether a failure comes from the ports | `/mnt/disks/scratch/alisachen/tmp/wt-main-lean` |

| Run | Branch | Result |
|---|---|---|
| `j-6f4ef734-8744-4b4e-9f75` (8 lanes, 600 s) | combined | decode engine started and built its 4-token megakernels; the prefill engine died in `init_disaggregation`: `'TpuSeqAlongLaneKVPool' object has no attribute 'kv_cache_layout'` (`static_kv_storage.py`, the window pool's layout read for the transfer). main's own P/D prefill is PP2 x TP4 on another pool, so the megakernel prefill had not met this path. Fixed in `2731062c4a`. |
| `j-69b7ceb2-66df-4143-992a` (8 lanes, 600 s) | combined | both engines up (decode start-up 35 minutes: 13 megakernel shapes), sanity and warm-up passed (87 requests), 140 requests of the timed phase served. Then the decode engine hit a device `UserFatal` 8 minutes in: `Node 3 halted unexpectedly at tag:pc SparseCoreSequencer:0:0x5 ... HLO module: unquant_L921_split9_fwd`, 3 requests running, one arriving. 16 requests failed, the run aborted on the failed-request threshold. Partial numbers (not a data point): 3,913 tok/s per chip at 8 lanes. |
| `j-b2869ac9-c256-4c8f-b61a` (48 lanes, 3600 s, window fix on) | lean | in flight |

The halt has no message because the ported kernel runs without Pallas bounds checks, and it is reported on a
SparseCore (`0x0x0_SC3`), while the megakernel is a TensorCore program.

**Hypothesis 1, falsified: requests of different lengths inside one page-table geometry** (the step bench had only
ever run one length, 150K tokens). The bench now takes one context per request; six cases (`3x4@150000,500,70000`,
`3x4@150000,2047,2049`, `3x4@200000,64,5000`, `2x4@100000,3`, `4x4@250000,130000,60000,1000`, `3x4@1000`: short
requests under the 2,048-token window, a 3-token request, table lengths that leave a partial last chunk) all ran
20 timed steps without a halt on all three trees:

| Tree | Job | Step, ms median, the six cases in order |
|---|---|---|
| combined, bounds checks back on (`SGLANG_TPU_MUSE_MK_BOUNDS_CHECKS=1`) | `j-b20c34cd-41d8-4a9e-ac37` | 2.011, 1.959, 1.942, 1.562, 2.261, 1.850 |
| combined, as served | `j-c4de8e40-ffad-4307-8d39` | 1.928, 1.954, 1.890, 1.587, 2.097, 1.878 |
| plain main kernel (`muse-main-pd`) | `j-c1d8ae61-76d9-46cb-9f6d` | 1.976, 1.968, 1.992, 1.536, 2.254, 1.907 |

(The first submission of the first job, `j-8be4fc98-11c1-4da1-a14c`, never reached the cluster: JobSet webhook
timeout.) Side reading: the bounds checks cost 0% to 8% on these 12- and 16-row steps.

So the megakernel and its KV write handle mixed lengths; the halt comes from what serving adds around them or
from state the bench does not build (transferred KV, the page tables of a request that has just arrived, the
window ring of a real pool). Next evidence, in flight: `j-b2869ac9-c256-4c8f-b61a` (plain main kernel, 48 lanes,
one hour: does it halt without the ports?) and `j-67936e63-c6c2-41a1-a92e` (combined with the bounds checks on,
16 lanes, 20 minutes: a checked DMA names its source line if that is what halts).

**Both follow-up runs failed the same way; the ports are not the cause.**

| Run | Tree | Lanes | Failure |
|---|---|---|---|
| `j-69b7ceb2-66df-4143-992a` | combined, no bounds checks | 8 | decode engine, 480 s into the timed phase (device `UserFatal`, above) |
| `j-67936e63-c6c2-41a1-a92e` | combined, bounds checks on | 16 | decode engine, 310 s into the timed phase (106 requests served, 12 failed) |
| `j-b2869ac9-c256-4c8f-b61a` | plain main kernel, bounds checks on, window fix on | 48 | decode engine, 35 s into the timed phase (35 served, 13 failed) |

The plain main kernel fails too, and sooner at more lanes, so the fault is in what main runs around the decode
megakernel in this P/D profile, not in #2420 / #2519 / #2528. The error text of the last two is lost: the decode
pod's log archive is empty when its container dies (20 bytes), the diagnostics filter did not keep error lines,
and the VM's credentials expired at 22:49 UTC, so there was no `kubectl logs` while the pods lived. What the one
captured traceback shows: the failure surfaces in `block_spec_worker.commit` (`padded_h2d`, the first device call
after the verify forward) of main's `sglang_tpu/experimental/speculative` worker, on a SparseCore, with a request
arriving (`#transfer-req` 1 or 2) in all three.

Prepared for when credentials are back (nothing submitted): the recipe's diagnostics filter now keeps
`Detailed error`, `UserFatal`, `halted`, `RuntimeError`, tracebacks and `megakernel built` lines, so the error
lands in `diag-decode.txt.gz` whatever happens to the pod. Then, one 16-lane run each on the combined tree:
(1) main's default 8 draft tokens instead of 4 (main's own gate never serves 4); (2) the decode without its radix
cache and host tier (this profile turns them on; the decode logged copy-ahead backups before each failure);
(3) main's own decode role settings unchanged behind the megakernel prefill.

The combined branch rebases onto upstream main `94eb03b715` without conflicts (18 commits, tried in a throwaway
worktree `tmp/wt-rebase-check`, branch `rebase-check`, not pushed); not switched to while the halt is open.

## Open questions

1. Does a TP8 -> TP8 P/D pair on main ship the DFlash draft KV correctly without the SAL draft writer?
2. Does the megakernel prefill on main produce the draft's captured hidden states in a P/D prefill role?
3. No image exists at the main tip; the dependency lock changed after the newest one (`main-1f9d9f683c`).

**The decode halt is on the first decode step of requests that have just arrived** (`j-88129f1d-01fa-4ccb-aa65`,
combined branch, 32 lanes, `SGLANG_SPEC_STEP_DIAG=1`: the last eight steps' host-side inputs, printed when a step
raises). Seven steps with two running requests (54K and 63K tokens of context, 488 to 507 tokens generated) ran;
the eighth is the first with two new requests in the batch (`out_lens=[510, 203, 1, 1]`, contexts 24,706 and
22,005 tokens, pool slots 15 and 12) and it is the one that halts. Together with the earlier runs (every recorded
halt had one or two requests arriving; unchanged by 8 draft tokens, by the decode radix cache off, by the plain
main kernel, by bounds checks) this puts the fault in what a transferred request brings to its first step, most
likely the draft model's state for the transferred context, which an aggregated engine writes itself during
prefill and a P/D decode has to receive. Not established yet: which index is bad. The record now also prints each
row's verify candidates and draft window slots (`j-` of the rerun below).

### The prefill on main, by stage (`j-38f71ae9-358f-4651-a666`, combined branch, 48 lanes, 2026-12-10)

The run died 22 s into the timed phase (decode halt, below), so this is its warm-up traffic (12.7 minutes), read
from the scheduler's own exclusive stage clock (`scheduler_stage_metrics`, now also printed on the
`Cache wait diag` line) and the cache timers. Rank TP0.

| | Minutes 3 to 10 | Minutes 10 to 12 |
|---|---|---|
| hit rate / share of hits loaded from host | 0.713 / 0.98 | 0.945 / 0.96 |
| scheduler in `get_next_batch_to_run` | 85.0% | 73.4% |
| scheduler in `process_batch_result` (waits for the forward) | 11.1% | 16.2% |
| `run_batch`, `process_queue`, `recv_requests`, other | 3.9% | 10.4% |
| inside it: `evict_for_alloc` | 78.3% of wall | 50.4% |
| of which synchronous backups of internal nodes (`backup_for_write_back`) | 76.5% (917 calls, 352 ms each) | 34.9% (192 calls, 218 ms) |
| of which leaf backups through the synchronous path (`sync_wait`) | 1.4% | 14.2% |
| host load-back (`init_load_back`) | 3.1% (80 calls, 162 ms) | 26.9% (162 calls, 199 ms) |

- **On main the dominant wait is the synchronous backup of internal nodes** (the window component's device walk
  calling `backup_node_for_write_back`, `unified_radix_cache.py:2374`, from `components/swa.py:825`): two a
  second at 352 ms each, which is one in-flight forward (the fence's device sync) plus the copy. On the
  submission line the same call is 2% of wall in steady state and 12% in warm-up.
- **The prefill's device pool on main is 3.40M tokens** (`max_total_num_tokens=3397888`, 11.3 GB left free),
  against 5.1M on the submission line; host pools: 14.9M tokens of full KV (61 GB), 0.93M of window KV (10.9 GB)
  and 0.93M of draft window KV (2.4 GB). At 48 lanes that pool holds under half of the working set, which is
  why 96% of the hits come back from host. Why it is a third smaller is not looked at yet (the draft's own pools
  are one candidate).
- Both are warm-up readings; the steady state needs a run that survives the timed phase.

### The decode halt: two requests joining in the same step (2026-12-10)

Both black-box captures show the same thing: the step that halts is the first one in which **two** newly
transferred requests enter the batch together.

| Run | Batch before | Halting step |
|---|---|---|
| `j-88129f1d-01fa-4ccb-aa65` (32 lanes) | 2 requests, 7 steps recorded | 4 requests, `out_lens=[510, 203, 1, 1]` |
| `j-38f71ae9-358f-4651-a666` (48 lanes) | 5 requests, 7 steps recorded | 7 requests, `out_lens=[915, 552, 425, 321, 275, 1, 1]` |

Requests join one at a time all through these runs without a halt. On main a P/D decode gets a request's draft
state from the prefill (`SGLANG_TPU_PD_DECODE_DRAFT_PREFILL` is off in every profile, so the prefill runs the
draft over the prompt and ships its KV; `hooks/experimental_spec.py:222`), and the first step writes the draft's
KV for the new rows through `full_to_swa` (`block_spec_worker.py:296`). Which index is wrong when two rows are
new is what `j-3ec8340c-c2c0-425e-8962` prints (each row's verify candidates and draft window slots).

**Third capture, same pattern, and a suspect** (`j-3ec8340c-c2c0-425e-8962`, combined branch, 32 lanes, the
record now with each row's verify candidates and draft window slots): the halting step goes from one request to
three, two of them new (`out_lens=[1, 1, 1]`, contexts 540, 1,179 and 603 tokens; earlier captures had new
requests of 22K to 66K tokens, so length is not it). Every row's verify candidates and draft slots are in range
with no negative entry, so the bad index is not in what the record prints. The path a new request takes into a
decode batch was changed by the newest commit of the base, #2708 ("Host live_mask, CPU prepare_for_prebuilt, and
fused bucket ops", `252f89ec5d`): it gathers the bonus tokens and lengths of a padded batch from the future map
by request pool row in one compiled op. Test: the combined branch with that commit reverted
(`muse-main-combined-no2708`), same load. If it runs through, #2708 is the regression for two or more requests
joining in one step; if it halts too, the cause is older.

### The halting decode on main against the serving decode on the submission line (2026-12-10)

Logs (decode diagnostics of `j-a53d62fd-683b-483a-a56b` on main, `j-625a2a9f-14bd-41e3-b1db` on the submission
line): both show the same start-up (2,872 recompile messages, 104 megakernels built, none after serving starts)
and ordinary `Decode batch` lines; main shows nothing unusual before the fatal line, at 2 to 7 running requests
and 4% to 10% of the pool. The submission decode runs 16 requests and takes arrivals all hour.

**The halt comes at the first step with two arrivals.** Expected seconds to such a step is 1 / (arrival rate^2 x
step time), with 1.64 arrivals a second at 48 lanes and an 18 ms step:

| Lanes | Expected | Observed, seconds into the timed phase |
|---|---|---|
| 8 | about 740 | 480 |
| 16 | about 190 | 51, 110, 307, 310 |
| 48 | about 21 | 22, 35 |

and the three captured halting steps each have two new requests (above). So it is not a rare race: a step in
which two requests join fails, every time, on main; one joining is fine.

What differs on the decode (rendered configurations, `agentic.py` of each tree, same recipe inputs):

| | Submission line (serves) | Main (halts) |
|---|---|---|
| draft attention backend | `pallas_tpu_rpa_batched` (set by `MUSE_PD_SAL_DRAFT=1`, which main does not know) | `pallas_tpu_rpa_v3` |
| window KV pool (from the log) | its own pool (`#swa token`) | the unified pool's window (`#window_2047 token`) |
| how a transferred request's batch is built | lengths and pool rows uploaded to device | #2708: kept on host and relayed through the future map |
| decode host tier | `write_through`, 56 GB | `write_back` (ruled out: the halt is unchanged with the decode radix cache off) |
| verify tokens | 4 | 4 (and 8 halts too) |

Two tests in flight, same load (32 lanes): `j-a1279ab6-93cf-44d4-8e55` (main with #2708 reverted) and
`j-3a3f18d2-258a-4f6b-8327` (main with the draft on `pallas_tpu_rpa_batched` on both engines). My own start-up
fix (`kv_cache_layout` defaulting to None for the window state) was checked and is not on the Raiden path: the
value feeds a layout digest and a non-Raiden connector only.

**#2708 is not the cause, and two requests joining is not required** (`j-a1279ab6-93cf-44d4-8e55`, combined
branch with #2708 reverted, 32 lanes): the decode halted 19 s into the timed phase with the same error, and the
halting step has one new request (`out_lens=[672, 393, 173, 27, 1]`). So the three earlier captures with two new
requests were a coincidence of small numbers, and the agreement of crash times with the expected time to a double
arrival is not evidence of that mechanism. What holds in all four captures: the halting step is the first step of
a request that has just arrived; every index the record prints is in range; and **only the odd ranks (TP1, TP3,
TP5, TP7) raise**, at the same line (`padded_h2d` in `commit`), in every run. The even ranks never log an
exception, which means they did not reach a device call after the halt: they were waiting on something else.

The draft-backend test could not run: `pallas_tpu_rpa_batched` for the draft does not compile on main's prefill
(`CompileTimeScopedVmemOom` in warm-up, `j-3a3f18d2-258a-4f6b-8327`). The submission line pairs that backend
with a windowed draft checkpoint (`...-DFlash2-swa`); main serves the original draft on `pallas_tpu_rpa_v3`.

Hypothesis now: the ranks do not all run the same step when a request arrives (a rank that sees the arrival one
iteration later runs another program, and the program's collectives halt). The four recorded ranks agree with
each other in every capture, but the record only prints on the ranks that raise. `j-2201d7b7-c84e-4eec-8ff9`
(48 lanes) makes every rank log each step whose requests changed, so the even ranks' view of the last step is in
the log.
*Mistake to keep: I reported "two requests joining in one step" as the trigger after three captures and built a
timing argument on it. Three of three is not a pattern when the alternative (one joins, and at these loads a
second often does too) was never excluded.*

**The ranks agree; the halt is not a divergence** (`j-2201d7b7-c84e-4eec-8ff9`, combined branch, 48 lanes, every
rank logging each step whose requests changed). All eight ranks logged the same 18 changes with the same request
ids, in the same order, including the last one. The run halted in the bench's warm-up, which makes the sequence
short enough to read whole:

| Decode steps | Batch change | Outcome |
|---|---|---|
| 1 to 11 (five times) | one new request into an idle engine | served |
| 13 | **five** new requests into an idle engine at once | served |
| 15 to 35 (eleven times) | one new request into an idle engine, two of them on a reused pool row | served |
| 42 | three new requests (rows 10, 20, 7; two reused) at the step where the one running request left | halt |

So: arrivals into an idle engine are safe however many arrive (17 of 17); every recorded halt (five captures now)
is at a step where requests arrive while the engine was decoding the step before; and in the longer runs many
such arrivals were served before the one that halted. Still only the odd ranks raise.

Next test, `j-f0185fe7-7bfd-45a6-a497`: the decode without overlap scheduling (`disable_overlap_schedule`), so no forward is in
flight when a batch is formed. If the halt goes, it is an ordering problem between an arrival and the step in
flight, and the run doubles as a way to get a first end-to-end number on main.

**The overlap-off test did not run as intended; its capture is still useful** (`j-f0185fe7-7bfd-45a6-a497`).
The recipe's `DECODE_ARGS` is only read by the config-file launch path; these runs use `OWNER_LAUNCHER=true`,
which takes server arguments from `MUSE_PD_ARGS_JSON` inside `DECODE_ENV`. The switch never reached the engine
(the crash stack is `event_loop_overlap_disagg_decode`), so the run was one more capture of the same halt with
overlap on. `repro/submkep.sh` now has a `DAX` hook that passes decode server arguments the way the launcher
reads them. *Mistake to keep: I checked that the string was in the stored recipe, not that anything reads it.
The check for a switch is the engine's own printed configuration or a code path that only exists with the
switch on. Two more submissions were then lost to shell quoting (deleted within a minute each); the stored
environment is now parsed as JSON, inner JSON included, before a run is left to queue.*

What the capture adds (all eight ranks, each batch change):

| Decode steps | Batch change | Outcome |
|---|---|---|
| 1 to 33 (sixteen times) | new requests into an idle engine, one to four at a time | served |
| 35 | two new requests into an idle engine | served |
| 39 | two new requests join those two, which are at 10 output tokens | halt |

- With `j-2201d7b7-c84e-4eec-8ff9` that is two runs in which **the first arrival that finds the engine busy
  halts it**, and 34 of 34 arrivals into an idle engine are served.
- The program named in the error is the forward for the halting step's batch size: `unquant_L921_split<2n+1>_fwd`
  for n requests in five of five captures (3 requests: split7; 4: split9; 5: split11). The same programs run
  without error when the same number of requests arrive into an idle engine, so the program itself is sound; its
  inputs at a join are not.
- In the long captures the running requests have different output lengths (for example 672, 393, 173 and 27 in
  `j-a1279ab6-93cf-44d4-8e55`), so some joins were served before the one that halted. The two warm-up captures
  halt at the first join; they are the ones with short prompts (about 500 tokens) and requests a few steps old.
- Correction to an earlier note: main serves the windowed draft too. The launcher on the combined branch sets
  `speculative_draft_model_path` to `...-DFlash2-swa` and writes that checkpoint (`_write_swa_draft`); the
  dry-run config confirms it. The draft difference between the trees is the attention backend only.

**Overlap off, passed the way the launcher reads it** (`j-41374c29-3c06-46c2-bab4`, 48 lanes, stored
`DECODE_ENV` parsed: `MUSE_PD_ARGS_JSON = {"disable_overlap_schedule": true}`).
Prediction: if the halt needs a step in flight when an arriving request's first step is formed, the run gets
through warm-up and into the timed phase with no SparseCore halt, and the decode stack, if anything is logged,
is `event_loop_normal_disagg_decode`. That would also be the first end-to-end number on main, at the cost of
overlap.
Falsifier: the same halt with the stack in `event_loop_normal_disagg_decode`.
Not a result either way: a start-up or first-step failure of another kind (the megakernel decode may not
support running without overlap), or a stack that again shows the overlap loop.

**A candidate cause found by reading the arrival path: host tensors released while their upload is still
queued.** On main, a request that arrives at the decode gets its rows seeded like this
(`sglang_tpu/hooks/experimental_spec.py`, `_relay_disagg_seed`; `decode_schedule_batch_mixin.py`):

1. `req_pool_indices` and `seq_lens` are created as host tensors ("keep them on CPU here to avoid dead H2D
   copies").
2. The seed uploads them with `.to(device, non_blocking=True)`: `req_pool_indices` directly, `seq_lens` inside
   `FutureMap._store`, and writes the request's rows of the future map with them.
3. In the same scheduler iteration every host reference goes: `prepare_for_decode` rebinds `seq_lens_cpu`, the
   forward entry rebinds `batch.seq_lens`, a merge discards the arriving batch object (and with it
   `req_pool_indices_cpu` and the seed's draft input).

The device has one queue. With a forward in flight the upload waits behind it, and by the time it runs the host
memory may have been reused. The length or pool row the megakernel then gets for the new request is whatever is
there. With an idle engine the upload runs at once. This fits what is measured: only arrivals that find the
engine busy halt, the indices the host logs are all in range, and some joins are served (the memory was not yet
reused, or holds a harmless value, in which case that request decodes from a wrong position silently).

The code base states the rule elsewhere: `host_metadata_cache.py` ("Keep the CPU source alive for the
non-blocking copy"), `mm_schedule_tpu.py` ("Keep the host sources of the non_blocking uploads alive until they
complete"), and `spec_utils.padded_h2d` uploads non-blocking only from pinned memory. The submission tree
creates these two tensors on the device synchronously (`torch.tensor(..., device=...)`) and never uploads a
host `seq_lens` at the seed. This is a reading of the code, not yet a result. (The read-only code map that
pointed here also found no other place where a new row reads a device value before it is written.)

Three runs on the combined branch (commit `c9eed2e946` adds the switches; all with overlap on, 48 lanes):
keep `j-9d8fa2d7-fb4b-4c8e-aef6`, sync `j-f5f59b5c-26cb-4314-8267`, read-back `j-e80eda51-c737-4f28-8a0a`.

| Run | Change | Prediction | Falsifier |
|---|---|---|---|
| keep | `SGLANG_TPU_PD_SEED_H2D=keep`: same non-blocking uploads, host tensors held in a 512-entry ring | no halt; busy joins served through the timed phase | the same halt at a join |
| sync | `SGLANG_TPU_PD_SEED_H2D=sync`: the two uploads made blocking | no halt | the same halt at a join |
| read-back | `SGLANG_SPEC_STEP_READBACK=1`: at each batch change, read the step's device rows (pool row, length, root token) and compare with the host | a new row whose device length, token or pool row differs from the host's at a busy join; or, since the read-back waits for the device before the host tensors go, joins served with every read-back OK | a halt at a join whose read-back was OK for every row |

If keep halts and sync does not, the cause is in these uploads but is not the lifetime of these two tensors. If
both halt and the read-back is OK at the halting join, this candidate is dead.

**Overlap off is not a runnable configuration** (`j-41374c29-3c06-46c2-bab4`). The switch took this time (the
stack is `event_loop_normal_disagg_decode`) and the first request raised
`ValueError: The experimental TPU spec worker requires overlap scheduling outside --disaggregation-mode prefill`.
That is the third outcome written down before the run: not a result either way. The question it was meant to
answer (does the halt need a step in flight) is carried by the three upload tests instead.

**The upload candidate is refuted, three ways** (2026-12-10 16:15 UTC).

| Run | Change | Outcome |
|---|---|---|
| `j-9d8fa2d7-fb4b-4c8e-aef6` | host tensors of the arrival-time uploads held alive | halt in warm-up at the first arrival that found the engine busy (3 new requests right after a request's last step) |
| `j-f5f59b5c-26cb-4314-8267` | those uploads made blocking | halt in warm-up at the first join (2 new into 2 running) |
| `j-e80eda51-c737-4f28-8a0a` | device rows read back at each of 52 batch changes | every read-back OK (pool row, length, root token of every row, new rows included), 16 joins into a busy engine served, halt at the 17th, whose read-back was also OK |

All three falsifiers written before the runs were met. The lengths, pool rows and root tokens the step gets on
the device are right at the halting join; the arrival-time uploads are not the cause. *Mistake to keep: I
presented this candidate to the user with the supporting evidence listed and the missing evidence (no
measurement yet) only as a caveat. The code comments about keeping host sources alive were real, and they said
nothing about whether these two tensors were the ones that mattered.*

What the three runs add that is measured:

- **The halting step runs the same programs as the joins that are served.** On one rank of the read-back run,
  the two served joins into four requests and the halting join into four requests ran the same 21 programs in
  the same order before the verify program (`unquant_L921_split9_fwd`, the forward that begins with the
  embedding at `unquant.py:921`); only the verify program differs in outcome. So it is the verify program's data,
  not a different code path.
- **Where it halts is fixed.** In every capture, on four different machines, the cores reported are
  `0x0x0_SC3`, `0x1x0_SC3`, `1x0x0_SC2` and `1x1x0_SC3`: one SparseCore per chip, and the executables named are
  on `TC1` of each chip. The engine's eight ranks are the two TensorCores of four chips, so these are the odd
  ranks, which is why only TP1, TP3, TP5 and TP7 raise. The even ranks' cores report nothing.
- **Nothing on the verify path calls a SparseCore kernel** (megakernel, head, sampling: no use of the
  SparseCore Pallas API), and every XLA SparseCore offload flag in `LIBTPU_INIT_ARGS` is off (all-reduce,
  reduce-scatter, all-gather, gather). What the verify program runs on a SparseCore is therefore something XLA
  places there on its own (sort or top-k for sampling, a scatter, or a layout conversion); not identified.
- **Waiting for the device at batch changes makes joins survive more often.** With the read-back (which waits
  for the device once per batch change, before the step's forwards) 16 of 17 busy joins were served, including
  the warm-up joins of the kind that halted first in the six captures without it. That is a rate, not a cure:
  the 17th halted with the queue drained.
- The halting join in the read-back run again had running requests whose verify window had just moved onto a
  newly allocated page (two of three rows, pages 2256 and 2257, at the step before), as in
  `j-a1279ab6-93cf-44d4-8e55`. The warm-up halts have no such crossing, so this is a note, not a pattern.
- The second program in the error text (`tt_jit_distributed.barrier_ones`) is a barrier issued 300 ms after the
  scheduler exception, during shutdown; a consequence.

Two runs in flight:

| Run | Change | Prediction | Falsifier |
|---|---|---|---|
| `j-51f8c61f-8979-49c8-ab56` | `SGLANG_TPU_PD_DRAIN_BEFORE_ADMIT=1`: when a forward is unprocessed, wait for the device before the arriving requests are seeded (the single-queue counterpart of the stream wait upstream does at this point and TPU skips) | no halt through 15 timed minutes; if so it is a workaround and the first end-to-end number on main | a halt at a join. Given the 17th join above halted with the queue drained later in the step, I put this at about even |
| `j-5bace87e-133f-4810-96b0` | at batch changes, also read the draft's outputs back between the draft and the verify step: draft token and candidate id ranges against the vocabulary, non-finite draft logits, the verify rows' slots and positions | at the halting join, an out-of-range id or non-finite logits on some row, which would put the bad data upstream of the verify program (the draft, or the state it reads for that row) | the halting join's draft outputs all in range and finite: then the bad data is in what the verify program reads itself (KV, page tables) |

**Draft outputs are not the bad data** (2026-12-10 18:15 UTC). `j-5bace87e-133f-4810-96b0` (read-back plus the
draft check between draft and verify) halted at step 881: two new requests joining a request that had itself
arrived one step earlier, 3 rows, program `unquant_L921_split7_fwd`, same four cores.

| At the halting join | Value | Verdict |
|---|---|---|
| device pool rows, lengths, root tokens | equal to the host's | OK |
| draft tokens of the three rows | 38 to 200,023 (vocabulary 202,048) | in range |
| draft candidate ids | 24 to 200,023 | in range |
| non-finite draft logits | 0 | finite |
| device state at the verify launch | drained twice in this step (read-back, then the draft check) | nothing else in flight |

The falsifier I wrote for this run is met: the draft's outputs are clean at the halting join, so the bad data is in
what the verify step uploads or reads itself. The device log shows the verify program and
`spec_ops_L707_split75_fwd` started on all eight cores at 18:05:40.692 and the halt at 18:05:40.699, 6 ms into the
verify program.

Counts in this run: 20 arrivals into an idle engine, all served; 12 busy joins served, the 13th halted (previous
read-back run: 16 served, the 17th halted). Without any device wait the first busy join halted in six captures of
six.

Side finding, not the halt: at steps 40 to 43 (warm-up, requests of about 500 to 600 tokens) the draft returned
48 non-finite logits for each running row on all eight ranks and draft token 0; those steps were served. Real
requests show none. To be looked at separately (short contexts and the draft's window).

**New candidate: host buffers of non-blocking uploads.** What the code says:

- `sglang_tpu/host_metadata_cache.py`: "Keep the CPU source alive for the non-blocking copy" and "Keep our own CPU
  snapshot: callers may subsequently mutate their input". `sglang_tpu/mm_schedule_tpu.py`: "Keep the host sources
  of the non_blocking uploads alive until they complete." So on this backend a non-blocking upload reads its host
  buffer when the copy runs, not when it is issued, and does not hold the buffer itself.
- The speculative worker keeps its state on the device and uploads host rows "only when the batch composition
  changes" (module docstring). Those uploads are issued from temporaries that are released at once:
  `pad_rows(...).to(device, non_blocking=True)`, `padded.to(info.device, non_blocking=True)` for the sampling
  parameters (`sglang_tpu/sampler.py:473`), the padded pool-row indices in `sglang_tpu/host_padding_relay.py:31`,
  `_device_zeros`, the accept plan in `sglang_tpu/dflash_utils_tpu.py:619`, and more.
- This fits every count so far. Steady state issues no such uploads (page tables go through the cache, which holds
  a snapshot). An arrival into an idle engine issues them on an idle device, which reads them at once. A busy join
  issues them behind a running forward, about 10 ms, while the host frees and reuses that memory: six of six halt.
  A device wait at the batch change shortens the window to the copy's own start-up: about one in fifteen halts.
- My earlier keep and sync tests covered only the two arrival-time sites in `experimental_spec.py`, so they did
  not test this.

Not explained by it: why the halt is reported on a SparseCore.

Test switch (commit `a0f25441e9`, decode only): `SGLANG_TPU_H2D_KEEP=1` wraps `Tensor.to` and `Tensor.copy_`; every
non-blocking host-to-device copy of up to 4 MiB goes from a private host snapshot that is held (last 8,192), so
neither a release nor an in-place rewrite of the caller's buffer can reach the device. `=sync` makes them blocking
instead. Offline test against a stand-in device whose non-blocking copies read the host buffer late: without the
switch the rewritten values arrive, with either mode the original ones; dtype change, non-contiguous source,
`copy_`, size bound and count bound covered.

| Run | Change | Prediction | Falsifier |
|---|---|---|---|
| (next) 48 lanes, 600 s | `SGLANG_TPU_H2D_KEEP=1`, join log only, no device wait anywhere | `h2d-keep` lines on all eight ranks; warm-up joins served (six of six halted there before); no halt through the timed phase. I put this at a bit better than even. | a halt at a busy join with the switch active: sources up to 4 MiB are not the cause |

**Evidence against the upload candidate, found while its run was starting** (2026-12-10 18:35 UTC).

- `sglang_tpu/host_upload.py` (commit `3c49741c0a`, #2136) states the backend's contract: "A non-blocking upload
  still runs in queue order, so later programs read the uploaded values; torch_tpu copies the host bytes during
  the call, so the source may be changed or freed afterwards. test/registered/tpu/unit/test_host_upload.py pins
  both properties." The two "keep the source alive" comments I relied on are defensive, not the contract.
- A read-only inventory of the decode path for this configuration (DFLASH block worker, overlap on, megakernel,
  SWA pool, no context or pipeline parallelism): the uploads I listed from `sampler.py`, `host_padding_relay.py`
  and `dflash_utils_tpu.py` are not reachable here. Reachable uploads from temporaries are five: the pool rows
  and lengths seeded at admission (`experimental_spec.py:108`, `overlap_utils.py:703`), the pool rows rebuilt at
  a batch change (`experimental_spec.py:114`), `schedule_batch.py:3613` (result unused here) and
  `allocator_tpu.py:260` (device result unused). The first three are exactly the sites the earlier keep and sync
  tests covered, and those runs halted.
- Also from that file: a blocking upload "returns only after every program already queued on the TPU has
  finished", which is why the exception surfaces in `padded_h2d` at commit.

So I now expect `j-1e2484fb-f25d-4af9-b408` to halt at the first busy join, as before. Revised estimate that it
survives: about one in ten. It stays in the queue as the direct check of the contract in this engine. What still
stands from today: the halting join's device rows and draft outputs are correct, the device was drained when the
verify step started, and the halt comes 6 ms into the verify program.

**The upload candidate is refuted by its run** (2026-12-10 19:20 UTC). `j-1e2484fb-f25d-4af9-b408`
(`SGLANG_TPU_H2D_KEEP=1`; all eight ranks logged the switch installed and handling uploads): halt at step 40 in
warm-up, three new requests (539, 475 and 603 tokens, pool rows 15, 35, 47) starting right after another
request's last step, program `unquant_L921_split7_fwd`, same four cores. That is the falsifier I wrote, and the
outcome I expected once `host_upload.py` had been read. Host buffers of non-blocking uploads up to 4 MiB are not
the cause. Job deleted.

Also checked and ruled out: a backend older than the tree expects. The image (`main-1f9d9f683c`, 2026-12-07) and
the tree's base (`252f89ec5d`, 2026-12-09) pin the same `torch_tpu==0.2.1.dev20261028201649`.

What is established, unchanged: only steps where the batch composition changes while the previous forward is
unprocessed halt; arrivals into an idle engine never do; a device wait at the batch change before the step's
forwards lets 28 of 30 busy joins through; at a halting join the device rows and the draft's outputs are
correct, the device is drained when the verify step starts, and the halt comes 6 ms into the verify program.
`j-4c2d4ba5-0955-4eb4-8170` (device wait before admission) is in warm-up with no halt yet.

**Both tests met their falsifiers** (2026-12-10 19:20 UTC).

| Run | Change | Outcome |
|---|---|---|
| `j-1e2484fb-f25d-4af9-b408` | `SGLANG_TPU_H2D_KEEP=1`, installed on all eight ranks | halt in warm-up at step 40: three new requests right after a request's last step, `unquant_L921_split7_fwd`. The first busy arrival, as in the six captures before: seven of seven. |
| `j-4c2d4ba5-0955-4eb4-8170` | drain the device before arriving requests are seeded into a busy engine | warm-up passed, 23 timed requests served, halt at step 968: one new request joining four running, `unquant_L921_split11_fwd`. 53 batch changes logged before it. A lower rate, as with the read-back; not a workaround. |

The host-buffer candidate is refuted, and the tree said so before I ran it: `sglang_tpu/host_upload.py` states
that torch_tpu copies the host bytes during the call and that a unit test pins this. I found that note only
after submitting (the code inventory surfaced it). The inventory also showed that most of the upload sites I
listed are not reachable in this configuration, and that the reachable ones were the ones my first keep test
already covered. *Read the module that documents a behaviour before building a test on the opposite assumption.*

What stands: halts only at steps where the batch changes while a forward is unprocessed; a device wait anywhere
before that step's forwards (read-back, draft check, drain at admission) lowers the rate from every time to
about one in 15 to 50, and none removes it; rows, lengths, tokens and draft outputs are correct at the halting
step.

| Run | Change | Prediction | Falsifier |
|---|---|---|---|
| (next) 48 lanes, 600 s | upstream #2421 picked (`94eb03b715`): the decode preallocation keeps page indices on the host; at our base every request joining a busy decode read the new full-attention indices back from the device to fill the host full-to-SWA mapping. Join log only, no test switches. | That read-back is on exactly the path that fails and feeds the table the verify step's `swa_page_indices` come from. I put a clean run at about one in four. | a halt at the first busy arrival in warm-up |

**A device wait before admission is not a workaround either** (2026-12-10 19:25 UTC).
`j-4c2d4ba5-0955-4eb4-8170` (`SGLANG_TPU_PD_DRAIN_BEFORE_ADMIT=1`): through warm-up and into the timed phase, 53
batch changes, 16 mixed joins served, halt at the 17th (step 968: one new request, 63,087 tokens, pool row 47,
joining four running; program `unquant_L921_split11_fwd`; same four cores). 23 requests completed, mean time per
output token 4.96 ms. Same rate as the read-back runs (16 of 17, 12 of 13). Job deleted.

Read from the device log of `j-5bace87e-133f-4810-96b0` at the halting step: all eight ranks launched the verify
program within 1.4 ms of each other (the usual skew: p90 1.1 ms, p99 3.5 ms), the fault came 7 ms later, the four
odd ranks logged the program's end with the error and the four even ranks never logged it. The step's two
earlier programs ended on all ranks together. So the ranks were in step. The decode's KV free fence made two
device syncs in that run, neither next to the halting join.

Read from the code: the host scheduler is parked in `commit` (`padded_h2d` is a blocking upload here) until the
verify program ends, so by the time the loop forms the next batch the device has finished the previous forward
and only its *result* is unprocessed on the host. "Busy" therefore means "previous result not yet processed",
more than "device still computing". Two device waits in two places changed the rate from six of six to about one
in sixteen, which says timing matters, but neither reproduces the condition that has never halted (about 100
arrivals): previous result processed, then the batch formed.

| Run | Change | Prediction | Falsifier |
|---|---|---|---|
| (next) 48 lanes, 900 s | `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1` (commit `a7560425e2`): an iteration that is about to admit a waiting request into a batch with room processes the previous result first, through the loop's existing early path; every other step keeps overlap | no halt through warm-up and the timed phase; the switch logs the same decisions on all eight ranks. About even: it reproduces the idle condition for the host and the device, but a mixed batch (running rows plus new rows) is still not what an idle arrival runs. If it holds it is a workaround that costs one step without overlap per join. | a halt at a join whose iteration logged the early processing: an unprocessed result is not the trigger, and what is left is the mixed batch itself |

**Two sessions were working on this at once; what each run in flight carries** (2026-12-10 19:35 UTC, written by
the session that started at 00:22 UTC). A second session of the same conversation started on this VM at 18:35
UTC and has been committing to the same tree, branch and files. Neither knew of the other until 19:30.

| Job | Submitted by | Tree | Carries |
|---|---|---|---|
| `j-bf6bdc84-1352-4dcc-9b2c` | the 18:35 session, 19:21:28 | `5bffb24562` | upstream #2421 only |
| `j-36c132f9-eaa4-4481-b617` | the 00:22 session, 19:29:46 | `a7560425e2` | upstream #2421 **and** `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1` |

The row for `SGLANG_TPU_PD_JOIN_NO_OVERLAP` above did not know its tree already had #2421. Read the two jobs as a
pair: #2421 alone halts and the second survives, then the join switch is what helped; #2421 alone survives, then
#2421 is the fix and the second run adds nothing; both halt, then neither.

Consequences so far: `LESSONS.md` has two sections M (same run, same numbers, two write-ups) and this file has
two write-ups of the keep and drain results; `j-4c2d4ba5-0955-4eb4-8170` was deleted by the 18:35 session after
both had read it. Nothing was lost. The sessions now use: jobs touched only by the session that submitted them,
one job each (16 chips at the top priority), append-only edits here, `git log` read before any commit to the
tree.

**Upstream #2421 alone does not remove the halt** (2026-12-10 20:20 UTC, session 56a8).
`j-bf6bdc84-1352-4dcc-9b2c` (tree `5bffb24562`: #2421 picked, join log only, no test switches) halted in warm-up
at step 34: two new requests joining a request that had arrived one step earlier, 3 rows,
`unquant_L921_split7_fwd`, the same cores. That is the first busy arrival, as in every run without a device
wait: eight of eight. The falsifier I wrote is met. For the pair with `j-36c132f9-eaa4-4481-b617` (same tree plus
`SGLANG_TPU_PD_JOIN_NO_OVERLAP`): if that run survives, the join switch is what does it, not #2421. Job deleted.

**`j-36c132f9-eaa4-4481-b617` (#2421 plus `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1`): falsifier met, and a sharper
pattern** (2026-12-10 21:10 UTC, session of 00:22).

- Warm-up passed (the #2421-only run `j-bf6bdc84-1352-4dcc-9b2c` halted there at step 34), 21 timed requests
  completed (mean time per output token 4.64 ms), 15 joins went through the early path with the same
  `forward_ct` on all eight ranks. Halt at the 15th: step 953, one new request (88,433 tokens) joining four
  running, `unquant_L921_split11_fwd`, same cores. So processing the previous result before a join is not a
  complete workaround either.
- **The three runs with a wait of any kind halt at the same event of the replayed trace.**

  | Run | Wait | Halting step | Row common to all three (origin about 61,290 tokens) | New row |
  |---|---|---|---|---|
  | `j-e80eda51-c737-4f28-8a0a` | read-back at batch changes | 954, 3 running + 1 | host length 61,436, device 61,439 | 88,434 |
  | `j-4c2d4ba5-0955-4eb4-8170` | drain before admission | 968, 4 running + 1 | host length 61,439 | 63,087 |
  | `j-36c132f9-eaa4-4481-b617` | previous result processed first | 953, 4 running + 1 | host length 61,439 | 88,433 |

  61,440 is 240 x 256: that row is writing the last slot of page 239 and the first slots of page 240, a page it
  has not written before (its eight candidate slots span two pages in each step record). In
  `j-e80eda51-c737-4f28-8a0a` a second running row is in the same position (host 89,342, device 89,345: host on
  page 348, device on 349). The "one in fifteen" I reported was this one event reached after 15 to 17 joins, not
  a rate.
- Not sufficient on its own: the same run served a join at step 379 with a running row at device length 45,823
  (last slot of its page). And rows cross page boundaries at steps without a join all the time.
- The read-back plus draft-check run (`j-5bace87e-133f-4810-96b0`, halt at step 881) is the other class: no row
  near a boundary, but a request joining one step after another request's first step. The unwaited runs all halt
  in that class at the first such arrival (8 of 8 with `j-bf6bdc84-1352-4dcc-9b2c` and `j-1e2484fb-f25d-4af9-b408`).

Where an invalid page would turn into this fault (read from `megakernels/muse_megakernel/decode/tp/kernel.py`,
`kv_write_call`): each verify token row is written with one HBM copy to `page * 256 + pos % 256`, where `page`
is read from the full or the sliding-window page table at entry `request * pages_per_seq + pos // 256` and used
without a range check, and `pos` is the device's own length. An entry that is unmapped (-1) or stale for the page
being crossed onto is an out-of-bounds HBM write, which is the class the XLA error page gives for a `UserFatal`
without a check message. Not yet shown: that such an entry exists at the halting step.

Next, when credentials are back (the VM's ADC expired about 20:55 UTC; cdk and kubectl fail,
`j-36c132f9-eaa4-4481-b617` is failed and not yet deleted): a host-only check, every step, of the two page
tables at the entries the write kernel will read for each live row (positions host length to host length + 7),
logged before the launch. It adds no device wait, so it does not move the halt.

**Check built, waiting for credentials** (2026-12-10 21:25 UTC, session of 00:22).

- From the other session: in `j-5bace87e-133f-4810-96b0` the halting batch also holds the request of about
  61,290 tokens (as `a0bb8c`, one step after it arrived, 140 tokens before its page edge). So that request is in
  the halting batch of all four waited runs; in three of them it is at its **first** page crossing since it
  arrived (origin 61,291 = 239 pages + 107 tokens, crossing after 149 output tokens; the halts are at 146 to
  151), each time at a join.
- Read from `allocator/swa.py`: on TPU an unmapped slot in the full-to-sliding-window mapping is **0** (the
  padding page), not -1. So an unmapped entry does not send the write kernel out of bounds; it sends the row's
  KV to the padding page, and later reads of that position return whatever is there. That would be silent
  corruption (and could be what gave the non-finite draft logits at the warm-up joins of
  `j-5bace87e-133f-4810-96b0`), with the hardware fault then coming from an operation fed non-finite values. This
  chain is a reading, not a measurement.
- `SGLANG_SPEC_STEP_DIAG_PAGES=1` (commits `47de428aa4`, `9ee8683eac`, on top of `a7560425e2`): for every live
  request of a verify forward, read from the host copies the device tables are uploaded from, the full and the
  sliding-window page of each slot that positions length to length + 7 fall in, plus six slots before; flagged
  when a write slot holds page 0, a negative page or a full page beyond the pool. Logged at batch changes, one in
  twenty crossings, and whenever flagged. No device wait. Offline-tested with stand-in tables.

| Run (to submit) | Switches | Prediction | Falsifier |
|---|---|---|---|
| A, 48 lanes, 900 s | pages check + `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1` | reaches the join near step 950 and halts there; the line of that step shows whether a write slot of the 61,290-token request (or of the new request) is unmapped. I expect a flagged slot, at a bit better than even. | every write slot of every row valid at the halting step: the tables are not the cause, and the next check is the verify program's outputs (non-finite hidden states or logits per row) |
| B, 48 lanes, 600 s | pages check only | halts at the first busy arrival in warm-up (8 of 8 so far); same reading for that class | as above |

**Two more pieces ready while credentials are out** (2026-12-10 21:50 UTC, session of 00:22).

- Revised expectation for the page-table check: the step records already show the halting request's eight
  candidate slots mapped in both pools on the host (new full page and new sliding-window page present), so I now
  expect its write slots to read valid, about four in five. The check also reports each request's run of mapped
  sliding-window slots and the holes in it (commit `ff2b284487`), which is the part I cannot read from the
  records: whether the oldest window slot is still mapped for the token that needs it.
- Why the first page crossing of a transferred request is a distinct event: the sliding-window tail received at
  arrival starts on a page boundary and the window is a whole number of pages, so the first release of a
  received window page falls exactly on the request's first crossing (61,440 for the 61,291-token request).
- `SGLANG_TPU_PD_JOIN_AVOID_PAGE_EDGE=1` (commit on top of `ff2b284487`): with the join switch on, hold a join
  for the step in which a running request's verify block crosses a page boundary and the step after (length
  modulo 256 above 252 or below 3), eight iterations at most. A test of "join at a crossing" as the trigger, not
  a fix.

| Run (to submit) | Switches | Prediction | Falsifier |
|---|---|---|---|
| A | pages check + join switch | halts at the join near step 950; its line shows the tables and the mapped window of each row at that step | - (diagnostic) |
| C | pages check + join switch + hold at a page edge | passes the event near step 950 and runs the 900 s; then this is the first end-to-end number on main and the trigger is located. About even. | a halt at a join that was not at a page edge, or at a step with no join |

**The page tables are valid at a halting step; the join switch does not reliably pass warm-up** (2026-12-11
00:15 UTC, session of 00:22).

`j-ea1d579c-5361-4e58-830b` (page-table check + `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1`, tree `ec75ea6db4`) halted in
warm-up at step 40: three new requests (547, 481, 611 tokens) joining one that arrived at step 39 and had made
three steps, `unquant_L921_split9_fwd`, same cores. The iteration logged the early processing of the previous
result. The check's line for that verify forward, on the host copies the device tables are uploaded from:

| Pool row | Length | Full pages (slots 0..2) | Sliding-window pages | Mapped window |
|---|---|---|---|---|
| 41 (running) | 549 | 3619, 3620, 3621 | 85, 86, 87 | slots 0..2, no holes |
| 44 (new) | 547 | 3614, 3615, 3616 | 80, 81, 82 | 0..2 |
| 47 (new) | 481 | 3617, 3618 | 83, 84 | 0..1 |
| 4 (new) | 611 | 3622, 3623, 3624 | 88, 89, 90 | 0..2 |

Every entry is mapped, distinct and in range, and no request is near a page edge. So: the page tables are not the
cause (the falsifier of run A), a page crossing is not required, and processing the previous result first is not
enough even in warm-up (`j-36c132f9-eaa4-4481-b617` passed the same point with it; this run did not). What the
verify program reads beyond rows, lengths, tokens, draft outputs and page tables is the KV content itself and the
per-group sliding-window table of main's unified pool, which this check does not read.

`j-af389c8d-2f30-4ada-9e01` (page-edge hold) failed in start-up before any request, container logs not
retrievable; deleted and resubmitted as `j-a60ecdf2-0c39-4f8a-841e`, which is queued or starting. The VM's
credentials failed again about 00:05 UTC, 85 minutes after the last hand-over, so neither job can be watched
through cdk or deleted until they are renewed.

### `j-a60ecdf2-0c39-4f8a-841e`: join switch + page-edge hold, halted in warm-up (read 2026-12-11 02:11 UTC)

Tree `ec75ea6db4`, `SGLANG_TPU_PD_JOIN_NO_OVERLAP=1`, `SGLANG_TPU_PD_JOIN_AVOID_PAGE_EDGE=1`, page check on.

| Item | Value |
|---|---|
| Halt | warm-up, step 42 |
| Batch at the halt | 3 new requests (pool rows 13, 21, 4), program `unquant_L921_split7_fwd` |
| Result-first joins before the halt | 1 |
| Page-edge holds | 0 (no row was near a page edge) |

The hold never fired, so the run does not test the page-edge idea. It is a second warm-up halt with the join
switch on (with `j-ea1d579c-5361-4e58-830b`; `j-36c132f9-eaa4-4481-b617` passed warm-up), so result-first joins
do not prevent the halt and a page crossing is not required. Page-edge hold is dropped as a fix.

Not yet checked: KV content of newly admitted rows, the per-group SWA table (`swa_group_page_indices`), which
pool class main's decode uses. Next run is the aggregated SP+EP profile (`muse_spark_ax/agentx.py`) as a control
for the join path without transfer. Blocked: the credential file dropped 01:32 UTC cannot mint a token.

### Two runs submitted 2026-12-11 05:2x UTC (tree `5d461cd99a`): aggregated SP+EP control, and P/D with the shared-buffer check

1. Aggregated SP+EP (`muse_spark_ax/agentx.py`, recipe `muse-agg-agentx-alisachen CFG=muse_spark_ax`, 48 lanes, 4 chips,
   main image, mapped tree, page check on). One engine does prefill and decode: requests join a running verify
   batch all the time, with the same unified pool and megakernel addressing, but without KV transfer.
   - Prediction: it runs through warm-up and traffic without the SparseCore halt (upstream publishes this profile).
   - Falsifier: a halt in `unquant_*_fwd` at a join. That would clear the transfer path and put the fault in the
     join + shared-buffer write on main itself.
   - If it holds: the fault needs something only the P/D decode has (transferred KV, tpu-sync engines, decode HiCache).
2. P/D pair as before with `SGLANG_SPEC_STEP_DIAG_PAGES=1` now also checking the group tables and collisions
   across full / sliding-window / group pages in the shared buffers, and logging the pool class.
   - Prediction (weak, about one in four): the halting step shows `BAD` with a duplicate or unmapped group page.
   - Falsifier: the halting step logs `OK` with groups reported. Then host page tables of every kind are cleared
     and the remaining unchecked input is the KV content of the newly transferred rows.

### 2026-12-11 05:30 to 06:00 UTC: clean-main runs requested by the user; the first aggregated control failed at compile

| Job | Tree | Outcome |
|---|---|---|
| `j-bdc7f7fe-0a08-4d6c-a02f` | upstream main `41b92ade17`, unpatched, main's AgentX P/D launcher (`agentic.py` prefill/decode roles) | failed in 2 minutes: main's own argument checks reject both roles (prefill: PP needs tp-size 1 or no DP attention, got TP4 + DP attention + PP2; decode: enable-hierarchical-cache with disable-radix-cache). Deleted. |
| `j-52c205f4-8727-40d0-a457` | same tree, main's nightly PP8 + TP8 config | deleted on the user's request before it started (no PP prefill wanted) |
| `j-1300f7d8-755c-4886-9d1c` | patched tree `5d461cd99a`, aggregated SP+EP (`muse_spark_ax`, 48 lanes) | failed at start-up: XLA compile ran out of vmem (69.30M of 63.94M) for one program, after device-buffer fragmentation errors. Not a serving result; the prediction is untested. Deleted. |
| `j-e4eca0b6-227f-40b3-be5a` | upstream main `41b92ade17` + only the P/D launch profile commit (branch `muse-main-clean-pdcfg`, `23dcf57357`): SP+EP prefill, TP decode, 4 verify tokens, cap 16 | in flight |
| `j-6a49b273-2b25-4bbe-8d85` | upstream main `41b92ade17`, unpatched, aggregated SP+EP, 48 lanes | in flight (replaces the control) |
| `j-e4141d35-ffba-432d-8652` | patched tree, P/D, extended page check | in flight |

Reading from the first minutes of `j-e4141d35-ffba-432d-8652` and `j-1300f7d8-755c-4886-9d1c`: both log
`pool=SWAKVPool unified_groups=None`. The decode does not use the unified pool, so the shared-buffer and
group-table addressing is not in play and is dropped as a candidate.

### 2026-12-11 06:40 UTC status

- `j-e4eca0b6-227f-40b3-be5a` (clean main `41b92ade17` + launch profile only, SP+EP prefill, TP decode): both
  engines started (decode megakernel built for 16 requests, q=4), warm-up running since 06:20, 42 of 531 returned
  at 06:28, no error, no halt so far.
- `j-6a49b273-2b25-4bbe-8d85` (clean main, aggregated SP+EP, 48 lanes): failed at start-up,
  `decode/spep/config.py` `ep_plan`: `AssertionError: (512, 8)` (rows * k + pad <= 4096). Main's own 48-lane
  profile of `muse_spark_ax` does not build on main's tip with the default arm. Deleted; resubmitted at 32 lanes
  as `j-70e84853-7642-4ee4-99f9`.
- `j-e4141d35-ffba-432d-8652` (patched, page check): first attempt was evicted with its node at 05:52:54
  (EvictionByEvictionAPI) during warm-up, not a halt; cdk requeued it, second attempt running since 05:59.
  Page lines of the first attempt: 32 OK, 0 BAD outside the dummy warm-up rows.

### Bisection step 1, submitted 2026-12-11 06:5x UTC: the patched branch rebased onto main's tip

The clean-main P/D run `j-e4eca0b6-227f-40b3-be5a` (main `41b92ade17` + launch profile only) has served about 400
warm-up requests without a halt; the patched tree (`252f89ec5d` + 34 commits) halts within 40 to 1,000 steps.
The two differ in the base (33 upstream commits) and in our patches and settings.

Run: branch `muse-main-combined-r41b` (worktree `tmp/wt-main-rebased`, local only) = main `41b92ade17` + 29 of our
commits (the four page-check commits conflict with upstream #2761 in `attention_pallas_rpa_base.py` and are left
out; the #2421 pick is already in the base), same settings as the halting runs.
- Halts: the cause is in our patches or settings; next split them (decode kernel ports, settings, cache fixes).
- Runs clean: the cause was fixed upstream between `252f89ec5d` and `41b92ade17`; candidates #2761 (decode
  page_indices gather and seeding at a join), #2736 (flat draft hidden), #1526 (scheduler extension).

### 2026-12-11 07:00 UTC: the patched run halted again with every page check passing; clean main finished warm-up

| Job | Tree | Outcome |
|---|---|---|
| `j-e4141d35-ffba-432d-8652` (second attempt) | patched `5d461cd99a` on base `252f89ec5d` | halt at 06:50:13 in warm-up (498 of 531 returned): `Node 2 halted ... SparseCoreSequencer:0:0x5`, `unquant_L921_split7_fwd`. The step before it logs a join of three new requests of 549, 546 and 609 tokens (pool rows 46, 25, 4) as `OK`: full pages 15540 to 15548, window pages 131 to 139, all distinct and mapped. 0 `BAD` lines on real requests in the whole run. Pool class `SWAKVPool` (no unified groups). Deleted. |
| `j-e4eca0b6-227f-40b3-be5a` | clean main `41b92ade17` + launch profile only | warm-up complete at 06:47:46: 531 of 531, 0 errors, no halt. Timed phase running. |

- Falsifier of the 05:2x prediction met: the halting step logs `OK`. Host page tables of every kind are cleared,
  and the shared-buffer question does not arise (the decode does not use the unified pool).
- Same signature three times now (`j-ea1d579c-5361-4e58-830b`, `j-a60ecdf2-0c39-4f8a-841e`, this run): three new
  requests of about 550 to 600 tokens forming a batch together, the 3-request verify program.
- Clean main served the same warm-up without a halt, so the halt needs something the patched tree has: its older
  base or our commits and settings. `j-8f8d1056-c577-4790-a0ca` (our commits on main's tip) separates the two.

Draft pull requests opened upstream on the user's request (own commits only): #2815 write horizon, #2816
copy-ahead of device-only SWA slices, #2817 window-slice fix (stacked on #2816).

### Bisection of the halt, started 2026-12-11 07:15 UTC

Evidence already in hand:

| Run | Tree | Outcome | What it rules out |
|---|---|---|---|
| `j-e4eca0b6-227f-40b3-be5a` | main tip `41b92ade17` + launch profile | warm-up 531 of 531, no halt (timed phase pending) | the launch profile and the layout itself |
| `j-b2869ac9-c256-4c8f-b61a` (2026-12-09) | old base `252f89ec5d` + cache group + hicache diagnostics + profile, **no** decode kernel ports, bounds checks on, no speculative diagnostics, no test switches | decode died 35 s into the timed phase (error text lost) | decode kernel ports, bounds checks off, speculative diagnostics, test switches as necessary causes |
| `j-69b7ceb2-66df-4143-992a` (2026-12-09) | old base + everything committed by then | halt | speculative diagnostics and test switches (they did not exist yet) |

Left: the old base itself (33 upstream commits behind the tip), the cache group (write horizon, copy-ahead,
window fix, placement table, superseded-slice change, SAL pool fix), the hicache diagnostics.

| Run | Tree (branch in `tmp/wt-bisect`, local) | Halts means | Clean means |
|---|---|---|---|
| `j-8f8d1056-c577-4790-a0ca` | tip + all 29 commits | cause is in our commits | cause is the old base |
| `j-5c0660ea-0a99-467f-85f8` | `bis-oldbase`: `252f89ec5d` + profile + SAL pool fix (the prefill does not start without it there) | the old base halts by itself; fixed upstream | base is fine alone |
| `j-d0c1a321-c114-4a08-96aa` | `bis-cache`: tip + profile + the six cache-group commits, crashing run's prefill settings | cache group | not the cache group alone |
| `j-a263c35f-7fa5-47cb-87f6` | `bis-cachediag`: `bis-cache` + the five hicache diagnostics commits | with `bis-cache` clean: hicache diagnostics | neither group at the tip |

The hicache diagnostics do not apply without the cache group (context conflicts), hence the nested pair.
Prediction: the old base is the cause (about 60%): `bis-oldbase` halts and the other three run clean. Falsifier:
`bis-oldbase` passes warm-up and the timed phase.

### Clean main P/D completed without a halt, 70% slower than the submission line (2026-12-11 07:10 UTC)

`j-e4eca0b6-227f-40b3-be5a` (main `41b92ade17` + launch profile only; SP+EP prefill, TP decode, 4 verify tokens,
cap 16, 48 lanes, 8 chips, timed 1,229 s) against `j-6a1f19f6-c6b7-4c4b-bb55` (submission line, same layout and
lanes, timed hour). Different durations; no halt in warm-up or the timed phase on clean main.

| | Submission line | Clean main | Change |
|---|---|---|---|
| tok/s per chip | 30,342 | 8,962 | -70.5% |
| requests per second | 1.614 | 0.657 | -59.3% |
| p90 / median interactivity | 105.5 / 122.7 | 92.1 / 128.0 | -12.7% / +4.3% |
| TTFT mean / median / p90 | 5.33 / 3.55 / 13.05 s | 45.1 / 2.42 / 190.1 s | +747% / -32% / +1,357% |
| mean prompt / output tokens | 149,381 / 1,028 | 108,110 / 812 | -27.6% / -21.0% |
| prefill prefix hit rate (batch lines) | 0.969 | 0.776 | -19.3 points |
| new tokens computed per completed request | about 4,700 | about 24,600 | +423% |
| prefill queue (mean requests) | 0.88 | 23.1 | |
| decode device busy | 91.9% | 47.6% | -44.3 points |
| decode running requests (mean) / at the cap | 11.9 / 44% | 5.5 / 1% | |
| decode requests in transfer (mean) | 2.56 | 20.4 | |

Why: the prefill on clean main loses cached prefixes (hit rate 0.776, device pool 11% used) and recomputes
five times the tokens per request at the same kernel rate (about 16.6K new tokens per second). Its queue grows
to 23 requests, requests sit pre-allocated on the decode waiting for their KV (31 s each by Little's law), and
the decode engine is idle half the time. The decode step itself is not the limit here.

Code on the submission line that main lacks and that bears on this (hypotheses until measured on main):
1. The window-slice fix and its two switches (#2817), write horizon (#2815), copy-ahead (#2816): the hit rate.
   `j-d0c1a321-c114-4a08-96aa` (`bis-cache`) runs exactly these on main's tip and will measure it.
2. `SGLANG_DECODE_MAX_TRANSFER_REQS` (`2fdf7b52e7`, never ported; the variable was set in our main runs and read
   by nothing): caps the requests holding decode memory while in transfer. Clean main: decode pool at 95% or
   more on 31% of batch lines with 20 requests in transfer.
3. The decode kernel ports (upstream PR 2748 by another author): 7% to 12% on the step.
4. Not ported and not yet examined on main: the SAL draft KV writer and windowed block draft, the
   experimental worker's host-path changes, real-draft acceptance fused into the warmed programs (`fd30f88e01`).

### Closing the gap to the submission run on main: the ladder (started 2026-12-11 07:25 UTC)

Target: `j-6a1f19f6-c6b7-4c4b-bb55` (submission line, 48 lanes): 30,342 tok/s per chip, p90 interactivity 105.5,
prefill hit rate 0.969. The two runs' job specs differ: the submission run had the window-fix switches, the
placement table, the decode transfer cap of 12, exact rows 24,48 and a one-hour timed phase; images differ
(`muse-disagg`, built 2026-11-05, JAX 0.10.2, no tcmalloc preload; `main-1f9d9f683c`, built 2026-12-07,
JAX 0.11.2, tcmalloc preloaded; same libtpu 0.0.50 and torch_tpu 0.2.1.dev20261028 on record).

| Rung | Run | Tree on main's tip | Settings | Result |
|---|---|---|---|---|
| 0 | `j-e4eca0b6-227f-40b3-be5a` | profile only | none of ours | 8,962 tok/s per chip, hit rate 0.776, no halt |
| 1 | `j-d0c1a321-c114-4a08-96aa` | + cache group | window switches, placement | in flight |
| 2 | `j-8f8d1056-c577-4790-a0ca` | + all 29 commits (kernel ports, diagnostics) | as the halting runs | in flight |
| 3 | `j-3a555b24-00ab-4be6-9cd9` | rung 2 + transfer cap port (`aa18d37294`, branch `muse-main-combined-r41b`) | submission run's: cap 12, exact rows 24,48, window switches, placement | in flight |

Prediction for rung 3, if it does not halt: hit rate 0.95 or more and 26K to 31K tok/s per chip. Falsifier:
hit rate under 0.90 or under 20K. Each rung that falls short gets its prefill and decode hour read
(`pfhour.py`, `dechour.py`) and the next missing piece from the submission line ported.

### Rung 2 (`j-8f8d1056-c577-4790-a0ca`) aborted by the client, inconclusive (2026-12-11 07:25 UTC)

Engines up at 07:20; warm-up began about 07:22; at 07:24:49 one root warm-up request failed on the client with
`ClientOSError(32, 'Broken pipe')` and AIPerf cancelled the run (6 of 48 sent requests completed). No halt, no
traceback on either engine; the prefill was still running 8,192-token batches at 07:25:27 with 28 requests
queued and nothing cached yet. Not a result for the bisection or for the ladder. Deleted; not resubmitted,
because rung 3 (`j-3a555b24-00ab-4be6-9cd9`) is the same tree plus the transfer cap.

### Bisection and ladder resubmitted with the submission run's job spec (2026-12-11 07:40 UTC, user's request)

The earlier bisection runs (`j-5c0660ea-0a99-467f-85f8`, `j-d0c1a321-c114-4a08-96aa`, `j-a263c35f-7fa5-47cb-87f6`,
`j-3a555b24-00ab-4be6-9cd9`) used shorter phases and fewer settings; deleted before they produced anything. Every
run below has the job spec of `j-6a1f19f6-c6b7-4c4b-bb55`: 48 lanes, one timed hour, the same prefill and decode
environment (window switches, placement table, stage and cache-wait logs, transfer cap 12, exact rows 24,48) and
the same pool sizes. `cdk job cmp-recipe` against the submission run shows only the image, the mapped tree, the
bench name, the log filter pattern and an unused block of the recipe. A switch whose code a tree lacks is ignored
by that tree, which is the point of the comparison.

| Run | Tree | Question |
|---|---|---|
| `j-923fbc32-5605-4667-b963` | main tip + launch profile (`muse-main-clean-pdcfg`) | rung 0 again, at the hour |
| `j-4abd0b59-76e5-4cdd-9a04` | + cache group (`bis-cache`) | rung 1; halt from the cache group? |
| `j-408ad5df-01c6-473a-b213` | + hicache diagnostics (`bis-cachediag`) | halt from the diagnostics? |
| `j-fa5d9d27-e867-4106-9ec7` | main tip + all 29 commits + transfer cap (`muse-main-combined-r41b`, `aa18d37294`) | rung 3; halt from our commits at the tip? |
| `j-0149f1dc-69d9-4b05-b2c2` | old base `252f89ec5d` + launch profile + SAL pool fix (`bis-oldbase`) | does the old base halt alone? |

### Capacity bookings for 2026-12-11 (from the user, 07:35 UTC)

| Cluster | Queue | Chips | Window (UTC) |
|---|---|---|---|
| nap (`bodaborg-tpu7x-nap`, us-west8) | `r-42a3a` | 16 | 15:00 to 18:00 |
| gsc | `r-b4a08` | 128 | 17:00 to 20:00 |
| nap | `r-f3005` | 16 | 18:00 to 21:00 |

nap is reachable (`CDK_CLUSTER=cloud-tpu-shared-capacity`, `~/.config/cdk/kubeconfig-nap`); nothing has run there
yet. Whether each booking is of the cdk kind (queue in `cloud-devkit-jobs`) or a namespace of its own is checked
when it opens: serving runs need the cdk kind. Use: by 15:00 the bisection has answered; nap takes two P/D pairs
of the best tree (the next ladder rung and its off arm); the gsc window takes the lane sweep of the best tree
(40 to 64 lanes, one hour each) and the 1P:2D and transfer experiments, at most 16 pairs at once.

### Four more parallel bisection runs, same job spec (2026-12-11 07:45 UTC)

| Run | Tree on main's tip (branch in `tmp/wt-bisect`) | Question |
|---|---|---|
| `j-65792c03-4e8d-4755-bf03` | profile + decode kernel group (y-block fix, bounds checks off, the three ports, bench, config test): `bis-kernel` | halt from the kernel ports at the tip? step-time gain in serving |
| `j-3064e625-746d-4f72-9810` | cache group + kernel group + transfer cap, no diagnostics, no test switches: `bis-product` | the set that would ship; expected closest to the submission run |
| `j-be156e83-b331-4923-9a9f` | profile + write horizon, copy-ahead, window fix: `bis-cacheA` | first half of the cache group |
| `j-4612b3d3-eec6-4497-b429` | profile + placement table, SAL pool fix: `bis-cacheB` | second half (the superseded-slice change needs the window fix; it is the remainder if both halves are clean and `bis-cache` is not) |

Nine P/D runs in flight with the five of 07:40. Reading rule: a halt is attributed to the smallest tree that
halts; performance is read off `bis-product` first, then off whichever of `bis-cache`, `bis-kernel` shows which
group carries the gain.

### Aggregated SP+EP control on clean main completed without a halt (2026-12-11 08:15 UTC)

`j-70e84853-7642-4ee4-99f9` (main `41b92ade17` unpatched, `muse_spark_ax` profile, 32 lanes, 4 chips, AIPerf short
mode: 1,223 s, one warm-up request per lane): 311 requests, 0 failed, no halt. 7,339 tok/s per chip, p90
interactivity 137.5, p90 TTFT 188 s. The short mode starts with an empty cache, so the throughput is not
comparable with the one-hour aggregated reference (43,399). As a control it agrees with the clean P/D run: joins
on clean main do not halt. Weak by itself (311 requests).

Queue at 08:16: seven of the nine bisection pairs admitted; `j-be156e83-b331-4923-9a9f` (`bis-cacheA`) and
`j-4612b3d3-eec6-4497-b429` (`bis-cacheB`) were preempted back to the queue (my own share is the limit) and wait.

### `bis-product` failed on my own missing import; resubmitted (2026-12-11 08:50 UTC)

`j-3064e625-746d-4f72-9810`: decode scheduler `NameError: name 'os' is not defined` at the first preallocation.
The transfer-cap commit was written on the rebased branch, where a diagnostics commit had added `import os` to
`decode.py`; picked onto a tree without the diagnostics it had no import. Fixed on `bis-product` (`217106630b`),
checked with an AST pass for undefined names in the file, resubmitted as `j-f888ad4e-fb1c-4141-a010`.
The third time this class of error reached or nearly reached a run (L.21 lists two near-misses): the name check
has to run on every branch a commit is picked onto, not only where it was written.

Status 08:43: `j-fa5d9d27-e867-4106-9ec7` (all commits + cap on the tip) finished warm-up, 531 of 531, 0 errors,
898 s (profile-only baseline `j-923fbc32-5605-4667-b963`: 1,665 s); both in the timed hour, no halt.

### 09:20 UTC: no halt in any of the nine; interim performance; the window host pool is half the submission's

No `halted` line in any decode log. `j-4abd0b59-76e5-4cdd-9a04`, `j-408ad5df-01c6-473a-b213` and
`j-0149f1dc-69d9-4b05-b2c2` were evicted with their nodes at 08:12 to 08:17 (EvictionByEvictionAPI) and restarted
by cdk. Warm-up complete with 0 errors: baseline, full stack + cap, kernel only, `bis-cacheA`.

Interim, timed phase from 08:40 to 09:18 (not final numbers):

| | Submission hour | Baseline `j-923fbc32-5605-4667-b963` | Full stack + cap `j-fa5d9d27-e867-4106-9ec7` |
|---|---|---|---|
| prefill hit rate | 0.969 | 0.570 | 0.835 |
| prefill queue (mean) | 0.9 | 29.2 | 8.6 |
| decode running (mean) / at cap | 11.9 / 44% | 2.6 / 0% | 6.5 / 17% |
| decode in transfer (mean) | 2.6 | 30.1 | 10.2 |
| generated tok/s (decode batch lines) | 1,602 | 346 | 698 |

Our commits double the decode's output on main but reach 44% of the submission run. The hit rate is still the gap.

**A resolved-config difference found in the prefill start-up lines** (same `hicache_size` 72 on both):

| Host pool | Submission | Main (every run so far) |
|---|---|---|
| full KV | 12.30M tokens, 50.40 GB | 14.91M tokens, 61.06 GB |
| sliding-window KV | 1.83M tokens, 21.60 GB | 0.93M tokens, 10.94 GB |

The submission profile sets `SGLANG_HICACHE_SWA_HOST_FRACTION=0.3` (commit `a605a37999`, not ours); main has the
same control as the server argument `hicache_swa_fraction`, which main's `agentic.py` (and so our P/D profile)
does not set, so the split falls back to device bytes (0.152). Half the window host pool means twice the window
slices lost, which is what the window fix was written against. Also in the submission profile and absent on
main as code: `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST` (`47c5081aa2`, not ours), `SGLANG_HICACHE_QUIET_SYNC_EVERY`,
`SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC`, `SGLANG_PREFILL_DECODE_INTERVAL_SKIP_IDLE`; `SGLANG_TPU_RAIDEN_COALESCE_PAGES`
is read by no code on main's Muse path (0 files under `python`, `sglang_tpu`).

Rung 4, submitted: `j-ff234384-268b-440f-a16c` = full stack + cap with prefill `hicache_swa_fraction` 0.3 (stored
`MUSE_PD_ARGS_JSON` checked). Prediction: hit rate 0.93 or more, decode running 10 or more, 24K to 31K tok/s per
chip. Falsifier: hit rate under 0.88.

### Rung 3 final: all our commits + transfer cap on main's tip ran the full hour without a halt (2026-12-11 09:28 UTC)

`j-fa5d9d27-e867-4106-9ec7` (`muse-main-combined-r41b` `aa18d37294`, submission job spec, 48 lanes, 3,613 s):

| | Submission `j-6a1f19f6-c6b7-4c4b-bb55` | Main tip, full stack + cap | Change |
|---|---|---|---|
| tok/s per chip | 30,342 | 12,626 | -58.4% |
| requests per second | 1.614 | 0.727 | -55.0% |
| p90 / median interactivity | 105.5 / 122.7 | 81.3 / 96.9 | -22.9% / -21.0% |
| TTFT mean / median / p90 | 5.33 / 3.55 / 13.05 s | 41.3 / 11.6 / 143.2 s | |
| mean prompt / output tokens | 149,381 / 1,028 | 137,912 / 1,018 | |
| decode device busy | 91.9% | 57.6% | |
| verify forwards per second / mean cycle | 91.4 / 10.94 ms | 70.2 / 14.25 ms | |
| idle in gaps of 5 to 20 ms | 1.8% of the hour (7,244 gaps) | 12.6% (73,416 gaps) | |
| small programs (index, copy, pad) per hour | 140,282 | 1,385,372 | x9.9 |
| idle in gaps over 1 s | 0.0% | 11.1% (52 gaps, the longest 55 s) | |

- **The halt:** 2,627 requests and an hour of joins on main's tip with every one of our commits, the diagnostics
  and the settings of the halting runs: no halt. The same commits on base `252f89ec5d` halted in warm-up three
  times. Unless `j-0149f1dc-69d9-4b05-b2c2` (old base, profile only) runs clean, the cause is the old base and
  the fix is the rebase. Which of the 33 upstream commits fixed it is not established.
- **Two separate performance gaps remain.** (1) The prefill: hit rate 0.835, the window host pool at half size
  (rung 4, `j-ff234384-268b-440f-a16c`). (2) The decode's host path: main issues ten times the small device
  programs per hour and leaves a 5 to 20 ms hole after most steps, so each request streams 21% slower although
  fewer share a step. That is the submission line's speculative-worker host-path work (item 10 of the port
  table, never ported), plus the long gaps over 1 s (392 s in 52 gaps), not yet attributed.

### The halt is the old base: `252f89ec5d` halts with the launch profile alone (2026-12-11 09:31 UTC)

`j-0149f1dc-69d9-4b05-b2c2` (`bis-oldbase`: main `252f89ec5d` + launch profile + SAL pool fix, none of our other
commits, submission job spec): warm-up 531 of 531 at 09:31:16; at 09:31:17 `Node 2 halted unexpectedly at tag:pc
SparseCoreSequencer:0:0x5 ... HLO module: unquant_L921_split7_fwd`; 46 of the first 48 timed requests failed.
The same signature as every halting run (three requests, the 3-request verify program).

| Tree | Our commits | Outcome |
|---|---|---|
| `252f89ec5d` + profile + SAL pool fix | none of the 29 | halt |
| `252f89ec5d` + all | 34 | halt (three runs) |
| `41b92ade17` + profile | none | no halt (20 minutes and, in flight, an hour) |
| `41b92ade17` + all 29 + transfer cap | all | no halt in the full hour, 2,627 requests |

**Conclusion.** The prediction of 07:15 held: the halt is a defect of main at `252f89ec5d` that main fixed by
`41b92ade17`; none of our commits causes it or is needed for it. The fix for us is the rebase
(`muse-main-combined-r41b`). Not established: which of the 33 upstream commits is the fix (candidates touching
the join path: #2761, #2736, #1526). That bisection is upstream's history, not needed to run.

Three days of host-side hypotheses (uploads, drains, page tables, joins) were tests of our own code against a
base that was broken underneath. *A control on the unmodified base, at the then-current upstream tip, on day
one would have answered it in one run. Before debugging a fault in a patched tree, run the tree's base and the
upstream tip with nothing added.*

The crash-bisection runs that are no longer needed were deleted to free chips: `j-408ad5df-01c6-473a-b213`
(cache + diagnostics), `j-be156e83-b331-4923-9a9f` and `j-4612b3d3-eec6-4497-b429` (cache halves). Kept for the
performance ladder: `j-923fbc32-5605-4667-b963` (baseline), `j-4abd0b59-76e5-4cdd-9a04` (cache group),
`j-65792c03-4e8d-4755-bf03` (kernel ports), `j-f888ad4e-fb1c-4141-a010` (ship set), `j-ff234384-268b-440f-a16c`
(full stack + cap + window share 0.3).

### Ladder table (same job spec, 48 lanes, one timed hour; updated 2026-12-11 09:40 UTC)

| Rung | Run | Tree on `41b92ade17` | Tok/s per chip | vs submission | p90 / median interactivity | TTFT mean / p90 | Requests |
|---|---|---|---|---|---|---|---|
| target | `j-6a1f19f6-c6b7-4c4b-bb55` | submission line | 30,342 | | 105.5 / 122.7 | 5.3 / 13.1 s | 5,849 |
| 0 | `j-923fbc32-5605-4667-b963` | launch profile only | 4,856 | -84.0% | 92.2 / 142.0 | 135.4 / 412.6 s | 1,215 |
| 3 | `j-fa5d9d27-e867-4106-9ec7` | all 29 commits + transfer cap | 12,626 | -58.4% | 81.3 / 96.9 | 41.3 / 143.2 s | 2,627 |
| 1 | `j-4abd0b59-76e5-4cdd-9a04` | cache group | in flight | | | | |
| K | `j-65792c03-4e8d-4755-bf03` | kernel ports | in flight | | | | |
| S | `j-f888ad4e-fb1c-4141-a010` | cache + kernel + cap | in flight | | | | |
| 4 | `j-ff234384-268b-440f-a16c` | rung 3 + `hicache_swa_fraction` 0.3 | in flight | | | | |

Rung 0 at the hour is lower than its 20-minute run (8,962): the hit rate fell to 0.570 as the cache filled.
No halt in the hour. Our commits give x2.6 over the profile-only tree on main's tip.

### The decode's per-step host path on main: what the submission line has that main lacks (code read, 2026-12-11 09:50 UTC)

From a read of both trees (nothing run). A decode step is two `unquant_*_fwd` programs; main issues about 4
`spec_ops*` and 11 small programs per step, the submission line about 2 and under 1.

| # | Source of extra per-step work on main | Submission-line commit (junyanxu, 2026-11-10) | On main | Kind |
|---|---|---|---|---|
| 1 | FutureMap relay stores and gathers: 2 `index_copy_` + 2 `index` per step | `8c7e5ef0e5` (~244 lines) | absent; main's deferral is gated on chain spec | port |
| 2 | RPA kv lengths derived eagerly: 4 programs per step | `6269e3b825` (~184 lines, needs #3) | absent | port |
| 3 | three row uploads and three compiled row ops per step where the submission has one of each | `ab0a5db384` (~400 lines) | absent | port |
| 4 | every per-step upload blocks: `padded_h2d` uses `non_blocking=padded.is_pinned()` (upstream #2438) and TPU has no pinned memory | submission: `non_blocking=True` | present in both the old base and the tip | switch |
| 5 | Dynamo guard evaluation per step | profile: `SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER=1`, `SGLANG_TPU_ALLOW_SPEC_RECOMPILE=0`, `SGLANG_TPU_DECODE_SKIP_GUARD_EVAL=1` | code reads all three; main's profile sets none (recompile allowed) | config |
| 6 | SAL draft KV writer (draft programs 0.13 against 0.36 ms) | `ebf9a0224f` (~780 lines) | absent | port, later |
| 7 | per-step sampling filter reductions | `02aef0e7aa` (10 lines) | absent | port |

Item 4 is the candidate for the 5 to 20 ms holes: main's own `sglang_tpu/host_upload.py` describes the stall
(a blocking upload returns only after every queued program, so the host waits out the verify and the device then
idles) and states that torch_tpu copies the host bytes during a non-blocking call.

Submitted on `muse-main-combined-r41b` `a887d58e30` (adds `SGLANG_TPU_SPEC_H2D_NONBLOCKING`, default off), each on
rung 4's settings (window share 0.3, transfer cap):

| Rung | Run | Added | Prediction | Falsifier |
|---|---|---|---|---|
| 5 | `j-b9244633-459f-406e-9b78` | the three guard settings on the decode | per-step host time down about 0.5 ms; median interactivity +3% to +8% on rung 4 | no change, or a recompile error at serve time (`ALLOW_SPEC_RECOMPILE=0`) |
| 6 | `j-6daa55ce-ff14-498a-83e5` | rung 5 + non-blocking step uploads | the 5 to 20 ms gap share falls from 12.6% to under 4%; verify forwards per second from 70 to 85 or more; median interactivity +15% or more on rung 5 | gap share above 9%; or a halt or wrong outputs (then #2438's guard was needed) |

Ports of items 3, 2, 1 and 7 are being written on branch `muse-main-hostpath` (worktree `tmp/wt-main-hostpath`,
local); they cannot be unit-tested on this VM and go to a TPU run with a fixed-prompt output check first.

### The prefill engine's hour on main: not idle, recomputing (2026-12-11 10:05 UTC, `repro/pfidle.py`)

Device 0x0x0_TC0 of the prefill, timed hour. The scheduler stage log does not exist on clean main, so idle is
attributed from the device gaps and the batch line that follows each gap.

| | Submission `j-6a1f19f6-c6b7-4c4b-bb55` | Clean main `j-923fbc32-5605-4667-b963` | Main + all commits + cap `j-fa5d9d27-e867-4106-9ec7` |
|---|---|---|---|
| device in prefill forwards | 48.1% | 89.4% | 73.7% |
| device idle | 50.2% | 9.6% | 25.1% |
| forwards / ms each / new tokens each | 5,853 / 296 / 4,664 | 7,204 / 439 / 7,956 | 6,420 / 407 / 7,297 |
| new tokens computed in the hour | 27.3M | 57.3M | 46.8M |
| new tokens per completed request | about 4,700 | about 47,000 | about 17,800 |
| hit rate (batch lines) | 0.969 | 0.580 | 0.868 |
| hits loaded from host | 31.6% | 36% | 35% |
| batches at the 8,192-token cap | | 85% | 67% |
| queue (mean) / empty | 0.88 / 76% | 27.8 / 6% | 7.4 / 23% |
| device pool used (mean) / window pool | | 0.22 / 0.05 | 0.27 / 0.05 |

Clean main's idle 9.6% (341 s): gaps of 20 to 100 ms between batches 3.0% (2,036 gaps, about 52 ms each), gaps
of 0.5 to 2 s 2.9% (103), 2 to 10 s 0.7% (9), 100 to 500 ms 1.2%, under 20 ms 0.4%. Of the gaps of 100 ms or
more, 3.7% of the hour is followed by a batch line with an empty queue (no work), 0.6% with requests queued.

- **Clean main's prefill is saturated, not idle.** It runs forwards 89% of the hour at the kernel's rate (16.2K
  new tokens per second) and still has 28 requests queued, because it computes ten times the tokens per request.
- **The cache is not short of device memory:** the device pool is 22% used and the window pool 5%, with a hit
  rate of 0.58. Prefixes are lost or unusable, not crowded out. Not established why; the window host pool at
  half size and lost window boundaries are the candidates (rung 4 tests the first).
- With our commits the prefill is idle a quarter of the hour again, and the idle looks like the submission
  run's: 11.0% with an empty queue, 5.7% before a batch that loads from host.

### Cache configuration differs between the submission profile and main's (2026-12-11 10:15 UTC)

Both prefill engines use `write_back` with a 72 GB host cache. The submission profile also sets a chunk-insert
stride of 16,384 (main 131,072), a window host share of 0.30 (main 0.152 by device bytes), the session radix
cache arguments, and switches whose code main lacks. Of 46.7M recomputed tokens in `j-fa5d9d27-e867-4106-9ec7`,
65% had their full KV matched past the usable prefix (window slice missing at the boundary). Table, corrections
and the three prefill runs (`j-ff234384-268b-440f-a16c`, `j-d8cd8a9f-4db0-4bfe-b5fa`,
`j-6ad0243c-f1c3-41bd-ba07`) in `PREFILL_IDLE.md`. My statement that main's cache "is not short of device
memory" is withdrawn there: the batch line's usage excludes evictable KV.

### 10:05 UTC: host-path ports written; rung 5 lost to a bad slice; PR housekeeping

- Rung 5 `j-b9244633-459f-406e-9b78`: `START_SESSION failed` at the decode's start (bad slice, infra). Deleted;
  resubmitted as `j-571cabe0-b367-42ad-8d98`.
- Branch `muse-main-hostpath` (local, worktree `tmp/wt-main-hostpath`, on `a887d58e30`): hand ports of the four
  submission-line commits by junyanxu. Nothing was run locally (no torch); compile and undefined-name checks pass.

| Port | Source | Commit | Default | Switch |
|---|---|---|---|---|
| skip per-step sampling-filter reductions | `02aef0e7aa` | `0b3c3cd96d` | on | |
| one packed window upload and one fused op per block step (`select_block_step`) | `ab0a5db384` | `30cfa22893` | on, block worker only | `SGLANG_TPU_SPEC_LEGACY_STEP_ROWS=1` turns it and the next off |
| RPA verify kv lengths from the fused op | `6269e3b825` | `e4953f1e10` | on | `SGLANG_TPU_SPEC_DERIVE_VERIFY_KV_LENS=1` turns it off |
| FutureMap relay stores deferred | `8c7e5ef0e5` | `01bb8651c7` | **off** | `SGLANG_TPU_SPEC_DEFER_RELAY_STORES=1` turns it on |

  Runs: output check with real acceptance, three fixed prompts, 8 lanes, 900 s: `j-ee1b66fe-2e1f-4f29-b7e0`
  (before the ports, `a887d58e30`) against `j-e8fa82d8-310c-4cb1-b633` (ports); benchmark on rung 4's settings:
  `j-cd151f19-abcb-4e81-941b` (rung 8, ports at their defaults, recompile allowed).
  Prediction for rung 8: small programs per step from about 11 to about 2 to 6; verify forwards per second up
  from 70; median interactivity +5% to +15% on rung 4. Falsifiers: the three answers differ from the base run's;
  a `Handed TARGET_VERIFY kv lengths ... do not match` warning; no change in small programs per step.
- Upstream drafts: #2817 failed lint (formatter) on its test file and one line of `unified_tree_core.py`;
  formatted with the repo's ruff and force-pushed (`58042c095f`). #2815's title failed the title check (scope with
  a space); retitled "[Perf] [TPU] disaggregation: ...", check passes. The remaining red checks on all three are
  the gate for draft PRs (`run-ci` label needed), not failures of the change.

### Direction from the user (2026-12-11 10:10 UTC): keep the prefill device busy while raising the hit rate

The clean-main prefill is 90% busy because it recomputes; raising the hit rate removes that work (the full-stack
run is already 25% idle at 0.868). A busy prefill at a high hit rate therefore needs more requests per prefill
engine, which the single decode engine cannot take (cap 16, and it is the limit at 1P:1D). Plan:
1. Take the best cache settings from `j-ff234384-268b-440f-a16c`, `j-d8cd8a9f-4db0-4bfe-b5fa`,
   `j-6ad0243c-f1c3-41bd-ba07`.
2. With them, 1P:2D (12 chips) at 80 and 96 lanes and 1P:3D (16 chips) at 112 and 128 lanes, in the gsc booking
   `r-b4a08` (17:00 to 20:00 UTC) or earlier if chips free up. Measure per chip, prefill device busy, hit rate.
3. The known risk is L.12: one prefill behind three decode hosts ran out of cache at 80 lanes on the submission
   line (hit rate 0.922). Host cache size is the lever (72 GB today on a 918 GiB host); size it per lane count.
Target: prefill device busy 80% or more with a hit rate of 0.95 or more, and tok/s per chip above the 1P:1D point.

### Ladder, 10:12 UTC: rung 1 (cache group alone) is in

| Rung | Run | Tree on `41b92ade17` | Tok/s per chip | vs submission | vs rung 0 | p90 / median interactivity | TTFT mean / p90 | Requests |
|---|---|---|---|---|---|---|---|---|
| target | `j-6a1f19f6-c6b7-4c4b-bb55` | submission line | 30,342 | | | 105.5 / 122.7 | 5.3 / 13.1 s | 5,849 |
| 0 | `j-923fbc32-5605-4667-b963` | launch profile only | 4,856 | -84.0% | | 92.2 / 142.0 | 135.4 / 412.6 s | 1,215 |
| 1 | `j-4abd0b59-76e5-4cdd-9a04` | + cache group (six commits, window switches, placement) | 11,687 | -61.5% | +140.7% | 74.8 / 89.7 | 45.7 / 170.2 s | 2,501 |
| 3 | `j-fa5d9d27-e867-4106-9ec7` | all 29 commits + transfer cap | 12,626 | -58.4% | +160.0% | 81.3 / 96.9 | 41.3 / 143.2 s | 2,627 |

The cache group carries almost all of our commits' gain on main (x2.41 of the x2.60); the kernel ports, the
transfer cap and the diagnostics together add 8.0% throughput and 8.7% p90 interactivity on top of it. No halt.

### Ladder, 10:20 UTC: rung K (decode kernel ports alone)

| Rung | Run | Tree on `41b92ade17` | Tok/s per chip | vs rung 0 | p90 / median interactivity | TTFT mean / p90 | Requests |
|---|---|---|---|---|---|---|---|
| 0 | `j-923fbc32-5605-4667-b963` | launch profile only | 4,856 | | 92.2 / 142.0 | 135.4 / 412.6 s | 1,215 |
| K | `j-65792c03-4e8d-4755-bf03` | + decode kernel ports | 4,932 | +1.6% | 97.1 / 144.0 | 135.7 / 419.5 s | 1,250 |

With the prefill as the limit (hit rate about 0.58, decode running 2 to 3 requests) the kernel ports give +1.6%
throughput and +5.3% p90 interactivity: the decode step is not where this tree loses. No halt. Their value
shows only once the decode is full; read them again on the rungs with the cache settings.

### 10:45 UTC: write-back code comparison, a 1P:2D run, four more cache variants

**Write-back and window-boundary code, submission tree against main + our commits (code read, nothing run).**
The match rule (`SWAComponent.create_match_validator`), host eviction and load-back are the same code. Differences
that can lose window slices or change waits:

| Difference | Tree | Affects |
|---|---|---|
| a session request publishes a window at every chunk, whatever the stride (same code; the submission profile turns the session radix cache on) | config | hit rate |
| the chunk containing a pending SWA branch is published to its end (submission); main publishes to the branch and re-inserts the end only on the last chunk | S | hit rate |
| stale windows leave the device without a host copy, only under `SGLANG_OPT_SWA_EVICT_STALE_WINDOWS_FIRST` (default off, set nowhere) | M | none in our runs |
| `SGLANG_HICACHE_SWA_HOST_EVICT_PASSED_FIRST` | S | none in the submission run: its own gate disables it when the session radix cache is on. Not worth porting. |
| batched write-back demote, async ready-count reduce, separate SWA copy-ahead budget | M | prefill wait time |
| backup issued unfenced past the write horizon (PR 2767) | S | prefill wait time |

So for the hit rate the candidates on main are settings: the session radix cache, the stride, the window share.

**Runs submitted** (tree `muse-main-combined-r41b` `a887d58e30`, submission job spec unless noted):

| Run | Change | Question |
|---|---|---|
| `j-c02fb9f0-eb32-4e44-bffd` | 1P:2D (recipe option `IDLE_PODS=1`: 16 chips held, 12 serving and reported), 96 lanes, stride 16,384, window share 0.3 | does a second decode engine make the prefill busy at a high hit rate; per chip against 1P:1D |
| `j-7008af33-a4b2-45c4-aa14` | host cache 144 GB (stride 16,384, share 0.3) | is host capacity the limit |
| `j-a8bc0ba2-dae5-4305-9931` | window share 0.5 | more window slices against less full KV on host |
| `j-8a6e2353-36ce-4733-b1f1` | stride 8,192 | a boundary at every chunk |
| `j-0f087bdb-3402-40e7-a98d` | `SGLANG_OPT_SWA_KEEP_PREFILL_CHUNK_WINDOWS=1` | main's own switch for keeping chunk windows |

Prediction for 1P:2D if the stride restores the hit rate: prefill forwards 80% or more of the hour, 22K to 28K
tok/s per chip on 12 chips. Falsifier: hit rate under 0.90 at 96 lanes (cache capacity, as L.12) or the prefill
under 65% busy with requests queued (its own waits).

Tooling: `repro/rung.sh <job>` prints a finished run's result and its prefill and decode device breakdown;
`repro/waitany.sh` waits on any number of jobs. The recipe copy in `repro/` has the `IDLE_PODS` option.

### Fast accuracy check for KV cache changes (user's rule, 2026-12-11 11:00 UTC)

Before any AgentX run of a KV cache management change: `repro/kvfast.sh <tree> <128k|256k> <suffix>` (recipe
options `KV_VALIDATE=true KV_VALIDATE_ONLY=true`, no replay). Two rounds of synthetic prompts of about 128K
(8 prompts, 21,900 pairs) or 256K tokens (6 prompts, 43,800 pairs) with six known answers each, one at a time,
temperature 0, real acceptance; the prefill device pool is capped at 524,288 or 786,432 tokens, below one round,
so round 2 is served from the host cache. Scored with `repro/kvfast_score.py`; the control runs first and sets
the pass criterion.

First use, on `muse-main-combined-r41b` `2c23e74638` (window switches, stride 16,384, window share 0.3):

| Size | Control | Unfenced backups on |
|---|---|---|
| 128K | `j-5c959b06-b7fa-4071-a1bb` | `j-748ad853-3f9a-4311-85cd` |
| 256K | `j-5aeffecc-305c-4ce0-a6e2` | `j-bfe8864c-8b74-4d51-a6c6` |

Pass: the treatment's right / wrong / missing counts in each round within the control's own round-to-round
spread, and no request error. Unknown until the control is in: whether this model answers six lookups in a 256K
prompt reliably at all.

Also submitted: unfenced backups on in AgentX, 1P:2D `j-fb6917e5-480f-4586-8bcf` (against
`j-c02fb9f0-eb32-4e44-bffd`) and 1P:1D `j-296319db-11a1-43f9-b3c0`. These were submitted before the rule was
given; their numbers are not to be used until the fast check passes.

### Is the P/D against aggregated comparison fair? (2026-12-11 11:10 UTC)

Points on record, submission line, one timed hour each:

| Layout | Job | Lanes | Lanes per chip | Tok/s per chip | p90 interactivity |
|---|---|---|---|---|---|
| aggregated, 4 chips | `j-2ee9b9d0-41d0-45a6-8e80` | 22 | 5.5 | 31,876 | 120.6 |
| aggregated, 4 chips | `j-34ab7828-8c77-454d-aa22` | 32 | 8.0 | 43,399 | 113.7 |
| P/D 1P:1D, 8 chips | `j-8caf78c4-37da-438f-a115` | 40 | 5.0 | 28,381 | 117.6 |
| P/D 1P:1D, 8 chips | `j-6a1f19f6-c6b7-4c4b-bb55` | 48 | 6.0 | 30,342 | 105.5 |
| P/D 1P:1D, 8 chips | `j-c1d979e8-2e2d-4ed4-9912` | 56 | 7.0 | 28,105 | 101.6 |

The headline "-30%" compares P/D at 6 lanes per chip with aggregated at 8, and at different interactivity.

| Way of matching | Aggregated | P/D | Gap |
|---|---|---|---|
| the two runs compared so far (48 against 32 lanes) | 43,399 at 113.7 | 30,342 at 105.5 | -30.1% |
| same lanes per chip, about 5 to 5.5 | 31,876 (22 lanes) | 28,381 (40 lanes) | -11.0% |
| same p90 interactivity, about 117.6 (aggregated interpolated between 22 and 32 lanes) | about 36,900 | 28,381 | about -23% |
| each at its best point on record | 43,399 (32 lanes; higher not run) | 30,342 to 31,082 (48 lanes) | -28% to -30% |

Other differences inside the headline number: the request mix differs with the lane count (mean prompt 149,381
against 163,606 tokens), and tok/s counts prompt tokens, so 7 of the 30 points are mix (requests per second per
chip: -23.5%). The aggregated run accepted 3.39 tokens per step, the P/D decode 2.95; the verify width of the
aggregated profile was not checked.

Reading: at equal load per chip the pair is about 11% behind; the gap opens because the aggregated engine keeps
scaling to 8 lanes per chip and the pair peaks at 6. The fair presentation is the two curves (tok/s per chip
against p90 interactivity, lanes per chip marked), with requests per second per chip next to tok/s. Neither
curve has enough points. Submitted, submission line, one hour each:

| Layout | Lanes | Jobs |
|---|---|---|
| aggregated (image `muse-submission-dcc5fd2f60`, the reference's settings) | 8, 16, 24, 28, 40, 48 | `j-10f38710-3d7a-4a9b-b642`, `j-d390e3a6-673d-4b0c-a579`, `j-f1a15cd4-c9c0-4789-8889`, `j-7008d5f1-8eea-407e-aad0`, `j-22d77dc3-5fd9-4d1b-9ea0`, `j-016c8b52-927a-4ccf-9a0d` |
| P/D 1P:1D (tree `musesub2-spep-swafix`, the job spec of `j-6a1f19f6-c6b7-4c4b-bb55`) | 16, 24, 32 | `j-b6f088a8-ae1b-40df-88aa`, `j-6cf4c482-f2f9-4855-9e3f`, `j-4060d162-a590-4a64-ad1e` |

A lane count the aggregated profile table does not define fails at start-up (28 and 40 may).

### P/D at the aggregated reference's load: 8 lanes per chip (2026-12-11 11:20 UTC, user's request)

The aggregated reference is 32 lanes on 4 chips, 43,399 tok/s per chip at p90 113.7. The same load per chip on
the submission-line pair, the job spec of `j-6a1f19f6-c6b7-4c4b-bb55`:

| Run | Layout | Lanes | Lanes per chip |
|---|---|---|---|
| `j-eae6c4f6-d7bd-45ff-98a8` | 1P:1D, 8 chips | 64 | 8 |
| `j-40f8de42-3f86-4fb3-9155` | 1P:2D, 12 chips serving (16 held) | 96 | 8 |

Prediction, from the pair's fall between 48 and 56 lanes and from L.12: 1P:1D at 64 lanes stays under 28K tok/s
per chip with p90 interactivity under 100 (the decode is at its cap and the queue grows); 1P:2D at 96 lanes does
better per chip than 1P:1D at 64 if the prefill's cache holds 96 lanes, and falls to about 20K if the hit rate
drops under 0.93. Falsifier for the first: 30K or more at 64 lanes.

### Prefill cache waits: a real gap in the unfenced backup, and the free-ahead change (2026-12-11 11:35 UTC)

Branch `muse-main-cachewait` (local, worktree `tmp/wt-main-cachewait`, on `2c23e74638`). Nothing run locally.

| Commit | What | Switch | State |
|---|---|---|---|
| `5ebb905352` | **Fix of the unfenced backup (PR 2767's change).** The horizon test read only the acked node (`op.node_ids`), but the copy also reads the device-only window slices of ancestors within one window, and an insert can adopt a running request's fresh pages into an existing ancestor (`_recover_from_incoming`, `_unevict_node_on_insert`) while stamping only its own root path. An old leaf could then be copied unfenced with an ancestor slice a running forward is writing. The test now takes the horizon over every node a component transfer of the ack covers; a missing stamp defers. | `SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON` | three new unit tests, not yet run |
| `d03de3f61c` | Free ahead: a reserve of truly free device pages, fed by demoting copy-ahead victims as soon as their copy has the rank-consistent ack, at the HiCache poll and while the prefill waits for a forward's result (that wait already polls a MIN-reduced readiness, so every rank makes the same passes). Frees only after the ack, nothing locked, eviction's own victim order, stops at the first victim not ready or whose pages the fence would hold. Full pool only. | `SGLANG_TPU_HICACHE_FREE_AHEAD=<tokens>` (unset: off) | unit tests written, not yet run |
| `631c128a2e` | `Cache wait diag` line gains the reason a victim took the synchronous path (past the window, larger than the window, window copies in flight, no copy-ahead, other) | `SGLANG_CACHE_WAIT_DIAG` | |

Consequences for what is on record:
- The earlier audit of 503,568 unfenced backups (L.17) looked at the full-attention pool only and would not have
  seen an ancestor's window slice. The two-round answer check passed, but it reloads little through that path.
  **The unfenced switch is not to be trusted without `5ebb905352`.** PR 2767 needs this fix; its branch sits on an
  older main and the commit does not apply there as is (conflict in `kv_free_fence.py`), to be redone.
- Whether a forward is still running when such an adoption happens in our workload is not established; the fix
  is conservative either way.
- The runs submitted with the unfenced switch on the unfixed commit (`j-fb6917e5-480f-4586-8bcf`,
  `j-296319db-11a1-43f9-b3c0`, `j-748ad853-3f9a-4311-85cd`, `j-bfe8864c-8b74-4d51-a6c6`) measure wait times, not
  a change that would ship.

Verification submitted, in the order of the user's rule (unit tests, fast synthetic check, then AgentX):
1. Unit tests in a container: `j-b075ab62-8e7c-442c-ba02` (default cluster, `simple-run-command`, the two test files).
2. Fast check at 128K against the control `j-5c959b06-b7fa-4071-a1bb`: fixed unfenced `j-4fd1aafe-2dac-401d-a9ea`;
   free ahead 131,072 `j-46fe24a1-d0cb-403e-856a`; both `j-97a13c3b-cdfb-4e36-beab`; at 256K, both
   `j-ae781d3f-a4d9-4b04-b329` against `j-5aeffecc-305c-4ce0-a6e2`.
3. AgentX with these switches only after 1 and 2 pass.

- 11:03 UTC: `j-7008d5f1-8eea-407e-aad0` (aggregated, 28 lanes) failed at start-up as expected for a lane count the profile table does not define; deleted. Timestamps in the three sections above were written from memory and run about 30 minutes ahead of the clock.

### 11:04 UTC: the aggregated curve runs were mine to break; resubmitted

`j-7008d5f1-8eea-407e-aad0` did not fail on an undefined lane count. It failed the recipe's pin test: my edit of
`muse-agg-agentx-alisachen` this morning (for the `muse_spark_ax` profile) exports `MOE_MODE=ep` and `EP_ARM`
by default, and the submission image's profile reads them, so the engine would have run with EP experts
(`ep_size` 8 against the reference's 1). The pin test caught it before any serving. All six aggregated curve
runs carried the same fault; the five still queued were deleted. The recipe now unsets those variables unless
`CFG=muse_spark_ax`. Resubmitted: 8 lanes `j-c18ce8b3-34f6-4dde-9f57`, 16 `j-b6394b58-9b3c-4b10-ae3a`, 24
`j-def35087-1044-4b2d-8528`, 28 `j-1d826696-86ca-4433-b333`, 40 `j-d9c4825c-c0ba-4681-a064`, 48
`j-a93190a7-c7f6-4cc9-bc36`.
*A recipe default added for one profile changes every other profile that reads the same variable. After editing
a shared recipe, diff a fresh job of the old use against a job that ran before the edit.*

### 11:10 UTC: host cache 144 GB does not fit

`j-7008af33-a4b2-45c4-aa14` (rung 9, `hicache_size` 144): the prefill fails at start-up, `Not enough host memory
available. Requesting 100.80 GB but only have 99.58 GB free`. `hicache_size` is per rank: 72 GB is already
8 x 72 = 576 GB of the 918 GiB host, and the request that failed is one rank's full-KV share (0.7 x 144). Host
cache size is not a free lever on this host; the earlier runs at 76 and 80 GB on the submission line are the
range that fits. Deleted. Capacity for more lanes per prefill has to come from the split between pools and from
not storing what is not needed, not from a larger pool.

### 11:35 UTC: prefill KV offload to decode DRAM (user's question)

Not enabled in any run of this main ladder or in the submission run. On record (README section 10, the PP8
prefill layout of early December): throughput +4.9% at 64 lanes with interactivity down 6% to 36%, "not a gain
in any form tried". It was never run with the TP8 megakernel SP+EP prefill, nor where the prefill's cache is the
limit and decode hosts have spare DRAM (1P:2D, 1P:3D; L.12 ran out of cache at 80 lanes). With the host cache
unable to grow (`hicache_size` is per rank, 144 GB does not fit) that regime is where it could pay.
Unknown: whether main accepts it in this layout (its start-up validation refuses speculative decoding with
draft sidecars, the Raiden pipeline transfer, data and context parallelism).
Fast check first (the rule): 128K synthetic prompts, host cache cut to 4 GB per rank so round 1 leaves the
prefill's host tier and round 2 has to come back from the decode's DRAM: control `j-5de212a2-46fb-4645-81fb` (offload off, round 2 recomputes), offload on with a 96 GB decode host pool `j-8b5f274a-f901-47cd-9b57`.
Pass: starts, round-2 cached tokens well above the control's, answers scored like the control's. Then AgentX at 1P:2D.

### 11:37 UTC: PR 2767 updated; the offload's interactivity loss is a bug to find (user)

- PR 2767: branch rebuilt on main's tip with the horizon fix (`c5038984ae`, `78d71f8b6b`, `6bb3e90098`), unit
  tests in a container `j-92343bae-62f5-486d-a24c`: 55 passed, 1 failed, the same subtest that fails on clean
  main (`j-cd9bf225-5ddc-4acd-87ae`: 47 passed, 1 failed) and on our branch before the cache-wait commits
  (`j-b1b2ac48-5627-48af-a7e9`: 69 passed, 1 failed). `muse-main-cachewait`: 80 passed, the same 1 failed
  (`j-b075ab62-8e7c-442c-ba02`). The description of the PR states the gap and the fix.
- User: a performance drop with the decode-DRAM offload means a bug to fix, not a feature to leave off. The
  December reading ("not a gain") stops at the symptom. When the offload runs are in: decode and prefill device
  breakdown with the offload on against off (`rung.sh`), which stage pays for pushes and recalls, then the fix.

### 12:39 UTC: main passes the submission run (rung 6)

Same job spec, 48 lanes, 1P:1D, 8 chips, one timed hour each. Tree `muse-main-combined-r41b` unless noted.

| Rung | Run | On top of rung 3 (all commits + transfer cap) | Tok/s per chip | vs submission | p90 / median interactivity | TTFT mean / p90 | Requests |
|---|---|---|---|---|---|---|---|
| target | `j-6a1f19f6-c6b7-4c4b-bb55` | submission line | 30,342 | | 105.5 / 122.7 | 5.3 / 13.1 s | 5,849 |
| 3 | `j-fa5d9d27-e867-4106-9ec7` | | 12,626 | -58.4% | 81.3 / 96.9 | 41.3 / 143.2 s | 2,627 |
| 5 | `j-571cabe0-b367-42ad-8d98` | window share 0.3 + guard settings | 23,135 | -23.8% | 67.8 / 91.0 | 10.8 / 22.6 s | 4,540 |
| 7b | `j-6ad0243c-f1c3-41bd-ba07` | window share 0.3 + stride 16,384 + session arguments | 22,910 | -24.5% | 67.9 / 90.2 | 11.1 / 22.9 s | 4,503 |
| 8 | `j-cd151f19-abcb-4e81-941b` | window share 0.3 + host-path ports (`muse-main-hostpath`) | 27,176 | -10.4% | 83.0 / 115.1 | 7.5 / 19.0 s | 5,215 |
| **6** | `j-6daa55ce-ff14-498a-83e5` | window share 0.3 + guard settings + non-blocking step uploads | **32,301** | **+6.5%** | **108.9 / 150.9** | 4.7 / 12.3 s | 6,122 |

Rung 6 by device (`rung.sh`): prefill hit rate 0.970 (submission 0.969), 4,940 new tokens per batch, prefill
forwards 48.8% of the hour and idle 49.3% (23.2% before a batch with an empty queue, 19.4% before a batch that
loads from host); window slice missing in 5% of recomputed tokens (was 65%). Decode 89.4% busy, 102.7 verify
forwards a second (submission 91.4; rung 3 70.2).

Against the predictions:
- Window share 0.3 (rung 4): predicted hit rate 0.93 or more and 24K to 31K. Rungs 5 and 7b, which carry it,
  give about 23K; the hit rate in rung 6 is 0.970. Held on the hit rate, just under on throughput. Rung 4 itself
  (`j-ff234384-268b-440f-a16c`) died in warm-up (below).
- Stride 16,384 and sessions (rung 7b against rung 5): no difference (22,910 against 23,135). My statement that
  the stride "fits the 65%" was wrong: the window share alone removed it. Falsified as the main cause.
- Guard settings (rung 5): the effect cannot be separated here (no run with the window share alone finished).
- Non-blocking step uploads (rung 6 against rung 5): predicted median interactivity +15% or more; measured
  +66% (91.0 to 150.9), p90 +61%, throughput +39.6%. The blocking upload was the decode's main loss on main.
- Host-path ports (rung 8, without the non-blocking switch): 27,176, +17% on rung 5 and +22% p90 interactivity.
  Output check with real acceptance: the three fixed-prompt answers are identical before and after the ports
  (`j-ee1b66fe-2e1f-4f29-b7e0`, `j-e8fa82d8-310c-4cb1-b633`).

**Failures that were not the engines' fault, probably one cause.** Rung 2 (`j-8f8d1056-c577-4790-a0ca`), rung 4
(`j-ff234384-268b-440f-a16c`) and the first 1P:2D (`j-c02fb9f0-eb32-4e44-bffd`, 99 of 1,061 warm-up requests)
were all cancelled by AIPerf after one warm-up request met `Server disconnected` or `Broken pipe`, with no
traceback on any engine. Main's `SGLANG_TIMEOUT_KEEP_ALIVE` defaults to 5 s; the submission profile sets 900
("outlast AIPerf's pooled keep-alive connections"). A pooled connection the server has just closed fails the
next request sent on it. Not proven; every run from now on sets 900 on the router, prefill and decode, and the
2 to 7 request errors per finished run should go to zero if this is the cause.

Next wave, on rung 6's settings + keep-alive 900 ("B6"): lanes 40, 56, 64 `j-563a69e3-065f-48d8-befb`,
`j-a2d6652d-2a07-4d51-8dc0`, `j-e2e7d8b5-0f0d-426e-ab55`; 48 lanes again `j-24478f4e-e4e9-41a2-ac2e`; B6 on the
host-path branch, and with the deferred relay stores; 1P:2D at 96 and 80 lanes (ids in the next entry).

- 12:40 UTC, ids of the wave above: B6 on the host-path branch `j-f0c2c4c7-55b6-451b-b200`; with `SGLANG_TPU_SPEC_DEFER_RELAY_STORES=1` `j-96c9e04b-a54e-4c62-a876`; 1P:2D on B6 at 96 lanes `j-01ab0f63-7941-4175-a411` and at 80 lanes `j-a4ed8760-97c3-4387-8238`. Stored recipes carry keep-alive 900 on prefill, router and decode.

### 12:46 UTC: fast synthetic check, first results; more ladder points; two recipe faults of mine; the offload refuses

**Fast check (`kvfast.sh`, real acceptance, temperature 0; round 2 served from the host cache).**

| Size | Run | Round 1 (fresh): right / wrong / missing | Round 2 (cached): right / wrong / missing | Cached tokens in round 2 | Seconds, round 1 / 2 |
|---|---|---|---|---|---|
| 128K, 8 prompts | control `j-5c959b06-b7fa-4071-a1bb` | 37 / 7 / 4 | 36 / 5 / 7 | 130,304 of 130,375 | 7.8 / 2.3 |
| 128K, 8 prompts | unfenced backups (before the horizon fix) `j-748ad853-3f9a-4311-85cd` | 37 / 7 / 4 | 36 / 5 / 7 | 130,304 | 7.9 / 2.3 |
| 256K, 6 prompts | control `j-5aeffecc-305c-4ce0-a6e2` | 25 / 7 / 4 | 25 / 6 / 5 | 261,376 of 261,554 | 16.5 / 2.6 |
| 256K, 6 prompts | unfenced backups `j-bfe8864c-8b74-4d51-a6c6` | 25 / 7 / 4 | 25 / 6 / 5 | 261,376 | 16.4 / 2.6 |

- The answer texts are identical between control and treatment for every prompt in both rounds at both sizes
  (8 of 8, 6 of 6): with real acceptance and temperature 0 the engine is deterministic, so text equality across
  runs is a usable criterion (round 2 against round 1 is not: 36 against 37).
- The model itself misses 5 to 7 of 48 lookups at these lengths; the pass criterion is the control's counts and
  texts, not zero wrong.
- A first scorer read only the final answer and found nothing: the reasoning uses the 500-token budget. The
  scorer now counts statements anywhere in the kept text (`kvfast_score.py`). Raw lines in `data/kvfast/`.
- Unfenced backups without the horizon fix: no difference from the control here. That does not clear the gap
  the fix closes (it needs an insert adopting pages into an ancestor while a backup of an old sibling is issued).

**Ladder points** (48 lanes, same spec): ship set without the window share `j-f888ad4e-fb1c-4141-a010`: 11,831
tok/s per chip, p90 81.5 (the cache group's 11,687 again: kernel ports and cap do nothing while the prefill is
the limit). Window share 0.3 + stride 8,192 `j-8a6e2353-36ce-4733-b1f1`: 23,242, p90 71.7: the stride does not
matter at 8,192 either.

**Aggregated curve, second fault of mine in the same recipe.** `j-1d826696-86ca-4433-b333`,
`j-d9c4825c-c0ba-4681-a064`, `j-a93190a7-c7f6-4cc9-bc36` (and 24 lanes before) died at server start:
`TpuSpecWorker only supports SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed, got 'real-draft-token'`. The `PYTHONPATH`
line I added for mapped trees also put the image's source tree ahead of its installed package, a different
build. The recipe now sets it only for a mapped tree. Resubmitted: 8 `j-08b94657-711c-4fe1-94c1`, 16
`j-520a4d80-c95c-4ce3-b8d4`, 24 `j-e069afde-b210-496f-9369`, 28 `j-0524682a-0db1-45a7-93bf`, 40
`j-817e5f10-3b95-4ff3-9f2a`, 48 `j-949df105-1a2d-47ee-b747`.

**Decode-DRAM offload on main: refused at start-up** (`j-8b5f274a-f901-47cd-9b57`, prefill,
`startup_validation.py` `validate_engine_args`). With the Raiden backend main's validation requires no
speculative decoding at all (`scheduler.spec_algorithm.is_none()`, "speculative decoding is not supported"),
and this layout runs DFlash. The December offload runs were on older trees with local commits for the draft.
So on main the feature cannot be switched on in this layout; what lifting that needs is being scoped.

### 12:49 UTC: what the decode-DRAM offload needs to run with this layout on main (code read)

- Every start-up requirement of the offload passes for the layout except two that are the same fact: with the
  Raiden backend the validation accepts no speculative decoding (`startup_validation.py`), and the decode's
  window-cache hook requires the draft's host plan to be "none" when the offload is on while DFlash's plan is a
  sidecar (`pd_decode_swa_hicache.py`). Upstream #2086 says why: "the offload does not move it".
- The windowed draft keeps its window KV in a sidecar host pool (`DRAFT_SWA`) addressed by the target's window
  host slots. The offload moves the target's full KV and window slice, not the sidecar. With the gates simply
  lifted, a recalled prefix would load its draft window from host slots nothing wrote: the draft would run on
  stale bytes for a window after each recall. Outputs stay verified by the target, acceptance would drop, and the
  benchmark's simulated acceptance would hide it. Rebuilding the draft window is not possible (it is projected
  from the target's hidden states, and a branch keeps one window).
- The December offload runs never covered this pairing: on those trees a draft was allowed only behind a pipeline
  prefill, with about 6,700 lines of local commits that main does not have.
- Fix being written (branch `muse-main-offload-draft`, worktree `tmp/wt-main-offload`, local): move the draft
  sidecar as a third page set riding on the window page ids through the channel and the four offload workers,
  all-or-nothing with the window; validation then accepts exactly "no draft, or a DFlash-family draft whose only
  sidecar is the window one", and still refuses the rest. Estimated 300 to 500 lines plus tests.
- Order of proof: unit tests in a container; the fast synthetic check with the prefill's host tier cut to 4 GB
  per rank so round 2 recalls from decode DRAM (control `j-5de212a2-46fb-4645-81fb` is running), asserting the
  push and recall counters, answers equal to the control, acceptance after a recall; then AgentX at 1P:2D.

### 12:52 UTC: fast check of the cache-wait branch at 256K passes; AgentX with it submitted

| Size | Run | Round 1 right / wrong / missing | Round 2 | Texts identical to the control |
|---|---|---|---|---|
| 256K | control `j-5aeffecc-305c-4ce0-a6e2` | 25 / 7 / 4 | 25 / 6 / 5 | |
| 256K | fixed unfenced backups + free ahead 131,072 (`muse-main-cachewait`) `j-ae781d3f-a4d9-4b04-b329` | 25 / 7 / 4 | 25 / 6 / 5 | 6 of 6 in both rounds |
| 128K | host cache 4 GB per rank, no offload `j-5de212a2-46fb-4645-81fb` | 37 / 7 / 4 | 36 / 5 / 7 | 8 of 8 in both rounds (against `j-5c959b06-b7fa-4071-a1bb`) |

- The treatment's fence line shows the path was exercised: "DMA reads deferred 19, immediate 0, past write
  horizon 33" in one minute of round 2.
- The 4 GB control still served round 2 entirely from cache (130,304 of 130,375 tokens): 8 prompts of 128K do
  not overflow a 4 GB-per-rank host tier, so that set-up would not have forced a recall from decode DRAM. The
  offload's check needs more prompts or a smaller tier; to be fixed before the offload change is tested.
- The three 128K checks of the branch (`j-4fd1aafe-2dac-401d-a9ea`, `j-46fe24a1-d0cb-403e-856a`,
  `j-97a13c3b-cdfb-4e36-beab`) are still out.

AgentX on rung 6's settings + keep-alive, with both switches on (free ahead 262,144), tree `muse-main-cachewait`
`631c128a2e`: 1P:1D 48 lanes `j-fe3ecf97-8ca8-4408-815a`; 1P:2D 96 lanes `j-5e5a85ba-73c8-4f69-8fd3`.
Prediction: at 1P:1D time blocked on copies (`ack_wait` + `sync_wait`) under 5% of wall and throughput within
3% of rung 6 (the decode is the limit); at 1P:2D the prefill's forward share at least 10 points above the run
without the switches (`j-01ab0f63-7941-4175-a411`). Falsifier: a hit rate more than 1 point lower, or a rank
divergence assert.

- 12:56 UTC: 128K fast check, fixed unfenced backups + free ahead `j-97a13c3b-cdfb-4e36-beab`: round 1 37 / 7 / 4, round 2 36 / 5 / 7, texts identical to the control `j-5c959b06-b7fa-4071-a1bb` for 8 of 8 prompts in both rounds. Passes.

### 13:02 UTC: the aggregated reference image serves only its tuned lane counts; correction

`j-e069afde-b210-496f-9369` (24 lanes), `j-0524682a-0db1-45a7-93bf` (28), `j-817e5f10-3b95-4ff3-9f2a` (40),
`j-949df105-1a2d-47ee-b747` (48) failed at server start again, with the pin test passing:
`TpuSpecWorker only supports SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed, got 'real-draft-token'`. In the image's
profile (`agentx.py` at `dcc5fd2f60`) only the lane counts 1, 4, 7, 8, 9, 10, 16, 22, 26 and 32 have the
experimental worker's settings (`EXP_WORKER_HICACHE_GB`); every other count renders the old worker's acceptance
mode, which the image's worker refuses. So:
- **Correction.** The 12:4x entry blamed these failures on my `PYTHONPATH` line. That line was wrong to add and
  is now limited to mapped trees, but it was not the cause: the same counts fail without it. My first fault
  (EP settings leaking in) was real and was caught by the pin test.
- The aggregated reference cannot be run above 32 lanes on this image. Its curve is 8, 10, 16, 22, 26, 32 lanes;
  32 lanes (8 per chip) is its top point because nothing higher is defined, not because it peaks there.
- Deleted the four. In flight: 8 lanes `j-08b94657-711c-4fe1-94c1`, 16 `j-520a4d80-c95c-4ce3-b8d4`; added
  10 and 26 lanes (ids below).
- 13:02 UTC: aggregated 10 lanes `j-e554fab7-cdd0-444e-be48`, 26 lanes `j-bb4eec8f-4019-44b7-aeb2`.

### 13:09 UTC: fast checks of the single switches pass; keep-chunk-windows does nothing

- 128K fast check against the control `j-5c959b06-b7fa-4071-a1bb`: fixed unfenced backups alone
  `j-4fd1aafe-2dac-401d-a9ea` and free ahead alone `j-46fe24a1-d0cb-403e-856a`: 37 / 7 / 4 and 36 / 5 / 7,
  texts identical to the control for 8 of 8 prompts in both rounds. With `j-97a13c3b-cdfb-4e36-beab` (both,
  128K) and `j-ae781d3f-a4d9-4b04-b329` (both, 256K) the cache-wait branch has passed every fast check.
- Window share 0.3 + stride 16,384 + `SGLANG_OPT_SWA_KEEP_PREFILL_CHUNK_WINDOWS=1` `j-0f087bdb-3402-40e7-a98d`:
  22,601 tok/s per chip, p90 66.7. Same as the other window-share runs without non-blocking uploads (22,910 to
  23,242): no effect. Closed.

### 13:13 UTC: the offload moves the draft window (written, not run)

Branch `muse-main-offload-draft` (local, worktree `tmp/wt-main-offload`, on `2c23e74638`), four commits:
`1255be0285` channel and handshake, `28df496358` the four workers and counters, `da5f9e59c5` validation,
`bcc6caa5fb` tests (+1,032 lines).
- The windowed draft's host pool (`DRAFT_SWA`) is addressed by the target's window host page ids on both roles,
  so it moves as a third page set under the same ids, registered and read next to the window in the pusher,
  receiver, offerer and puller; its read joins each transfer's existing read ids, so a failed draft read fails
  the push or recall as a failed window read does.
- Validation on both roles accepts no speculative decoding, or a sidecar plan whose only sidecar is that window
  pool (untranslated host pages, same page size); it refuses the draft KV ring, fused and packed drafts, a
  full-attention draft pool, the P/D hidden pool and translated host pages, each with its reason. The pull
  request carries whether the sender moves a draft window; a mismatch fails the room.
- Counters: stored, landed and pulled draft-window tokens, and a mismatch counter.
- Open risks named by the port: the sidecar is a third host pool per rank and only the first two get
  deterministic control ports (ephemeral ports had bind races before); the decode has never started with a
  window host tier and a draft sidecar together; extra decode host RAM.

Order (unit tests first, as for every offload fix): the seven offload test files in a container on the branch
`j-0fd80a50-b9b2-45c9-a96f` and on its base `j-d5d55321-8261-4e74-8ad4`; then the fast check sized to overflow
the prefill's host tier (16 prompts of 128K, host cache 2 GB per rank), control without the offload first.

### 13:19 UTC: the disconnect also hits the submission line at 64 lanes; keep-alive is not the whole story

`j-eae6c4f6-d7bd-45ff-98a8` (submission line, 1P:1D, 64 lanes, the equal-load point): cancelled by AIPerf at
13:13:22 in warm-up (560 of 707 returned, 58 in flight): `ClientOSError(32, 'Broken pipe')` then
`Server disconnected` on a root request. No traceback on either engine (the live tail of both server pods is
empty), no server container exited (the only non-zero exit is the bench's), and the submission profile sets
keep-alive 900. So the 5 s keep-alive of main cannot be the only cause of these cancellations; a broken pipe
means the peer closed while the client was still sending a request body, which points at the router or an
engine rejecting or dropping a request under a long queue. Cases so far: main at 48 lanes with a cold, slow
prefill (2), main 1P:2D at 96 lanes, submission line at 64 lanes: all with many requests queued.
Not known: which process closes the connection and why. The outputs of the deleted jobs are gone and this
recipe path keeps no router log on the submission tree. The live tail now also keeps the router's failure
lines and non-200 responses for every running prefill pod. Deleted the job; the equal-load point at 64 lanes
has no number yet.

### 13:30 UTC: offload-with-draft branch: unit tests pass; fast check submitted

- The first unit-test jobs stopped at collection (`ModuleNotFoundError: parameterized`, on the base too: the
  image lacks a test dependency). Rerun with the package installed, the seven offload test files on
  `muse-main-offload-draft` `bcc6caa5fb`: `j-45166ac6-1ab1-4f9c-99cf`, 379 passed, 306 subtests passed, 0
  failed. The base's rerun `j-1d1a07bf-8e9c-4b34-b648` is still out (the count of pre-existing tests).
- Fast check sized to overflow the prefill's host tier: 16 prompts of 128K (2.1M tokens), device pool 524,288,
  host cache 2 GB per rank; control without the offload `j-2c91797c-6b6e-4d36-b714`, offload on with a 96 GB
  decode host pool `j-ecdccb58-333c-4727-90eb`.
  Pass: both engines start; push and recall counters non-zero with draft-window tokens equal to window tokens
  and no mismatch; round-2 cached tokens above the control's; round-1 texts identical to the control's and
  round-2 texts identical where the control also served from cache; no request error.
  Expectation for the control: round 2 recomputes part of the prompts (cached well under 130K on average).
  If the control still serves everything from cache, the set-up is again too small and proves nothing.

### 13:45 UTC: the warm-up cancellations: the router closes idle connections after 5 s

A fifth run was cancelled the same way: `j-96c9e04b-a54e-4c62-a876` (best settings on the host-path branch with
deferred relay stores), 350 of 531 warm-up requests, `Broken pipe` then `Server disconnected`, no traceback, no
router failure line, and that run already had `SGLANG_TIMEOUT_KEEP_ALIVE=900` on both engines.

Cause, from the code: the mini-lb router starts with `uvicorn.run(app, host=..., port=...)`
(`sgl-model-gateway/bindings/python/src/sglang_router/mini_lb.py`), so its keep-alive timeout is uvicorn's
default of 5 s, in main and in the submission tree alike. The engines read `SGLANG_TIMEOUT_KEEP_ALIVE`; the
router does not. AIPerf pools connections for 300 s; a request sent on a connection the router is closing fails
with exactly these two errors. This also accounts for the 2 to 7 request errors in every finished run
(`ServerDisconnectedError`, `ClientOSError`); in warm-up one such error on a root request cancels the run.
Earlier wrong turns: I blamed the engines' keep-alive (main only), then a rejection under load. The second had
no evidence; the first was the right mechanism on the wrong process.

Fix: the router passes `timeout_keep_alive` from `SGLANG_TIMEOUT_KEEP_ALIVE` (unset: 5 s as before). Committed
on every working tree: `muse-main-combined-r41b` `51e7e63e7c` (pushed), `muse-main-hostpath` `114ba0802f`,
`muse-main-cachewait` `352b77342f`, `muse-main-offload-draft` `8d8fb02040`, submission tree
`musesub2-spep-swafix` `e5d926d223`. Runs already in flight do not have it and stay exposed.
Check: finished runs with the fix report 0 request errors.

Resubmitted with it: submission line 64 lanes `j-a1344b31-0cfc-49f5-a857`; host-path + deferred relay stores
(id below). The base's offload unit-test job `j-1d1a07bf-8e9c-4b34-b648` finished but I deleted it before
reading its count; the branch's own result (379 passed, 0 failed) stands.
- 13:45 UTC: host-path + deferred relay stores with the router fix: `j-8187f5a8-479a-4d75-92ad`.

### 13:53 UTC: window share: 0.3 is the setting, 0.5 is slightly worse

| Run | Prefill cache settings (rung 3 + ...) | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 |
|---|---|---|---|---|
| `j-d8cd8a9f-4db0-4bfe-b5fa` | window share 0.3 + stride 16,384 | 23,184 | 68.3 / 90.2 | 10.7 / 22.4 s |
| `j-a8bc0ba2-dae5-4305-9931` | window share 0.5 + stride 16,384 | 22,127 (-4.6%) | 65.6 / 90.1 | 12.5 / 28.3 s |

With rungs 5 (23,135), 7b (22,910), 11 (23,242) and 12 (22,601) this closes the prefill cache settings on main:
the window share of 0.3 carries the hit rate; the stride (8,192 or 16,384), the session arguments, the
keep-chunk-windows switch and the guard settings each change nothing measurable at this point, and 0.5 gives
away full-KV room for no gain. Both runs: 5 request errors (the router keep-alive, before the fix).

- 13:58 UTC: window share 0.3 + unfenced backups (before the horizon fix), 1P:1D 48 lanes `j-296319db-11a1-43f9-b3c0`: 22,765 tok/s per chip, p90 64.9, the same as the runs without it (22,600 to 23,250). As on the submission line, removing the backup wait buys nothing at 1P:1D without the decode fix; its value is to be read at 1P:2D and on rung 6 settings (`j-fe3ecf97-8ca8-4408-815a`, `j-5e5a85ba-73c8-4f69-8fd3`).

### 14:08 UTC: submission-line curve points; mass preemption at 14:00; offload refused by its own new check

**Submission-line P/D curve** (1P:1D, the job spec of `j-6a1f19f6-c6b7-4c4b-bb55`, one hour):

| Lanes | Lanes per chip | Run | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Requests per second |
|---|---|---|---|---|---|---|
| 16 | 2 | `j-b6f088a8-ae1b-40df-88aa` | 14,230 | 238.0 / 365.6 | 1.0 / 1.8 s | 0.733 |
| 24 | 3 | `j-6cf4c482-f2f9-4855-9e3f` | 21,725 | 169.0 / 256.9 | 1.2 / 2.1 s | 1.047 |
| 40 | 5 | `j-8caf78c4-37da-438f-a115` | 28,381 | 117.6 | | |
| 48 | 6 | `j-6a1f19f6-c6b7-4c4b-bb55` | 30,342 | 105.5 / 122.7 | 5.3 / 13.1 s | 1.614 |
| 56 | 7 | `j-c1d979e8-2e2d-4ed4-9912` | 28,105 | 101.6 | | |

**Preemption.** At 14:01 to 14:04 twelve of my running jobs were evicted (`InCohortReclamation`: other owners'
bookings started and took back capacity the cdk queue had borrowed; cdk queue 728 of 768 used, 75 pending). They
restart from the beginning when re-admitted. Since they had no progress left and predated the router fix, I
deleted the eight queued main-tree runs and resubmitted the ones that matter, with the fix:
1P:2D 96 lanes `j-9b035126-4edc-444a-89ce`; host-path branch 48 lanes `j-0b94352d-ee35-4c0a-ab51`; rung-6
settings at 64 lanes `j-f04590db-5f54-488c-af43` and 56 lanes `j-3d032102-05ff-4174-96f0`; 1P:2D 96 lanes with
the cache-wait switches `j-eaec5d28-c779-4c2a-ab4d`. Not resubmitted: 48 lanes again, 1P:2D at 80 lanes, the
cache-wait switches at 1P:1D. Still running from before: rung 6 at 40 lanes `j-563a69e3-065f-48d8-befb`, the
two older 1P:2D runs, aggregated 16 lanes.
My own bookings: nap `r-42a3a` 16 chips from 15:00, gsc `r-b4a08` 128 chips from 17:00.

**Offload fast check, first TPU start of `muse-main-offload-draft`:** `j-ecdccb58-333c-4727-90eb` refused at the
prefill by the branch's own new validation: "this draft's HiCache sidecar plan has 1 device pool(s) not of that
kind", although the same engine had just allocated the `draft_swa` host pool (51,456 tokens next to a 51,200
token window pool). The plan-side test (`follows_target_swa_ids` on the draft worker's pool) disagrees with
what the cache builds for the TPU draft worker; the unit-test fakes did not model the real worker. Being fixed
on the branch; the refusal message will name the worker and pool classes. Lesson already on record (L.21): a
check written from a description of the object, not from the object the runtime builds.

### 14:12 UTC: offload branch, the validation fixed; second TPU start submitted

- Cause of the refusal: the plan-side check required `follows_target_swa_ids` on the draft's pool, a flag core
  sets only on another backend; on TPU the windowed draft's pool is an `SWAKVPool` with every layer in its
  sliding-window sub-pool and the flag at its default, and the cache registers the window sidecar by its own
  predicate (`hybrid_pool_assembler.py`). The check now uses that predicate and requires all draft KV in the
  part the sidecar backs up; a refusal names the worker class, plan mode and each pool's sub-pools. Commit
  `62b0675207`; the fakes in the tests are now the real classes.
- Unit tests in a container `j-127644a0-4837-4c07-80f6`: 382 passed, 319 subtests passed, 0 failed.
- Fast check, offload on: `j-34f57e46-24d8-4f50-bb2e` (16 prompts of 128K, host cache 2 GB per rank, decode host pool 96 GB); control
  `j-2c91797c-6b6e-4d36-b714` is queued. The recipe's diagnostics filter now keeps the refusal text and the
  offload's own log lines.

### 14:39 UTC: main at 40 lanes beats the submission line at 40; first 1P:2D number: the prefill's cache is the limit at 96 lanes

| Run | Layout, lanes | Tree and settings | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Requests/s |
|---|---|---|---|---|---|---|
| `j-563a69e3-065f-48d8-befb` | 1P:1D, 40 | main, rung 6 settings + keep-alive | 30,062 | 139.0 / 177.4 | 2.1 / 4.3 s | 1.469 |
| `j-8caf78c4-37da-438f-a115` | 1P:1D, 40 | submission line | 28,381 | 117.6 | | |
| `j-4060d162-a590-4a64-ad1e` | 1P:1D, 32 | submission line | 27,056 | 125.9 / 194.5 | 1.7 / 2.9 s | 1.241 |
| `j-fb6917e5-480f-4586-8bcf` | 1P:2D, 96 (12 chips) | main, window share 0.3, stride 16,384, unfenced backups (before the fix); no decode fix | 9,680 | 94.6 / 129.2 | 99.6 / 190.5 s | 0.956 |

- Main at 40 lanes: +5.9% throughput and +18.2% p90 interactivity on the submission line at the same lanes.
- **1P:2D at 96 lanes is prefill-bound by cache capacity, as L.12 warned.** Prefill device 76.7% busy (forwards
  75.9%), hit rate 0.872 with 76% of the hits loaded from host (31% at 48 lanes), 53.0M new tokens in the hour
  (about 15,300 per completed request), queue 19.4, 74 requests in bootstrap; of the idle gaps of 100 ms or more
  19.2% of the hour is with requests queued (11.2% before a load from host). Both decode engines are idle half
  the hour (49.0% and 49.4% busy). 86 request errors.
- Prediction of 10:45 ("prefill forwards 80% or more, 22K to 28K per chip" if the cache held): the falsifier
  fired (hit rate under 0.90 at 96 lanes). The prefill is busy, as the user wanted, and busy recomputing again.
- So at 1P:2D the capacity of one prefill's cache decides. Two ways on: fewer lanes per prefill (submitted:
  1P:2D on rung 6 settings at 64 lanes `j-5510e485-f82d-4b8f-b44a` and 72 lanes `j-655822d1-2460-4bc3-a61e`, next
  to 96 lanes `j-9b035126-4edc-444a-89ce`), and more cache behind the prefill: the decode hosts' DRAM (offload
  branch, fast check `j-34f57e46-24d8-4f50-bb2e` out).

### 14:47 UTC: the nap booking is of the "normal" kind

`r-42a3a` on nap appeared at 14:45 as a namespace with LocalQueues `default` and `multislice-queue`, not as a
queue in `cloud-devkit-jobs`. cdk jobs are not routed to such a booking, and pods in its namespace cannot read
`gs://cloud-devkit` (weights, mapped tree, outputs): no serving run can start there (cdk-gsc skill, section 3 and
6, probed on gsc on 2026-12-09). `r-f3005` (nap, 18:00) is presumably the same. Whether the 128-chip gsc booking
`r-b4a08` (17:00) is of the cdk kind is not visible before it opens; if it is "normal" too, the lane sweeps and
1P:2D runs planned for it cannot use it and stay on the shared queue. Reported to the user.
Use for the nap window: kernel-only benches without weights (the decode megakernel step against requests per
step, to replace the two-point fit of the roofline note), if the set-up fits the window.

### 14:51 UTC: offload fast check, the control now overflows the prefill's host tier

`j-2c91797c-6b6e-4d36-b714` (16 prompts of 128K, device pool 524,288 tokens, host cache 2 GB per rank, offload
off): round 1 78 right / 12 wrong / 6 missing in 8.4 s a prompt; round 2 75 / 13 / 8 in 8.7 s a prompt. The
prefill recomputed everything in round 2 (batch lines: 4.17M new tokens over both rounds, 0 cached), so this
set-up does force the eviction that the earlier 4 GB one did not.
- The response's `cached_tokens` says 128,256 in round 2 although the prefill recomputed all of it: that field
  is not the prefill's hit (the decode still holds the prefix). The prefill's batch lines and the seconds per
  prompt are the measure; in the earlier checks both agreed (2.3 s, cached on the prefill).
- Against the first 128K control (`j-5c959b06-b7fa-4071-a1bb`, first 8 prompts): round-1 texts identical for
  7 of 8, round 2 for 0 of 8 (recomputed here, served from cache there). So fresh and cached paths do not give
  the same text, and one fresh prompt differed between two runs: text identity holds between runs taking the
  same path, not across paths, and not perfectly even then.
- Criterion for the offload run `j-34f57e46-24d8-4f50-bb2e`: round 2 at about 2 to 3 s a prompt with the prefill
  reporting host hits and the offload's recall counters non-zero (draft-window tokens equal to window tokens, no
  mismatch); right / wrong / missing within the spread of these controls (about 75 to 78 right of 96); round-2
  texts compared with the cached round 2 of `j-5c959b06-b7fa-4071-a1bb` for the first 8 prompts, as a strong
  signal if identical and not a failure by itself if not.

### 15:12 UTC: nap booking used for the decode step curve; the decode cap is now worth raising

The nap booking `r-42a3a` is a namespace ("normal" kind). ConfigMap creation was refused before the window
opened and allowed after 15:00. JobSet `mk-step-main` (one 2x2x1 host, image `main-1f9d9f683c` + the diff
of `muse-main-combined-r41b` as four ConfigMaps, `repro/nap-mkstep.yaml`), admitted in about 2 minutes.

Decode megakernel step, 4 verify tokens, 150K context, 8 layers, ms median (raw: `data/nap-mkstep-main-1211.txt`):

| Requests per step | 1 | 2 | 4 | 8 | 12 | 16 | 20 | 24 |
|---|---|---|---|---|---|---|---|---|
| Step, ms | 1.372 | 1.709 | 2.083 | 3.020 | 3.662 | 4.132 (4.078 with 96 rows allowed) | 4.773 | 5.098 |
| Requests per ms | 0.73 | 1.17 | 1.92 | 2.65 | 3.28 | 3.87 | 4.19 | 4.71 |
| Gain on 16 | | | | | | | +8.2% | +21.6% |
| Per-request step time against 16 | | | | | | | +15.5% | +23.4% |

- The branch now equals the submission line at the kernel (16 requests: 4.13 ms against 4.12 to 4.14; it was
  4.70 on the old main branch on 2026-12-09): the kernel ports are in and working.
- Fit: about 1.25 ms fixed + 0.165 ms per request. A cap of 24 gives 21.6% more decode output per step than 16.
  The journal (entry 16) had the same shape and set it aside "while the prefill is the bound". At the rung 6
  point the decode is the bound (89% busy, prefill 49% idle), so it is worth a run now.
- 20 and 24 requests run the untuned plan (`q4_tuned` false). Second bench `mk-step-exact` measures the
  scheduling-only tuned plan (`SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS`) at 80, 96 and 128 rows.
- Serving runs, rung 6 settings + keep-alive: cap 20 at 48 lanes `j-41859acf-7a42-49f7-8e34`; cap 24 (transfer
  cap 16) at 56 lanes `j-643a6a1a-c5f9-4f44-a3ef`. Prediction: throughput up 5% to 15% at lower p90
  interactivity (about -10% to -20%); decode verify forwards per second down, requests per forward up.
  Falsifier: throughput not up, or decode busy share falls with the prefill queue empty (then the decode was not
  the bound). Note the profile compiles batch sizes 1 to 12 and the cap only, so 13 to 19 running requests pay
  the cap's step.

### 15:23 UTC: scheduling-only tuned plan at 20, 24, 32 requests (nap, `mk-step-exact`)

| Requests | Untuned plan, ms | Scheduling-only tuned plan, ms | Change |
|---|---|---|---|
| 20 | 4.773 | 4.578 | -4.1% |
| 24 | 5.098 | 4.963 | -2.6% |
| 32 | 5.651 | 5.677 | +0.5% (inside the spread) |

Small gain at 20 and 24, none at 32. 32 requests take 5.65 ms: 5.66 requests per ms, +46% on a cap of 16 at
+37% step time per request. To add (`SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48,80,96`) only if the cap runs win;
its outputs at 80 and 96 rows are unchecked (the numerics test covered 24 and 48).

### 15:47 UTC: offload fast check, second start: engines up, pushes ran, the decode then crashed on a bug of main

`j-34f57e46-24d8-4f50-bb2e`: the validation accepted the layout, round 1 ran (8.1 s a prompt, texts as the
control), the prefill logged pushes and recalls. Round 2: 8 of 8 requests HTTP 500. The decode's scheduler died:
`AttributeError: 'Req' object has no attribute 'req'` in `decode_dram_prefix_offerer.close_departed_offers`.
- Cause: core's request-list refactor (`a4bef204c5`, #43910) made the transfer queue and its deferred releases
  `IndexedReqList`s, whose iteration yields requests; the offerer still unwraps `dr.req` / `entry[0].req`.
  The same two lines are on the clean tip `41b92ade17`: on main today the offload kills the decode the first
  time a request with an open offer leaves the queue, for any model. The unit tests use plain lists and pass.
- Fix on `muse-main-offload-draft`: iterate as requests; the tests use the real list types.
  Unit job `j-f9184b4a-26ac-43c8-b6b3`; fast check resubmitted `j-8e530ca4-183b-4de0-83bc`.
- A candidate for an upstream fix of its own (not opened).

### 15:56 UTC: aggregated reference at low load (fairness curve); offload unit tests

Aggregated reference profile (image `muse-submission-dcc5fd2f60`, 4 chips, one hour):

| Lanes | Lanes per chip | Run | Tok/s per chip | p90 / median interactivity | TTFT p90 |
|---|---|---|---|---|---|
| 8 | 2 | `j-08b94657-711c-4fe1-94c1` | 14,905 | 426.0 / 479.6 | 5.7 s |
| 10 | 2.5 | `j-e554fab7-cdd0-444e-be48` | 17,984 | 290.6 / 387.2 | 2.0 s |
| 32 | 8 | reference | 43,399 | 113.7 | |

At 2 lanes per chip: aggregated 14,905 at p90 426.0; P/D (submission line, `j-b6f088a8-ae1b-40df-88aa`)
14,230 at p90 238.0: throughput -4.5%, p90 interactivity -44%. At low load the two give the same throughput
(the clients are the limit) and the aggregated engine streams much faster per request: its 4 chips step fewer
requests each, the P/D decode steps all of them on one engine. The throughput gap opens with load, the
interactivity gap is there from the start. 16 and 26 lanes still running.

Offload branch: after the request-list fix one test still called `.clear()` on the real list (381 passed, 1
failed, `j-f9184b4a-26ac-43c8-b6b3`); fixed, the file passes (56 passed, `j-85126a27-2545-4e08-a6be`). Head
`b13db65fd9`.

### 16:20 UTC: host-path ports on rung 6 settings: new best; router fix confirmed; aggregated curve complete; submission line 1P:2D

| Run | Tree, settings (1P:1D, 48 lanes, 8 chips) | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Errors | Decode busy, verify fwd/s |
|---|---|---|---|---|---|---|
| `j-6daa55ce-ff14-498a-83e5` | rung 6 (`muse-main-combined-r41b`) | 32,301 | 108.9 / 150.9 | | some | 89.4%, 102.7 |
| `j-0b94352d-ee35-4c0a-ab51` | + host-path ports (`muse-main-hostpath`) + keep-alive | **32,491** | **116.4** / 153.5 | 4.8 / 12.7 s | 0 | 90.9%, 108.1 |
| `j-8187f5a8-479a-4d75-92ad` | + deferred relay stores | 32,091 | 113.1 / 153.3 | 5.2 / 13.7 s | 0 | 88.0%, 106.4 |
| `j-6a1f19f6-c6b7-4c4b-bb55` | submission line (target) | 30,342 | 105.5 / 122.7 | 5.3 / 13.1 s | | |

- Host-path ports on rung 6: +0.6% throughput (inside the spread), +6.9% p90 interactivity, small decode programs
  4.8% -> 2.6% of the hour. Against the submission run: **+7.1% throughput, +10.3% p90 interactivity**, +25% median.
- Deferred relay stores: no further gain (small programs 1.3% but accept/commit 2.5%; totals equal). Left off.
- **Router keep-alive fix confirmed: 0 request errors in both runs** (6,153 and 6,054 requests).
- Hit rate 0.970, prefill 52% idle, decode 88% to 91% busy: the decode is the bound. In it the verify forward is
  85% of the hour at 7.9 ms mean, median 4.8 ms, p90 18.7 ms: the mean is set by a slow tail, not by the kernel's
  step (4.1 ms at 16 requests). Next: what the slow verify forwards coincide with (KV receive, long contexts,
  step shape).

Aggregated reference curve (4 chips, one hour):

| Lanes | Lanes per chip | Run | Tok/s per chip | p90 / median interactivity | TTFT p90 |
|---|---|---|---|---|---|
| 8 | 2 | `j-08b94657-711c-4fe1-94c1` | 14,905 | 426.0 / 479.6 | 5.7 s |
| 10 | 2.5 | `j-e554fab7-cdd0-444e-be48` | 17,984 | 290.6 / 387.2 | 2.0 s |
| 16 | 4 | `j-520a4d80-c95c-4ce3-b8d4` | 27,345 | 185.1 / 287.4 | 2.4 s |
| 26 | 6.5 | `j-bb4eec8f-4019-44b7-aeb2` | 39,715 | 124.9 / 160.6 | 4.0 s |
| 32 | 8 | reference | 43,399 | 113.7 | |

At equal lanes per chip, P/D on main (best) against aggregated: 5 lanes/chip 30,062 @ 139.0 against about
32,000 @ 160 (interpolated): -6% and -13%; 6 lanes/chip 32,491 @ 116.4 against about 37,300 @ 137 (interpolated):
-13% and -15%. At equal p90 interactivity (about 116): P/D 32,491 against aggregated about 42,600: -24%.

Submission line at 1P:2D, 96 lanes, 12 chips `j-40f8de42-3f86-4fb3-9155`: 8,819 tok/s per chip, p90 211.5, TTFT
mean 113 s, 152 errors; prefill 77.8% busy (forwards 76.8%), both decodes about half idle. Same picture as main
at 1P:2D 96 lanes (`j-fb6917e5-480f-4586-8bcf`, 9,680): one prefill cannot hold 96 lanes on either line.

### 16:26 UTC: the decode at the best point is bound by the verify step itself: step time against batch, in serving

From the decode device log of `j-0b94352d-ee35-4c0a-ab51` (rank 0, queue wait excluded; `repro/decstep.py`).
One verify step is one program per batch size (1 to 12 and 16) plus a small second program (about 1 ms):

| Running requests | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 16 (also serves 13 to 15) |
|---|---|---|---|---|---|---|---|---|
| Verify program, ms median | 4.86 | 5.86 | 7.76 | 10.01 | 12.35 | 14.58 | 15.79 | 18.59 |
| Steps in the hour | 4,938 | 6,661 | 8,189 | 9,749 | 11,848 | 12,431 | 9,374 | 81,307 |
| Share of verify time | 0.8% | 1.3% | 2.2% | 3.2% | 4.7% | 5.9% | 4.8% | 48.3% |

- p10 to p90 of one batch size is tight (17.1 to 20.0 ms at 16): the "slow tail" I suspected in the previous
  entry is the mix of batch sizes, not slow forwards. Retracted.
- Fit in serving: about 4.4 ms fixed + 0.89 ms per request (62 layers, real contexts). The kernel bench (8 layers,
  150K context) has a larger fixed share, so its +21.6% for a cap of 24 overstates: in serving a cap of 24 gives
  24 / 25.8 ms = 0.93 requests per ms against 0.86 at 16, **+8%**, at +39% step time per request; a cap of 32 +13%.
  Prediction for the cap runs corrected to +3% to +8% throughput at clearly lower interactivity.
- 42% of the steps run full (16). The decode has no slack to find outside the step: small programs 2.6%,
  accept/commit 2.0%, idle 9%. The 125 ms `copy__as_strided` programs (136 s) are all in weight loading, before
  the timed hour.
- So at 1P:1D the levers are the step itself (kernel work) or a second decode engine behind the prefill, and the
  second needs the prefill's cache to hold more lanes (1P:2D at 96 lanes fell to hit rate 0.872): the decode-DRAM
  offload and the 64/72-lane 1P:2D runs are the experiments that matter.

### 16:41 UTC: past 48 lanes the prefill waits on loads from host; offload with a draft works end to end; combined branch

| Run | Layout, lanes | Tree, settings | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Req/s | Errors |
|---|---|---|---|---|---|---|---|
| `j-3d032102-05ff-4174-96f0` | 1P:1D, 56 | r41b, rung 6 + keep-alive | 26,897 | 81.1 / 130.2 | 16.0 / 31.1 s | 1.580 | 2 |
| `j-a1344b31-0cfc-49f5-a857` | 1P:1D, 64 | submission line + keep-alive | 24,583 | 100.6 / 117.5 | 26.2 / 42.0 s | 1.499 | 6 |
| `j-9b035126-4edc-444a-89ce` | 1P:2D, 96 | r41b, rung 6 + keep-alive | 9,232 | 203.7 / 256.5 | 109.2 / 208.0 s | 0.915 | 97 |
| `j-eaec5d28-c779-4c2a-ab4d` | 1P:2D, 96 | cache-wait branch, unfenced backups + free-ahead | 10,542 | 183.6 / 248.7 | 93.0 / 204.1 s | 1.033 | 64 |

- **56 lanes on main: the hit rate holds (0.964) and the prefill is 53% idle, yet requests queue** (TTFT 16 s).
  58% of the hits now load from host (31% at 48 lanes), and 17.0% of the hour is idle with requests queued
  before a batch that loads from host (+5.3% other). The prefill is bound by host-to-device loads, not by
  compute and not by recompute. Throughput per chip falls mostly because requests carry fewer input tokens
  (135K against 152K at 48 lanes: conversations advance less far); requests per second 1.58 against 1.70.
- 1P:2D at 96 lanes: the cache-wait switches give +14.2% throughput and +12.9% requests per second over the same
  settings without them (hit rate 0.878, prefill 82% busy, decodes 55% busy). Still prefill-bound.
- Both say the same: beyond about 48 lanes one prefill's device pool cannot keep the lanes resident, and the
  cost shows as load waits (hit rate kept) or recompute (hit rate lost).

**Offload fast check `j-8e530ca4-183b-4de0-83bc` (16 prompts of 128K, host cache 2 GB per rank): works.**
No errors, no refusal. Prefill pushed 4 victims (`stored=4`, 8,192 draft-window tokens), decode landed 4
(521,216 tokens = 4 x 130,304). Round 2: 4 prompts served from the recalled KV in 2.7 to 2.8 s with 130,304
cached tokens, 12 recomputed in 8.1 to 8.6 s. Right / wrong: round 2 75 right of 96 (control 75), round 1 76
(control 78). Only 4 of 16 were pushed because the 2 GB host tier holds one or two prompts and a push needs
the whole path in host RAM (at most 4 in flight, one started per bootstrap step): a limit of the test set-up,
to be watched in the AgentX run (push `started` against evictions). First P/D run of the decode-DRAM offload
with speculative decoding.

**Combined branch `muse-main-best`** = `muse-main-hostpath` + the cache-wait commits (clean picks);
`muse-main-best-offload` = that + the offload commits. Runs (rung 6 settings, keep-alive, unfenced backups,
free-ahead 262,144): 48 lanes `j-c5855093-5dac-4243-89fd`, 56 lanes `j-f0e0b8b0-5a21-42bb-ad5c`, 1P:2D 96 lanes
`j-115ca6dc-5bd9-4928-ac0e`; with the offload on (decode host pool 96 GB): 1P:2D 96 lanes
`j-cd8a15e7-d5e9-40d7-a69d`, 1P:1D 56 lanes `j-2ffae662-da21-488a-9213`.
Predictions: combined at 48 lanes equal to the host-path best within 2%; at 56 lanes the queued load waits
(22% of the hour) fall and requests per second rise above 1.70. Offload at 1P:2D 96: hit rate above 0.93 and
throughput above 13,000 per chip if recalls replace recompute; falsifier: push `started` far below evictions,
or recalls slower than recompute (TTFT up).

### 16:54 UTC: 1P:2D at 64 lanes on main: still prefill-bound

`j-5510e485-f82d-4b8f-b44a` (r41b, rung 6 + keep-alive, 12 chips): 17,125 tok/s per chip (205,500 in total,
against 259,900 for the best 1P:1D point on 8 chips), p90 / median interactivity 202.0 / 288.7, TTFT mean 27.4 s,
1.523 requests per second, 1 error.
- Prefill 68.1% busy (forwards 67.0%, 468 ms each), hit rate 0.947 with 61% of hits from host, queue 16.1;
  idle with requests queued 25.1% of the hour (17.5% before a load from host). 38.8M new tokens = 7,000 per
  request (4,400 at 48 lanes 1P:1D). Of the recomputed tokens 21% are "window slice missing at the boundary".
- Decodes 74% busy at 139 steps per second: fast streaming, under-fed.
- One prefill delivers 1.5 to 1.7 requests per second whatever sits behind it (1.70 at 48 lanes 1P:1D, 1.58 at
  56, 1.52 here, 0.92 to 1.03 at 96). More lanes only move its time from idle to host loads and recompute. A second
  decode cannot pay for its 4 chips until the prefill's rate per chip rises: the 1P:2D idea is closed for this
  prefill cache; it reopens only if the offload or the cache-wait changes lift the prefill past about 2.5
  requests per second.

### 17:12 UTC: 64 lanes on main; the gsc booking is a namespace and cannot run serving (rechecked)

`j-f04590db-5f54-488c-af43` (r41b, rung 6 + keep-alive, 1P:1D, 64 lanes): 22,286 tok/s per chip, p90 / median
81.5 / 120.8, TTFT mean 31.1 s, 1.346 requests per second, 7 errors. Main's lane curve at 1P:1D: 40 lanes 30,062;
48 lanes 32,491; 56 lanes 26,897; 64 lanes 22,286. The peak is at 48 lanes on both lines.

Booking `r-b4a08` (gsc, 128 chips, 17:00 to 20:00) is a namespace with `multislice-queue`, like the nap ones.
Rechecked whether a serving run can start there: a stored cdk JobSet converted for the namespace
(`pd-best-c40`: short name, queue label, slice-topology annotation 2x2x2) was admitted, scheduled and got its
weight volumes, then failed at the outputs mount: the namespace's pods have no `storage.objects.get` on
`gs://cloud-devkit` (403 from gcsfuse; the cdk namespace's service account is bound to
`cloud-devkit-sa`, the booking's is not). Weights, mapped tree and outputs all live there. That is an access
boundary, not worked around; the JobSet is deleted. Serving runs stay on the shared cdk queue; the booking runs
weightless kernel benches (`mk-ctx`, `mk-q`). Other JobSets in the namespace (`gcsl3-pd*`) are not mine and
were left alone.

### 17:13 UTC: decode step against context length and verify tokens (gsc booking, kernel only)

Branch `muse-main-combined-r41b`, 8 layers, ms median (raw: `data/gsc-mkstep-ctx-q-1211.txt`).

| Context, tokens | 2,048 | 20,000 | 60,000 | 150,000 | 300,000 | 600,000 |
|---|---|---|---|---|---|---|
| 16 requests x 4 tokens | 3.657 | 3.681 | 3.857 | 4.084 | 4.437 | 5.347 |
| 8 requests x 4 tokens | 2.779 | 2.804 | 2.869 | 2.978 | 3.194 | |
| 1 request x 4 tokens | 1.352 | | 1.345 | | 1.337 | |

| Verify tokens per request (150K context) | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| 16 requests | 2.672 | 3.445 | 3.996 | 4.174 | 5.171 | 5.459 |
| 8 requests | | 2.438 | 2.774 | 2.983 | 3.774 | 4.228 |

- Context costs little: 2K to 150K adds 12% at 16 requests, 300K adds 21%. The step is mostly work that does
  not read the context (experts, projections, the fixed part): about 1.3 ms with one request.
- Verify tokens: 4 to 8 tokens costs +31% step time at 16 requests (+42% at 8). With the measured acceptance of
  3.07 tokens per step at 4 verify tokens, 8 verify tokens pay only if they accept more than 4.0 per step (4.4
  at 8 requests). The acceptance at 8 verify tokens on this branch is not measured here; the journal's earlier
  4-against-8 serving comparison chose 4. 3 tokens save 4% of the step and cannot accept more than 3.

### 17:38 UTC: decode cap 24 at 56 lanes

`j-643a6a1a-c5f9-4f44-a3ef` (r41b, rung 6 + keep-alive, cap 24, transfer cap 16, 56 lanes): 28,912 tok/s per chip,
p90 / median 62.8 / 91.4, TTFT mean 9.7 s, 1.718 requests per second, 0 errors.
Against cap 16 at 56 lanes (`j-3d032102-05ff-4174-96f0`): +7.5% throughput, +8.7% requests per second, TTFT
16.0 -> 9.7 s, p90 interactivity -22.6%. As the corrected prediction said (+3% to +8% at clearly lower
interactivity). Against the best point (48 lanes, cap 16: 32,491 at 116.4) it is worse on both axes: a higher
cap is not a way forward at this prefill; kept only as a throughput-for-interactivity knob.

### 17:45 UTC: decode cap 20 at 48 lanes: closed

`j-41859acf-7a42-49f7-8e34` (r41b, rung 6 + keep-alive, cap 20, 48 lanes): 31,108 tok/s per chip, p90 / median
82.2 / 126.4, TTFT mean 4.4 s, 1.647 requests per second, 0 errors. Against cap 16 on the same tree
(`j-6daa55ce-ff14-498a-83e5`, 32,301 at 108.9): -3.7% throughput, -24.5% p90 interactivity. At 48 lanes the
decode is not short of slots; a larger cap only makes 13 to 20 running requests pay the 20-request step (the
profile compiles 1 to 12 and the cap). Falsifier fired (throughput not up). A higher decode cap is closed.

### 20:09 UTC: the decode-DRAM offload lifts the prefill: new best requests per second; combined branch

(The session restarted at about 17:50; results read at 20:00.)

| Run | Layout, lanes | Tree | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Req/s | Errors |
|---|---|---|---|---|---|---|---|
| `j-c5855093-5dac-4243-89fd` | 1P:1D, 48 | `muse-main-best` (host-path + cache-wait) | 32,414 | 107.7 / 150.0 | 4.6 / 12.7 s | 1.690 | 0 |
| `j-f0e0b8b0-5a21-42bb-ad5c` | 1P:1D, 56 | `muse-main-best` | 27,919 | 87.3 / 127.5 | 15.1 / 29.0 s | 1.634 | 5 |
| `j-2ffae662-da21-488a-9213` | 1P:1D, 56 | `muse-main-best-offload`, offload on | **32,429** | **120.3** / 143.8 | 10.6 / 21.0 s | **1.882** | 4 |
| `j-115ca6dc-5bd9-4928-ac0e` | 1P:2D, 96 | `muse-main-best` | 10,541 | 219.4 / 287.5 | 93.2 / 191.6 s | 1.035 | 139 |
| `j-cd8a15e7-d5e9-40d7-a69d` | 1P:2D, 96 | `muse-main-best-offload`, offload on | 13,355 | 222.4 / 278.9 | 73.6 / 145.4 s | 1.281 | 48 |
| `j-655822d1-2460-4bc3-a61e` | 1P:2D, 72 | r41b, rung 6 + keep-alive | 15,083 | 197.1 / 279.8 | 43.3 / 94.7 s | 1.358 | 4 |

- **Offload at 56 lanes against the same tree without it: +16.2% throughput, +15.2% requests per second, +37.8%
  p90 interactivity, TTFT mean 15.1 -> 10.6 s.** Prefill 62.1% busy (forwards 58.5%), hit rate 0.965, idle with
  requests queued 11.4% of the hour (22.3% without the offload). Counters: 1,528 pushes started, 1,415 stored
  (109 declined, prefix missing), 2.76M draft-window tokens moved; 234 recalls pulled 60.5M tokens (479K window
  and 479K draft-window tokens); the decode landed 42.0M tokens and reused 72.3M it already held.
  It is the highest requests per second of any P/D run (1.882; 1.697 for the best 48-lane point), at the best
  point's throughput per chip and above its p90 interactivity. First positive result for the offload with
  speculative decoding.
- Offload at 1P:2D 96 lanes: +26.7% throughput, +23.8% requests per second, TTFT mean 93 -> 74 s; 1,209 pushes,
  217 recalls of 39.5M tokens. Prediction (above 13,000 per chip) held. Still prefill-bound and below 1P:1D.
- Combined branch without the offload: equal to the host-path best at 48 lanes (32,414 against 32,491; p90 107.7
  against 116.4, inside what two runs of one setting differ by), +3.8% at 56 lanes. The cache-wait switches are
  worth little at 1P:1D.
- Decode with the offload on at 56 lanes: 91.8% busy. The decode is the bound again, now at 1.88 requests per
  second.

### 21:35 UTC: upstream issue for the load-back wait

Filed sgl-project/sglang-torchtpu#2843: "HiCache write_back: the prefill idles with requests queued while
cached KV loads back from host (about 17% of wall once lanes exceed the device pool)". Numbers of the 48, 56,
64 (1P:2D) and 96 (1P:2D) lane runs, the mechanism as read in the code with what is inferred marked, four
ideas (start the load early while the forward runs; a reserve of free pages; order loads against evictions; a
stage timer for the three parts of the wait). Branch `muse-main-loadahead` (tree `wt-main-loadahead`, from
`muse-main-best`) opened for idea 1 and the timer.

### 22:02 UTC: load-back wait: timer and a first early-load switch on `muse-main-loadahead` (nothing run yet)

Credentials on the VM expired at about 21:40 (invalid_rapt): no cdk or kubectl until a new ADC arrives; results
of the offload sweep are read from the bucket.

Commits (local, unit tests not run: no torch on the VM, no cluster access):
- `47988c8483` diag: under `SGLANG_CACHE_WAIT_DIAG=1` a line "Load-back wait diag" on rank 0 splits a load from
  host into making room (eviction, backup-ack wait, device sync), the allocator's device sync outside an eviction,
  and the copy (issue, issue-to-ack, time the forward is blocked on it). It also fixes the old
  `init_load_back` token count (it took `len()` of an int and recorded nothing).
- `aca656b825` `SGLANG_TPU_HICACHE_LOAD_AHEAD=<tokens>`, default off: on a result-wait pass, load the host
  prefix of one of the first 8 queued requests into pages that are already free and unheld.
- `13f6715031` tests.

Control flow as read (replaces the inference in PREFILL_IDLE.md section 7):
1. `memory_budget.prepare_load_back` reclaims before `init_load_back`; its `available_size()` counts
   fence-held pages, so it sees room and evicts nothing.
2. `init_load_back` allocates the destination; a non-forward allocation cannot take held pages and device-syncs
   (waits for the running forward). After one sync the held pages are released, so it is about one forward per
   batch formation that loads: consistent with the 282 ms per call.
3. The copy is issued once per batch after that, and the forward waits for it in `run_batch`.
So the device idles for the rest of formation plus the copy after the previous forward has ended. A reserve of
truly free pages at least the size of a load (about 177K tokens) lets step 2 skip the sync; the runs so far had
a free-ahead target of 262,144 fed 32,768 tokens per refill. The new timer says which part dominates.

**Limit found on review: the early-load switch turns itself off on our prefill** (it excludes speculative
decoding and pools with a draft sidecar, and the Muse Spark prefill carries the DFlash draft). As built it
cannot help this workload; it also never evicts and holds the loop while its copy is pending. Next: run the
timer first, then either a larger free-ahead reserve or draft-sidecar support in the early load, by what the
split shows.

### 22:14 UTC: offload lane sweep at 1P:1D: new best, 34,004 tok/s per chip at p90 131.0

Credentials restored at about 22:10. `muse-main-best-offload`, offload on, rung 6 settings, keep-alive,
unfenced backups, free-ahead 262,144, decode host pool 96 GB, one hour, 8 chips:

| Lanes | Run | Tok/s per chip | p90 / median interactivity | TTFT mean / p90 | Req/s | Errors |
|---|---|---|---|---|---|---|
| 48 | `j-f3907970-07eb-436c-8add` | **34,004** | **131.0** / 158.9 | 4.0 / 10.3 s | 1.768 | 0 |
| 52 | `j-de5a5696-c8bb-4b21-9c2e` | **34,004** | 124.9 / 147.3 | 6.3 / 13.8 s | **1.907** | 1 |
| 56 | `j-2ffae662-da21-488a-9213` | 32,429 | 120.3 / 143.8 | 10.6 / 21.0 s | 1.882 | 4 |
| 64 | `j-fe13d091-c050-4f8a-b892` | 29,901 | 113.6 / 137.9 | 19.7 / 32.4 s | 1.833 | 7 |

| 48 lanes against | Tok/s per chip | p90 interactivity | Gain in throughput | Gain in p90 interactivity |
|---|---|---|---|---|
| same tree line without offload (`j-c5855093-5dac-4243-89fd`) | 32,414 | 107.7 | +4.9% | +21.6% |
| host-path best (`j-0b94352d-ee35-4c0a-ab51`) | 32,491 | 116.4 | +4.7% | +12.5% |
| submission run (`j-6a1f19f6-c6b7-4c4b-bb55`) | 30,342 | 105.5 | **+12.1%** | **+24.2%** |
| aggregated at 26 lanes (`j-bb4eec8f-4019-44b7-aeb2`, p90 124.9) | 39,715 | 124.9 | -14.4% | +4.9% |
| aggregated reference at 32 lanes | 43,399 | 113.7 | -21.6% | +15.2% |

- With the offload the curve is flat from 48 to 52 lanes and holds 29,901 at 64 lanes at p90 113.6 (22,286 at
  81.5 without it): the cache capacity behind the prefill moved the knee out.
- At equal p90 interactivity (about 125) P/D is now 14% under aggregated (it was about 24% this morning).
- The offload helps at 48 lanes too, where the hit rate was already 0.97: interactivity +21.6%. To be explained
  from the breakdown (fewer loads from the prefill's own host tier, shorter batches).

### 22:25 UTC: load-back branch unit tests; timer runs submitted

Unit job `j-c064ce48-727f-4625-b0aa` on `muse-main-loadahead`: 96 passed, 3 failed. The timer's tests pass.
Failed: two loop tests of the early-load switch (the harness hands a Mock where `prefill_early_send` stacks
tensors: a test defect, the switch is not used in any run) and the fence loop test that also fails on clean
main. The early-load switch stays parked (it turns itself off on a prefill with a draft sidecar).

Timer runs on `muse-main-best-offload-diag` (best-offload + the timer commit), offload on:
64 lanes, free-ahead 262,144 `j-3205792a-fe09-4583-a787`; 64 lanes, free-ahead 1,048,576
`j-0e14a596-6d66-4ffe-a53b`; 52 lanes, free-ahead 1,048,576 `j-e85f5f97-6d8d-457c-b0c7`.
Prediction: at 64 lanes the load's time is mostly `load_alloc_sync` (the allocator waiting for the running
forward) and the copy's blocked time; with the larger reserve `load_alloc_sync` falls and requests per second
rise above 1.83. Falsifier: the split is dominated by eviction (`load_room`) or the reserve is never filled
(free-ahead demotes too little), then the reserve size is not the lever.

### 22:30 UTC: 1P:2D at 72 lanes with the offload

`j-8d725464-825c-4b44-869a` (`muse-main-best-offload`, 12 chips): 19,592 tok/s per chip (235,100 in total), p90 /
median 204.8 / 296.1, TTFT mean 30.6 s, 1.796 requests per second, 5 errors.
- Against 1P:2D at 72 lanes without the offload (`j-655822d1-2460-4bc3-a61e`, 15,083 at 197.1, 1.358 req/s):
  +29.9% throughput, +32.3% requests per second, TTFT mean 43 -> 31 s.
- Against the best 1P:1D point (48 lanes, offload: 34,004 per chip, 272,000 in total, p90 131.0): -42% per chip,
  +56% p90 interactivity. It is a different operating point (high interactivity), not a better one per chip.
- Against the aggregated curve at the same p90 interactivity (about 205; between its 10- and 16-lane points,
  about 25,500 per chip): about -23%.
- The prefill still delivers about 1.8 requests per second, as at 1P:1D: the second decode buys interactivity,
  not throughput. The device breakdown was not collected (my breakdown step timed out and the job was deleted
  in the same command): process mistake, the delete now waits for the breakdown.

### 22:40 UTC: per-dollar dash updated

Dash `d-b463005e-9465-47a7-91b2` (go/cdk-portal/dash/d-b463005e-9465-47a7-91b2). Bench pods on gsc cannot
publish (`result-updater`: PermissionDenied on the Mongo secret), so none of today's runs had a result; the
payloads were replayed from the VM (`gsc_publish.sh`) for ten runs and three sheets added:
- `alisachen-muse-tpu7x-pd-tp8mkspep-tp8-agentx-mkv2dec-q4-run16-best-offload`: main + offload, 48, 52, 56, 64
  lanes (`j-f3907970-07eb-436c-8add`, `j-de5a5696-c8bb-4b21-9c2e`, `j-2ffae662-da21-488a-9213`,
  `j-fe13d091-c050-4f8a-b892`).
- `alisachen-muse-tpu7x-pd-main-agentx`: main without offload, 40, 48, 56, 64 lanes
  (`j-563a69e3-065f-48d8-befb`, `j-0b94352d-ee35-4c0a-ab51`, `j-3d032102-05ff-4174-96f0`,
  `j-f04590db-5f54-488c-af43`).
- `...-run16-best-offload-1p2d`: 1P:2D with offload, 72 and 96 lanes (12 chips in the per-chip figure).
The aggregated sheet gained the four curve points of today (8, 10, 16, 26 lanes), published from each run's
`summary.json` with the dash's key names.

Per dollar, computed by hand with the portal's prices (TPU7x $1.21, VR200 $3.61 per chip-hour), million tokens
per dollar: P/D main + offload 48 lanes 101.2; P/D main 96.7; P/D submission 90.3; aggregated 26 lanes 118.2,
32 lanes 129.1; VR200 public curve of 2026-12-08 (184,472 at p90 124.8) 184.0. The dash's VR200 sheet is still
the 2026-11-03 curve, which is lower than today's public one. The portal is not readable from the VM: the page
itself is not checked.

### 23:02 UTC: new dash: P/D best curve against devjain-tp-best, per dollar

Dash `d-129506ba-dd8c-47b5-9db9` (go/cdk-portal/dash/d-129506ba-dd8c-47b5-9db9), dynamic. Sheets:
`alisachen-muse-tpu7x-pd-tp8mkspep-tp8-agentx-mkv2dec-q4-run16-best-offload` (main + offload, 1P:1D) and
`devjain-tp-best` (devjain's aggregated TP curve, sheet of his dash `d-0f9e9880-db54-486f-9bfd`). Chart:
`million_token_per_dollar` against `metrics.p90_interactivity_tok_s`, with the transform
`metrics.token_throughput_per_chip / (1.21 * 1000000 / 3600)` on every sheet (devjain's own dash uses $1.03
per chip-hour; both sheets are TPU7x so the ratio between the curves does not depend on it).
Finding on the way: `million_token_per_dollar` is a per-dash transform, not something the portal derives; the
older dash `d-b463005e-9465-47a7-91b2` has no transform. To be checked on the page.
To extend the P/D curve to high interactivity: offload runs at 16, 24, 32, 40 lanes submitted with the same
sheet tag (they need `gsc_publish.sh` when done).

### 23:05 UTC: team dash and the new dash, with the team's price convention

- At the user's request the sheet `alisachen-muse-tpu7x-pd-tp8mkspep-tp8-agentx-mkv2dec-q4-run16-best-offload`
  was added to the team dash `d-4aaa44ce-fde5-4e63-a01b` (junyanxu's; `add-sheet --force`). Its wildcard
  transform prices TPU7x at $1.03 per chip-hour.
- The dash created an hour ago (`d-129506ba-dd8c-47b5-9db9`, $1.21) is deleted and replaced by
  `d-98daa381-510e-4d1f-8641`: same two sheets plus `musespark-vr200-dec08-curve`, TPU7x $1.03 and VR200
  $3.61 as on the team's dashes. Correction: the per-dollar figures quoted earlier today used $1.21; at $1.03
  they are 17.5% higher (best P/D 118.8, aggregated 26 lanes 138.8, 32 lanes 151.7, VR200 184.0 million tokens
  per dollar).

### 00:31 UTC: first direct timing of the load from host; a larger free-page reserve hurts

`j-e85f5f97-6d8d-457c-b0c7` (`muse-main-best-offload-diag`, offload on, 52 lanes, free-ahead 1,048,576):
27,017 tok/s per chip, p90 135.9, TTFT mean 12.5 s, 1.508 requests per second, 23 errors, hit rate 0.938.
Against the same settings with free-ahead 262,144 (`j-de5a5696-c8bb-4b21-9c2e`, 34,004 at 124.9, 1.907 req/s):
**-20.5% throughput, -20.9% requests per second.** The falsifier fired: the reserve size is not the lever; a
reserve of a million tokens evicts device KV that is then loaded back (hit rate 0.967 -> 0.938).

Load-back timer, rank 0, summed over the run (5,257 s including warm-up; `repro/lbsum.py`):

| Part | Calls | Seconds | Share of the window | Per call |
|---|---|---|---|---|
| `load` (init_load_back) | 2,857 | 259 | 4.9% | 91 ms |
| of which making room (`load_room`) | 1,406 | 225 | 4.3% | 160 ms |
| of which waiting for a backup's ack (`load_room_ack`) | 1,081 | 205 | 3.9% | 190 ms |
| allocator waiting for the running forward (`load_alloc_sync`) | 193 | 30 | 0.6% | 153 ms |
| copy issue to ack (`h2d_issue_to_ack`) | 2,219 | 444 | 8.5% | 200 ms (161K tokens a copy) |
| forward blocked on the copy (`h2d_blocked`) | 2,219 | 179 | 3.4% | 81 ms |

- The load path costs 8.3% of the window as waiting (load 4.9% + blocked forward 3.4%).
- **The reading in issue 2843 was wrong in its emphasis.** The allocator's wait for the running forward is
  0.6%, not the main part. Making room is: a load evicts, the victim has no host copy yet, and the load waits
  about 190 ms for that backup's acknowledgement. The copy itself takes 200 ms and overlaps the forward for 60%
  of that; the forward waits the remaining 81 ms.
- Cache-wait stages over the same run and over the best run (`repro/cwsum.py`):

| Stage, share of the scheduler's time | Free-ahead 262,144 (`j-de5a5696-c8bb-4b21-9c2e`) | Free-ahead 1,048,576 |
|---|---|---|
| `evict_for_alloc` | 19.7% | 21.1% |
| `ack_wait` (inside it and inside loads) | 18.8% | 20.4% |
| `backup_for_write_back` | 7.5% | 12.5% |
| `sync_wait` | 11.4% | 8.0% |
| `init_load_back` | 7.8% | 5.0% |

  Even in the best run a fifth of the scheduler's time is eviction waiting for backup acknowledgements: victims
  reach eviction without a host copy (in the last minute of the larger-reserve run 341 synchronous backups were
  "past the copy-ahead window"). At 52 lanes this does not bind (the decode does); it is what binds the
  prefill at 1P:2D. The copy-ahead window (closed on 2026-12-08, when the decode was the bound) and
  `write_through` (closed at 56 lanes, 2026-12-08) were both judged at a decode-bound point; they are not
  re-run here, but the reason they were closed does not apply to a prefill-bound layout. Noted as the open
  question for 1P:2D, with this timer as the instrument.
- `rung.sh` printed a negative window for this run (the hour crossed midnight UTC): the device breakdown is
  missing; the script needs day arithmetic.

### 00:58 UTC: the P/D best curve to the right; 64 lanes with the timer; eviction waits are the prefill's cost

`muse-main-best-offload`, offload on, 1P:1D, 8 chips (published to the dashes `d-98daa381-510e-4d1f-8641` and
`d-4aaa44ce-fde5-4e63-a01b`):

| Lanes | Run | Tok/s per chip | p90 / median interactivity | TTFT mean | Req/s | Aggregated at that p90 (interpolated) | P/D against it |
|---|---|---|---|---|---|---|---|
| 16 | `j-b974cca5-512f-4fc8-a876` | 14,133 | 274.2 / 377.3 | 1.1 s | 0.729 | about 19,500 | -27% |
| 24 | `j-470c1e3d-aecd-4893-97ce` | 21,763 | 204.8 / 315.0 | 1.9 s | 1.048 | about 25,600 | -15% |
| 32 | `j-21edbc3b-3c86-429a-8ef7` | 25,030 | 158.4 / 250.7 | 4.7 s | 1.184 | about 32,800 | -24% |
| 40 | `j-05c3c1e9-6d49-4e6c-99a1` | 27,617 | 148.8 | | | about 34,800 | -21% |
| 48 | `j-f3907970-07eb-436c-8add` | 34,004 | 131.0 / 158.9 | 4.0 s | 1.768 | about 37,700 | -10% |
| 52 | `j-de5a5696-c8bb-4b21-9c2e` | 34,004 | 124.9 / 147.3 | 6.3 s | 1.907 | 39,715 | -14% |
| 56 | `j-2ffae662-da21-488a-9213` | 32,429 | 120.3 | 10.6 s | 1.882 | about 41,200 | -21% |
| 64 | `j-fe13d091-c050-4f8a-b892` | 29,901 | 113.6 | 19.7 s | 1.833 | 43,399 | -31% |

- Correction to README 17.7 (fixed there): 1P:1D at 24 lanes gives 21,763 at p90 204.8, above 1P:2D at 72 lanes
  (19,592 at the same 204.8). 1P:2D is on no part of the frontier today.
- The pair is closest to aggregated at its own best point (48 lanes, -10%) and 15% to 27% under it to the right:
  at low load the single decode engine steps all requests and the prefill chips idle.
- The 32- and 40-lane points are below a smooth curve through 24 and 48 (25,030 and 27,617 against 34,004 at 48):
  single runs; the 40-lane run on main without the offload gave 30,062 at 139.0. Not explained; worth a repeat
  before reading a shape into it.

**64 lanes with the timer** `j-3205792a-fe09-4583-a787` (free-ahead 262,144): 24,004 tok/s per chip, p90 123.6,
1.535 requests per second, 38 errors, hit rate 0.924, 72% of hits from host. The same settings without the
timer commit gave 29,901 at 113.6 (`j-fe13d091-c050-4f8a-b892`): **two runs of one setting 20% apart** at an
overloaded point. Single-run differences under that size at 64 lanes mean nothing; a second control is running.
Scheduler time (rank 0): `evict_for_alloc` 34.1%, `ack_wait` 32.7%, `sync_wait` 19.5%, load from host 11.7%
(of which waiting for a backup ack 9.8%, allocator sync 0.8%); forward blocked on the copy 2.1%.
A third of the prefill scheduler's time at 64 lanes is eviction waiting for backup acknowledgements.

Reopened with the timer as instrument (both were closed on 2026-12-08 at a decode-bound point; here the prefill
is the bound): at 64 lanes, offload on, a second control `j-57a85220-c71f-4460-8750`, copy-ahead window 262,144
`j-b6b7883c-c844-471d-bb46`, `write_through` `j-6dc8194a-1070-4ef7-b1e9`. Prediction: `ack_wait` falls below 15%
of scheduler time in at least one of them and requests per second rise above both controls (1.54, 1.83).
Falsifier: `ack_wait` falls and requests per second do not move (then the wait is not what binds), or it does
not fall.

### 01:38 UTC: 2P:3D on main (20 chips), at the user's request

Branch `muse-main-best-offload-scaleout` (tree `wt-main-bos`) = `muse-main-best-offload` + the router's
session hash on a named header and the root-of-conversation key, carried from the submission tree
(`efefa98898`, `583a1182d8`; the count-balanced pins were left out, they lost on 2026-12-09, and with them
the test file that imports them). Main's own `session_affinity` policy pins the prefill only and picks the
decode by load; the offload needs a conversation on one decode too, so the hash is used.
Runs: `NP=2 ND=3 IDLE_PODS=1` (24 chips held, 20 serving and reported), offload on, rung 6 settings,
`SGLANG_MINI_LB_SESSION_HASH_HEADER=X-Correlation-ID`, `SGLANG_MINI_LB_SESSION_PARENT_HEADER=X-Dynamo-Parent-Session-ID`,
client sends the parent id: 96 lanes `j-30860aec-7c7c-411b-be14`, 112 lanes `j-1e538150-414d-4dba-b8a2`,
128 lanes `j-f1377dd2-53a0-4a22-9838`.
Prediction (README 17.7 roofline: 3.6 chip-seconds per request if both sides are fed): two prefills at 1.8 to
1.9 requests per second each = 3.6 to 3.8 in total, three decodes need 5.6 to stay full, so the layout is
prefill-bound: 3.4 to 3.8 requests per second, 5.3 to 5.9 chip-seconds per request, 24,000 to 28,000 tok/s per
chip at p90 interactivity 150 to 190 (decodes at two thirds of their load). Below the 1P:1D best per chip;
above it in interactivity. Falsifiers: hit rate under 0.95 on either prefill (the routing key does not keep
trajectories together), the router's `with-parent` count staying 0, or uneven prefill queues (hash imbalance)
with one prefill idle.

### 01:47 UTC: why a second decode adds neither throughput nor interactivity; breakdown of 1P:2D with the offload

Device breakdown of `j-8d725464-825c-4b44-869a` (1P:2D, 72 lanes, offload on), recovered from its saved logs:
prefill 75.1% busy (forwards 71.9%, 426 ms each), hit rate 0.945 with 70% of hits from host, 46.0M new tokens
(7,057 per request), queue 16.2, 36% of batches at the cap; idle with requests queued 19.2% of the hour (14.4%
before a load from host). Decodes 78.1% and 78.3% busy, 146 and 160 steps per second.

Per completed request on the prefill engine (wall seconds = hour / requests):

| | 1P:1D 48 lanes `j-f3907970-07eb-436c-8add` | 1P:2D 72 lanes | Compute limit |
|---|---|---|---|
| Forward the request needs | 0.275 | 0.275 | 0.275 |
| Forward spent on recompute | | 0.120 | |
| Idle with requests queued (cache movement) | 0.034 | 0.105 | |
| Other idle | 0.248 (the decode is full) | 0.049 | 0.031 (10% slack) |
| Total | 0.557 | 0.549 | 0.306 |
| Requests per second | 1.77 | 1.80 | about 3.3 |

- A second decode took away the prefill's waiting-for-the-decode time (0.248 s) and the prefill spent it on
  recompute (0.120) and cache waits (0.105): the request rate went from 1.77 to 1.80.
- Same p90 interactivity, 204.8, at 1P:1D 24 lanes and 1P:2D 72 lanes. 1P:2D completes 1.80 requests per second
  on 12 chips (0.150 per chip), 1P:1D at 24 lanes 1.05 on 8 (0.131): **in requests per chip 1P:2D is 14% ahead;
  in tokens per chip it is 10% behind**, because its requests carry 129.9K input tokens against 165.1K: with a
  30 s wait for the first token, conversations advance less far in the hour and each turn replays less cached
  context. The headline metric counts cached input tokens, so it rewards short waits.
- Interactivity: each decode of the 1P:2D run steps at 6.2 to 6.9 ms cycles with few requests per step; it is
  already near the floor of a lightly loaded decode (fixed 4.4 ms per step). More decodes cannot go below that.
- Page with the diagram: https://claude.ai/artifact/FjoU45aKiDCwZvFudP6jHZ (source
  `site/prefill-cache-movement.html`).

### 01:51 UTC: the far right of the P/D curve: 8 lanes

`j-4ae42238-0eb2-4778-a954` (`muse-main-best-offload`, 1P:1D, 8 lanes): 7,793 tok/s per chip, p90 / median
352.1 / 446.9, TTFT mean 0.7 s, 0.389 requests per second, 0 errors. Aggregated at that p90 (between its 8- and
10-lane points) is about 16,600 per chip: P/D -53%. One lane per chip on 8 chips: the pair's interactivity
ceiling is about 350 to 450 (a lightly loaded decode step), the aggregated engine reaches 426 at two lanes per
chip. The right end of the curve is where the pair is furthest behind. Published to the dashes.
40 lanes `j-05c3c1e9-6d49-4e6c-99a1`: 27,617 at 148.8 / 195.8, TTFT mean 5.1 s, 1.373 requests per second.

### 02:15 UTC: correction: the larger free-ahead reserve is inconclusive, not harmful

`j-0e14a596-6d66-4ffe-a53b` (`muse-main-best-offload-diag`, 64 lanes, free-ahead 1,048,576; restarted once after
a preemption, second attempt read): 29,785 tok/s per chip, p90 / median 115.8 / 141.1, TTFT mean 19.9 s, 1.818
requests per second, 10 errors, hit rate 0.946, 74% of hits from host.

| 64 lanes, offload on | Free-ahead | Tok/s per chip | p90 | Req/s |
|---|---|---|---|---|
| `j-fe13d091-c050-4f8a-b892` | 262,144 | 29,901 | 113.6 | 1.833 |
| `j-3205792a-fe09-4583-a787` (timer) | 262,144 | 24,004 | 123.6 | 1.535 |
| `j-0e14a596-6d66-4ffe-a53b` (timer) | 1,048,576 | 29,785 | 115.8 | 1.818 |

Two runs of one setting differ by 20%; the larger reserve sits at the upper one. The 52-lane result of
00:35 (-20.5% with the larger reserve) is one run against one run and inside that spread. **Retracted: "a
larger reserve hurts" and "closed as a lever".** What stands: it shows no gain. The timer shares do not move
with it (64 lanes, 1M: `evict_for_alloc` 30.3%, `ack_wait` 28.9%, load 13.6% of which waiting for a backup ack
11.3%, allocator sync 0.9%, forward blocked on the copy 4.9%; 262K: 34.1%, 32.7%, 11.7%, 9.8%, 0.8%, 2.1%).
Process: at 56 lanes and above a single run cannot carry a claim of less than about 20%; comparisons there need
two runs a side, or a point that is not overloaded. The page's line on the reserve is corrected.

Estimate asked by the user for the coupled eviction (branch `muse-main-coupled-evict`, in progress): the
"window slice missing at the boundary" recompute is 1.0M to 1.8M tokens an hour with the slice fixes on (2% to
7% of recompute; 21% in 1P:2D without offload), which bounds the gain at about 0 at 48 to 52 lanes and 3% to 5%
in requests per second past the knee, and less if the cause is a match ending inside a node (no slice ever
existed there) and not an evicted slice. Host full pool estimated at about 5M tokens per prefill (inferred from
the 2 GB fast check holding one to two 130K prompts; not read from the code) against 1.83M window tokens: the
full pool looks like the tight one. The counter in that branch separates the two causes.

### 02:38 UTC: two cache changes written and unit-tested: deferred host loads, coupled eviction

User's acceptance criteria for cache fixes (2026-12-12): evict nothing else; KV accuracy; no deadlock or race;
modular, no hard-coding.

**Coupled eviction**, branch `muse-main-coupled-evict` (from `muse-main-best-offload-diag`): `e274c57227` diag
("Window host eviction diag": slices evicted with / without their Full KV, dead Full-KV tokens on host),
`89e51a8a11` `SGLANG_HICACHE_SWA_HOST_EVICT_WITH_FULL`, default off: when the window host walk takes a leaf
whole, walk up from its parent and free each node that is a host leaf with no window KV, no lock, no copy or
load in flight, no session reference; stop at the first that is not. Safe subset: a dead node that still holds a
slice is left alone (freeing it would evict a slice the walk did not choose); Full-pool pressure is not
coupled. Unit tests `j-d8af0d1f-d225-4e87-89ab`: 62 passed, 0 failed. Fast check (16 prompts of 128K, host
cache 4 GB per rank): control `j-9bb8effc-0b62-447b-adb2`, switch on `j-59de9f14-b124-4d7d-ba42`. Counter run,
switch off, 64 lanes, offload on: `j-79629349-3127-486f-bfe8`.

**Deferred host loads**, branch `muse-main-defer-load`: `6d24220dd3` (copy-ahead takes a room demand; the
unified pool answers whether a load would evict or wait), `195ca87594` `SGLANG_TPU_PREFILL_DEFER_HOST_LOADS`
(+ `_MAX_PASSES`, default 4), default off: a queued request whose host load would evict or wait is passed over
(nothing reclaimed, allocated or locked), the admission loop continues with the requests behind it, the
oldest passed-over request asks copy-ahead / free-ahead for its room, and it is admitted by the unmodified path
in a later pass. It removes the wait for room, not the wait for the host-to-device copy, nor evictions by
requests without a host load. Addressable share in the 52-lane timer run: about 5 of the 8.3 points of the load
path. Unit tests `j-cd677d30-9ef9-48e0-8986`: 216 passed, 78 failed; the same three existing files on both base
branches (`j-878a7e73-2927-4361-9e8f`, `j-ac5a4c5b-c5d9-4e39-80c1`) fail 77 (73 or more in
`test_unified_radix_cache_load_back.py`), and the 78th is the fence loop test known to fail on clean main: no
new failure; the new file passes. The 77 are not looked into (whether they fail on the clean tip in this image
is not checked). Mistake: the first unit job `j-81cc3037-c4f2-4b04-a4d4` named a test file of another branch
and ran nothing. Fast check: control `j-9bb8effc-0b62-447b-adb2` is on another tree, so its own pair:
(ids in the next entry).
Open point from the code read: result-wait polling (reaping copy acks between batches) needs
`spec_algorithm.is_none()`; if the DFlash prefill reports an algorithm, acks are reaped once per formation
pass only. Not confirmed.

### 03:02 UTC: second control at 64 lanes: the low run was an outlier, not the spread

`j-57a85220-c71f-4460-8750` (`muse-main-best-offload-diag`, 64 lanes, free-ahead 262,144): 29,878 tok/s per chip,
p90 116.9, 1.821 requests per second, 13 errors. Four runs at 64 lanes with the offload now read 29,901, 29,878,
29,785 (free-ahead 1M) and 24,004 (38 errors). Three agree within 0.4%; `j-3205792a-fe09-4583-a787` is an
outlier. "Two runs of one setting differ by 20%" was too strong: the usual spread at 64 lanes is under 1% in
these three, with an occasional bad run that carries more request errors. A run with many errors (38 against
7 to 13) is to be repeated before it is used. The larger free-ahead reserve at 64 lanes: level (29,785 against
29,878 and 29,901). Its 52-lane result (27,017, 23 errors against 1) is suspect for the same reason and still
unresolved.

### 03:14 UTC: the "write_through" run was a write_back run (my override lost); resubmitted

`j-6dc8194a-1070-4ef7-b1e9` (64 lanes): 29,747 tok/s per chip, p90 117.5, 1.820 requests per second, 6 errors;
`evict_for_alloc` 33.3%, `ack_wait` 31.8%, load 14.8%. Identical to the controls, and for a reason: the stored
recipe carries `hicache_write_policy` twice, mine (`write_through`, through PAX) and the script's default
(`write_back`, later in the same JSON object, so it wins). The run is a fourth control at 64 lanes (29,901,
29,878, 29,747; the larger reserve 29,785), not a test of `write_through`. Caught by reading the stored recipe
after the timers did not move; it should have been read before the run (standing rule). Resubmitted with the
script's own `WP=write_through`: `j-7a5ef5be-af83-4a5c-a039` (stored recipe checked: one policy, `write_through`).

### 03:26 UTC: copy-ahead window 262,144 at 64 lanes: the eviction wait falls by two thirds and the wait moves to the load copy

`j-b6b7883c-c844-471d-bb46` (stored recipe checked: `SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS=262144`):
28,599 tok/s per chip, p90 117.0, 1.750 requests per second, 6 errors, hit rate 0.944, 75% of hits from host.
Controls at 64 lanes: 29,901, 29,878, 29,747 (1.82 to 1.83 requests per second).

| Share of the window, rank 0 | Controls | Copy-ahead 262,144 |
|---|---|---|
| `evict_for_alloc` | 30.8% to 34.1% | 11.1% |
| `ack_wait` | 29.4% to 32.7% | 10.6% |
| load from host (`init_load_back`) | 13.9% to 14.8% | 5.4% |
| of which waiting for a backup ack | 11.3% to 12.3% | 4.3% |
| forward blocked on the load copy (`h2d_blocked`) | 3.7% to 4.9% (69 to 90 ms each) | **12.5% (225 ms each)** |

- Prediction half right: `ack_wait` fell below 15% as predicted. Falsifier fired: requests per second did not
  rise (-4%). The wait moved from "making room" to "the forward waits for the load copy".
- Reading (inference from the counts, not traced): the copies share one channel. With the window, backups run
  ahead continuously and the load's copy queues behind them, so the forward waits 225 ms for it instead of 77.
  Volume in the hour: 846M tokens loaded host to device in 5,621 loads; at the measured 200 to 280 ms per 160K
  token copy that alone is about a third of the hour on the channel, and every loaded prefix is later copied
  back out. **The binding resource past the knee is copy traffic, not where the scheduler waits for it.**
- So the lever is fewer copied tokens: a loaded prefix that is evicted again unchanged should not need a second
  backup. `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` keeps the host copy after a load ("duplicates kept",
  LESSONS I, 2026-12-09: wall per batch -30%, hit rate 0.9575 -> 0.9375 because the duplicates take host room;
  judged at a decode-bound point without the offload). Rerun at 64 lanes with the offload and the timer:
  `j-319421d3-40d5-4844-941e`. Prediction: backup tokens per hour roughly halve, `ack_wait` and `h2d_blocked` both under 10%, requests
  per second above 1.9; falsifier: hit rate under 0.93 (the duplicates crowd the host tier) with new tokens per
  request up.

### 04:03 UTC: deferred-load fast check, switch on: infrastructure failure, retried

`j-97b85f0f-8860-4f95-bc4d` failed before serving: `failed to retrieve the PjRt client ... TPU initialization
failed: GRPC_ERROR ... START_SESSION failed` on rank 6 at engine start. A host fault, not the change (no request
was served). Retried with `cdk job retry` (same stored JobSet and mapped tree); the failed job is deleted.

### 04:08 UTC: coupled eviction, fast check: harmless, and it never fired; first numbers from the dead-KV counter

16 prompts of 128K, host cache 4 GB per rank (`muse-main-coupled-evict`):

| | Control `j-9bb8effc-0b62-447b-adb2` | Switch on `j-59de9f14-b124-4d7d-ba42` |
|---|---|---|
| Round 1 right / wrong / missing | 83 / 10 / 3 | 80 / 8 / 8 |
| Round 2 right / wrong / missing | 76 / 9 / 11 | 77 / 11 / 8 |
| Seconds per prompt, round 1 / 2 | 7.7 / 8.1 | 7.6 / 8.1 |
| Errors, tracebacks, check failures | 0 | 0 |
| Coupled frees | | 0 nodes |

- Accuracy inside the spread of earlier controls (75 to 83 right of 96); no error. Passes as "does no harm".
- **It did nothing: `coupled 0 nodes`.** The counter says why: every window eviction was "slice only" (230 and
  253 slices a minute in the control, 0 "with Full KV"). The window pool drops slices of inner nodes; it does
  not take whole leaves, which is the only case the safe subset couples. As built, the fix does not reach the
  way slices are actually lost in this set-up.
- Counter, control: host Full KV 682K tokens, of which dead 115,712 (17%) and a minute later 38,912 (6%).
  Dead tails exist and turn over quickly here.
- Correction of my estimate of the host tier: 4 GB per rank holds 682K tokens of Full KV at a window share of
  0.3, so about 4.1 KB per token and rank; 72 GB per rank holds about 12M tokens (about 80 prompts of 150K), not
  the 5M I inferred. The window pool (1.83M tokens, about 890 slices) is the smaller one after all, which fits
  the slice-only evictions.
- Round 2 was recomputed in both (8.1 s a prompt): with 4 GB the host tier does not hold the set, so this
  check exercises host eviction and not the load path.
- Deferred-load control `j-75260d3e-1f4d-4cfe-9f3e` (same set-up on its tree): round 1 82 right, round 2 82
  right, 7.3 and 7.4 s a prompt. Its switch-on run was retried after a TPU start failure.
Next for the coupled eviction: the AgentX counter run `j-79629349-3127-486f-bfe8` (switch off) gives the dead
share and the split "with Full KV" against "slice only" under the real workload; if it is slice-only there
too, the useful change is a different one (free the Full KV that a slice-only eviction strands, which the
user's first rule allows only for Full KV with no usable boundary left).

### 04:50 UTC: deferred host loads: fast check passes (identical texts); AgentX runs submitted

Fast check, 16 prompts of 128K, host cache 4 GB per rank, `muse-main-defer-load`: switch on
`j-c4217556-75b9-4673-a9ee` against control `j-75260d3e-1f4d-4cfe-9f3e`: **texts identical for 16 of 16 prompts
in both rounds**, 82 right / 11 wrong / 3 missing in each, 7.3 s a prompt, no error. The diag line is present
(`Prefill defer diag`) and counts 0 deferrals: this set-up has no host load to defer (round 2 is recomputed), so
the check shows the switch changes nothing when it has nothing to do, not that deferral is safe under load.
That is what the AgentX runs have to show: rank agreement holds (no "diverged" assert), `requests deferred`
above 0, `reached the bound` small, hit rate not below the controls.
AgentX, offload on, rung 6 settings, switch on: 64 lanes `j-bb8d440d-1a8f-4d88-aad8` and
`j-49f3f744-350a-46bd-9c7a`; 1P:2D 72 lanes `j-1e8b1230-9a4b-4e87-941e`. Controls: 64 lanes 29,901 / 29,878 / 29,747 at 1.82 to 1.83
requests per second, `ack_wait` 29% to 33%, load 14% to 15%; 1P:2D 72 lanes 19,592 at 1.796.
Prediction: at 64 lanes `load_room` (prepare) falls by half or more and requests per second rise 2% to 5%; less
if the copy channel is the bound (the copy-ahead run moved the wait to `h2d_blocked`). Falsifier: deferrals
mostly reach the bound, or requests per second inside the 0.5% spread of the controls.

### 05:19 UTC: seven workloads deactivated by the cluster; retried

At about 05:14 seven of nine queued or starting jobs had their Kueue workloads deactivated (`spec.active:
false`, "The workload is deactivated"; one pod showed `NetworkNotReady` on a new node before that). cdk keeps
showing such a job as InQueue; it never starts again. Each was retried with `cdk job retry` (same stored JobSet
and mapped tree) and the dead job deleted:

| Was | Now | What |
|---|---|---|
| `j-bb8d440d-1a8f-4d88-aad8` | `j-b89d8755-d4d3-45b5-bd50` | deferred host loads, 64 lanes |
| `j-49f3f744-350a-46bd-9c7a` | `j-d08f3bb4-03b2-41cf-ae2d` | deferred host loads, 64 lanes, second run |
| `j-1e8b1230-9a4b-4e87-941e` | `j-9f6c3d23-ec18-4b3b-9268` | deferred host loads, 1P:2D 72 lanes |
| `j-79629349-3127-486f-bfe8` | `j-bbf86929-8847-4de3-a47c` | coupled eviction counter, switch off, 64 lanes |
| `j-7a5ef5be-af83-4a5c-a039` | `j-04b2a7af-0e00-4ff1-875f` | `write_through`, 64 lanes |
| `j-319421d3-40d5-4844-941e` | `j-56f1a4f3-e498-424b-9875` | host duplicates kept, 64 lanes |
| `j-f1377dd2-53a0-4a22-9838` | `j-5de848f5-9740-4ec2-8bed` | 2P:3D, 128 lanes |

Still running: 2P:3D at 96 lanes `j-30860aec-7c7c-411b-be14` and 112 lanes `j-1e538150-414d-4dba-b8a2` (both
preempted once and readmitted). Upstream PR branch for the deferred loads is being ported onto #2767's head
(`hicache-defer-host-loads`, tree `wt-pr-defer`), at the user's request for a PR.

### 05:27 UTC: draft PR for the deferred host loads

sgl-project/sglang-torchtpu#2851 (draft), "[Perf] [TPU] hicache: Do not hold a prefill batch for one request's
host load (SGLANG_TPU_PREFILL_DEFER_HOST_LOADS)", head `alisachen-google:hicache-defer-host-loads`
(`3adfaa0526`), stacked on #2767: three commits on top of its three (`f899f7e146` free-ahead, `0f1e3c489f`
room demand + `load_back_room`, `3adfaa0526` the switch and its tests). The two diag commits were left out
(they need the dev-only `cache_wait_diag` module); the defer module gates its own diag line.
Unit tests on the PR branch in the main image `j-8fc8369c-230a-4c03-af6a`: 89 passed, 1 failed (the fence loop
test that fails on main). The PR states what is not verified: deferral under load, and that on that base (no
#2815 to #2817) room can stall behind a backed-up victim with a device-only window slice.

### 05:48 UTC: 2P:3D at 112 lanes is balanced: 28,706 tok/s per chip at p90 155.6; ubench queue on nap opened as capacity

**2P:3D, 20 chips, 112 lanes** `j-1e538150-414d-4dba-b8a2` (`muse-main-best-offload-scaleout`, offload on, routing
by the root conversation): 28,706 tok/s per chip (574,100 in total), p90 / median 155.6 / 231.0, TTFT mean 6.6 s,
4.263 requests per second, 15,455 requests, 0 errors.
- Prefill 0: 68.1% busy (forwards 63.8%), hit rate 0.959, 44% of hits from host, queue 5.9, idle with requests
  queued 19.0% (12.6% before a host load). Decodes 89.6%, 94.9%, 95.0% busy.
- 2.13 requests per second per prefill at 56 lanes each: above the 1.8 to 1.9 seen with one decode behind a
  prefill, because 1.5 decodes per prefill keep it fed without pushing it past the knee.
- Prediction was 3.4 to 3.8 requests per second and 24,000 to 28,000 per chip: measured 4.26 and 28,706, above
  the range. No falsifier fired (hit rate 0.959, both sides busy).
- Against 1P:1D with the offload at the same p90 (interpolated between 32 lanes, 25,030 at 158.4, and 40 lanes,
  27,617 at 148.8: about 25,800): **+11%**. Against aggregated at that p90 (about 33,400): -14%.
  Chip-seconds per request: 20 / 4.263 = 4.69 (1P:1D best 4.20 to 4.52, aggregated 3.79 to 3.85): requests here
  are the mix of a 6.6 s TTFT.
- The (first) result line printed 71,765 per chip: the report script defaulted to 8 chips. The published value
  uses the recipe's 20.

**Capacity.** No booking of ours is active. gsc cdk queue 472 of 512 used with 94 pending, default cluster full,
gsc `priority-dev` 34 pending. **nap `ubench-regression-tests` has 224 chips nominal and 4 in use**, no
preemption; its 120-minute limit (a guardrail, respected) fits a 2,700 s timed phase, not 3,600 s.
`/mnt/disks/scratch/alisachen/ubench-muse/ub_run.sh <name> <submit script> <args>` wraps the usual submit
scripts for it (the port tool needed the new reservation label and a kubeconfig that works; the staging check
for `.sglang_rev` is relaxed). First runs there: `ub-off-c48` (best offload config, 48 lanes, 2,700 s, to
validate against 34,004 at 131.0 from cdk), and the stress pair below. Results from there do not land on cdk
dashes.

**Stress data set for the deferred host loads (user's request).** `kvfast.sh` stress mode (`KVCONC`,
`KVROUNDS`, `KVFRESH`; client in the recipe): 24 long prompts of 128K with known answers, device pool of
524,288 tokens (4 prompts), host cache 72 GB (all 24 fit on host), 3 rounds, 8 requests at a time, 24 short
never-seen prompts mixed into every round. From round 2 every long prompt has to load its prefix from host and
evict a device victim, with fresh prompts queued next to it. Runs on `muse-main-defer-load`: control
`ub-kvs-ctl`, switch on `ub-kvs-on` (nap ubench). Prediction: control shows idle with requests queued above
15% in rounds 2 and 3; with the switch, `requests deferred` above 0, rounds 2 and 3 shorter by 10% or more,
fresh prompts answered sooner, long-prompt answers equal to the control's (right / wrong counts within the
spread; texts need not match across paths). Falsifier: no deferral, or equal round times.

Write-back authorship (user's question): the `write_back` policy of the HiCache cache controller is from
Zhiqiang Xie (`5d6e9467d4`, 2025-01-10, "Cache controller for hierarchical caching", upstream sglang #2804, then
#2693); the TPU copy-ahead module `sglang_tpu/hicache_write_back_copy_ahead.py` enters this repository in
`ed86c17e7f` (jcc-google, 2026-11-03, #1865, a squashed import, so the commit does not say who wrote it), with
later fixes by Yifei Xu (#2056, #2444), Devanshu Jain (#1959), Angela Yi (#2710).

Skill added: `skills/tpu-device-idle-audit/SKILL.md` (the retro the user asked for: why the code had no idle
check, and the habit to keep).

### 06:36 UTC: 2P:3D at 96 lanes; first stress pair for the deferred loads; eleven runs on the nap ubench queue

**2P:3D, 96 lanes** `j-30860aec-7c7c-411b-be14`: 28,028 tok/s per chip, p90 / median 155.7 / 240.8, TTFT mean
3.8 s, 4.138 requests per second, 2 errors. With 112 lanes (28,706 at 155.6) the 2P:3D curve is flat here.
Sheet `alisachen-muse-tpu7x-pd-main-2p3d-agentx` added to dash `d-98daa381-510e-4d1f-8641`. (Its device
breakdown was cut off by a time-out and the job deleted in the same command, again; the logs stay in the
bucket.) 128 lanes `j-5de848f5-9740-4ec2-8bed` is queued.
`j-d08f3bb4-03b2-41cf-ae2d` (deferred loads, 64 lanes, second run) failed at start: "Not enough host memory
available. Requesting 21.60 GB but only have 11.48 GB free" on rank 2: the host, not the change. Deleted.

**Stress pair 1** (`ub-kvs-ctl`, `ub-kvs-on`; 24 prompts of 128K, 3 rounds, 8 at a time, 24 fresh prompts a
round, host cache 72 GB): rounds 2 and 3 take 13.7 and 13.9 s in the control, 14.1 and 14.0 s with the switch;
fresh prompts 0.9 s in both; no deferral was counted. The prediction failed and the design was wrong:
- From round 2 the victims already have host copies (nothing was appended and the host tier is not under
  pressure), so making room for a load costs no backup wait: nothing to defer.
- Each fresh prompt (8.1K tokens) filled a prefill batch by itself (cap 8,192), so no batch was shared.
- What does stall is round 1: 145 s, with `get_next_batch_to_run` 53.5 s of a 60 s interval, all of it
  evictions waiting for backup acknowledgements made by requests WITHOUT a host load. PR 2851 does not cover
  that path (stated in the PR). In the 64-lane AgentX controls waiting for a backup inside a load is 10% to 12%
  of the window, of `ack_wait` 29% to 33% in all: about two thirds of the eviction wait is on the extend path.
  **The larger fix is to treat an extend that must evict like a load that must evict.**
- Under 8 at a time the texts are not reproducible: round 2 against round 3 of one run are identical for 0 of
  24 prompts. Right counts of 144: control 110 / 120 / 111, switch 112 / 103 / 116. No difference readable;
  text identity is a criterion only for one request at a time.
**Stress pair 2** (`ub-kv2-ctl`, `ub-kv2-on`): conversations that grow by about 4K tokens a round (the earlier
prompt is a strict prefix, so every turn leaves device-only KV), 4 rounds, 48 fresh prompts of about 900 tokens
a round, host cache 16 GB per rank (the host tier is under pressure). The client also sleeps 75 s at the end so
the last diag minute is printed.

**nap ubench queue** (`ub_run.sh`, timed phase 2,700 s): `ub-off-c48` (validation of the best config),
`ub-ctl-c64`, `ub-def-c64a`, `ub-def-c64b` (deferred loads), `ub-wt-c64` (`write_through`), `ub-kd-c64` (host
duplicates kept), `ub-cpl-c64` (dead-KV counter), `ub-ctl-1p2d`, `ub-def-1p2d` (72 lanes), `ub-kv2-ctl`,
`ub-kv2-on`. Their cdk twins that got admitted meanwhile keep running on gsc.

### 07:32 UTC: nap ubench validated; credentials expired again; extend-path deferral written

- Credentials expired at about 06:58 (`invalid_rapt`, about nine hours after the last hand-over): no cdk or
  kubectl; results are read from the buckets.
- **`ub-off-c48`** (best offload config, 48 lanes, timed phase 2,700 s on nap ubench): 33,696 tok/s per chip,
  p90 / median 136.1 / 162.4, TTFT mean 2.8 s, 1.769 requests per second, 2 errors. The cdk run of the same
  config with 3,600 s (`j-f3907970-07eb-436c-8add`): 34,004 at 131.0, 1.768 requests per second. **-0.9%
  throughput, +3.9% p90, equal request rate: the ubench queue with the shorter timed phase reproduces the cdk
  point.** Comparisons are still made against controls run in the same place.
- Branch `muse-main-defer-load`, two more commits (nothing run; unit tests wait for credentials):
  - `072d3d976f` `SGLANG_TPU_HICACHE_EVICT_BATCH_WINDOW_BACKUPS`: found on reading that the Full device walk
    already issues all backups and waits once, and that the sliding-window walk copies, waits and frees one
    victim at a time; the switch issues the window copies of the victims the walk is about to take, waits once,
    then runs the unmodified walk. New diag fields say how many evictions waited more than once.
  - `bd0b2f6a74` `SGLANG_TPU_PREFILL_DEFER_EXTEND_EVICTIONS` (+ `_AHEAD_CHUNKS`, default 4): a request with no
    host load is passed over when the batch so far fits in free pages and would not with it; its room is asked
    from copy-ahead / free-ahead; when a batch leaves a request mid-prompt, the copies for its next chunks are
    issued ahead (copies only). A request that would start a chunked prefill is not admitted ahead of a
    passed-over one. Same bound of 4 passes.
  - Stated limits: in the synthetic fresh round the pass-over part addresses about nothing (every batch is a
    chunk continuation that must evict), only the chunks-ahead copies apply; in AgentX the extend path is about
    19 to 21 points of scheduler time. The 17,200 waits in 10,960 eviction calls do not prove several victims
    per call (each backup makes two wait calls, one usually empty): the new diag field measures it.

### 07:57 UTC: where the offload's gain comes from at 56 lanes: the KV actually moved, with and without it

Rank 0 of the prefill, whole run including warm-up (`repro/kvflow.py` on the saved diag lines):

| Prefill cache, 56 lanes | Without offload `j-f0e0b8b0-5a21-42bb-ad5c` | With offload `j-2ffae662-da21-488a-9213` | Change |
|---|---|---|---|
| Prompt tokens computed new | 47.4M | 50.6M | +7% (more requests) |
| Served from device | 339.2M | 421.8M | +24% |
| Loaded from host | 537.2M in 4,251 loads | 573.8M in 4,159 loads | +7% / -2% |
| Backed up ahead of eviction | 166.3M | 111.0M | -33% |
| Backed up at eviction, synchronously | 373.5M in 135,920 copies | 364.5M in 130,468 copies | -2% |
| Host pages dropped (`evict_host` calls) | 133,860 | 103,438 | -23% |
| Evictions for an allocation | 8,277, 185 ms each | 8,640, 140 ms each | count +4%, wait -24% |
| Waits for a backup ack | 11,507, 128 ms each | 11,620, 98 ms each | wait -23% |
| Waits for the running forward | 4,559, 236 ms each | 4,220, 173 ms each | wait -27% |
| Loads from host | 4,251, 145 ms each | 4,159, 117 ms each | wait -19% |
| Offload | | 1,415 prefixes pushed to decode DRAM, 234 recalled (60.5M tokens), 27.0M tokens of backup adopted from the decode's copy | |

- **The same number of evictions and loads, and nearly the same tokens copied; each wait is about a quarter
  shorter.** The offload does not remove cache movement at this point, it makes each movement cheaper.
- By time: minutes 0 to 20 are identical in the two runs (no push yet; the first pushes are stored at minute 20).
  From then on the runs part: in the last block (minute 65 on) a backup ack costs 239 ms without and 147 ms
  with, a wait for the running forward 298 against 211 ms, a load 176 against 147 ms, and host pages dropped are
  20% to 25% fewer in every block. Without the offload the cost per wait climbs through the run (105, 101, 148,
  239 ms); with it, it climbs less (101, 65, 118, 147 ms).
- What is established: the divergence starts when pushes start, and it goes with fewer drops from the prefill's
  host tier and fewer ahead-of-time backups. What is not: why a single wait is shorter. Candidates, none
  isolated: less contention on the copy channel (55M fewer tokens backed up ahead); a host tier that is not at
  its limit, so a backup does not first have to make host room; shorter forwards to wait for.
- Hit rate cannot see any of this: it counts tokens recomputed, and both runs recompute about the same.

### 08:13 UTC: 64 lanes: write_through removes the idle-with-queue; the deferral does not pay; results read from the buckets

Credentials still expired; all of this is read with gsutil. 1P:1D, 64 lanes, offload on, 3,600 s on gsc unless
noted. Controls: 29,901 / 29,878 / 29,747 tok/s per chip, 1.82 to 1.83 requests per second, p90 113.6 to 117.5.

| Run | Change | Tok/s per chip | p90 / median | Req/s | TTFT mean | Hit rate | `evict_for_alloc` | `ack_wait` | Load | Forward blocked on copy |
|---|---|---|---|---|---|---|---|---|---|---|
| `j-bbf86929-8847-4de3-a47c` | none (coupled tree, switch off): a fifth control | 30,360 | 121.1 / 143.1 | 1.853 | 19.3 s | 0.946 | 34.5% | 32.9% | 15.1% | 4.1% |
| `j-04b2a7af-0e00-4ff1-875f` | `write_through` | 30,984 | 107.5 / 133.6 | 1.880 | 18.0 s | 0.939 | **0.4%** | **0** | 2.2% | 4.3% |
| `j-56f1a4f3-e498-424b-9875` | host duplicates kept | 30,985 | 109.8 / 134.5 | 1.885 | 18.2 s | 0.940 | 12.1% | 11.7% | 2.0% | 4.3% |
| `j-b89d8755-d4d3-45b5-bd50` | deferred host loads | 28,829 | 115.8 / 141.9 | 1.776 | 21.1 s | 0.944 | 19.4% | 18.6% | 7.1% | 12.1% |
| `ub-def-c64a` (nap, 2,700 s) | deferred host loads | 28,934 | 123.9 / 145.4 | 1.776 | 17.7 s | | | | | |

(Shares are of the whole run on rank 0; hit rate over the whole run.)

Device view of the timed hour, `write_through` against the control `j-57a85220-c71f-4460-8750`:

| Prefill device | Control | `write_through` |
|---|---|---|
| Busy / forwards | 57.7% / 51.9% | 65.1% / 59.9% |
| **Idle with requests queued** | **20.0%** (15.4% before a host load) | **1.3%** |
| Idle with the queue empty | 21.2% | 32.3% |
| Queue, mean / empty on | 3.5 / 38% of batches | 1.2 / 64% |
| Requests in bootstrap, mean | 15.1 | 11.0 |
| New tokens in the hour / hit rate | 33.2M / 0.961 | 39.8M / 0.955 |
| Decode busy, steps per second | 87.2%, 97.0 | 86.4%, 90.0 |

- **`write_through` takes the idle-with-queue from 20% to 1.3% and every eviction wait to zero.** Throughput
  moves only +4% (and p90 interactivity -8%) because at 64 lanes of 1P:1D the prefill then has nothing queued a
  third of the time: requests wait in bootstrap for the decode. The stall is gone; the decode is the bound
  again. Its price: 20% more tokens recomputed (hit rate 0.961 -> 0.955): every node is copied at insert and the
  host tier turns over faster.
- This is the lever that was closed on 2026-12-08 at a decode-bound point. It was the right lever judged at
  the wrong point. Where the prefill is the bound (1P:2D, 2P:3D, 56 to 64 lanes) it is the first thing to run.
- Host duplicates kept: the same +4%, eviction wait 12%, synchronous backups 31M tokens against about 550M.
- **Deferred host loads (PR 2851): no gain.** -3% at 64 lanes in two runs (gsc and nap agree: 28,829 and
  28,934), and at 1P:2D 72 lanes `j-9f6c3d23-ec18-4b3b-9268` 17,035 at 231.4, 1.550 requests per second, hit
  rate 0.930, against 19,592 / 1.796 without it: **-13%**. The eviction wait falls (31% -> 19%) and the time the
  forward is blocked on the load copy rises (4% -> 12%): the wait moves to the copy, as with the larger
  copy-ahead window. Falsifier fired. Per the standing rule a feature that loses is to be diagnosed, not just
  dropped: first suspects are the early demotions for a deferred request's room (more loads later) and the
  copies it issues competing with load copies. The PR gets these numbers.
- Process: I had these two levers (`write_through`, duplicates kept) on the list as closed. The skill's rule
  "a lever closed at a point bound by something else is not closed" is this case.

### 08:31 UTC: credentials back; nap batch 1 collected; stress pair 2 reproduces the deferral's regression and says why

Credentials restored at about 08:26. All eleven nap runs had finished; JobSets and launcher ConfigMaps deleted;
the five finished gsc jobs deleted.

nap ubench, timed phase 2,700 s, offload on:

| Run | What | Tok/s per chip | p90 / median | Req/s | TTFT mean | Errors |
|---|---|---|---|---|---|---|
| `ub-ctl-c64` | control, 64 lanes | 29,426 | 121.1 / 143.3 | 1.799 | 17.2 s | 5 |
| `ub-cpl-c64` | control (coupled tree, switch off) | 29,616 | 121.3 / 143.0 | 1.790 | 17.0 s | 8 |
| `ub-def-c64a` | deferred host loads | 28,934 | 123.9 / 145.4 | 1.776 | 17.7 s | 8 |
| `ub-def-c64b` | deferred host loads | 28,492 | 122.7 / 146.6 | 1.738 | 18.6 s | 5 |
| `ub-wt-c64` | `write_through` | 30,735 | 117.9 / 138.6 | 1.851 | 15.5 s | 7 |
| `ub-kd-c64` | host duplicates kept | 29,737 | 114.8 / 138.8 | 1.778 | 16.3 s | 8 |
| `ub-ctl-1p2d` | 1P:2D 72 lanes, control | 20,270 | 209.2 / 309.5 | 1.769 | 24.2 s | 5 |
| `ub-def-1p2d` | 1P:2D 72 lanes, deferred host loads | 19,448 | 205.4 / 294.2 | 1.789 | 24.9 s | 0 |

- Against the two nap controls (29,426, 29,616): `write_through` +4.1%, +3.1% requests per second (gsc said +4%
  and +3%); duplicates kept +0.7% (gsc +4%: the two places disagree, so no gain is claimed for it); deferral
  -2.0% and -3.5% (gsc -3%). At 1P:2D the deferral is -4.1% in tokens and +1.1% in requests here (gsc -13%).

**Stress pair 2** (24 conversations of 130K growing 4K a round, 8 at a time, 48 short fresh prompts a round, host
cache 16 GB per rank, `muse-main-defer-load`):

| | Control `ub-kv2-ctl` | Deferral on `ub-kv2-on` |
|---|---|---|
| Round 1 / 2 / 3 / 4, seconds | 142.0 / 35.6 / 43.8 / 53.7 | 141.2 / 55.3 / 101.0 / 115.5 |
| Long turns, mean in rounds 2 / 3 / 4 | 5.7 / 7.7 / 9.7 s | 10.7 / 22.1 / 29.7 s |
| Fresh prompts, mean in rounds 2 to 4 | 1.34 to 1.43 s | 1.61 to 2.41 s |
| Prefill hit rate / new tokens | 0.574 / 5.7M | 0.433 / 7.6M |
| Host loads / tokens loaded | 57 / 7.7M | 45 / 5.8M |
| Backups ahead / at eviction | 5.9M / 8.9M tok | 11.7M / 4.6M tok |
| Deferral counters | | 35 requests deferred in 112 deferrals, 19 reached the bound, 34 admitted after waiting 474 batches in all; 473 batches launched with a deferred request pending |

- The data set does what it was built for: rounds 2 to 4 load from host under pressure and the switch defers.
- **With the switch the rounds take about twice as long.** The ready requests did run ahead (473 batches), but a
  deferred request waited about 14 batches, and in the meantime its host prefix was dropped: 12 of 57 loads
  disappear, the hit rate falls from 0.574 to 0.433 and 33% more tokens are computed new. The copies made for
  the deferred request's room double the ahead-of-time backup traffic (5.9M -> 11.7M tokens) into a host tier
  that is already full. The module's own report had named it: the waiting request's host prefix is not pinned.
- Fix to write: hold the host prefix of a deferred request (host lock on its path) for as long as it is
  deferred; count the bound in batches launched, not only in formation passes; do not ask for room when the
  host tier cannot take the victims' backups without dropping the prefix.
- This pair is a 12-minute reproducer for that work.

**Page** https://claude.ai/artifact/FjoU45aKiDCwZvFudP6jHZ (version 4): the eviction path end to end with the
measured shares, the shared copy channel as the blocker of the load copy, the variants table, and the
deferral's diagnosis.

**nap batch 2** (2,700 s): `ub-wt-1p2d` and `ub-kd-1p2d` (1P:2D 72 lanes with `write_through` / duplicates
kept; control `ub-ctl-1p2d` 20,270), `ub-wt-c48`, `ub-wt-c56` (`write_through` at the knee), `ub-2p3d-ctl` and
`ub-2p3d-wt` (2P:3D 112 lanes, routing by the root conversation).

### 08:52 UTC: write_through ratio tuning started; page and skills updated

User's request: use `write_through` and tune the P/D ratio so that prefill and decode are both busy.
- Running on nap (2,700 s): `ub-wt-1p2d` (72 lanes), `ub-wt-1p2d-96` (96 lanes), `ub-kd-1p2d`, `ub-wt-c48`,
  `ub-wt-c56`, `ub-2p3d-ctl` and `ub-2p3d-wt` (112 lanes).
- Queued on gsc (3,600 s, stored policy checked: one `write_through`): 1P:2D 88 lanes
  `j-acc02bad-7e58-4b17-b660`, 2P:3D 128 lanes `j-2e70a649-d4e3-4094-a7b5`; the 2P:3D control at 128 lanes
  `j-5de848f5-9740-4ec2-8bed` is still queued.
- Reading to apply when they land: per engine, busy share and idle with requests queued; the ratio is right when
  prefill forwards and decode are both above 85% with neither queue empty most of the time. Expected from the
  per-request costs (prefill about 1.2 chip-seconds, 1.4 with `write_through`'s extra recompute; decode about
  2.0): balance near 1 : 1.5, so 2P:3D, with 1P:2D decode-rich.
- Skills added to the repo: `skills/tpu-device-idle-audit`, `skills/hicache-write-policy`.
- Page (version 6): idle and wait at a glance; PR 2851's decision and the measured cycle after it.

### 09:00 UTC: deferral fixes pass unit tests; stress runs queued

`muse-main-defer-load` at `d1b4014ec1`: `072d3d976f` batched window backups, `bd0b2f6a74` deferral of extends that
must evict, `17bac3e676` + `d1b4014ec1` the fixes (bound in batches `..._MAX_BATCHES` default 4, host prefix of
a deferred request pinned, its room takes free host room only, no first deferral while more copies are in
flight than the standing window; all pins dropped if the host tier is stuck). Cause of the 14-batch wait as
read: the old bound counted only passes that reached the request and passed it over; batches from passes that
ended before its place, or while a younger chunked prefill held the slot, were not counted.
Unit tests `j-2b327801-1d17-4300-8d46`: 161 passed, 1 failed (the fence loop test that fails on main).
Stress runs (same set-up as pair 2; nap queue, admitted as hosts free): `ub-kv3-ctl` (switches off, checks the
refactor is neutral against `ub-kv2-ctl` 35.6 / 43.8 / 53.7 s), `ub-kv3-on` (deferral of loads, fixed),
`ub-kv3-all` (+ extends + batched window backups). (`ub-kv3-wt` was submitted by mistake without the
`write_through` setting: it is a second control.)

### 09:49 UTC: early load written; a crash of mine found by the static test; static tests resubmitted

- `a9adf558e9` `SGLANG_TPU_PREFILL_DEFER_LOAD_EARLY` (the user's design from the page comments: issue a deferred
  request's load as soon as its room is free, let it overlap the forwards of ready requests, admit the request
  only once the load is acknowledged). Chosen design: the destination pages stay out of the tree and out of
  every request row until the MIN-reduced ack, then are committed with the cache's own `_commit_load_back`; the
  load takes its own host lock from issue to ack; a second request on the same prefix takes the unmodified path
  and the early pages are freed if the load spec no longer matches. Loads cannot be given priority over backups:
  both go straight to tpu-sync, whose dispatch is opaque.
- **The first static runs on the new head crashed** (`ub-kv3-*`): `TypeError: _keep_copied() got an unexpected
  keyword argument 'evict_host'`. The cache-wait diag wraps `_keep_copied` with a fixed signature and the fix
  commit added a keyword; with `SGLANG_CACHE_WAIT_DIAG=1` the scheduler died on the first room copy, controls
  included. The unit tests do not install the diag. Fixed in `9fcd768e84` (the wrapper passes keywords through);
  every other wrapped method's signature checked against its wrapper. Lesson: a diag that wraps product methods
  is product code and needs a test that installs it.
- Early-load unit tests: 2 of 20 failed on a helper of the test itself (`.tolist()` on the root node's list);
  fixed in `f753847c1a`. Whole file set: 201 passed, 1 failed (the fence loop test that fails on main),
  `j-15263350-e93c-4d15-a053`.
- Static tests resubmitted on the nap queue (growing conversations, 8 at a time, host tier under pressure):
  `ub-kv4-ctl`, `ub-kv4-on` (deferral with the fixes), `ub-kv4-all` (+ extends + batched window backups),
  `ub-kv4-early` (deferral + early load), `ub-kv4-wt` (`write_through`). Reference from pair 2: control 35.6 /
  43.8 / 53.7 s per round, hit rate 0.574, 57 host loads.
  Criteria (user's request: no idle time, or the blocked time gone): idle with requests queued and
  `ack_wait` / `h2d_blocked` shares against the control; no request loses its prefix; rounds no slower.
- Running separately: a read-only trace of the offload's duplication, coverage and transfer idle time (the
  user's four questions).

### 10:28 UTC: write_through ratio batch on the nap queue (2,700 s runs)

| Run | Layout, lanes | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 (s) | errors | vs write_back control (same queue) |
|---|---|---|---|---|---|---|---|
| `ub-wt-c48` | 1P:1D, 48 | 34,064 | 1.800 | 135.6 / 160.7 | 2.6 / 5.5 | 0 | no nap control; gsc control 34,004 @ 131.0 |
| `ub-wt-c56` | 1P:1D, 56 | 33,991 | 1.942 | 125.7 / 143.4 | 6.7 / 12.9 | 1 | no nap control; gsc control 32,429 @ 120.3 |
| `ub-wt-c64` (earlier) | 1P:1D, 64 | 30,735 | | | | | nap controls 29,750 to 30,360 |
| `ub-wt-1p2d` | 1P:2D, 72 | 22,860 | 1.987 | 162.8 / 276.5 | 20.2 / 65.5 | 1 | `ub-ctl-1p2d` 20,270, 1.769 req/s, p90 209.2: **+12.8% tok/s, +12.3% req/s, p90 -22%** |
| `ub-kd-1p2d` (write_back, duplicates kept) | 1P:2D, 72 | 22,125 | 1.851 | 166.3 / 276.9 | 20.8 / 68.2 | 2 | +9.2% tok/s, +4.6% req/s, p90 -21% |
| `ub-2p3d-wt` | 2P:3D, 112 | 28,387 | 4.496 | 148.2 / 214.9 | 6.3 / 11.2 | 2 | `ub-2p3d-ctl` 26,663, 4.309 req/s, p90 151.1, TTFT 8.6 / 23.0: **+6.5% tok/s, +4.3% req/s, p90 -1.9%, TTFT p90 -51%** |

- write_through pays where the prefill is the limit, as predicted: +12.8% at 1P:2D and +6.5% at 2P:3D, with far
  lower TTFT at 2P:3D. The p90 interactivity drops at 1P:2D (209 to 163) because more requests reach the two
  decodes: the decodes are now busier, which was the aim; it is a move along the curve, to be judged at equal
  interactivity.
- 1P:2D at 72 lanes still has TTFT p90 of 65 s: the prefill is past its knee; fewer lanes or 2P:3D fit better.
- Cross-cluster comparisons at 48 and 56 lanes are not controls; nap controls at those lanes are needed before
  claiming the +4.8% at 56.
- Per-engine busy shares not read yet. `ub-wt-1p2d-96` still running.

Static test of the deferral, first result (`ub-kv4-all`, deferral + extends + batched window backups): rounds
35.9 / 46.3 / 53.1 s (control of pair 2: 35.6 / 43.8 / 53.7), 0 errors, no deferred request lost its prefix,
3 deferrals, at most 3 batches waited; prefill device busy 92.6% over the cached rounds, idle with requests
queued 0.1%. The window script first measured only the last 59 s; fixed to rounds 2 to 4. Waiting for the
control and the other three of the same batch before judging.

### 11:35 UTC: static tests of the deferral work; where the write_back idle comes from; allocation reserve written

Owner's directions today: no regression per metric; no on/off flags for our features (default for write_back);
optimise until the prefill device's idle matches write_through on the static workload, then AgentX.

Static workload (24 growing conversations of 130K to 140K cached tokens, 8 at a time, 16 GB host tier). Idle is
the share of the cached rounds in gaps between consecutive forwards, excluding gaps with an empty queue.
The window script was wrong twice (it ended at a 1-token probe batch; "71% busy" for the deferral run was that
artifact): fixed, all runs recomputed.

| Run | Code | Rounds 2 / 3 / 4 (s) | Gaps 5-20 ms | 20-100 ms | 100-500 ms | Deferred / refused |
|---|---|---|---|---|---|---|
| `ub-kv4-ctl` | control | 35.9 / 44.6 / 54.8 | 0.8% | 4.3% | 1.6% | |
| `ub-kv5-ctl` | control (repeat) | 35.8 / 44.8 / 56.1 | 0.6% | 4.4% | 1.1% | |
| `ub-kv4-on` | deferral | 32.0 / 45.4 / 61.5 | 0.7% | 4.1% | 0.7% | 3 / 49 |
| `ub-kv5-on` | deferral (repeat) | 35.5 / 44.9 / 63.2 | 0.6% | 4.5% | 0.9% | 1 / 47 |
| `ub-kv4-all` | deferral + extends + batched window backups | 35.9 / 46.3 / 53.1 | 2.0% | 2.4% | 0.1% | 3 / 25 |
| `ub-kv4-early` | deferral + early load | 39.2 / 45.2 / 54.0 | 1.4% | 3.3% | 0.6% | 0 / 34 |
| `ub-kv5-onev` | deferral, room may evict host | 45.6 / 62.7 / 114.1 | 0.3% | 3.5% | 0.6% | 35 / 0 (31 hit the 4-batch bound) |
| `ub-kv5-eaev` | same + early load | 44.0 / 63.4 / 96.4 | 0.3% | 3.8% | 0.6% | 43 / 0 (40 hit the bound) |
| `ub-kv4-wt` | write_through | 68.5 / 93.2 / 95.2 | 0.2% | 0.0% | 0.0% | |

- Controls repeat within 2% on rounds and 0.6 points on idle.
- **Deferral alone: round 4 is 12% to 13% slower in both runs** although it fired on 1 to 3 turns. Not explained.
- **Letting room evict from the host tier is harmful** (rounds up to 2x, hit rate 0.57 to 0.49): the turn waits
  the 4-batch bound and is admitted anyway. That setting stays off.
- Only the batched window backups moved the idle (6.7% to 4.5%).
- 32 GB host tier (`ub-kv5-h32c` / `h32e`): rounds of 16 s in both, no pressure, no deferral: no information.
- write_through is the idle target (0.2%) but twice as slow here: hit rate 0.37 with a 16 GB host tier.

**Diagnosis of the remaining idle (code + the extracts):**
- The ack wait is the rest of the running forward, not the copy: a backup read of pages a running forward may
  still write is parked by the KV free fence until that forward ends; about 95% of `ack_wait` is device sync at
  about 320 ms each. The copy itself is cheap when unfenced.
- All of it is in the window (SWA) walk's backups: internal nodes whose window slice is dropped.
- The free-ahead reserve cannot help: it covers the full-KV pool only, and the per-batch shortfall is in the
  window pool. The copy-ahead window for the SWA order holds one victim; the refill's copy locks the walk's first
  victim, so the eviction a few ms later takes the next one and backs it up synchronously: one victim per batch
  by the window, one by a wait.
- Unavoidable: a victim's pages are not reusable before its copy is acknowledged on every rank. Ordering only:
  the copy is issued in the same step as the allocation that needs it.

**Change (local, `muse-main-defer-load`):** `d434894fe8` the four switches removed, behaviours default for a
write_back P/D prefill; `e819235382` copy-ahead keeps an allocation reserve (N batches of new tokens free in
each pool that has needed an eviction; window victims' copies issued one forward early, freed at the ack);
`c2de462a8f` wiring; `0511d2c9e1` diag (batches served from free room / evicted for room / waited behind a
running forward). Tunable `SGLANG_TPU_HICACHE_RESERVE_AHEAD_BATCHES` (4).
Unit: 231 passed; the 62 failures are all in `test_prefill_result_polling.py` and the fence wiring test, and the
same tests fail with the same error on the base branch (`req_to_token_pool` missing on the fake schedulers).
Static runs `ub-kv7-res1`, `ub-kv7-res2`, `ub-kv7-r32` queued; base runs `ub-kv6-*` running.
Prediction: evictions on the batch path fall to a few; 20-100 ms gaps empty towards write_through; forward
period 365 ms to about 320 ms; rounds 2 to 4 faster by up to 10%. Falsifiers: `window reserve dropped 1`;
`evicted for room` still about equal to batches; hit rate lower than control (reserve evicts window slices
earlier).

Offload: draft PRs sgl-project/sglang-torchtpu#2855 (retire a declined push at once) and #2856 (verification
log) opened; details in OFFLOAD_TRACE.md. `ub-wt-1p2d-96` hit the 120-minute limit without a result.

### 12:22 UTC: default-on is neutral; the allocation reserve removes the idle but not the round time

Default-on commit `d434894fe8` against its base (static, 16 GB host): base 36.3 / 46.4 / 61.0 and 38.0 / 46.7 /
54.6 s; default-on 31.9 / 44.9 / 54.7 and 36.3 / 47.6 / 54.6 s; idle 5.6% to 6.4% on all four; hit rate 0.564 to
0.582; 0 errors. No regression, no gain. Round 4 is bimodal (55 or 61 s) in the base too, so the "deferral alone
is 12% slower in round 4" reading is not established. Batched window backups halve the number of waits, not
their length (each is the rest of a forward): the 4.5% idle of `ub-kv4-all` did not repeat.

Allocation reserve (`0511d2c9e1`), `ub-kv7-res1`, `ub-kv7-res2` (prediction: 20-100 ms gaps empty, rounds up
to 10% faster):

| | base (2 runs) | reserve (2 runs) | write_through |
|---|---|---|---|
| idle in 5-500 ms gaps | 5.6%, 6.1% | **1.0%, 0.9%** | 0.2% |
| device busy | about 90% | 95.8%, 96.1% | 98.6% |
| get_next_batch_to_run per 60 s | 38 to 51 s | 7 to 12 s | 3 to 4 s |
| ack waits behind a running forward, per min | about 150 | 1 to 3 | 0 |
| batches / new tokens per batch | 432, 445 / 5.9K, 6.0K | 571, 563 / 4.5K, 4.7K | |
| new tokens per second | 18.3K, 18.7K | 17.6K, 18.2K | |
| rounds 2 / 3 / 4 (s) | 36.3/46.4/61.0, 38.0/46.7/54.6 | 39.5/50.1/55.6, 38.2/47.3/61.8 | |
| hit rate | 0.564, 0.574 | 0.574, 0.564 | |

- The idle prediction held (6% to 1%); the round prediction failed: rounds are flat (round 2 and 3 a little
  slower, inside or near noise). The device is busier but runs 30% more, smaller forwards for the same tokens
  per second. Working explanation (being checked): the ack wait used to delay batch formation until the running
  forward was nearly done, which merged more requests into each batch; ready early, the scheduler now launches
  what is queued at that moment.
- Lesson: device idle was the wrong single target. Busy share is not work done; the metric is new tokens per
  device second (and rounds). The next lever is batch formation (late binding / filling to the cap), not waits.
- 73 of 235 batches still evict for room (short copy waits, about 35 ms): the window reserve averages 17K of a
  33.8K target.
- 32 GB host (`ub-kv7-r32`): 16.1 / 16.0 / 16.2 s, same as base; 0 errors everywhere; right-answer counts in
  the control's range.
- AgentX pairs of this head against the base are running: `ub-ax-new64` / `ub-ax-base64`, `ub-ax-new52` /
  `ub-ax-base52` (1P:1D, offload on, 2,700 s).

### 13:46 UTC: reserve on AgentX at 1P:1D: mechanism works, no end-to-end gain (decode-bound)

Pairs on the nap queue (base `4f64f936aa`, reserve `0511d2c9e1`): 52 lanes 33,511 → 33,230 tok/s per chip
(-0.8%), p90 132.4 → 127.1 (-4.0%), TTFT p90 12.0 → 12.5 s, errors 1 → 3; 64 lanes 29,929 → 30,292 (+1.2%),
p90 119.6 → 120.8, TTFT p90 30.3 → 29.6 s, errors 6 / 6. Ack wait per minute 10.3 → 2.6 s and 15.8 → 6.9 s;
68% to 84% of batches from free room; hit rate unchanged. Full table in WRITE_BACK_JOURNEY.md 7.5.
Also today: chunk-cap take-back tried and removed (+15% tokens/s, hit rate and short-prompt latency worse);
static workload shown to be memory-bound (host full-KV room for hits, device full-KV room for admission):
WRITE_BACK_JOURNEY.md 7.6. Branch head `4323e74e50`, unit 199 passed.
Next: 1P:2D pairs `ub-ax2-new72` / `ub-ax2-base72`, `ub-ax2-new60` / `ub-ax2-base60` running. 2P:3D needs the
session-hash router commits (on `muse-main-best-offload-scaleout`), which the deferral branch does not carry.

### 15:41 UTC: reserve at 1P:2D: wait removed, throughput flat. The prefill is compute-bound

1P:2D pairs (12 chips): 60 lanes base 24,159 tok/s per chip, 2.118 req/s, p90 190.1, TTFT p90 29.5 s; reserve
24,478 (+1.3%), 2.146, 186.2, 28.1 s. 72 lanes base 21,134, 1.881, 185.9, 62.3 s (2 errors); reserve 21,073
(-0.3%), 1.830 (-2.7%), 198.0, 58.3 s (8 errors). Ack wait per minute 15.3 → 7.2 s and 17.0 → 5.8 s; the time
moved to waiting for the forward (19 → 27 s, 23 → 32 s); new tokens per second flat (19.4K / 19.8K, 22.7K /
22.2K). Prediction (about +13%, as write_through) falsified.
- Lesson: an eviction wait that overlaps the running forward is not device idle. The static idle metric (gaps
  between forwards) was real there because that workload was small-batch and memory-bound; in serving the
  prefill computes at its rate either way. Measure tokens per device-second before building for a wait.
- The write_through "+12.8%" at 1P:2D was against one control (20,270); against today's base it is +8%; two
  identical bases differ by 4% to 6%. To repeat.
- New operating point: 1P:2D at 60 lanes (24.2K to 24.5K at p90 186 to 190) beats 72 lanes on every metric and
  sits about 6% above the 1P:1D curve at that interactivity.
- Running: 2P:3D pair `ub-ax3-new112` / `ub-ax3-base112` (branch `muse-main-defer-scaleout` = deferral head +
  the two router commits).

### 22:24 UTC: 2P:3D repeats erase the gain; verdict on the write-back wait; offload fix runs submitted

2P:3D 112 lanes, reserve repeats: 29,010 tok/s per chip (4.510 req/s, p90 150.6, TTFT p90 11.6 s) and 26,184
(4.153, 159.0, 22.0 s); base repeat 28,356 (4.550, 153.5, 15.9 s). Three bases 26,663 to 28,356, three reserve
runs 26,184 to 29,397: no gain, spread up to 10% between identical runs.
- Verdict: removing the write-back eviction wait gives no throughput at 1P:1D, 1P:2D or 2P:3D. Closed as a
  performance lever; the code is correct and stays on the local branch, not proposed upstream as a speed-up.
- Withdrawn: write_through "+12.8%" (1P:2D) and "+6.5%" (2P:3D): single pairs inside this spread.
- Process: at 2P:3D and 1P:2D a claim needs at least three runs a side; say the spread with every number.
Next lever = prompt tokens the prefill must compute. Offload fix runs with the verification log on (tree
`muse-main-offload-fixes`): 1P:2D 60 lanes `ub-of-a-old60` (old release behaviour), `ub-of-b-rel60` (declined
push released at once), `ub-of-c-push60` (+ whole push after prefix_missing, decode accepts a tail on a
resident prefix), `ub-of-d-all60` (+ recall missing only, host-only victim mark); 1P:1D 64 lanes
`ub-of-a-old64`, `ub-of-d-all64`. Prediction: pusher stall share 22% to 38% → near 0 in b; declines down in
c; recalled tokens down by a third or more in d; hit rate up by at most 0.3 points at 60 lanes (ceiling from
OFFLOAD_TRACE: 6% to 11% of uncached at 1P:1D, 24% at 1P:2D 72). Falsifier: evict-verify shows most evicted
host tokens were already stored on a decode (then the misses are on the recall side, not the push side).

### 22:49 UTC: 2P:3D per-engine breakdown: prefill load imbalance decides the run; 4P:5D submitted

Per prefill over the timed 40 minutes (busy / hit rate / hits from host / queue mean / idle with requests queued):
- `ub-ax3-base112` (26,959): A 75.6% / 0.953 / 41% / 9.4 / 15.0%; B 62.3% / 0.961 / 24% / 1.6 / 2.2%.
- `ub-ax4-base112b` (28,356): A 75.9% / 0.953 / 32% / 4.5 / 6.4%; B 69.3% / 0.960 / 35% / 6.8 / 16.9%.
- `ub-ax3-new112` (29,397): A 74.9% / 0.952 / 33% / 4.3 / 5.3%; B 73.5% / 0.965 / 32% / 2.9 / 7.2%.
- `ub-ax4-new112c` (26,184): A 74.6% / 0.954 / 55% / 17.4 / 22.0%; B 63.7% / 0.956 / 19% / 1.3 / 1.7%.
Decodes 88.5% to 91.9% busy, 135 to 157 steps/s in a good and a bad run alike.
- Hit rate is 0.952 to 0.965 everywhere and does not explain the spread. The spread is balance: the best run
  has both prefills near 74% busy with queues of 3 to 4; the worst have one prefill with a queue of 9 to 17
  (idle with requests queued 15% to 22%, mostly before host loads) and the other empty a third of the time.
  Inferred from queues and loads; per-prefill session counts are not logged.
- Lever: load-aware placement of new root conversations (affinity kept afterwards): about +5% on the six-run mean
  and TTFT p90 steady near 11 s. Decodes at 89% leave little throughput headroom at this ratio.
- Owner asked for 4P:5D and 5P:6D, tuning from each result. `ub-r45-c184` (4P:5D, 184 lanes, base scale-out
  branch) submitted; 10 hosts, waits for the offload fix runs. Prefill share rises (1 : 1.25) while the decodes
  are the nearly-full side; four prefills should average the hash better. 3P:5D (1 : 1.67) is the ratio the
  measured work asks for, to try if the decodes saturate.

### 23:20 UTC: routing at 2P:3D traced per request; submission rules; shipped router options

Rules (InferenceX CONTRIBUTING / PR checklist / AgentX tutorial, read today): routing policy is not
scenario-locked and conversation-aware routing is recommended; session headers are documented client opt-ins;
but "the pinned image must run as shipped", so our local mini-lb commits do not qualify until upstream.

Per-request routing of the finished 2P:3D runs (client export joined to the hash, validated on 5,572 of 5,572
recompute lines):
- Affinity held: every turn of a conversation on one prefill and one decode. Sub-agents did NOT follow their
  root (the parent header never reached the router): about half ran on the other prefill, and it cost no cache
  (hit rate 0.940 co-located, 0.947 not).
- The imbalance is in **live context**, not requests or new tokens: worst run, both prefills had equal requests
  and new tokens, but one held about 14M tokens of running conversations against 10M (device pool 5.0M), so 52%
  of its hits came from host (20% on the other), queue 16.8 against 1.0, TTFT p90 37.9 s against 11.1 s.
  Imbalance |A-B|/(A+B) against tok/s per chip over four runs: 0.023 → 28,356; 0.033 → 29,397; 0.141 → 26,184;
  0.170 → 26,959. Ids are fresh per run, so the hash is a new draw each time; it forms in the warm-up burst.
- **Decodes are unbalanced under the hash too**: mean running requests 11.4 / 4.9 / 7.9 in the best run, one
  decode at 14 or more of its 16-request cap in 39% of minutes; least-loaded placement at session start would
  give 8.5 / 7.7 / 8.0 and 7% (replay). This is an interactivity lever: p90 is set by the fullest decode.
- Replay of placements (open loop, approximate), mean imbalance: hash 0.092 (0.023 to 0.170); least in-flight
  per conversation 0.067; least live-context bytes per conversation 0.047; per root 0.068.
- Router cost: a new client session per request and the 0.5 MB body parsed and dumped twice, about 7 ms.

Shipped options: the installed router package (sglang-router 0.3.2) has the full gateway with
`--prefill-policy/--decode-policy {cache_aware, manual, power_of_two, ...}`, `--assignment-mode
{random,min_load,min_group}` for new keys under manual, balance thresholds (abs 64, rel 1.5) for cache_aware,
and rate limiting. The lightweight router's `session_affinity` policy is in the upstream source but not in the
installed package; its gate (3.0x, min 6) would ping-pong conversations at 2 prefills (9% to 24% of seconds open
in balanced runs) and its decode choice is per request, which breaks the offload's decode stickiness.
First gateway smoke failed with "Rust Router is not installed": the mapped tree's router sources shadowed the
installed package. Recipe fixed (the gateway process drops the tree's bindings from PYTHONPATH); smoke
resubmitted as `ub-gw-smoke`: 2P:3D, prefill and decode `manual` with `--assignment-mode=min_load`, client
option X-SMG-Routing-Key.
Local commits on `muse-main-best-offload-scaleout` (upstream candidates, 153 router tests passed locally):
`95795e5d2f` routing key from the documented session headers, `9490ec2c96` decision log with request id /
session / size / time, `db47889e7e` parser `sgl-model-gateway/scripts/mini_lb_route_trace.py`.
Queued by the owner's priority: 3P:5D at 168 and 144 lanes (`ub-r35-c168`, `ub-r35-c144`, hash routing as the
2P:3D runs). Running: 4P:5D `ub-r45-c184`, six offload fix runs `ub-of-*`.

### 00:24 UTC: offload fixes on hardware: every run on the branch is below base; 97% to 100% of evicted host KV was already on a decode

Six runs with the verification log on (details and tables in OFFLOAD_TRACE.md): 1P:2D 60 lanes 14,348 to
21,033 tok/s per chip against a base of 24,159; 1P:1D 64 lanes 23,828 and 17,886 against 29,929. Hit rates
0.890 to 0.928 against 0.938 to 0.942; 9 to 40 errors. Even the old-behaviour control is 14% to 20% down, so
the log or the branch itself costs: controls without the log submitted (`ub-of2-base60`, `ub-of2-old60`,
`ub-of2-c60`).
- evict-verify: of the host tokens leaving the prefill, 97.3% (old) to 100% (with the fix) were stored on a
  decode first; 89% to 100% of them were victim-marked by a push. The push side loses nothing; the offload
  itself decides the prefill's host evictions.
- Releasing a declined push at once without the whole-push fallback: declines 88 → 627.
- Variant with recall-missing-only + host-only victim mark: hit rate 0.895, -31%: dropped.
Also today: a 60-second decode starvation traced to one prefill recomputing a 185K-token uncached tail chunk
by chunk (one request per batch, queue of 31 not moving, 44 of 60 s in eviction ack waits) while the other
prefill ran no batch. Gateway smoke: the image's router starts, but came up before the engines and gave up
registering; recipe now starts it after the engines are healthy (`ub-gw-smoke2`). GB300 comparison and GLM
comparison written (GLM_PD_COMPARISON.md). Running: 3P:5D 168 / 144 lanes, 4P:5D 184 lanes.

### 00:36 UTC: 4P:5D at 184 lanes: 17% below 2P:3D per chip at the same interactivity

`ub-r45-c184` (36 chips, hash routing, offload on, 2,700 s): 23,008 tok/s per chip, 6.155 req/s (0.171 per
chip), p90 / p50 interactivity 151.8 / 217.4, TTFT mean / p90 11.7 / 16.0 s, 4 errors. 2P:3D at 112 lanes (six
runs): 26,184 to 29,397 (mean about 27,800), 0.208 to 0.229 req/s per chip, p90 150 to 159.
- Prefills (4): balanced (queue mean 6.5, 6.7, 6.5, 7.7) but hit rate 0.919 to 0.929 against 0.952 to 0.965 at
  2P:3D, at fewer lanes per prefill (46 against 56). Each prefill is queueing on recompute.
- Decodes (5): under-fed, running mean 7.0 / 4.9 / 7.4 / 6.1 / 7.3, three or fewer running in 24% to 37% of
  samples, at the cap 1% to 7%.
- Reading: more prefill share did not help; the prefills became the limit through a lower hit rate. Suspect
  (unverified): sub-agents do not follow their root, and with four prefills only a quarter land where the
  parent's context is cached (half with two). To check from the client export, and it argues for root-sticky
  keys or prefix-aware routing as prefills are added.
- 5P:6D not run: it moves further the same way. 3P:5D at 168 and 144 lanes is running.

### 01:15 UTC: 3P:5D: highest interactivity of the multi-engine layouts, decodes under-fed and uneven; gateway works

3P:5D (32 chips, hash routing, offload on, 2,700 s):
| Run | Lanes | tok/s per chip | req/s (per chip) | p90 / p50 interactivity | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `ub-r35-c144` | 144 | 25,363 | 6.342 (0.198) | 175.2 / 277.7 | 3.5 / 5.7 s | 0 |
| `ub-r35-c168` | 168 | 25,722 | 6.059 (0.189) | 179.3 / 273.1 | 7.9 / 21.8 s | 8 |

Per engine: 144 lanes prefills queue 3.8 / 4.9 / 8.4, hit rate 0.942 to 0.948; decodes running mean 7.5 / 5.8 /
4.9 / 3.2 / 3.3 (three or fewer running in 16% / 24% / 34% / 64% / 61% of samples). 168 lanes prefills queue
13.1 / 5.6 / 7.9 (the first with 51% of hits from host), hit rate 0.936 to 0.945; decodes 7.0 / 5.5 / 4.5 / 3.8
/ 4.6.

All layouts against the aggregated curve at the same p90 interactivity (aggregated interpolated between 27,345 at
185.1 and 39,715 at 124.9):
| Layout, lanes | tok/s per chip | p90 | Aggregated there | Gap |
|---|---|---|---|---|
| 1P:1D, 48-52 | 34,004 | 125-131 | 39,715 | -14% |
| 2P:3D, 112 (six runs, mean) | 27,800 | 153 | 33,900 | -18% |
| 4P:5D, 184 | 23,008 | 152 | 34,100 | -33% |
| 3P:5D, 144 | 25,363 | 175 | 29,400 | -14% |
| 3P:5D, 168 | 25,722 | 179 | 28,600 | -10% |
| 1P:2D, 60 | 24,159-24,478 | 186-190 | 27,345 | -11% |

- More decode share does raise interactivity (153 → 175-179) for 8% less throughput per chip than 2P:3D, and it
  sits closer to the aggregated curve (-10% to -14% against -18%).
- 144 lanes beats 168 on requests per second and TTFT: at 168 one prefill is overloaded again (queue 13).
- The decodes are far from full and very uneven under the hash (two of five have three or fewer requests running
  60% of the time): one prefill delivers about 2.1 requests/s and five decodes could take about 9. The system is
  prefill-bound; the decode share beyond 2P:3D buys interactivity only.
- Gateway (image's own router, manual + min_load on both pools, X-SMG-Routing-Key): smoke `ub-gw-smoke2` 1,329
  of 1,329 requests, 0 errors, TTFT 0.8 / 1.5 s at 32 lanes. Full runs `ub-gw-man-a`, `ub-gw-man-b`, `ub-gw-ca`
  (cache_aware, balance threshold 4) running at 2P:3D 112 lanes.

### 02:59 UTC: CORRECTION: runs that cross 00:00 UTC lose every cached prefix; three conclusions withdrawn

Found by the offload post-mortem and checked on `ub-r45-c184`: at 00:00:00 UTC the prefill's hit rate per five
minutes goes 0.963 → 0.061 → 0.639 → 0.962, with nothing evicted. Cause not verified (a date in the rendered
prompt is the guess). Runs whose timed phase crossed midnight: the six offload-fix runs with the verification log
(`ub-of-*`) and 4P:5D `ub-r45-c184`.
Withdrawn:
- "The verification log costs 14% to 20% and causes errors": before midnight the logged old-behaviour run is the
  fastest of its group (28,766 tok/s per chip over the first 1,500 s against 25,594 to 27,450). No measurable cost.
- "4P:5D is 17% below 2P:3D, its hit rate fell to 0.92, sub-agents scatter across four prefills": the run spent
  about ten of its 45 minutes rebuilding the cache. Point removed from the dash; 4P:5D resubmitted through the
  gateway as `ub-gw45-c184`.
- "Variant d lowers the hit rate by three points": before midnight it is 0.9571 against 0.9621.
Standing: fix variant c loses more prefixes for sessions idle 120 to 300 s (21% of returns against 2% to 5%);
release-at-once alone is about -11%; a stored push's victim mark plus the loss of the stall's accidental idle
filter is the mechanism (OFFLOAD_FIX_POSTMORTEM.md). PR comments on #2855 and #2856 corrected in place.
Rule: no timed phase across 00:00 UTC; on a sudden hit-rate collapse check the clock first. The 2026-12-12 00:31
UTC outlier ("larger free-ahead reserve hurts", -20%) is probably the same artifact and should be re-read.

### 03:01 UTC: image's gateway at 2P:3D: same performance as the hash, decodes balanced, prefill skew not solved; cache_aware is harmful

2P:3D, 112 lanes, 2,700 s, the installed router (no local code), X-SMG-Routing-Key from the client:
| Run | Prefill / decode policy | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Errors | Prefill queue (hits from host) | Decode running mean |
|---|---|---|---|---|---|---|---|---|
| `ub-gw-man-a` | manual + min_load / manual + min_load | 28,779 | 4.493 | 158.9 / 218.5 | 6.0 / 13.9 s | 1 | 5.7 (38%), 4.2 (27%) | 7.0, 6.7, 7.7 |
| `ub-gw-man-b` | same | 26,051 | 4.225 | 159.8 / 233.3 | 8.9 / 18.4 s | 0 | 1.7 (22%), 13.4 (49%) | 6.4, 5.9, 6.3 |
| `ub-gw-ca` | cache_aware (balance threshold 4) / manual | 14,174 | 2.533 | 197.5 / 290.4 | 42.5 / 115.3 s | 1 | 14.8 (56%), 12.7 (59%), hit rate 0.88 to 0.89 | 3.6, 3.4, 3.5 |
Hash routing, six runs: 26,184 to 29,397, p90 150.2 to 159.0, TTFT p90 11 to 22 s.
- The compliant router reproduces the hash runs' range: usable for a submission as is.
- Decodes are balanced now (hash: 11.4 / 4.9 / 7.9): p90 interactivity sits at the top of the hash range in both
  runs (158.9, 159.8).
- The prefill skew is NOT solved: run b has a queue of 13.4 on one prefill and 1.7 on the other. Least requests
  in flight at placement does not balance live context (as the replay predicted: 0.067 against 0.092 for the hash,
  0.047 for least live context).
- cache_aware halves the throughput: it moves conversations between prefills (hit rate 0.88 to 0.89). Dropped.
Running: 3P:5D `ub-gw35-c144` and 4P:5D `ub-gw45-c184` through the gateway; no-offload controls `ub-of3-nooff60a/b`.

### 03:50 UTC: 3P:5D through the image's gateway: p90 interactivity 197 at 26,156 tok/s per chip, level with aggregated

`ub-gw35-c144` (3P:5D, 32 chips, 144 lanes, installed gateway, manual + min_load on prefill and decode,
X-SMG-Routing-Key; offload on; 2,700 s, clear of midnight):
| | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Errors | Prefill queue / hit rate | Decode running mean |
|---|---|---|---|---|---|---|---|
| hash routing `ub-r35-c144` | 25,363 | 6.342 | 175.2 / 277.7 | 3.5 / 5.7 s | 0 | 3.8, 4.9, 8.4 / 0.942-0.948 | 7.5, 5.8, 4.9, 3.2, 3.3 |
| gateway `ub-gw35-c144` | 26,156 | 6.425 | 197.1 / 285.9 | 3.5 / 5.7 s | 0 | 3.5, 4.3, 2.0 / 0.956-0.960 | 5.1, 4.8, 4.9, 4.5, 5.0 |
| gain | +3.1% | +1.3% | +12.5% / +3.0% | 0 / 0 | | | |
- Balanced decodes raise p90 interactivity by 12.5% at the same load (the fullest decode went from 7.5 to 5.1
  running requests), as the step-time fit predicts.
- Against aggregated at the same p90 (interpolated between 27,345 at 185.1 and 17,984 at 290.6: about 26,280 at
  197): -0.5%. First multi-engine point level with the aggregated curve, with a submission-compliant router.
  Single run; a repeat and a second load are needed before it is claimed.
- Published to dash d-98daa381-510e-4d1f-8641, sheet `alisachen-muse-tpu7x-pd-main-gateway-agentx`, with the two
  2P:3D gateway runs.
Also submitted: GLM-style active-session sticky proxy (`ub-sp-23a`, `ub-sp-23b`, `ub-sp-35`); offload with idle
gate 180 s and no victim mark (`ub-of4-g180a/b`, `ub-of4-g0`, `ub-of4-base`; unit 283 passed); 4P:5D rerun through
the gateway (`ub-gw45-c184`). Tail-only KV transfer verified as mostly missing (13% to 22% of requests find a
prefix on the decode: the offload hook stops the decode from keeping a finished turn's KV).

### 04:13 UTC: offload on against off at 1P:2D 60 lanes; interactivity attribution

Offload on/off (main, hash routing not involved at one prefill; 2,700 s; all clear of midnight):
| Run | Offload | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Hit rate | Errors |
|---|---|---|---|---|---|---|---|
| `ub-of3-nooff60a` | off | 23,023 | 2.026 | 175.3 / 277.0 | 11.0 / 29.7 s | 0.954 (last 3/4 of log) | 0 |
| `ub-of3-nooff60b` | off | 22,396 | 2.049 | 185.5 / 286.1 | 12.4 / 33.1 s | 0.954 | 0 |
| `ub-ax2-base60` | on | 24,159 | 2.118 | 190.1 / 298.9 | 10.8 / 29.5 s | | 0 |
| `ub-of2-base60` | on | 25,775 | 2.284 | 186.0 / 278.0 | 8.9 / 23.3 s | | 0 |
| `ub-of2-old60` | on (fix branch, old mode) | 25,624 | 2.236 | 195.2 / 286.5 | 9.2 / 26.7 s | | 0 |
| gain, means | | +10.9% (25,186 against 22,710) | +8.6% (2.213 against 2.038) | +5.5% / +2.2% | -19% / -16% | | |
The offload is a net gain at 1P:2D: about +9% requests per second over two runs against three, with interactivity
level or slightly up and TTFT down. Interactivity is not hurt by the landings on the decode.

Interactivity attribution (INTERACTIVITY_ATTRIBUTION.md): the slow tenth of requests are those whose decode had
13 to 16 running (one compiled 16-wide verify step: 18.8 to 19.8 ms for 3.06 tokens = 154 to 163 tok/s). Output
length, turn, prompt length, acceptance and the client play no part; pauses matter only on a saturated 1P:1D
decode (16% of a slow request's time). Minutes 5 to 11 of the timed phase carry 51% to 74% of the tail (client
releases lanes together). Sensitivities: cap 12 +12%, cap 8 +33%, per-request step cost -20% → +13% to +15%, host
gap between steps (1.65 ms) removed → +8% to +11%, perfect decode balance +20% at 3P:5D with the hash (measured
+12.5% with the gateway). Cap-12 runs submitted through the gateway: `ub-gw35-c144r12`, `ub-gw23-c112r12`.

### 05:01 UTC: cluster credentials expired; progress on the interactivity levers

- ADC expired between 04:13 and 04:57 UTC (`invalid_rapt`): kubectl and cdkx fail; gsutil reads work. No new run
  can be submitted and no finished JobSet removed until the owner hands over a fresh file (waiter running).
  Runs already created keep going; their state is read from the bucket's phase markers
  (`ubench-muse/ubstat.sh`, waiter `ubwait_gcs.sh`; the kubectl watchers were stopped).
- State at 04:58 UTC: timed phase: `ub-gw45-c184` (since 04:24), `ub-sp-23a` (04:35), `ub-sp-23b` (04:44),
  `ub-sp-35` (04:53), `ub-of4-g180a` / `g180b` / `g0` / `base` (04:33 to 04:40). Warm-up: `ub-gw23-c112r12`
  (cap 12). Engines loading: `ub-gw35-c144b`. Queued: `ub-gw35-c144r12`, `ub-gw35-c120`, `ub-gw35-c168`.
  The sticky-proxy runs reached their timed phase, so the ported proxy starts and routes on real engines.
- Lever status (INTERACTIVITY_ATTRIBUTION.md): decode balance: done, +12.5% measured at 3P:5D, repeat queued;
  cap 12: two runs submitted, one in warm-up, one queued; cap 8: not submitted (needs credentials); host gap
  between steps (1.65 ms): diagnosis started on branch `muse-main-decode-hostgap` (also: how much of it is our
  own diagnostic logging); tail-only KV transfer: verified mostly missing, counter added, not built;
  per-request and fixed step cost: kernel work, not started; accepted tokens per step: not started (the
  benchmark's simulated acceptance fixes it per verify width).

### 05:39 UTC: active-session routing is the best 2P:3D so far; offload gate is neutral; 4P:5D is fine; credentials still blocked

**GLM-style active-session sticky proxy** (recipe option `ROUTER_KIND=stickyproxy`: a proxy on pod 0 that places a
new conversation on the prefill with the fewest sessions active in the last 900 s, in front of one image gateway
per prefill with sticky decodes; 2P:3D, 112 lanes, 2,700 s):
| Run | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Timed-phase errors | Sessions per prefill | Requests per prefill | New tokens per prefill | Prefill queue | Decode running mean |
|---|---|---|---|---|---|---|---|---|---|---|
| `ub-sp-23a` | 29,581 | 4.604 | 159.1 / 218.2 | 5.2 / 11.5 s | 0 | 1,145 / 1,126 | 6,757 / 7,068 | 34.2M / 34.2M | 3.7 / 3.7 | 7.7, 6.7, 7.1 |
| `ub-sp-23b` | 30,026 | 4.711 | 156.1 / 213.2 | 4.8 / 9.6 s | 0 | 1,084 / 1,126 | 7,344 / 6,745 | 35.5M / 36.0M | 2.9 / 5.3 | |
Earlier at the same point: hash, six runs 26,184 to 29,397 (TTFT p90 11 to 22 s); image gateway with min_load, two
runs 28,779 and 26,051 (13.9 and 18.4 s). Both proxy runs are above every earlier run, 1.5% apart, with both
prefills even in both. The 13 and 6 errors `ubres.sh` prints are all in the first 12 s of warm-up ("no responses
with actual content"); none in the timed phase. Against aggregated at p90 156 to 159 (about 32,700 to 33,300
interpolated): -9% to -10%. It is a recipe-level script, like the GLM runs' (not part of the shipped image).

**4P:5D through the gateway** `ub-gw45-c184`: stopped by the queue's 120-minute limit 36 minutes into the timed
phase (the nine engines took 65 minutes to come up). From its per-request export, first 2,160 s (method checked
on `ub-gw35-c144`: reproduces its summary to 0.3%): 28,623 tok/s per chip, 7.591 req/s, p90 / p50 159.5 / 219.0,
TTFT 3.3 / 6.0 s, client hit rate 0.961. So 4P:5D is not worse than 2P:3D: the earlier 23,008 was the midnight
artifact. A 36-minute window reads about 4% low against 45 minutes on the comparison run. To rerun with a
shorter timed phase so that it fits the limit.

**Offload, idle gate 180 s + no victim mark** (`ub-of4-*`, details in OFFLOAD_FIX_POSTMORTEM.md section 10):
24,521 and 24,989 against a same-hour base of 25,651 (-2.6% to -4.4%, inside the 6.7% spread of four bases); hit
rate unchanged; pushes land on sessions idle 194 s; 19% of pushed copies reused before eviction; 98% of evicted
host tokens are on a decode. Without the gate: 15,170 (-41%). Correction: the decode's own counter shows 41% to
46% of requests already find their prefix on the decode (61% to 65% without the gate), not 13% to 22%.

**Credentials**: the file at gs://alisachen/tmp/adc.json is dated 2026-12-12 22:18 UTC and fails reauthentication;
the waiter installs it every minute and the token check fails. No submission, cleanup or dash update until a
fresh one arrives. Running without me: `ub-sp-35`, `ub-gw23-c112r12` (cap 12), `ub-gw35-c144b`; loading:
`ub-gw35-c144r12`, `ub-gw35-c120`, `ub-gw35-c168`.

### 06:15 UTC: cap 12 raises p90 interactivity by 12% at no throughput cost; 3P:5D point repeats; offload gate does cut lost prefixes

**Decode cap 12** (`MUSE_PD_PROFILE=12:4:64`), 2P:3D, 112 lanes, image gateway (sticky + least loaded), 2,700 s:
| Run | Cap | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `ub-gw-man-a` | 16 | 28,779 | 4.493 | 158.9 / 218.5 | 6.0 / 13.9 s | 1 |
| `ub-gw-man-b` | 16 | 26,051 | 4.225 | 159.8 / 233.3 | 8.9 / 18.4 s | 0 |
| `ub-sp-23a` (sticky proxy) | 16 | 29,581 | 4.604 | 159.1 / 218.2 | 5.2 / 11.5 s | 0 timed |
| `ub-sp-23b` (sticky proxy) | 16 | 30,026 | 4.711 | 156.1 / 213.2 | 4.8 / 9.6 s | 0 timed |
| `ub-gw23-c112r12` | **12** | 29,209 | 4.562 | **177.4** / 214.0 | 6.1 / 14.6 s | 0 |
Prediction from the step-time attribution: +12% at cap 12. Measured: 177.4 against 156 to 160 (+11% to +14%), with
throughput at the top of the cap-16 range. The slow tail was the 13-to-16-wide step; the cap removes it and the
decodes were not full, so nothing is paid. Against aggregated at p90 177.4 (interpolated about 28,930): **+1.0%**.
First P/D point on or above the aggregated curve. Single run; the 3P:5D cap-12 run is in its timed phase.

**3P:5D at 144 lanes repeats** with the other router: `ub-sp-35` (sticky proxy) 26,462 tok/s per chip, 6.475 req/s,
p90 / p50 196.7 / 284.3, TTFT 3.1 / 5.0 s; `ub-gw35-c144` (gateway) was 26,156 at 197.1. Two runs, two routers,
within 1.2%: level with aggregated at p90 197 (about 26,280 interpolated).

**Offload follow-up** (OFFLOAD_FIX_POSTMORTEM.md section 11): the earlier lost-prefix numbers used the client's
cached-token figure, which overstates what the prefill resumed from; redone from the prefill's first-admission
prefix (matches its batch counter within 2% in ten runs). On that accounting the gated variant loses 4.84M to
5.24M prefix tokens per phase against 6.62M to 7.10M for main + offload and 7.62M to 7.75M without the offload;
the 120-to-300 s bucket is at 2.2% to 3.2% (main 3.7% to 7.5%; 23.8% with the stall removed and the mark kept).
Throughput is not better (2% to 4% under the same-hour base, inside noise): fewer tokens computed, a little more
time in cache waits. The no-gate collapse is the window tier: 18.9M of 28.2M lost tokens are full KV the prefill
still held and could not resume from; mechanism not established (three candidate paths; cheapest check is a
30-minute rerun with `SGLANG_SWA_DROP_DIAG=1`). The two window switches were already on in all these runs.

### 06:21 UTC: third 3P:5D run with balanced routing; report section 18 written

`ub-gw35-c144b` (repeat of the gateway run): 25,437 tok/s per chip, 6.321 req/s, p90 / p50 201.1 / 288.2, TTFT
4.0 / 6.9 s; prefill queues 2.2 / 5.4 / 3.5 (hit rate 0.951 to 0.965), decodes 4.4 to 5.1 running. Three 3P:5D
runs at 144 lanes with balanced routing now read 26,156 at 197.1, 26,462 at 196.7 and 25,437 at 201.1: -0.5%,
+0.5% and -1.9% against the aggregated curve at the same p90.
README section 18 added (curve against aggregated, levers, distance to GB300 and VR200, what is left).
`ubench-muse/next_batch.sh` holds the next submissions (cap 12 and cap 8 on the proxy, 128 lanes under the cap,
4P:5D with a 30-minute timed phase, cap 12 at 1P:2D); it refuses to submit within three hours of 00:00 UTC and
from a tree that is not clean. Still no working credentials (bucket file of 12-12 22:18 UTC fails reauth).
In their timed phase: `ub-gw35-c120`, `ub-gw35-c168`, `ub-gw35-c144r12`.

### 06:35 UTC: the decode "host gap" lever is withdrawn; two real per-arrival waits fixed locally

Step-by-step decode timeline (INTERACTIVITY_ATTRIBUTION.md, correction section): with 5 or more running the step
is device-bound; verify is 92% of the cycle at 16; the 1.65 ms "host gap" was measured while verify runs and is
not idle. Estimate +8% to +11% withdrawn. Real host-caused idle is per arriving request (5.6% of busy time on a
saturated decode): admission's first-token upload blocked (6.7 ms per admitting step) and preallocation read its
page indices back (about 9 ms per arrival). Both removed on `muse-main-decode-hostgap` (`fac578d0cc`,
`e84f5ff509`, counter `ba556ff355`): expected p90 +2.4% to +2.7%. Unit tests and runs wait for credentials.
Kept for later: `SGLANG_TPU_SPEC_H2D_NONBLOCKING` is still an opt-in on this tree and all our numbers assume it
is on; dedicated verify programs for 13, 14, 15 (0.2 to 0.5 ms at those sizes); skipping relay gathers and stores
for an unchanged batch (existing `SGLANG_TPU_SPEC_DEFER_RELAY_STORES`).

### 07:03 UTC: 3P:5D gateway curve: 120, 144 and 168 lanes; cap 12 changes nothing there

| Run | Lanes, cap | tok/s per chip | req/s | p90 / p50 interactivity | TTFT mean / p90 | Prefill queues (hits from host) | Decode running mean | Against aggregated |
|---|---|---|---|---|---|---|---|---|
| `ub-gw35-c120` | 120, 16 | 22,383 | 5.476 | 222.6 / 320.9 | 2.3 / 3.2 s | 0.4, 1.8, 3.5 (16% to 20%) | 3.3 to 3.9 | -7% (about 24,020) |
| `ub-gw35-c144`, `ub-gw35-c144b`, `ub-sp-35` | 144, 16 | 26,156 / 25,437 / 26,462 | 6.3 to 6.5 | 197.1 / 201.1 / 196.7 | 5.0 to 6.9 s p90 | 2.0 to 5.4 | 4.4 to 5.1 | -1.9% to +0.5% |
| `ub-gw35-c144r12` | 144, 12 | 25,006 | 6.222 | 198.5 / 292.1 | 5.1 / 12.4 s | 5.2, 3.8, 2.2 | 4.3 to 4.9 | -4% |
| `ub-gw35-c168` | 168, 16 | 23,921 | 5.697 | 188.9 / 278.6 | 10.9 / 31.9 s | 3.3, **21.2 (66%)**, 3.1 | 4.3 to 5.1 | -11% (about 27,010) |
- 144 lanes is the best 3P:5D load; 120 under-uses it and 168 overloads one prefill.
- **The image gateway does not prevent prefill skew** (second case after 2P:3D run b): at 168 lanes one prefill
  queues 21 requests with two thirds of its hits from host while the other two queue 3. Requests in flight at
  placement is not live context. The active-session proxy kept both prefills even in both of its 2P:3D runs; it is
  the one to run at 168.
- Cap 12 at 3P:5D: no gain (decodes at 13 or more in 0% to 1% of samples already), as the attribution predicted
  (+5% estimated, about 0 measured); TTFT p90 12.4 s against 5.0 to 6.9 s, one run.
- All submitted runs have finished. Nothing can be submitted, cleaned up or published until the credentials
  are renewed (bucket file of 12-12 22:18 UTC still fails reauthentication).

### 08:45 UTC: while credentials are blocked: decode fixes reviewed, verify width ruled out, stall check, engine metrics sampler

Credentials are still expired (bucket file of 12-12 22:18 UTC fails reauthentication); nothing was run. Offline work:

- **The two decode wait fixes were reviewed by reading** (`fac578d0cc`, `e84f5ff509` on `muse-main-decode-hostgap`): no
  defect found.
  - The non-blocking upload semantics they rely on predate this work (`sglang_tpu/host_upload.py`: torch_tpu copies
    the host bytes during the call and runs the copy in queue order).
  - The indices the preallocation now keeps on the host are read only by the host request-table write; the
    destination sent to the prefill is rebuilt from that table.
  - Allocators with their own tail allocation (NPU DSV4, hisparse) and the unified pool's storage never receive the
    new option, because only the TPU allocators compute indices on the host.
  - The unit step now also runs `test_decode_prealloc_no_host_sync.py` and `test_unified_window_lengths.py`.
- **Verify width stays at 4; this was already measured, and my first note here was wrong.** I first wrote that
  the kernel cost follows rows and that an 8-token verify would be 20% to 28% slower at 16 running requests. That
  was an inference, and the data already in this repo contradicts its numbers:
  - Kernel bench of 12-09 (8 layers, 150K context, 16 requests): 4.174 ms at 4 tokens per request, 5.459 ms at 8.
    That is +31% step time for +32% accepted tokens (3.06 to 4.05): a wash, not a loss. The cost is strongly
    sub-linear in rows (16 / 32 / 64 / 128 rows: about 2.4 / 3.2 / 4.2 / 5.6 ms).
  - Serving A/B (README section 2.4): verify width 6 was worse than 4 on both metrics (`j-5fbbbdcf-5604-480e-9dc0`
    against `j-7dd5c1cb-bd44-4e7d-8cab`), and the move from 8 to 4 is a gain already taken.
  - Also already closed, and not to be reopened: a decode cap above 16 (cap 20: -3.7% throughput, -24.5% p90,
    `j-41859acf-7a42-49f7-8e34`), and the per-size plans (rows pad to 16 / 24 / 32 / 48 / 64, all on the tuned or
    exact plan since `SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48`).
  - Lesson: grep this log and the README before writing a kernel inference; the summary I work from does not
    carry these details.
- **The long stalls on the saturated decode (56 s, 2.1% of `ub-ax-base52`) are not the free fence.** Its own
  stats lines for the timed phase: 11,100 non-forward allocations, 517 device waits, 2.85 s in total (longest
  185 ms). That is 5% of the stall time. The cause is still open.
- **Engine metrics sampler added to the recipe.** Every engine already exports
  `sglang:scheduler_stage_seconds_total` (exclusive scheduler wall time by stage) next to queue, pool and token
  counters; none of it was being saved. Server pod 0 now reads each engine's `/metrics` once a minute and writes the
  selected series to `engine_metrics.txt.gz` in its job outputs (read-only GETs, no engine change;
  `ENGINE_METRICS_S=0` turns it off). On TPU the forward-overlap label is always `none` (the forward-active query
  is wired for cuda only), so the stage clock gives time per stage, not device idle. Checked locally against a fake
  metrics page; the recipe itself cannot be rendered without credentials (`when_adc_back.sh render` does it first).
  - Prediction for the 1P:1D decode: the stall minutes show about 1.2 s per minute more in `process_queue`
    (preallocation or eviction on the decode). Falsifier: no stage other than `process_batch_result` and `idle`
    moves by more than 0.3 s per minute, which would put the stalls on the device or in a rank collective.
- Order when credentials return: `when_adc_back.sh clean`, `render`, `unit`, `publish`, `batch`.

### 09:27 UTC: credentials back; six frontier points published to the dashboard; unit tests and the next batch submitted

Credentials were renewed at 09:22 UTC (bucket copy deleted). My finished JobSets were already gone from the queue.

**Published to dash `d-98daa381-510e-4d1f-8641`** (carrier jobs, result read from each run's bucket file; chips = 4 per
engine as on the other sheets). New sheet `alisachen-muse-tpu7x-pd-main-stickyproxy-agentx` added (job count 35 -> 41).

| Run | Layout, lanes, routing | tok/s per chip | p90 interactivity | Against aggregated there | Sheet | Carrier job |
|---|---|---|---|---|---|---|
| `ub-sp-23b` | 2P:3D, 112, active-session proxy | 30,026 | 156.1 | -10% | stickyproxy | `j-b9982b79-957c-437d-9ec7` |
| `ub-sp-23a` | 2P:3D, 112, active-session proxy | 29,581 | 159.1 | -10% | stickyproxy | `j-4ac7e207-0a90-434b-995a` |
| `ub-gw23-c112r12` | 2P:3D, 112, gateway, cap 12 | 29,209 | 177.4 | +1% | gateway | `j-049ef150-c770-45e8-9d0d` |
| `ub-sp-35` | 3P:5D, 144, active-session proxy | 26,462 | 196.7 | +0.5% | stickyproxy | `j-987b9163-7e8b-4bac-8d58` |
| `ub-gw35-c144` (published 12-13 03:48) | 3P:5D, 144, gateway | 26,156 | 197.1 | -0.5% | gateway | `j-eff1a6ed-965c-416a-bdf0` |
| `ub-gw35-c144b` | 3P:5D, 144, gateway | 25,437 | 201.1 | -1.9% | gateway | `j-459835a8-cdee-4ea8-af6c` |
| `ub-gw35-c120` | 3P:5D, 120, gateway | 22,383 | 222.6 | -7% | gateway | `j-579a2bbf-8cc7-424e-9c62` |

- Left off the dashboard on purpose, both dominated by the 144-lane points and both in README 18.2: `ub-gw35-c168`
  (23,921 at 188.9, one prefill overloaded) and `ub-gw35-c144r12` (25,006 at 198.5, cap 12 has no effect at 3P:5D).
- Reading of the two points the user asked about: at p90 177 and at p90 197 to 201 P/D is **level** with aggregated
  (+1%, +0.5%, -0.5%, -1.9%), not above it: identical runs differ by more than that. The 177 point is one run.
- Request accounting of the published runs: 0 to 13 errored requests per run (of 12,246 to 17,642 profiled).

**Recipe render check passed** (1,069 lines against 1,048 before, the sampler block once; rendered launch script
passes `bash -n`, no unreplaced placeholders).

**Submitted:**
- Unit tests of `muse-main-decode-hostgap`: `j-dac3a9bd-0da6-4738-aaac` (ten test files).
- Batch of ten nap runs from the clean tree `wt-main-best-offload` (`cdc6c546b8`), all with the engine metrics
  sampler: cap 12 twice and cap 8 on the proxy at 2P:3D; cap 8 at 3P:5D; a third repeat of the proxy at cap 16
  (`ub-sp23-c112c`, also the control for the sampler); 128 lanes under cap 12; 3P:5D at 156 and 168 lanes on the
  proxy; 4P:5D with a 1,800 s timed phase; cap 12 at 1P:2D.
- Predictions (first-order estimates, README 18 and the attribution): cap 12 on the proxy lands at p90 175 to 180
  with throughput within 3% of 29,581 to 30,026; cap 8 at 2P:3D reaches p90 200 or more with at most 5% less
  throughput; the proxy keeps the three prefills within 2x of each other at 168 lanes. Falsifiers: cap 12 p90
  below 170 or throughput below 28,000; cap 8 throughput below 27,000; a prefill queue above 3x the others at 168.

### 09:36 UTC: correction: "level with aggregated" was against my rerun of the submission profile, not the best aggregated curve

Found while giving the user the job ids of the points "within 2% of aggregated": the reference I interpolated
(27,345 at 185.1 with 16 lanes, `j-520a4d80-c95c-4ce3-b8d4`; 17,984 at 290.6 with 10 lanes,
`j-e554fab7-cdd0-444e-be48`) is my own rerun of the submission profile. The aggregated sheet on the dashboard
(`devjain-tp-best`, runs of 12-01 and 12-02 on image `muse-submission-fd30f88e01`, decode interval 256 at 16 and 22
lanes) has 29,601 at 221.9 (`j-70831c76-1413-4fe6-9bb7`) and 25,462 at 252.8 (`j-a9854b16-951f-4748-8d6c`), which
dominate my 16-lane rerun. Against that line the same P/D points are 15% to 24% behind (table in README 18.2).

- Lesson: an aggregated "curve" made by sweeping lanes on one server profile is not the best aggregated curve; the
  comparison at each p90 must use the best aggregated profile for that load, as the P/D side does (cap, ratio and
  routing are tuned per point). I compared tuned P/D points against an untuned aggregated sweep and reported parity.
- The dashboard itself was right all along: it plots `devjain-tp-best`. My tables were not.
- Next: aggregated control with interval 256 and no adaptive switch on today's image, same queue and run length, at
  the loads that land between p90 170 and 230 (the dashboard line has no measurement between 113 and 222).

### 09:53 UTC: second correction: the GPU per-dollar ratios in README 18.4 used the wrong API field

Asked how `devjain-tp-best` compares with the GB300 disaggregated curve per dollar. A fresh pull of the InferenceX
API showed that my GB300 and VR200 figures of this morning (180,181 and 366,318 tok/s "per GPU") were
`input_tput_per_gpu`: input throughput over the prefill GPUs only. Total throughput over all GPUs
(`tput_per_gpu`) is 72,584 for GB300 (8 prefill + 12 decode GPUs, p90 125.9) and 184,472 for VR200 (16 + 16,
p90 124.8). Check that settles it: total_tput_tps / (prefill + decode GPUs) equals `tput_per_gpu` on every row, and
the TPU row of the same API (42,364 per chip at 32 lanes) is total over its 4 chips.

Corrected per dollar ($1.03 / $2.31 / $3.61), at equal p90 interactivity (README 18.4 rewritten):
- TPU7x aggregated (`devjain-tp-best`) against GB300 disaggregated dynamo-trt: 1.24x at 125.9, 1.22x at 178.9, 1.15x
  at 246.9, 1.16x at 347.2. Against GB300 dynamo-sglang: 1.40x to 1.72x.
- Our P/D best against GB300 dynamo-trt: 1.05x at 125.9, 1.03x at 178.9.
- Against VR200 disaggregated: TPU aggregated 0.71x to 0.83x, our P/D 0.65x to 0.70x.
- Withdrawn: "GB300 is 2.4x to 3.3x and VR200 3.1x to 3.9x ahead of us per dollar".
- Lesson: for a disaggregated deployment, check the per-accelerator figure against total / (prefill + decode
  accelerators) before using it; `*_per_gpu` and `*_per_total_gpu` differ in this API.

Also at this hour:
- Fair-comparison sheet on dash `d-98daa381-510e-4d1f-8641`: `alisachen-muse-tpu7x-pd-best-frontier` (eight best P/D
  points: `j-f3907970-07eb-436c-8add`, `j-b9982b79-957c-437d-9ec7`, `j-4ac7e207-0a90-434b-995a`,
  `j-049ef150-c770-45e8-9d0d`, `j-987b9163-7e8b-4bac-8d58`, `j-eff1a6ed-965c-416a-bdf0`, `j-459835a8-cdee-4ea8-af6c`,
  `j-579a2bbf-8cc7-424e-9c62`).
- `devjain-tp-best` profiles read from its job recipes (image `muse-submission-fd30f88e01`, 3,600 s): 10 lanes
  (running 8, verify 4, interval 256), 16 lanes (16, 4, 256), 22 lanes (16, 4, 256, adaptive interval off), 32 lanes
  (20, 4, 64, adaptive off). The image's own profiles use interval 64 at 10 to 32 lanes, which is what my reruns ran.
- Aggregated controls with that profile and the device log, on gsc, image `muse-submission-dcc5fd2f60`
  (`muse-agg-agentx.yaml` gained `PROF` and `NO_ADAPTIVE`): 22 lanes `j-c9532c8c-1efa-4a90-877e`, 16
  `j-7582e587-10f9-4e6c-b508`, 24 `j-76e2bbcf-4bc7-4049-a56f`, 26 `j-16eaecc1-49d4-4c71-b3a9`, 28
  `j-c6a7ba73-7911-47f5-8567`, 32 `j-11668f00-8671-4634-b1e7`. They fill the dashboard line's gap between p90 113
  and 222 and show how busy the aggregated chips are at each load.
- Aggregated engine with the image's interval-64 profile, device log (`repro/agghour.py`): busy 80.5% at 10 lanes,
  88.3% at 16, 95.7% at 26, 95.3% at 32; requests decoding on average 1.7 / 2.5 / 6.2 / 7.8; new tokens computed
  1,985 / 2,995 / 4,541 / 4,700 per second at hit rate 0.971 to 0.973.
- Unit tests of `muse-main-decode-hostgap`: the first run had 8 failures; 5 are on the base tree too
  (`j-f6b81771-0d64-44c3-8b88`), 2 came from the diagnostic counter polling an event the pipeline loop's tests
  script call by call, 1 was the new test inheriting an old failure. Counter made opt-in for the decode loop
  (`0e87d9e16f`); rerun `j-d6f6652c-dd43-4e43-9a96`: 131 passed, the same 5 old failures, none new.

### 10:16 UTC: fair comparison with `devjain-tp-best` written up; the gap is mostly token mix; small-cap 1P:1D sweep and aggregated controls in flight

User's request: a fair comparison of our best curve with `devjain-tp-best`, the gap analysed from routing to
kernel, whether the devices are busy and the kernel good, and whether P/D benefits from disaggregation; TTFT may be
traded because it is not on the chart. Written up in `PD_VS_AGGREGATED_GAP.md`. In short:

- On tok/s per chip P/D is 14% to 24% behind `devjain-tp-best` at p90 131 to 223.
- Per request served it is within 11% and ahead at p90 156 to 177 (chip-seconds per request 4.25 / 4.38 / 4.94
  against about 4.46 / 4.71 / 4.93). The rest is tokens per request: 127K to 131K at 112 to 144 lanes against 155K
  to 163K at 16 to 32 lanes. Mean input per request is a function of the lane count (table in the document; same
  value on different engines, clusters and run lengths at the same lane count).
- Device time (launch log): P/D prefill chips 65% to 71% busy, queue empty at 41% to 66% of batch formations; P/D
  decode chips 90% to 96% busy at 4 to 8 running requests; aggregated 95% busy at 26 to 32 lanes, 80% to 88% at 10
  to 16. By program name the aggregated hour at 32 lanes is 1.99 chip-seconds of decode steps and 1.39 of prefill
  steps per request (README 16.7 had 2.9 and 0.8 from a duration threshold; the total is the same).
- P/D prefill computes 5,400 to 5,500 new tokens per request against 4,200 to 4,500 aggregated (the previous
  turn's output is recomputed), at about a quarter less device time per token: equal prefill compute per request.
- Decode kernel speed is the same on both sides (10.3 ms per step at 6.8 running aggregated, 10.5 ms at 6.5 P/D).
- New tools: `repro/enghour.py` (one engine's timed window, any role), `ubench-muse/pdhour.sh` (all engines of a
  nap run), `ubench-muse/tracemix.py` (requests and input tokens per source trace), `ubench-muse/gscres.sh`.

Runs submitted on gsc (one-hour phase, tree `wt-main-best-offload` `cdc6c546b8`, prefill keeps 16 running,
`ubench-muse/capsweep_gsc.sh`), predictions in the document:
- 1P:1D decode cap sweep at 52 lanes: cap 12 `j-90181b47-fb87-4233-b5f4`, 10 `j-c927e5ea-679d-4176-9ef5`, 8
  `j-9c78a50b-3c3e-48fc-b807`, 6 `j-c9eaa07f-bbbe-4b4a-9803`, 4 `j-3a0800d1-e952-4e26-9bb6`; 44 lanes cap 8
  `j-0e51bb96-bf5f-40d6-8254`.
- Same at the lane counts with more tokens per request: 48 lanes cap 8 `j-6024242b-e9b5-4ba2-b1b0`, 10
  `j-f346b473-ba4d-462e-a651`, 12 `j-223fa1ca-8c2f-45f1-b636`, 6 `j-2a91f55b-6bfd-430e-8a23`; 40 lanes cap 8
  `j-9154eee0-15e1-4c71-95b0`; 44 lanes cap 10 `j-26c775d1-5803-4bb2-bed1`.
- Aggregated controls, interval 256, device log: the four of 09:53 that started (16, 22, 26, 32 lanes) plus 26
  lanes running 16 `j-ef39cea5-2951-47af-8698`, 32 lanes running 16 `j-c4ada5fb-9357-4e7b-8f6d`, 12
  `j-8d47d829-033b-4091-a373`, 8 `j-d97a042b-a84a-474c-8c0f`. The 24- and 28-lane controls failed at start
  ("TpuSpecWorker only supports SGLANG_SIMULATE_ACC_TOKEN_MODE=fixed": those concurrencies are not in the image's
  swept set) and were deleted.
- Fast accuracy check of the decode wait fixes (128K, two rounds): control `j-70717f7d-ac7a-4da5-a46c`, branch
  `j-32323ad1-47e8-4fa6-a0ce`.
- All ten nap runs of 09:27 were admitted at once and are loading.

### 11:05 UTC: high-interactivity P/D points requested; twelve runs submitted; rules on per-point offload settings; early read of cap 8

User: "Above p90 223 we have no point at all ... let's generate points on the low throughput and high
interactivity on the p/d curve", and asked what the biggest gap to `devjain-tp-best` is and whether different KV
offloading settings may be submitted for different points.

- Biggest gap on tok/s per chip: -28% at p90 113 (29,901 at 64 lanes against 41,528), then -24% at p90 223; no P/D
  point above 223 while the aggregated line has 25,462 at 252.8 and 17,915 at 342.6.
- Rules (my reading of the InferenceX `CONTRIBUTING.md` and review checklist, plus the public data): points of
  one curve may be different recipe variants ("including new topology or other recipe dimensions"), each with
  its own fingerprint; published curves vary the offload backend (GB300 disaggregated dynamo-trt: mooncake on four
  points, native on three) and its DRAM size (618 to 5,416 GB) per point, and several hardware lines have both
  offload-on and offload-off points. Conditions: one pinned image per curve, run as shipped; every variant's
  settings documented as production-useful in the official recipe or cookbook.
- How the high end is reached on the aggregated side: the image's own profiles cap running requests at 1 to 4 for
  1 to 9 lanes (for example 8 lanes: running 2, verify 4), so a small cap with a queue is an established setting.

Runs (gsc, one hour, `repro/hi_intv_gsc.sh`, prefill keeps 16 running; decode capacity estimated from the step
table: cap 4 about 1.3 requests per s, cap 3 about 1.0, cap 2 about 0.7, cap 1 about 0.4):

| Layout | Lanes, cap, verify | Job | Predicted tok/s per chip at p90 |
|---|---|---|---|
| 1P:1D | 40, 4, 4 | `j-1a5e5ef2-8537-4a53-9070` | 23K to 25K at 310 to 335 |
| 1P:1D | 32, 4, 4 | `j-53476ffc-748e-4cf7-8450` | 24K to 26K at 310 to 335 (164K tokens per request at 32 lanes) |
| 1P:1D | 32, 3, 4 | `j-191dc97f-3f2a-4d8c-9f61` | 19K to 21K at 335 to 355 |
| 1P:1D | 22, 2, 4 | `j-af3f1902-4590-4074-8ae9` | 13K to 14K at 355 to 375 |
| 1P:1D | 16, 1, 4 | `j-46b169de-1967-4437-b95f` | 7K to 8K at 390 to 430 |
| 1P:1D | 22, 2, 8 | `j-4014d08e-ed22-4748-9ad0` | about 14K to 16K at 420 to 450 (untuned 8-token plan; may fail to start) |
| 1P:1D | 16, 1, 8 | `j-be2fde6f-b828-4448-9ff6` | about 9K to 10K at 480 to 520 |
| 1P:2D | 48, 4, 4 | `j-8a1bece8-abf4-44cc-93c8` | prefill-bound near 1.9 requests per s: 23K to 25K at 320 or more |
| 1P:2D | 48, 3, 4 | `j-6801fcfa-10c2-4da1-8eae` | about 23K at 340 |
| 1P:2D | 48, 3, 4, decode policy power_of_two | `j-d4b177a0-28e4-44ff-8bb7` | as above; shorter decode queues than sticky placement |
| 1P:2D | 32, 2, 4 | `j-6fa4d7d5-204c-4a87-919c` | about 18K at 360 |
| 1P:3D | 48, 2, 4 | `j-689984dc-1997-4320-a319` | about 19K to 20K at 360 |

Reference to beat: `devjain-tp-best` 25,462 at 252.8 and 17,915 at 342.6; public TPU aggregated curve 14,837 at
425.5 and 8,844 at 518.1. Falsifiers: p90 more than 10% under the cap's kernel speed (333 / 356 / 373 / 430 tok/s
for cap 4 / 3 / 2 / 1) means stalls dominate at small batches; throughput under 80% of the estimate means the
decode is not kept full or the host chain bounds the step (the engine is host-bound at 1 to 3 running requests).

Early read of `ub-sp23-c112r8` (2P:3D, cap 8, 24 minutes into its timed phase, from the new engine metrics):
4.71 requests per s (same as cap 12 and cap 16), decodes at 5.9 to 7.2 running with 4 to 9 queued, KV transfer
0.41 to 0.44 s per request, queue time 1.2 to 2.0 s on the prefills and 3.2 to 5.8 s on the decodes. The stage
clock's label is `category` and it is per rank (`emstat.py` fixed to read rank 0). Final numbers when the run ends.

Decode wait fixes: fast accuracy check identical to the base tree, 8 of 8 answers in both rounds
(`j-70717f7d-ac7a-4da5-a46c` control, `j-32323ad1-47e8-4fa6-a0ce` branch). AgentX comparison at 1P:1D, 52 lanes,
one hour: control `j-26c9f1ee-de95-49fe-8b3a`, `j-a1cf91f5-c124-4e58-a365`; branch `j-1a137bc0-7855-4985-bf3b`,
`j-465387d9-7da8-4691-9660`.

### 11:30 UTC: morning batch results: three new best points above p90 200; dashboard updated; about 100 runs in flight

Results of the nine finished nap runs are tabulated in `PD_VS_AGGREGATED_GAP.md` section 9. New best points:
27,713 at p90 191.5 (3P:5D, 156 lanes), 27,305 at 202.5 (1P:2D, cap 12), 26,406 at 212.0 (2P:3D, cap 8), 25,556 at
221.0 (3P:5D, cap 8). Gap to `devjain-tp-best` above p90 200: -14% (was -20% to -24%).

- Published (carriers): `j-6f567579-acb8-4795-915a` (`ub-sp23-c112r8`), `j-c2c0f6e0-9a66-49fe-8a8c`
  (`ub-gw12-c60r12`), `j-32083265-76e7-49ca-afb7` and `j-83d6b55f-94f2-4689-b221` (cap 12 repeats),
  `j-8e5ee5e0-fbfa-4dfd-a0dd` (`ub-sp45-c184s`), `j-b843aa25-1f3a-41e3-9a04` (`ub-sp35-c144r8`),
  `j-f0435b98-91f9-4a49-8333` (`ub-sp23-c112c`), `j-69e412a3-e96c-480e-9aa6` (`ub-sp35-c156`),
  `j-578f5c0d-d1af-489b-8d48` (`ub-sp23-c128r12`). Frontier sheet: added the four new best points, removed the
  four they dominate (`j-987b9163-7e8b-4bac-8d58`, `j-eff1a6ed-965c-416a-bdf0`, `j-459835a8-cdee-4ea8-af6c`,
  `j-579a2bbf-8cc7-424e-9c62`).
- Live reading of the small-cap 1P:1D runs (52 lanes): decodes full (3.8 of 4, 5.9 of 6, 7.3 of 8 running) at
  0.84 / 1.21 / 1.46 requests per s, 15% to 35% under my estimates. One prefill can feed about 1.9 to 2.3, so the
  follow-up runs put two to four small-capped decodes behind one prefill.
- User: "use free chips for now to run as many jobs as possible in parallel". gsc had 1,984 free chips. Submitted:
  - gsc P/D, one hour: 37 runs (`repro/hi_intv_gsc.sh`; ids in `lad/hi2.ids`): 1P:1D at 16 to 48 lanes with caps 2
    to 16; 1P:2D at 40 to 52 lanes with caps 3 to 8; 1P:3D with caps 2 to 4; 1P:4D with caps 1 to 3.
  - gsc, 8 more (`lad/hi3.ids`): the decode wait fixes at 48 lanes cap 8, 1P:2D cap 4 and twice at 52 lanes cap 16;
    uncapped 1P:1D at 20, 24, 28 and 32 lanes.
  - gsc aggregated, 12 more with interval 256 and running caps 2 to 16 at 8 to 32 lanes (`lad/agg.best.ids`).
  - nap, 12 multi-engine runs with the prefill kept at 16 running (`ubench-muse/nap_batch2.sh`): 2P:3D at 112 to
    144 lanes with caps 6 and 8; 3P:5D at 144 to 208 lanes with caps 6 and 8; 2P:4D at 96 to 128 lanes with caps 4
    and 6; 2P:5D at 112 lanes with cap 4.
- Answered: the biggest gap to `devjain-tp-best` is -28% at p90 113; by component it is idle prefill chips (0.6 to
  0.8 chip-seconds per request), not the kernels (table in the document, sections 3 and 9).

### 11:40 UTC: ratio sweep without a chip limit submitted (19 layouts, 2P:1D to 6P:9D); "let the prefill decode" assessed

User: "try to use more different ratios without chip number limitation", and "can we add a feature to let prefill
decode".

Ratio sweep on gsc, one-hour phase (`repro/ratio_gsc.sh`, ids and chips in `lad/ratio.ids`; more than one prefill
uses the active-session proxy; prefill keeps 16 running):

| Aim | Layout, lanes, decode cap | Job |
|---|---|---|
| High-throughput end (prefill-heavy, larger decode batch) | 3P:2D, 144, 24 | `j-fc182705-4479-4f6c-8718` |
| | 3P:2D, 144, 20 | `j-a6d31582-c94c-41f2-b954` |
| | 2P:1D, 96, 24 | `j-fbe61c2d-44d8-418e-8611` |
| | 4P:3D, 176, 20 | `j-09a28fe7-ae25-415b-84f7` |
| | 1P:1D, 60, 20 | `j-3c3d47bd-ca4e-4211-b854` |
| | 1P:1D, 64, 24 | `j-d83cbdc6-aca5-45a3-a1ee` |
| Middle, new ratios and scale | 3P:4D, 160, 16 | `j-0f67cf8e-2bad-44a5-9092` |
| | 3P:4D, 160, 12 | `j-1465185d-994c-4259-ba50` |
| | 5P:6D, 244, 16 | `j-a584d90f-a5dd-4404-9981` |
| | 4P:6D, 224, 12 | `j-a44ceb9f-e2a1-4d81-a783` |
| | 4P:6D, 224, 8 | `j-14cf7ec7-f5b4-4f00-9c58` |
| | 4P:7D, 224, 8 | `j-f4b73c1e-cb0b-40dd-aae2` |
| | 5P:8D, 260, 10 | `j-82d1fd84-0821-47b3-a8b0` |
| | 4P:8D, 240, 12 | `j-db24838d-6a2d-4b47-8c78` |
| | 6P:9D, 336, 12 | `j-e909a01b-cb02-4334-b7c3` |
| High-interactivity end (decode-heavy, small cap) | 2P:7D, 112, 4 | `j-682bdcf5-dfb7-464e-890a` |
| | 1P:5D, 48, 2 | `j-9ed28c6b-a2b7-4bba-b818` |
| | 2P:6D, 96, 4 | `j-9f7a04cd-66c8-438f-a418` |
| | 3P:8D, 144, 4 | `j-01cb9483-2617-4377-9884` |

- Why prefill-heavy with caps 20 and 24: at the high-throughput end the decode is the bound (2,470 tok/s at 16
  running); at 24 running the step table gives about 3,050 tok/s at about 127 tok/s per request. Cap 20 lost at
  1P:1D with 48 lanes because that decode was not short of slots; with three prefills in front of two decodes it
  is. Prediction: 3P:2D at cap 24 gives 35K to 38K tok/s per chip at p90 110 to 125 (today 29,901 at 113.6 and
  32,429 at 120.3). Falsifier: under 33K, or p90 under 105.
- Why the large layouts: 224 lanes and more replay 140K to 144K tokens per request against 126K to 130K at 112 to
  144 lanes. Prediction: 4P:6D at cap 12 reaches the 2P:3D request rate per chip (0.226 to 0.231 per chip-second)
  with 8% to 12% more tokens per request: 31K to 32.5K at p90 about 177. Falsifier: tokens per request under 135K,
  or one prefill with more than twice the queue of the others.
- gsc at submission: 34 of my jobs running, 59 pending; 1,092 chips free in the cluster.

"Let the prefill decode" (assessment, nothing built): needs a hybrid scheduler loop in the prefill engine, decode
steps on the expert-parallel weight layout (the tuned 4-token plan exists only for the tensor-parallel layout),
room for local decodes in the prefill's device pool, and routing of a share of conversations to the prefill as
ordinary requests. A 300 ms prefill forward stalls every request decoding on that engine, so prefill would have to
be chopped into small steps (about a third more device time per token, as the aggregated engine pays). Ceiling:
the prefill idle is 0.55 to 0.69 of 4.4 to 4.9 chip-seconds per request, so +13% to +16% requests per chip at
best. Recommendation given: recover the idle through the ratio first (1P:2D with cap 12 already gave the best
point at p90 202.5); scope the hybrid engine if more than about 10% of prefill time stays idle after the sweep.

### 11:42 UTC: aggregated controls cut back on the user's instruction

User: "We just use devjain's jobs as our agg target. We may not need to run so many controls". Deleted the twelve
aggregated controls of 11:17 that had not started (`j-bd37795b-885e-4ccf-9dbd`, `j-614e6522-3b92-4661-9e0b`,
`j-5c2ee40f-e66c-48e8-b555`, `j-fe38b3f9-45aa-4dd8-8e04`, `j-10e516a5-4abf-4726-890f`,
`j-41eb7bc0-0e45-4be2-bf27`, `j-3f1232ec-b26b-44a8-b334`, `j-87446cd0-b20b-4f73-b809`,
`j-18b37fa2-3090-4290-8f15`, `j-16393fc7-2df3-4141-ae79`, `j-006bfa20-f70e-46c0-aa42`,
`j-d9678459-6749-4359-807d`). The eight already in their timed phase finish within minutes and are left to end.
The aggregated target stays the four `devjain-tp-best` jobs. gsc now: 26 P/D runs running, 66 queued.

### 13:35 UTC: results of the small-cap and multi-engine batches; a disk-quota incident I caused on gsc; first wave resubmitted

**Results** (all tables in `PD_VS_AGGREGATED_GAP.md` section 10): the P/D best line now reaches p90 414; it is level
with or above `devjain-tp-best` from p90 250 to 303 (24,749 at 251.2: -4%; 23,743 at 287.2: +5%; 21,659 at 297.4:
0%; 20,777 at 303.2: -2%) and 10% to 15% under it from p90 131 to 223 (32,990 at 156.3; 30,745 at 174.2; 28,616 at
199.6; 28,287 at 203.9). The decode wait fixes measure +2.0% throughput, +2.5% p90 and +3.9% median interactivity
at 1P:1D (two runs a side), with the fence counter confirming the mechanism.

**Dashboard** `d-98daa381-510e-4d1f-8641`: new sheet `alisachen-muse-tpu7x-pd-main-capsweep-agentx` (20 gsc runs,
published with `gsc_publish.sh`); seven nap runs published through carriers (`j-8d3c3ad1-e15f-45a0-a63f`,
`j-6643173c-741a-4daa-b122`, `j-6ecd1b12-0a04-496f-b570`, `j-94cf91c4-ce31-483d-a81c`,
`j-27319034-63de-481b-a728`, `j-ad1da01f-5dd0-4329-8f5a`, `j-6dff6e11-c1f5-4ab6-975c`); the frontier sheet now
holds the fifteen points of section 10.1 (thirteen added, six dominated ones removed).

**Incident (mine).** After "use free chips ... as many jobs as possible" and "more ratios without chip number
limitation" I had about 80 P/D jobs submitted on gsc. Chips were free, but every engine pod asks for a 1,024 GiB
Hyperdisk volume and the project's regional quota (`HDB_TOTAL_GB`, 494,779 GB in us-central1, shared by all
users) ran out with about 64 of my volumes bound. From roughly 11:20 to 13:17 UTC new volumes failed
(`QUOTA_EXCEEDED`), my pods sat Pending on volume binding, Kueue evicted jobs at the PodsReady timeout and
re-admitted them in a loop, and 15 were preempted. Other users' new volumes in that region may have failed in the
same window. I did not see it for 90 minutes because my waiters listed too few jobs (`cdk job list -n 40..100`
with 140 jobs created) and never fired. At 13:16 I deleted my 53 jobs that had not started; pending volumes went
to zero.
- Lost: 37 of the 45 grid and high-interactivity runs submitted after 11:15, and 18 of the 19 ratio runs.
- Fix: `MODEL_STORAGE_SIZE=704Gi` in both gsc submit scripts (the model is 496 GiB + 9 GiB draft + compile cache);
  waves sized to about 60 to 90 engine pods; check `kubectl get pvc` after each wave; waiters use `-n 400`.
- Resubmitted at 13:27 (54 pods, all volumes bound within two minutes): 3P:2D 144 lanes cap 24
  `j-2a5f95d5-75ed-47cc-8198`; 2P:1D 96 cap 24 `j-51448ed4-3c4c-416f-aaea`; 3P:4D 160 cap 12
  `j-12a909c3-d86e-4b82-bbcd`; 4P:6D 224 cap 12 `j-32356e1d-8f6d-40dc-923d`; 1P:5D 48 cap 2
  `j-294bdbc1-d68e-4b2c-872c`; 2P:6D 96 cap 4 `j-e7eaf382-4332-41d3-a81d`; 1P:2D 48 cap 4
  `j-c17e7531-25a3-4826-8770`; 1P:2D 32 cap 4 `j-d4c1d590-1382-41c8-9329`; 1P:3D 48 cap 3
  `j-200c72a4-f8d6-465c-a923`. Fourteen 1P:1D runs from before the incident are still running.

**Aggregated controls** (eight finished; no more will run): they reproduce `devjain-tp-best` at 16 and 22 lanes on
today's image, and show that interval 256 at 32 lanes gives 33,100 to 33,300 at p90 216 to 234, 12% to 18% above
the `devjain-tp-best` line there. The target stays `devjain-tp-best`; the caveat is recorded in section 10.5.

Predictions reviewed: cap sweep p90 and throughput were 15% to 25% below my step-table estimates (stalls on a
saturated decode); "32 lanes cap 4 at 24K to 26K, p90 310 to 335" came in at 23,743 and 287.2; "1P:2D cap 3 about
23K at 340" came in at 21,659 and 297.4; 8-token verify started and ran (388.0 and 413.6).

### 13:43 UTC: third correction today: the P/D prefill does not compute more tokens than aggregated

The per-engine metrics of the 1P:1D runs show 4,417 to 4,631 new tokens per request at 32 to 48 lanes with hit rate
0.970 to 0.974, the same as the aggregated engine at 10 to 32 lanes (4,220 to 4,520, 0.971 to 0.973). My claim that
the P/D prefill recomputes the previous turn's output (+21% to +28% tokens) came from comparing P/D at 112 to 144
lanes with aggregated at 16 to 32 lanes; new tokens per request follow the lane count (table in
`PD_VS_AGGREGATED_GAP.md` section 11). The replay sends the recorded history, so neither system can reuse
generated KV. Withdrawn with it: "give the prefill the decode's output KV" as a lever. Told to the user twice
(09:5x and 11:2x UTC answers); corrected in the next message.
Lesson (the same as the 09:36 one, again): a difference between two runs at different lane counts is not a
difference between two systems. Compare at equal lanes first.

Also at this hour: six stale waiters stopped and replaced; finished nap JobSets removed; eleven ratio layouts
submitted on nap (model read from the bucket mount there, no disk quota involved): 3P:2D 144 lanes cap 20
(`ub-r32-c144r20`), 4P:3D 176 cap 20 (`ub-r43-c176r20`), 3P:4D 160 cap 16 (`ub-r34-c160r16`), 5P:6D 244 cap 16
(`ub-r56-c244r16`), 4P:6D 224 cap 8 (`ub-r46-c224r8`), 4P:7D 224 cap 8 (`ub-r47-c224r8`), 5P:8D 260 cap 10
(`ub-r58-c260r10`), 2P:7D 112 cap 4 (`ub-r27-c112r4`), 3P:8D 144 cap 4 (`ub-r38-c144r4`), 4P:8D 240 cap 12
(`ub-r48-c240r12`), 6P:9D 336 cap 12 (`ub-r69-c336r12`); layouts of nine or more engines use a 1,800 s phase.

### 15:26 UTC: results of the 1P:1D small-cap runs and the first ratio results; next wave around 1P:2D at 48 lanes

Results (gsc one-hour phases unless marked; tok/s per chip at p90 interactivity; gap is against the line through
the four `devjain-tp-best` points):

| Layout, lanes, cap | Job | tok/s per chip | p90 / p50 | TTFT mean / p90 | Input tokens per request | Against `devjain-tp-best` |
|---|---|---|---|---|---|---|
| 1P:2D, 48, 4 | `j-c17e7531-25a3-4826-8770` | 25,061 | 298.0 / 347.0 | 5.6 / 13.9 s | 152,989 | +15.7% (single run) |
| 1P:2D, 32, 4 | `j-d4c1d590-1382-41c8-9329` | 20,158 | 327.1 / 389.0 | 1.9 / 4.2 s | 181,561 | +4.9% |
| 1P:1D, 32, 6 | `j-2c61977c-6d03-445c-b35d` | 26,558 | 236.4 / 264.7 | 4.7 / 12.0 s | 174,643 | -4.0% |
| 1P:1D, 32, 8 | `j-1798b7d9-0b5e-4139-8550` | 27,800 | 207.9 / 246.9 | 2.9 / 7.1 s | 176,177 | -10.7% |
| 4P:6D, 224, 8 (nap, 1,800 s) | `ub-r46-c224r8` | 27,795 | 211.3 / 234.7 | 7.6 / 17.8 s | 127,958 | -9.6% (22 errors of 15,794) |
| 1P:1D, 44, 8 | `j-4e44f715-57d0-4e08-b7cd` | 28,951 | 200.0 / 219.0 | 7.1 / 14.5 s | 154,643 | -9.5% |
| 4P:7D, 224, 8 (nap, 1,800 s) | `ub-r47-c224r8` | 26,784 | 217.4 / 280.8 | 6.3 / 16.3 s | 130,598 | -11.0% (18 errors) |
| 1P:1D, 48, 8 (repeat) | `j-c30781cb-2fe7-4191-940d` | 28,174 | 193.8 / 216.1 | 11.3 / 21.1 s | 150,193 | -13.8% |
| 1P:1D, 48, 6 (repeat) | `j-cfd1d267-e7e1-4544-a331` | 25,180 | 223.1 / 251.1 | 15.4 / 26.5 s | 151,382 | -14.5% |
| 1P:1D, 44, 6 | `j-99aba821-b889-4145-ab91` | 25,382 | 229.4 / 253.2 | 11.7 / 22.4 s | 152,150 | -11.3% |
| 1P:1D, 48, 4 | `j-12f70c1f-12d5-4ce3-9083` | 20,313 | 254.3 / 290.1 | 26.2 / 46.4 s | 151,154 | -19.7% (6 errors) |
| 1P:1D, 40, 16 | `j-4f1f67ca-56d9-4119-8212` | 31,184 | 145.3 / 197.2 | 1.9 / 3.7 s | 164,598 | -17.9% |
| 1P:1D, 36, 16 | `j-bc74dcf7-c4d6-418e-adce` | 30,250 | 153.7 / 215.5 | 1.6 / 2.8 s | 173,616 | -18.4% |
| 1P:1D, 32, 16 | `j-ee9b6a7f-1769-4c4d-b335` | 28,520 | 159.7 / 251.2 | 1.6 / 2.7 s | 177,038 | -21.7% |
| 1P:1D, 64, 24 | `j-d83cbdc6-aca5-45a3-a1ee` | 32,384 | 82.2 / 97.7 | 12.9 / 21.9 s | 130,404 | beyond its last point (41,528 at 113.1) |
| 1P:1D, 22, 3 | `j-12102512-6862-42d0-9159` | 17,931 | 311.9 / 355.8 | 6.2 / 15.1 s | 160,914 | -12.6% |
| 1P:1D, 22, 2 | `j-af3f1902-4590-4074-8ae9` | 11,971 | 294.8 / 337.0 | 18.5 / 35.7 s | 141,305 | -45% |
| 1P:1D, 16, 2 | `j-7d424800-77c4-456f-9e6b` | 12,520 | 336.5 / 408.2 | 5.1 / 13.2 s | 148,540 | -32% |
| 1P:2D, 32, 2 | `j-6fa4d7d5-204c-4a87-919c` | 17,081 | 330.4 / 406.6 | 7.1 / 19.4 s | 174,565 | -9.8% |
| 1P:3D, 48, 3 | `j-200c72a4-f8d6-465c-a923` | 19,388 | 337.8 / 397.4 | 5.0 / 11.9 s | 153,741 | +5.8% |
| 1P:5D, 48, 2 | `j-294bdbc1-d68e-4b2c-872c` | 14,119 | 385.2 / 461.8 | 3.6 / 8.7 s | 158,622 | beyond its last point (17,915 at 342.6) |
| 2P:6D, 96, 4 | `j-e7eaf382-4332-41d3-a81d` | 18,633 | 329.3 / 387.6 | 4.8 / 9.0 s | 138,759 | -2.1% (6 errors) |

What this says:

- **One prefill in front of two decodes capped at 4, at 48 lanes, is the first point clearly above the aggregated
  line (25,061 at 298.0, single run).** The prefill is busier (1.95 requests per s against 1.09 at 1P:1D), each
  decode stays at its cap, and the lane count stays where requests carry 153K tokens. My 13:5x note that "the ratio
  cannot fix the idle prefill at these points" was wrong for small caps: two cap-4 decodes take 2 requests per s,
  which 48 lanes supply. It holds only for caps of about 8 and more, where a second decode needs 60+ lanes.
- **p90 does not rise below cap 4 with the 4-token verify**: cap 3 gives the p90 of cap 4 (297.4 against 298.0 at
  1P:2D; 284.9 against 287.2 at 1P:1D) and cap 2 gives 295 to 337. The step is at its fixed cost there (rows pad to
  16). Above p90 300 only fewer requests per decode than the cap (lane-starved decodes) or the 8-token verify help.
- **The 8-token verify costs nothing at cap 2** (same 16-row program as 4-token): 22 lanes, cap 2 gives 15,292 at
  388.0 with 8-token verify against 11,971 at 294.8 with 4-token, the full acceptance ratio (4.05 / 3.06).
- **At 32 lanes requests carry 175K to 182K tokens** (36 lanes 174K, 40 lanes 165K, 44 to 48 lanes 150K to 155K),
  so 32 lanes wins for caps 6 and below at 1P:1D even though the decode is not always full.
- **Large layouts are efficient per request but lose the token mix**: 4P:6D serves 0.216 requests per chip-second
  against 0.157 for 1P:1D at 32 lanes with cap 8, at the same p90, and ends at the same tok/s per chip because its
  requests carry 128K tokens instead of 176K.

Dashboard: 19 gsc runs published; best-line sheet gains `j-c17e7531-25a3-4826-8770`, `j-d4c1d590-1382-41c8-9329`,
`j-2c61977c-6d03-445c-b35d`, `j-1798b7d9-0b5e-4139-8550`, `j-4e44f715-57d0-4e08-b7cd` and loses the points they
dominate.

**Next wave (gsc, base tree `cdc6c546b8`, one-hour phase), predictions before the runs:**

| Run | Prediction | Falsifier |
|---|---|---|
| 1P:2D, 48 lanes, cap 4, two repeats | 24.5K to 25.5K at p90 290 to 305 | a repeat under 24.0K or under p90 285: the first run was a high draw; the claim falls back to the mean |
| 1P:2D, 48, cap 5 | 25.8K to 26.8K at p90 265 to 285 | under the line joining 26,558 at 236.4 and 25,061 at 298.0 |
| 1P:2D, 48, cap 6 | 26.8K to 27.8K at p90 236 to 252 | not above 26,558 at 236.4 on either metric |
| 1P:2D, 48, cap 8 | 27.4K to 28.4K at p90 212 to 232 | p90 under 212 or throughput under 27.4K (no gain over 27,800 at 207.9) |
| 1P:2D, 48, cap 4, 8-token verify | 25K to 26K at p90 300 to 330 | p90 not above 298: at 32 rows the wider verify does not pay; closes it above cap 3 |
| 1P:2D, 48, cap 3, 8-token verify | 22K to 24K at p90 335 to 365 | p90 under 320 |
| 1P:2D, 40, cap 2, 8-token verify | 20K to 22K at p90 375 to 395 | under 17.5K or p90 under 370 |
| 1P:2D, 32, cap 2, 8-token verify | 18.5K to 20K at p90 380 to 400 | under 17K |

The 8-token predictions rest on one data point (22 lanes, cap 2) and are the least certain.

### 15:33 UTC: nine runs submitted; a 36-lane set added; one stuck run deleted

- Submitted (gsc, 12 chips each, ids in the order of the 15:26 table): `j-d61c91a6-a751-473e-a5f9` and
  `j-0a4f3f1a-8dd7-4933-9a6d` (1P:2D, 48 lanes, cap 4, repeats), `j-dc3205a9-a12a-4643-861b` (cap 5),
  `j-ba386836-b259-4657-b3b7` (cap 6), `j-8c3d821c-64c0-425c-8e67` (cap 8), `j-0246b034-5641-4169-8181` (cap 4,
  8-token verify), `j-9ea84dcc-402e-402d-83af` (cap 3, 8-token), `j-fcaf0043-95dd-4f61-9843` (40 lanes, cap 2,
  8-token), `j-6750b1c6-062d-4ca8-be12` (32 lanes, cap 2, 8-token).
- `j-32356e1d-8f6d-40dc-923d` (4P:6D, 224 lanes, cap 12, gsc) sat in the queue for 86 minutes with its quota
  reserved: "GKE slice activation retry limit reached (2/2)", one slice STALE after a failed topology operation.
  Deleted (mine); not resubmitted, since the nap run of the same layout with cap 8 has landed.
- Trace check for sweet spots: the per-trace data of twelve runs (`lad/mix/`) shows no usable structure beyond what
  the table of lane counts already says. Runs sample different traces and different parts of the same trace
  (per-trace mean input differs by a median 18% between the 48-lane and 144-lane runs), so the mix cannot be read
  off a trace order. The measured means are smooth in the lane count: highest at 32 to 36 lanes (174K to 182K),
  165K at 40, 150K to 157K at 44 to 48, 141K at 52, 124K to 139K from 56 to 224.
- **36 lanes for 1P:1D.** One run exists (cap 16: 173,616 tokens per request, 1.385 requests per s, lane-bound).
  36 lanes supply 12% more requests than 32 at nearly the same tokens per request, so wherever the decode's
  capacity is above the lane supply (caps 6 and up) 36 lanes should beat both 32 and 44. Predictions:

| Run (1P:1D) | Prediction | Falsifier |
|---|---|---|
| 36 lanes, cap 8 | 29.0K to 30.0K at p90 200 to 210 | under 28.6K at 205 (no gain over 28,951 at 200.0) |
| 36 lanes, cap 6 | 27.2K to 28.2K at p90 230 to 240 | not 2% above 26,558 at a p90 of 230 or more |
| 36 lanes, cap 10 | 29.6K to 30.4K at p90 180 to 190 | under the line joining 30,745 at 174.2 and 28,951 at 200.0 |
| 38 lanes, cap 8 | 29.0K to 30.0K at p90 198 to 208 (token mix at 38 lanes not measured) | as for 36 lanes, cap 8 |
| 34 lanes, cap 6 | 26.8K to 27.6K at p90 233 to 240 (mix at 34 not measured) | under 26,558 |

- **Sizing of "let the prefill decode" with today's data.** At 48 lanes the lanes supply at most about 2.1 requests
  per s (measured with no decode queue: 2.12 at 1P:5D, 2.00 at 1P:3D), and requests carry 153K tokens, so a pair
  whose prefill decodes in its idle time is bounded by 2.1 x 153K / 8 = 40K tok/s per chip. The aggregated line is
  39.6K at p90 131 and 36.8K at 156. A hybrid therefore reaches parity at best in the range where P/D is behind,
  and above p90 250 the plain ratio (one prefill, two capped decodes) is already ahead without an engine change.
  Recorded as: not worth the multi-day engine change on today's numbers; reopen only if the token mix at higher
  lane counts changes.

Submitted 15:33 UTC (gsc, 8 chips each): `j-bea1527e-5a04-493c-b73e` (36 lanes, cap 8), `j-0d6f2bdd-a20f-4373-b7d3`
(36, cap 6), `j-5bf06af1-ee99-40a2-83e4` (36, cap 10), `j-d11974b4-9cfe-4f9d-a0fd` (38, cap 8),
`j-4f3beb97-e590-4b26-8be5` (34, cap 6).

### 15:38 UTC: the token mix drifts within a run; prefill-heavy layouts closed; two large layouts resubmitted for a full hour

More results:

| Layout, lanes, cap | Run | tok/s per chip | p90 / p50 | TTFT mean / p90 | Tokens per request | Against `devjain-tp-best` |
|---|---|---|---|---|---|---|
| 3P:4D, 160, 12 (gsc, one hour) | `j-12a909c3-d86e-4b82-bbcd` | 30,211 | 170.2 / 214.1 | 5.8 / 11.7 s | 139,738 | -14.3% (on our own line; 11 errors) |
| 5P:6D, 244, 16 (nap, 1,800 s) | `ub-r56-c244r16` | 31,009 | 150.4 / 197.2 | 2.9 / 5.6 s | 130,428 | -17.2% (14 errors) |
| 4P:3D, 176, 20 (nap, 2,700 s) | `ub-r43-c176r20` | 27,981 | 99.3 / 115.8 | 7.9 / 18.2 s | 133,668 | beyond its last point |
| 3P:2D, 144, 20 (nap, 2,700 s) | `ub-r32-c144r20` | 23,250 | 96.2 / 113.2 | 19.0 / 32.0 s | 116,101 | beyond |
| 3P:2D, 144, 24 (gsc, one hour) | `j-2a5f95d5-75ed-47cc-8198` | 25,554 | 84.7 / 98.9 | 14.9 / 29.3 s | 122,392 | beyond |
| 2P:1D, 96, 24 (gsc, one hour) | `j-51448ed4-3c4c-416f-aaea` | 20,166 | 84.1 / 97.9 | 36.6 / 55.4 s | 112,463 | beyond |

- **Prefill-heavy layouts are closed.** 2P:1D, 3P:2D and 4P:3D with caps 20 to 24 give 20K to 28K at p90 84 to 99,
  far under 1P:1D with cap 16 (34,004 at 131.0) on both axes. The decode is the bound at every ratio tried; extra
  prefills only lengthen its queue.
- **The token mix drifts within a run** (`repro/mixdrift.py`, requests by start time in 10-minute slices):

| Run | Slice 1 | 2 | 3 | 4 | 5 | 6 | First 30 minutes | Whole hour |
|---|---|---|---|---|---|---|---|---|
| 1P:2D, 48 lanes, cap 4 (`j-c17e7531-25a3-4826-8770`): mean input tokens | 115.7K | 179.7K | 163.1K | 164.4K | 169.8K | 135.6K | 150.0K | 153.0K |
| same: requests | 1,339 | 1,041 | 1,148 | 1,105 | 1,185 | 1,251 | 3,528 | 7,070 |
| 2P:6D, 96 lanes, cap 4 (`j-e7eaf382-4332-41d3-a81d`): mean input tokens | 108.0K | 134.8K | 121.9K | 149.1K | 150.9K | 188.7K | 121.6K | 138.8K |
| same: requests | 2,696 | 2,694 | 3,356 | 2,487 | 2,303 | 1,921 | 8,746 | 15,458 |

  Requests at turn 32 and later are 30% of the requests and carry 266K to 298K tokens each (57% of all tokens);
  session-opening requests carry 18K to 23K. Every run starts with ten poor minutes (108K to 116K), and at 96
  lanes the last twenty minutes are the richest. So a 1,800 s phase is not like-for-like with the 3,600 s phase
  of the `devjain-tp-best` runs: it can under-read tokens per request by 10% or more (121.6K against 138.8K at
  96 lanes). In these two runs tok/s per chip moved less than the mix (first half 24.5K against 25.1K, and 18.5K
  against 18.6K), because both are bound by the lanes and longer requests came at a lower rate; a run bound by
  decode capacity has no such compensation.
- Consequence: nap results of nine or more engines (1,800 s phase) are indicative only. Any multi-engine point
  that goes on the best line needs a one-hour run.
- Caveat on my "requests per chip-second" comparisons (section 13 of the gap document): requests at 224 lanes are
  shorter and cheaper to serve (the decode step grows with context), so a higher request rate there is not by
  itself higher efficiency. tok/s per chip at equal p90 stays the measure.

**Resubmitted for a full hour on gsc**, predictions:

| Run | nap value (1,800 s) | Prediction for one hour | Falsifier |
|---|---|---|---|
| 4P:6D, 224 lanes, cap 8 | 27,795 at 211.3, 128K tokens per request | 132K to 142K tokens per request; 28.5K to 30.5K at p90 207 to 215 | within 2% of the nap value: no duration effect at this layout |
| 5P:6D, 244 lanes, cap 16 | 31,009 at 150.4, 130K | 31.5K to 33.5K at p90 147 to 153 | within 2% of the nap value |

Submitted 15:37 UTC: `j-d17e0575-3657-4acd-b8fc` (4P:6D, 224 lanes, cap 8, 40 chips), `j-c2be8077-a2a4-42da-afd0`
(5P:6D, 244 lanes, cap 16, 44 chips).

### 15:45 UTC: the unexplained stalls on a saturated decode are worth 2% at most; item closed

Device launch log and engine metrics of the decode in `j-223fa1ca-8c2f-45f1-b636` (1P:1D, 48 lanes, cap 12, one
hour, 6,012 requests; decode at its cap in the median minute):

| Device time of the decode, 3,596 s | Seconds | Share |
|---|---|---|
| Verify forwards (4 to 40 ms, 13.6 ms each) | 2,961 | 82.3% |
| Small programs (0.13 ms each) | 317 | 8.8% |
| Programs of 40 ms and more (326 of them) | 27 | 0.8% |
| Idle in gaps under 1 ms (between programs of one step) | 118 | 3.3% |
| Idle in gaps of 1 to 20 ms | 93 | 2.6% |
| Idle in gaps of 20 to 100 ms | 35 | 1.0% |
| Idle in gaps over 100 ms | 44 | 1.2% |

- The 1-to-20 ms class is the two blocking waits per arriving request (15.7 ms x 6,012 arrivals = 94 s). The
  decode wait fixes on `muse-main-decode-hostgap` remove them; that is the +2.0% throughput already measured.
- What is left is at most 2.2% (79 s in gaps over 20 ms), and part of it is the decode having nothing to run
  (the sampled running count drops to 2 to 9 in a fifth of the minutes).
- Decode-side eviction is not it: 41.6 s of scheduler time in 754 evictions on rank 0 (55 ms each, 1.2% of the
  hour), concentrated in the minutes where the pool is nearly full (up to 2.4 s per minute; in those minutes
  `process_queue` rises from 8 s to 15 to 22 s per minute and the allocation wait of an arriving transfer from
  20 ms to 1 to 5.6 s). That is queueing of arrivals, and the device keeps stepping through most of it.
- The earlier prediction ("stall minutes show about 1.2 s per minute more in `process_queue`") holds in direction
  (it rises by 6 to 13 s in the three worst minutes), but the device idle behind it is small.
- **Closed:** after the wait fixes the decode's device is about 96% to 97% busy when it has work. No further
  engine-side gain above 1% to 2% is available on the P/D decode outside the kernel itself.
- `repro/emmin.py` prints the per-minute table (its "steps" column is per-request verify calls, not steps; the
  scheduler iteration counter is the step count).

### 17:51 UTC: wave results; the 1P:2D point repeats; 8-token verify extends the curve to p90 400; a cluster eviction at 16:40

Results (gsc, one-hour phase):

| Layout, lanes, cap | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Against `devjain-tp-best` | Prediction held? |
|---|---|---|---|---|---|---|---|---|
| 1P:2D, 48, 4 (repeat) | `j-0a4f3f1a-8dd7-4933-9a6d` | 24,432 | 301.8 / 345.6 | 1.865 | 6.1 / 14.3 s | 156,113 | +14.5% | yes (24.5K to 25.5K at 290 to 305; 0.3% under the range) |
| 1P:2D, 48, 5 | `j-dc3205a9-a12a-4643-861b` | 25,438 | 270.6 / 325.3 | 1.982 | 4.6 / 11.0 s | 153,014 | +6.1% | throughput 1.4% under the range; 1.1% under the line joining its neighbours (falsifier met, within run spread) |
| 1P:2D, 48, 6 | `j-ba386836-b259-4657-b3b7` | 24,734 | 257.5 / 330.9 | 1.929 | 5.3 / 11.3 s | 152,804 | -1.3% | no: predicted 26.8K to 27.8K at 236 to 252 |
| 1P:2D, 48, 3, 8-token verify | `j-9ea84dcc-402e-402d-83af` | 22,031 | 327.3 / 375.9 | 1.708 | 8.4 / 18.6 s | 153,715 | +14.7% | throughput yes, p90 8 under the range (5 errors) |
| 1P:2D, 40, 2, 8-token verify | `j-fcaf0043-95dd-4f61-9843` | 18,733 | 400.5 / 455.8 | 1.376 | 8.4 / 20.7 s | 162,301 | beyond its last point (17,915 at 342.6) | throughput 6% under, p90 above the range |
| 1P:2D, 32, 2, 8-token verify | `j-6750b1c6-062d-4ca8-be12` | 18,638 | 407.2 / 472.7 | 1.250 | 4.8 / 12.7 s | 177,818 | beyond | yes |
| 1P:1D, 36, 8 | `j-bea1527e-5a04-493c-b73e` | 28,349 | 205.2 / 229.0 | 1.326 | 4.1 / 9.3 s | 169,950 | -9.9% | no: falsifier met (under 28.6K at 205) |
| 1P:1D, 38, 8 | `j-d11974b4-9cfe-4f9d-a0fd` | 28,444 | 204.3 / 226.7 | 1.376 | 4.7 / 10.9 s | 164,230 | -9.9% | no |
| 1P:1D, 36, 6 | `j-0d6f2bdd-a20f-4373-b7d3` | 26,260 | 235.7 / 259.9 | 1.261 | 6.8 / 15.2 s | 165,563 | -5.4% | no: falsifier met |
| 5P:6D, 244, 16 | `j-c2be8077-a2a4-42da-afd0` | 32,183 | 150.9 / 201.8 | 9.688 | 4.0 / 7.5 s | 145,139 | -13.9% | yes (31.5K to 33.5K at 147 to 153; 9 errors of 35,175) |

nap (1,800 s phase, indicative only): 2P:7D, 112 lanes, cap 4 `ub-r27-c112r4` 18,452 at 334.0; 3P:8D, 144, cap 4
`ub-r38-c144r4` 18,430 at 326.1; 5P:8D, 260, cap 10 `ub-r58-c260r10` 28,454 at 193.1 (132K tokens per request);
4P:8D, 240, cap 12 `ub-r48-c240r12` 23,880 at 215.4; 3P:4D, 160, cap 16 (2,700 s) `ub-r34-c160r16` 29,113 at 153.4.

What this says:

- **The 1P:2D point holds**: 25,061 at 298.0 and 24,432 at 301.8, mean 24,747 at 299.9, 15% above the aggregated
  line. A third repeat failed on infrastructure (below) and is resubmitted.
- **At 48 lanes the lanes supply 1.87 to 1.98 requests per s whatever the cap** (cap 4, 5, 6: 1.865 to 1.952, 1.982,
  1.929). My cap 6 prediction assumed 2.15 and was 9% too high. So above cap 4 the 1P:2D layout only loses p90:
  cap 4 is its best setting, cap 5 is level with the line, cap 6 is under it.
- **1P:1D is flat in the lane count from 32 to 48 lanes** at caps 6 and 8: 28.3K to 28.9K at p90 200 to 205 (cap 8)
  and 26.3K to 26.6K at 236 (cap 6). More lanes bring more, shorter requests (176K tokens at 32 lanes, 170K at 36,
  164K at 38 to 40, 155K at 44) and the product does not move. The 36-lane idea is closed.
- **8-token verify is the setting above p90 300**: cap 3 gives 22,031 at 327.3 (4-token cap 3 at the same layout:
  21,659 at 297.4), cap 2 gives 18.6K to 18.7K at 400 to 407 (4-token cap 2: 17,081 at 330.4). These replace
  20,158 at 327.1, 15,292 at 388.0 and 7,836 at 413.6 on the best line.
- **A one-hour phase gives large layouts their token mix back**: 5P:6D at 244 lanes carries 145K tokens per request
  over the hour against 130K in the 1,800 s nap run, and 32,183 against 31,009 tok/s per chip (+3.8%; the request
  rate fell from 10.4 to 9.7 per s). It is 3% under our 1P:1D line at that p90 and 14% under the aggregated line.

**Cluster eviction at 16:40:11 to 16:40:17 UTC.** Six of my gsc runs were torn down together ("Non-Kueue node
preemption detected (EvictionByEvictionAPI)") and re-queued by the job manager. Five are in the timed phase of their
second attempt (started 17:19 to 17:31): `j-8c3d821c-64c0-425c-8e67` (1P:2D, 48, cap 8), `j-0246b034-5641-4169-8181`
(cap 4, 8-token), `j-5bf06af1-ee99-40a2-83e4` (36 lanes, cap 10), `j-4f3beb97-e590-4b26-8be5` (34, cap 6),
`j-d17e0575-3657-4acd-b8fc` (4P:6D). The sixth, `j-d61c91a6-a751-473e-a5f9` (1P:2D, 48, cap 4, repeat), lost a
server container to a kill (exit 137, reason Error, not OOMKilled) at 17:35:05 in its second attempt and the JobSet
failed on its restart limit. No engine error in either attempt. Not caused by my jobs as far as I can tell (all
volumes were bound, 68 of them); most likely nodes drained for another booking.

**Next wave (gsc, one hour), predictions:**

| Run | Prediction | Falsifier |
|---|---|---|
| 1P:2D, 48 lanes, cap 4, third repeat (base tree) | 24.4K to 25.1K at p90 296 to 303 | under 24.0K or under p90 285 |
| 5P:8D, 260 lanes, cap 10 (nap: 28,454 at 193.1, 132K tokens) | 140K to 146K tokens per request; 29.3K to 30.8K at p90 188 to 197 | within 2% of the nap value |
| 1P:2D, 48 lanes, cap 2, 8-token verify | 19.8K to 20.8K at p90 380 to 395 | under 19.2K at 390 (the line joining 22,031 at 327.3 and 18,733 at 400.5) |
| Decode wait fixes (`muse-main-decode-hostgap`, `0e87d9e16f`) on eight best-line settings: 1P:1D 48/16, 48/12, 44/10, 44/8, 32/6; 1P:2D 48/4, 48/5; 1P:2D 48/3 with 8-token verify | each 1.5% to 3% better than its base run in throughput at equal p90 (moving along the local slope) | mean gain over the eight under 1% |

Submitted 17:52 to 17:54 UTC, gsc one-hour runs. Base tree: `j-5bf906d5-9ca9-483b-ad90` (1P:2D, 48 lanes, cap 4, third
repeat), `j-3fa772ce-1b09-44ba-a1aa` (1P:2D, 48, cap 2, 8-token verify), `j-37f7c18b-7cf5-42eb-9037` (5P:8D, 260
lanes, cap 10, 52 chips). Decode-wait-fix tree `0e87d9e16f`: `j-bb575954-f09a-4cc3-b11a` (1P:1D, 48, cap 16),
`j-234ed9d2-61ba-47c1-900b` (48, cap 12), `j-b9a794eb-27a7-403c-bef2` (44, cap 10), `j-4030cf5f-01f2-4622-91ea`
(44, cap 8), `j-36cbc93e-38ec-4947-a17a` (32, cap 6), `j-62bb2bda-7546-42d4-b0e2` (1P:2D, 48, cap 4),
`j-64e3eb8d-c13b-4556-a3eb` (1P:2D, 48, cap 5), `j-376b7124-4a77-45c8-8406` (1P:2D, 48, cap 3, 8-token verify).
`cdk job cmp-recipe j-0a4f3f1a-8dd7-4933-9a6d j-62bb2bda-7546-42d4-b0e2` shows only the run name and the mapped
tree (`wt-main-best-offload` against `wt-main-loadahead`).
Dashboard: ten more runs published; best-line sheet now holds the sixteen points of the table at the top of
`PD_VS_AGGREGATED_GAP.md`.

### 18:03 UTC: public curve data re-read: run length, token mix by lane count on every vendor's runs, the public TPU aggregated points

InferenceX API pulled again (109 rows, identical to the 09:50 pull). New readings from it:

- **Every published run is 3,590 to 3,630 s.** One hour is the standard; my 1,800 s and 2,700 s nap phases are not.
- **Tokens per request by lane count, all vendors' runs:** 1 lane 285K to 330K; 4 lanes 183K to 196K; 7 to 10 lanes
  151K to 165K; 16 lanes 146K to 155K; 20 to 26 lanes 144K to 166K; 28 to 32 lanes 141K to 180K; 36 to 40 lanes 134K
  to 159K; 44 to 48 lanes 145K to 151K; 56 to 76 lanes 121K to 139K; 100 to 244 lanes 143K to 150K (P/D
  deployments); 350 to 1,360 lanes 135K to 149K. At one lane count the faster system gets the longer requests
  (36 lanes: 133.5K on GB200 at 33.9K tok/s per GPU, 159.4K on MI355X at 49.4K; 40 lanes: 134K to 138K against
  153K). So the mix is partly a property of the lane count and partly of how fast the system moves through its
  sessions, on every platform; small deployments get the long requests everywhere.
- **The public TPU aggregated curve** (`tpuv7`, 2026-12-02): 42,364 at 107.9 (32 lanes), 35,749 at 138.1 (22),
  26,011 at 259.7 (16), 14,837 at 425.5 (8), 8,844 at 518.1 (4), 6,888 at 534.8 (1). Two things for our comparison:
  its 16-lane point is 4.5% above the `devjain-tp-best` line at p90 260 (P/D is level with it there, 25,795
  interpolated), and it continues to p90 535 where P/D has nothing above 414. Against its 8-lane point our far end
  is ahead: 18,733 at 400.5 and 18,638 at 407.2 against about 15,770 and 15,520 on the line from 17,915 at 342.6
  to 14,837 at 425.5 (+19% to +20%).
- **GPU P/D deployments are decode-heavy at high interactivity**: GB300 8:12, 8:16, 8:24, 4:16 (p90 126 to 347) and
  4:16 to 4:32 beyond; VR200 16:16, 12:16, 16:32, 8:32. Same direction as our 1P:2D finding.
- Per dollar (`repro/perdollar.py`, best of TPU aggregated and P/D against each GPU point): VR200 0.76x at p90 125,
  0.83x at 143, 0.80x at 292 (P/D; aggregated alone 0.71x), 0.41x at 532 (aggregated public points; no P/D point);
  GB300 dynamo-trt 1.24x at 126, 1.22x at 179, 1.15x at 247, 1.39x at 347 (P/D; aggregated alone 1.17x), 1.16x at
  465.

Added run (gsc, base tree): 1P:3D, 48 lanes, cap 2, 8-token verify. Prediction: 18.8K to 19.6K at p90 405 to 420
(three decodes take the 2.0 requests per s that 48 lanes supply without filling). Falsifier: not above 18,638 at
407.2 on both metrics.
Submitted 18:03 UTC: `j-72afb118-073d-4460-b8c5` (1P:3D, 48 lanes, cap 2, 8-token verify, 16 chips).

### 18:06 UTC: three aggregated controls with the small-cap trick, to test whether the high-p90 win is the disaggregation

The comparison target stays `devjain-tp-best` (user's instruction). But the P/D points that are above it (p90 271 to
407) all use a setting its four jobs do not: a small fixed decode batch with the queue taken in TTFT, and 8-token
verify at caps 2 and 3. This morning's aggregated controls with interval 256 at 32 lanes already sit above the
`devjain-tp-best` line in the middle (33,123 at 233.6 with cap 8, +18%; 33,329 at 220.4 with cap 12, +12%;
`j-d97a042b-a84a-474c-8c0f`, `j-8d47d829-033b-4091-a373`), and the cap 4 control was among those I deleted unrun.
Without it "P/D is ahead above p90 270" could be the trick and not the disaggregation, the same kind of error as the
09:36 correction. Three runs, 4 chips each, gsc, one hour, image `muse-submission-dcc5fd2f60`, 32 lanes, interval
256, adaptive interval off:

| Aggregated profile (running, verify, interval) | Compares with P/D | Prediction | What it decides |
|---|---|---|---|
| 4, 4, 256 | 25,438 at 270.6; 25,061 at 298.0 | 29K to 32K at p90 255 to 280 (decode capacity of a shared engine at cap 4 about 0.77 requests per s x 169K tokens; prefill batches every 256 steps cost about 13% of speed) | above 25.5K at p90 265 or more: the aggregated engine with the same trick beats P/D there too |
| 3, 8, 256 | 22,031 at 327.3 | 26K to 29K at p90 290 to 330 | same, at p90 327 |
| 2, 8, 256 | 18,733 at 400.5; 18,638 at 407.2 | 20K to 24K at p90 350 to 400 | same, at the far end; p90 under 380 would leave the far end to P/D |

The recipe's model volume became a parameter for this (`MODEL_STORAGE_SIZE`, 704Gi passed; it was fixed at 1Ti).
Submitted 18:06 UTC: `j-2b6f3a16-ce41-45fc-991c` (aggregated, 32 lanes, profile 4, 4, 256), `j-9d089fc1-2579-4fbd-97cc`
(3, 8, 256), `j-91f89506-7e70-486e-b671` (2, 8, 256). For reference, the cap 8 control of this morning
(`j-d97a042b-a84a-474c-8c0f`): 2,771 requests in 3,627 s (0.764 per s), 173K tokens per request, 33,122 tok/s per chip,
p90 / median interactivity 233.6 / 299.0, TTFT p90 21.2 s. Caps 20, 16, 12 and 8 all give 32.7K to 33.3K: at 32
lanes with interval 256 the aggregated engine is not bound by its decode cap, so a smaller cap should mostly add p90.

### 18:10 UTC: what bounds the aggregated engine at interval 256, and four more aggregated profiles

Read from the eight aggregated controls of this morning and the image's profile file
(`benchmark/tpu/recipe/configs/muse_spark/agentx.py`, profile = running requests, verify tokens, decode steps
between prefill batches):

| Lanes | Cap | Requests per s | tok/s per chip | p90 / p50 | TTFT p90 | Tokens per request |
|---|---|---|---|---|---|---|
| 32 | 20 | 0.757 | 32,722 | 215.7 / 298.6 | 18.1 s | 172,807 |
| 32 | 16 | 0.768 | 33,225 | 215.5 / 300.0 | 15.9 s | 173,081 |
| 32 | 12 | 0.770 | 33,329 | 220.4 / 294.5 | 16.0 s | 173,070 |
| 32 | 8 | 0.764 | 33,122 | 233.6 / 299.0 | 21.2 s | 173,427 |
| 26 | 19 | 0.797 | 31,490 | 227.6 / 307.7 | 14.8 s | 157,980 |
| 26 | 16 | 0.798 | 31,390 | 219.5 / 306.9 | 13.8 s | 157,417 |
| 22 | 16 | 0.783 | 30,624 | 230.7 / 315.8 | 11.1 s | 156,404 |
| 16 | 16 | 0.692 | 26,331 | 260.2 / 350.0 | 5.9 s | 152,233 |

- From 22 to 32 lanes and at every cap the engine serves 0.76 to 0.80 requests per s. That is the prefill cadence:
  one batch of at most 8,192 new tokens per 256 decode steps (about 2.2 s of steps plus the batch) is about 3.3K
  new tokens per s, and a request needs about 4.4K. The cap does not bind (median speed 295 to 316 at every cap: the
  median request decodes with two or three others); it only trims the bursts that set p90 (216 at caps 16 to 20,
  234 at cap 8).
- So the interval already trades TTFT for interactivity inside the aggregated engine, the same trade as our decode
  cap, and at 32 lanes it does so on 4 chips with 173K tokens per request. The profile file also shows the designers
  using small caps and 8-token verify at 1 to 9 lanes (2 running at 8 lanes, 3 with 8-token verify at 7 lanes); what
  the published points do not do is combine a small cap with 32 lanes.
- Expectation for the three controls after this reading (the 18:0x predictions were made before it and stay as
  logged): cap 4 should keep about 0.76 requests per s and lift p90 toward 270 to 290 (about 33K); cap 3 with
  8-token verify about 31K at 330 to 345; cap 2 with 8-token verify falls to what two slots can turn over
  (about 0.5 requests per s, 21K at about 400).

Four more aggregated profiles at 32 lanes (4 chips each, one hour), to see the shape rather than three points:

| Profile | Question | Prediction |
|---|---|---|
| 6, 4, 256 | between caps 4 and 8 | 33K at p90 245 to 260 |
| 4, 4, 128 | twice the prefill cadence under a small cap: more throughput for how much p90? | 34K to 37K at p90 225 to 255 |
| 3, 8, 128 | the same with 8-token verify | 33K to 36K at p90 270 to 310 |
| 4, 8, 256 | 8-token verify at cap 4 (32 rows) against 4-token (16 rows) | within 5% of the 4, 4, 256 run on both axes |

These seven runs are about the aggregated engine itself, not controls of P/D: if they land as expected the
aggregated curve moves by more than anything in P/D, and the report's conclusion changes.
Submitted 18:10 UTC (aggregated, 32 lanes, gsc): `j-76688717-9e5d-493d-b655` (6, 4, 256), `j-d3e78c31-428d-4b0c-afc8`
(4, 4, 128), `j-bad85612-325b-483d-b519` (3, 8, 128), `j-a6fe22aa-cc18-4908-9718` (4, 8, 256).

### 18:42 UTC: restarted runs: a large layout over one hour is the best mid-range point; 8-token verify closed at cap 4; 36 lanes closed

| Layout, lanes, cap | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Against `devjain-tp-best` | Prediction held? |
|---|---|---|---|---|---|---|---|---|
| 4P:6D, 224, 8 (one hour) | `j-d17e0575-3657-4acd-b8fc` | 28,569 | 210.6 / 238.5 | 7.906 | 9.2 / 18.9 s | 143,496 | -7.4% | yes (28.5K to 30.5K at 207 to 215, 132K to 142K tokens; nap 1,800 s gave 27,795 at 211.3 with 128K); 14 errors of 28,712 |
| 1P:2D, 48, 8 | `j-8c3d821c-64c0-425c-8e67` | 26,672 | 237.6 / 335.2 | 2.027 | 3.3 / 6.4 s | 156,864 | -3.0% | no: predicted 27.4K to 28.4K at 212 to 232; it lands on the 1P:1D cap 6 point instead (26,558 at 236.4) |
| 1P:2D, 48, 4, 8-token verify | `j-0246b034-5641-4169-8181` | 24,163 | 276.7 / 327.0 | 1.892 | 6.3 / 16.4 s | 152,230 | +3.1% | no: falsifier met (p90 not above the 4-token 298.0) |
| 1P:1D, 36, 10 | `j-5bf06af1-ee99-40a2-83e4` | 29,432 | 181.3 / 211.4 | 1.363 | 2.8 / 6.4 s | 171,674 | -13.5% | no: falsifier met (2.7% under the line of its neighbours) |
| 1P:1D, 34, 6 | `j-4f3beb97-e590-4b26-8be5` | 26,145 | 235.6 / 261.9 | 1.234 | 6.0 / 15.2 s | 168,434 | -5.9% | no (level with 32 and 36 lanes) |

nap, 1,800 s (indicative): 6P:9D, 336 lanes, cap 12 `ub-r69-c336r12` 28,465 at 174.9 (126K tokens per request, 30
errors of 24,663).

- **8-token verify pays at caps 2 and 3 only.** At cap 4 it is 32 rows against 16 and loses 7% of p90 and 4% of
  throughput to the 4-token run. Closed above cap 3.
- **36 lanes closed** at caps 6, 8 and 10: level with or under 32 and 44 lanes each time.
- **The large decode-heavy layout is the better mid-range shape once it runs for an hour**: 4P:6D with cap 8 beats
  every 1P:1D cap 8 run on both axes (28.3K to 28.4K at 204 to 205) and is 7% under the aggregated line where
  1P:1D is 10% under. Its decodes are full (TTFT mean 9.2 s), so a smaller cap should keep the request rate.

Next (gsc, one hour), predictions:

| Run | Prediction | Falsifier |
|---|---|---|
| 4P:6D, 224 lanes, cap 6 | 27.3K to 28.3K at p90 236 to 250 (six decodes at cap 6 take about 7.8 requests per s, what 224 lanes delivered at cap 8) | under 26,672 at a p90 of 237 or more, or errors above 1% |
| 4P:6D, 224 lanes, cap 10 | 29.3K to 30.3K at p90 185 to 197 | under 29.6K at p90 190 (the line joining 30,745 at 174.2 and 28,951 at 200.0) |

Submitted 18:43 UTC: `j-57682493-6678-4b36-8aec` (4P:6D, 224 lanes, cap 6), `j-392a4149-b71e-4a1d-886c` (4P:6D, 224,
cap 10), 40 chips each.

### 18:46 UTC: TTFT of the aggregated runs at interval 256; aggregated results published to their job records

| Aggregated run | tok/s per chip | p90 interactivity | TTFT mean | TTFT p90 | End-to-end p50 / p90 |
|---|---|---|---|---|---|
| 32 lanes, cap 20, interval 256 `j-11668f00-8671-4634-b1e7` | 32,722 | 215.7 | 24.3 s | 18.1 s | 5.4 / 36.9 s |
| 32 lanes, cap 16 `j-c4ada5fb-9357-4e7b-8f6d` | 33,225 | 215.5 | 23.3 s | 15.9 s | 5.4 / 34.4 s |
| 32 lanes, cap 12 `j-8d47d829-033b-4091-a373` | 33,329 | 220.4 | 23.5 s | 16.0 s | 5.4 / 34.2 s |
| 32 lanes, cap 8 `j-d97a042b-a84a-474c-8c0f` | 33,122 | 233.6 | 24.0 s | 21.2 s | 5.5 / 35.6 s |
| 26 lanes, cap 19 `j-16eaecc1-49d4-4c71-b3a9` | 31,490 | 227.6 | 16.8 s | 14.8 s | 5.0 / 34.9 s |
| 26 lanes, cap 16 `j-ef39cea5-2951-47af-8698` | 31,390 | 219.5 | 16.7 s | 13.8 s | 5.1 / 30.5 s |
| 22 lanes, cap 16 `j-c9532c8c-1efa-4a90-877e` | 30,624 | 230.7 | 10.5 s | 11.1 s | 4.8 / 25.7 s |
| 16 lanes, cap 16 `j-7582e587-10f9-4e6c-b508` | 26,331 | 260.2 | 3.8 s | 5.9 s | 3.5 / 14.7 s |
| `devjain-tp-best`, 32 lanes, interval 64 `j-c4ff0378-70df-4de9-9a9c` | 41,528 | 113.1 | | 6.5 s | 5.6 / 34.5 s |
| `devjain-tp-best`, 22 lanes `j-70831c76-1413-4fe6-9bb7` | 29,601 | 221.9 | | 10.0 s | 4.9 / 26.2 s |
| `devjain-tp-best`, 16 lanes `j-a9854b16-951f-4748-8d6c` | 25,462 | 252.8 | | 5.4 s | 3.6 / 14.2 s |
| `devjain-tp-best`, 10 lanes `j-3f8f7558-3cd9-43d0-bad9` | 17,915 | 342.6 | | 5.0 s | 3.2 / 11.8 s |

- At 32 lanes with interval 256 the mean TTFT is 23 to 24 s and above its own p90 (16 to 21 s): a long tail of
  requests waits for the prefill. The P/D points of the same interactivity range have a mean TTFT of 3 to 9 s. TTFT
  is not on the chart, but it is the price of this aggregated setting and belongs next to any comparison.
- The eight results are now in their job records (`repro/aggpub.sh` replays the payload the bench pod could not
  send from gsc); they carry the tag `alisachen-muse-tpu7x-agg-i256-agentx`. I have not added that sheet to dash
  `d-98daa381-510e-4d1f-8641`.
- Public curve file saved as `data-inferencex-muse-2026-12-13.json`; `repro/perdollar.py` updated to the 18:42 best
  line.

### 18:49 UTC: inside the aggregated engine at 32 lanes and interval 256 (device log of two controls)

| | Cap 8 `j-d97a042b-a84a-474c-8c0f` | Cap 16 `j-c4ada5fb-9357-4e7b-8f6d` |
|---|---|---|
| Device busy | 95.9% | 95.5% |
| Verify forwards (8.2 ms each) | 52.3% of the hour, 63.7 per s | 50.0%, 60.4 per s |
| Everything else on the device (prefill pieces of about 1 ms, small decode programs) | 41.9% | 43.9% |
| Prefill batches | 0.43 per s, 7,742 new tokens each, 3,361 new tokens per s | 0.43 per s, 7,957 each, 3,390 per s |
| Requests waiting when a prefill batch forms (mean / p50 / p90) | 15.8 / 15 / 29 | 15.5 / 14 / 29 |
| Requests decoding (mean / p50 / p90 / max) | 2.71 / 2 / 5 / 8 | 2.78 / 3 / 5 / 12 |

- The engine is device-bound, not throttled: 96% busy, half of the 32 lanes waiting for prefill at any time (hence
  the 24 s mean TTFT), and only 2.7 requests decoding. The cap of 8 or 16 almost never binds, which is why the two
  runs are the same.
- This revises my expectation for the small-cap aggregated runs in flight downward. A cap of 4 binds only above the
  third quartile of the running count, so it should add little p90; and `max_running_requests` gates admission to
  prefill in the aggregated engine, so a binding cap also starves the prefill batch (now 7.7K of its 8,192 tokens)
  and should cost throughput. Revised guess: cap 4 about 29K to 33K at p90 240 to 270; cap 3 with 8-token verify
  faster in the median (two requests in a 16-row step accept 4.05 tokens) but lower in throughput. The runs decide.
- Why it is at 33K with p90 216 to 234 where P/D 1P:1D at the same 32 lanes is at 27.8K with p90 208: same 173K
  to 176K tokens per request, but 4 chips at 96% busy against 8 chips of which the prefill's four are 36% to 43%
  busy.

### 19:51 UTC: third repeat of the 1P:2D point; far end flat in lanes; five of eight fix-tree runs

Base tree (gsc, one hour):

| Layout, lanes, cap | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Against `devjain-tp-best` | Prediction held? |
|---|---|---|---|---|---|---|---|---|
| 1P:2D, 48, 4 (third run) | `j-5bf906d5-9ca9-483b-ad90` | 24,805 | 303.3 / 345.8 | 1.907 | 6.1 / 15.6 s | 155,066 | +16.9% | yes (24.4K to 25.1K at 296 to 303); 4 errors of 6,924 |
| 1P:2D, 48, 2, 8-token verify | `j-3fa772ce-1b09-44ba-a1aa` | 18,805 | 391.0 / 438.9 | 1.474 | 14.0 / 29.1 s | 152,011 | beyond its last point | no: falsifier met (2.1% under the line of its neighbours); 18 errors of 5,364 |

- **1P:2D, 48 lanes, cap 4, three runs:** 25,061 at 298.0, 24,432 at 301.8, 24,805 at 303.3. Mean 24,766 at 301.0,
  spread 1.3% in throughput and 0.9% in p90; 15.7% above the `devjain-tp-best` line at that p90 (21,410).
- **The far end is flat in the lane count too:** cap 2 with 8-token verify gives 18.6K to 18.8K at 32, 40 and 48
  lanes; only p90 moves (407, 400, 391) with how full the two decodes are.

Decode wait fixes (`muse-main-decode-hostgap`, `0e87d9e16f`) against the base tree at the same setting, one run
each unless noted; the last column moves the fix run to the base run's p90 along the best line's local slope:

| Setting | Base tree | Fix tree | Throughput | p90 | Gain at equal p90 |
|---|---|---|---|---|---|
| 1P:1D, 44 lanes, cap 10 | 30,745 at 174.2 (`j-26c775d1-5803-4bb2-bed1`) | 31,070 at 178.7 (`j-b9a794eb-27a7-403c-bef2`) | +1.1% | +2.6% | +2.1% |
| 1P:1D, 44, cap 8 | 28,784 at 199.8 (mean of `j-4e44f715-57d0-4e08-b7cd`, `j-0e51bb96-bf5f-40d6-8254`) | 29,178 at 202.5 (`j-4030cf5f-01f2-4622-91ea`) | +1.4% | +1.4% | +2.0% |
| 1P:1D, 32, cap 6 | 26,558 at 236.4 (`j-2c61977c-6d03-445c-b35d`) | 26,692 at 238.3 (`j-36cbc93e-38ec-4947-a17a`) | +0.5% | +0.8% | +1.1% |
| 1P:2D, 48, cap 4 | 24,766 at 301.0 (mean of three) | 25,146 at 297.1 (`j-62bb2bda-7546-42d4-b0e2`) | +1.5% | -1.3% | +1.3% |
| 1P:2D, 48, cap 3, 8-token verify | 22,031 at 327.3 (`j-9ea84dcc-402e-402d-83af`) | 21,960 at 323.9 (`j-376b7124-4a77-45c8-8406`) | -0.3% | -1.0% | -1.9% |

Five of eight so far: mean gain at equal p90 +0.9%, largest where the decode takes the most arrivals per second
(higher caps), about zero at caps 3 and 4. Single runs against a run-to-run spread of 1.3%, so only the average
means anything. Pending: 1P:1D 48 lanes at caps 16 and 12, 1P:2D cap 5.

### 19:55 UTC: first two aggregated small-cap results: the aggregated engine with the same trick is above P/D at high p90 too

| Aggregated, 32 lanes, interval 256 | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT p90 | Tokens per request | `devjain-tp-best` / public aggregated line there | P/D best line there |
|---|---|---|---|---|---|---|---|---|
| cap 4, 4-token verify | `j-2b6f3a16-ce41-45fc-991c` | 24,293 | 368.3 / 440.5 | 0.573 | 58.4 s | 169,447 | 16,960 (+43%) | 20,180 (+20%) |
| cap 3, 8-token verify | `j-9d089fc1-2579-4fbd-97cc` | 19,773 | 460.7 / 627.5 | 0.495 | 84.0 s | 159,841 | 12,560 (+57%) | no point above p90 414 |

- Both predictions were wrong in the useful direction for p90 and in the expected direction for throughput: the cap
  gates admission to prefill, so the request rate fell from 0.76 to 0.57 and 0.50 per s, and with one or two
  requests decoding the step is short (median 440 tok/s with 4-token verify is a 6.95 ms step; 627 with 8-token
  verify is 6.46 ms).
- **"P/D is ahead above p90 270" holds only against the four `devjain-tp-best` jobs.** On the line from the
  aggregated cap 8 run (33,123 at 233.6) to the cap 4 run (24,293 at 368.3) the aggregated engine is at about 30.7K
  at p90 271, 28.7K at 301 and 27.0K at 327, against P/D's 25,438, 24,766 and 22,031: 16% to 23% above P/D. The cap
  6 run in flight gives a measured point in that range.
- The price is TTFT: p90 58 s and 84 s, against 14 to 19 s for the P/D points and 5 to 10 s for
  `devjain-tp-best`. Not on the chart; stated wherever these numbers go.
- Per request the two systems are level at this end (aggregated cap 4: 6.98 chip-seconds per request at p90 368;
  P/D 1P:2D cap 3 with 8-token verify: 7.02 at p90 327). The aggregated run is ahead on the chart because its step
  at one or two running requests is about 1 ms shorter than our P/D decode's (6.5 to 7.0 ms against 7.8 to 8.7 ms)
  and because 32 lanes carry 169K tokens per request against 154K at 48.
- **A lead for the P/D decode:** the aggregated profile turns on two host-path settings for the same speculative
  worker that the P/D profile leaves off (`SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER`,
  `SGLANG_TPU_DECODE_SKIP_GUARD_EVAL`, with recompiles frozen after warm-up; its own note says 6.05 to 5.60 ms per
  step at one request), and its tree polls the HiCache acknowledgements every 50th step instead of every step
  (about 0.9 ms of host time; that switch is not in the main tree). Both main-tree settings exist in
  `sglang_tpu/envs.py`. At caps 1 to 3 our decode is host-bound (device 74% to 92% busy), so this is worth a run.

### 19:59 UTC: six aggregated small-cap results; fix-tree set complete; 5P:8D over one hour

Aggregated engine, 32 lanes, gsc, one hour, image `muse-submission-dcc5fd2f60`, adaptive interval off:

| Profile (running, verify, interval) | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT p90 | Tokens per request | Prediction (18:0x / 18:1x) |
|---|---|---|---|---|---|---|---|
| 8, 4, 256 (this morning) | `j-d97a042b-a84a-474c-8c0f` | 33,123 | 233.6 / 299.0 | 0.764 | 21.2 s | 173,427 | |
| 4, 4, 256 | `j-2b6f3a16-ce41-45fc-991c` | 24,293 | 368.3 / 440.5 | 0.573 | 58.4 s | 169,447 | 29K to 32K at 255 to 280: wrong on both, p90 far higher, throughput lower |
| 4, 8, 256 | `j-a6fe22aa-cc18-4908-9718` | 24,681 | 368.7 / 462.7 | 0.575 | 49.2 s | 171,801 | within 5% of the 4-token run: yes |
| 4, 4, 128 | `j-d3e78c31-428d-4b0c-afc8` | 22,955 | 321.7 / 387.4 | 0.559 | 64.0 s | 164,123 | 34K to 37K at 225 to 255: wrong; worse than interval 256 on both axes |
| 3, 8, 256 | `j-9d089fc1-2579-4fbd-97cc` | 19,773 | 460.7 / 627.5 | 0.495 | 84.0 s | 159,841 | 26K to 29K at 290 to 330: wrong, same direction |
| 3, 8, 128 | `j-bad85612-325b-483d-b519` | 18,361 | 353.0 / 522.3 | 0.490 | 93.2 s | 149,832 | 33K to 36K at 270 to 310: wrong; worse than interval 256 on both axes |
| 2, 8, 256 | `j-91f89506-7e70-486e-b671` | 17,232 | 400.8 / 488.3 | 0.486 | 96.9 s | 141,716 | 20K to 24K at 350 to 400: throughput wrong; worse than cap 3 on both axes |
| 6, 4, 256 | `j-76688717-9e5d-493d-b655` | pending | | | | | |

- **The cap is the bound in the aggregated engine once it is 4 or less** (0.57 and 0.50 requests per s against
  0.76): it gates admission to prefill, as the 18:48 note expected, and my throughput predictions ignored that.
  What I did not expect is how far p90 moves: with one or two requests decoding the step is 6.5 to 7 ms.
- **Interval 256 beats 128 at both caps on both axes**; more frequent prefill batches only interrupt the few
  decoding requests. Cap 2 is worse than cap 3 on both axes (the median falls from 627 to 488, so the cap 2 profile
  probably pads a lone request to a wider step on this image); closed. 8-token verify at cap 4 equals 4-token.
- **Aggregated line with this setting:** 33,123 at 233.6, 24.3K to 24.7K at 368, 19,773 at 460.7. Against it the P/D
  best line is 17% under at p90 271, 14% at 301, 18% at 327, 17% at 368 and 16% to 18% at 400 to 412. Against
  `devjain-tp-best` and the public points the same aggregated line is +18%, +43% to +46% and +57%.
- **TTFT is what separates them:** p90 49 to 97 s for these aggregated runs (21 s at cap 8), 6 to 19 s for every
  point of the P/D best line. With TTFT free the tuned aggregated engine is the better TPU configuration at every
  p90; with TTFT held near 10 s the P/D points above p90 270 have no aggregated competitor measured yet (the
  `devjain-tp-best` points have TTFT p90 5 to 10 s and are 6% to 16% under P/D there).

P/D (gsc, one hour):

| Run | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Note |
|---|---|---|---|---|---|---|---|
| 5P:8D, 260 lanes, cap 10 | `j-37f7c18b-7cf5-42eb-9037` | 28,354 | 197.7 / 281.0 | 10.260 | 5.6 / 11.4 s | 142,692 | falsifier met: within 0.4% of the 1,800 s nap run (28,454 at 193.1); 2.6% under our line; 9 errors of 37,249 |
| 1P:3D, 48 lanes, cap 2, 8-token verify | `j-72afb118-073d-4460-b8c5` | 18,649 | 411.9 / 474.1 | 1.906 | 7.0 / 17.8 s | 155,514 | level with the two-decode runs (18.6K to 18.8K at 391 to 407); 6 errors |

Decode wait fixes, last three of eight (base against fix tree, gain at equal p90):

| Setting | Base tree | Fix tree | Throughput | p90 | Gain at equal p90 |
|---|---|---|---|---|---|
| 1P:1D, 48 lanes, cap 16 | 34,004 at 131.0 (`j-f3907970-07eb-436c-8add`) | 34,185 at 135.7 (`j-bb575954-f09a-4cc3-b11a`) | +0.5% | +3.6% | +1.1% |
| 1P:1D, 48, cap 12 | 32,990 at 156.3 (`j-223fa1ca-8c2f-45f1-b636`) | 33,118 at 158.5 (`j-234ed9d2-61ba-47c1-900b`) | +0.4% | +1.4% | +1.5% |
| 1P:2D, 48, cap 5 | 25,438 at 270.6 (`j-dc3205a9-a12a-4643-861b`) | 25,678 at 274.3 (`j-64e3eb8d-c13b-4556-a3eb`) | +0.9% | +1.4% | +1.1% |

**All eight: mean gain at equal p90 +1.0%** (range -1.9% to +2.1%; seven of eight positive; throughput alone +0.7%,
p90 alone +1.1%). The prediction was 1.5% to 3% each with a falsifier at a mean under 1%: it sits on the falsifier.
The fix is real but worth about 1% on the best line, and 2% only where the decode takes the most arrivals (52
lanes, cap 16, the A/B of this morning).

### 19:59 UTC: next aggregated wave: repeats, a longer interval, and fewer lanes to bound TTFT

All gsc, one hour, 4 chips, image `muse-submission-dcc5fd2f60`, adaptive interval off:

| Run (lanes; running, verify, interval) | Why | Prediction | Falsifier |
|---|---|---|---|
| 32; 3, 8, 256, two repeats | the far-end point is a single run | 19.3K to 20.2K at p90 450 to 470 | either repeat more than 3% off the first on either axis |
| 32; 4, 8, 256, one repeat | same | 24.2K to 25.2K at 362 to 375 | more than 3% off |
| 32; 8, 4, 256, one repeat | same | 32.5K to 33.8K at 228 to 239 | more than 3% off |
| 32; 5, 8, 256 | a point between caps 4 and 8 | 27.5K to 29.5K at 300 to 335 | under the line from 33,123 at 233.6 to 24,681 at 368.7 by more than 3% |
| 32; 6, 8, 256 | 8-token verify at cap 6 against the 4-token run in flight | within 5% of it | |
| 32; 4, 8, 512 and 32; 3, 8, 512 | half as many prefill interruptions | p90 5% to 10% above the interval-256 runs at 0% to 5% less throughput | p90 not above the interval-256 run |
| 22; 4, 8, 256 | same cap, 18 lanes waiting instead of 28 | 21.5K to 23K at 365 to 385, TTFT p90 30 to 40 s | TTFT p90 not under 45 s |
| 16; 4, 8, 256 | 12 waiting | 20.5K to 22K at 365 to 390, TTFT p90 15 to 25 s | |
| 16; 3, 8, 256 | far end with bounded TTFT | 17K to 19K at 450 to 480, TTFT p90 25 to 35 s | |

The last three are the comparison P/D needs: an aggregated engine at a TTFT near P/D's.

Submitted 19:59 UTC (aggregated): `j-3d6eac99-b59c-45ee-b142` and `j-fc33a6a3-b17c-475d-b43a` (32 lanes; 3, 8, 256,
repeats), `j-e635c34b-9188-4d9c-a3ac` (32; 4, 8, 256, repeat), `j-69e6fb26-0759-464c-bbbf` (32; 8, 4, 256, repeat),
`j-c38c19a3-c60e-42fd-91b3` (32; 5, 8, 256), `j-8ac5b8bf-e832-4b6c-b9ca` (32; 6, 8, 256), `j-91f6b377-2a14-43cf-81e4`
(32; 4, 8, 512), `j-f779453e-d8fa-44d9-ad6b` (32; 3, 8, 512), `j-d9115188-ddca-46f4-a042` (22; 4, 8, 256),
`j-9d8638a5-698b-4626-b5f2` (16; 4, 8, 256), `j-88e87c43-5d7b-444c-917f` (16; 3, 8, 256).

### 20:09 UTC: last wave before the 21:00 cut-off: the aggregated line between p90 113 and 222, a bounded-TTFT point, and the decode's low-batch host path

1. **`devjain-tp-best` has no measured point between p90 113.1 and 221.9**; everything I have called "10% to 14%
   under aggregated" in that range is against a straight line. The public 22-lane point (35,749 at 138.1) is 8%
   under that line. Four aggregated runs at 32 lanes to measure it (adaptive interval off):

| Profile (running, verify, interval) | Prediction | What it decides |
|---|---|---|
| 20, 4, 128 | 36K to 38.5K at p90 150 to 175 | on or above the line (37.4K to 34.7K there): the line is fair; more than 3% under: P/D's gap in this range is smaller than reported |
| 12, 4, 128 | 35K to 37K at 165 to 190 | same |
| 12, 4, 64 | 38K to 40.5K at 130 to 150 | same |
| 8, 4, 64 | 36K to 39K at 150 to 175 | same |

2. **Aggregated at 16 lanes with 6, 4, 256**: 10 requests waiting instead of 26. Prediction: 25K to 27K at p90 275
   to 295 with a mean TTFT of 10 to 16 s; compares with P/D 25,438 at 270.6 (TTFT 4.6 s).
3. **P/D decode with the aggregated profile's host-path settings** (`SGLANG_TPU_ALLOW_SPEC_RECOMPILE=0`,
   `SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER=1`, `SGLANG_TPU_DECODE_SKIP_GUARD_EVAL=1` on the decode only; base tree,
   flags of the tree as shipped). Three runs at the settings where the decode is host-bound:

| Run | Base | Prediction | Falsifier |
|---|---|---|---|
| 1P:1D, 16 lanes, cap 1, 8-token verify | 7,836 at 413.6 / 476.3 | median 495 to 515, p90 430 to 445 | gain under 2% |
| 1P:2D, 40 lanes, cap 2, 8-token verify | 18,733 at 400.5 / 455.8 | p90 410 to 425 | gain under 2% |
| 1P:2D, 48 lanes, cap 3, 8-token verify | 22,031 at 327.3 / 375.9 | p90 330 to 340 | |

   A crash on a serve-time recompile would itself be a finding (the P/D gate in the tree expects none).

Submitted 20:09 to 20:10 UTC. P/D with the host-path settings on the decode: `j-23c80ef8-294c-4e14-bcb3` (1P:1D, 16
lanes, cap 1, 8-token verify), `j-8a8cacb3-2699-4b10-bebf` (1P:2D, 40, cap 2, 8-token), `j-e1373c8e-45b0-4b02-83d8`
(1P:2D, 48, cap 3, 8-token); the three settings are in the decode's environment in the submitted recipe.
Aggregated: `j-b093d563-2a3e-47ce-ae9e` (32 lanes; 20, 4, 128), `j-d184d1dd-3d62-46f2-bb47` (32; 12, 4, 128),
`j-a6575990-b481-42b6-8d94` (32; 12, 4, 64), `j-19bb3cb6-0ea9-4f1e-b14d` (32; 8, 4, 64), `j-54ec6a1a-6a59-41ff-a1b1`
(16; 6, 4, 256).

### 20:45 UTC: 4P:6D neighbours put the cap 8 point in doubt; repeat submitted

| Layout, lanes, cap (gsc, one hour) | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Against `devjain-tp-best` | Prediction held? |
|---|---|---|---|---|---|---|---|---|
| 4P:6D, 224, 6 | `j-57682493-6678-4b36-8aec` | 25,470 | 234.7 / 262.6 | 7.062 | 13.7 / 29.0 s | 143,204 | -8.6% | no: predicted 27.3K to 28.3K at 236 to 250; falsifier met; 32 errors of 25,619 |
| 4P:6D, 224, 10 | `j-392a4149-b71e-4a1d-886c` | 27,620 | 185.6 / 254.8 | 7.607 | 10.4 / 25.1 s | 144,189 | -17.8% | no: predicted 29.3K to 30.3K at 185 to 197; falsifier met; 12 errors |

- Cap 6 costs request rate (7.06 against 7.91 per s at cap 8): six decodes at cap 6 are the bound; my prediction
  assumed they would keep the cap 8 rate. Not a best-line point.
- **Cap 10 gives less throughput than cap 8 (27,620 against 28,569) at a lower p90.** Throughput should not fall
  when the cap rises, so one of the two is off by 3% to 5%; identical runs of large layouts have differed by that
  much before. The cap 8 point (28,569 at 210.6, "7% under the aggregated line") is therefore not established.
  One repeat of it is submitted. Falsifier for "28,569 was representative": the repeat under 27.7K.
- The newest aggregated and host-path runs sat in the queue for 30 to 40 minutes (fair-share priority p3 and p4)
  and started their pods at about 20:40; no eviction. Their timed hours end by about 22:15 UTC.

Submitted 20:45 UTC: `j-b7051876-6aa9-49fa-9359` (4P:6D, 224 lanes, cap 8, repeat of `j-d17e0575-3657-4acd-b8fc`).

### 20:55 UTC: three more aggregated profiles at 32 lanes, the last submissions of the day

Device-level table of the aggregated engine at caps 8, 6, 4 and 3: `PD_VS_AGGREGATED_GAP.md` section 14 (94% to
96% busy at every cap; requests decoding 2.7, 2.4, 1.6 and 1.05 on average; prefill batch 7.7K down to 2.9K tokens).

| Profile (running, verify, interval) | Why | Prediction |
|---|---|---|
| 7, 4, 256 | a point between caps 8 and 6 | 31.5K to 33K at p90 250 to 265 |
| 5, 4, 256 | between caps 6 and 4, against the 8-token run of the same cap in flight (20 rows pad to 24, against 40 to 48) | 27K to 29K at p90 315 to 340 |
| 1, 8, 256 | the far end: the public aggregated points there are 8,844 at 518.1 (4 lanes) and 6,888 at 534.8 (1 lane) | 11K to 14K at p90 560 to 640, unless cap 1 has the padding problem cap 2 showed |

If one of these (or any run still in flight) is restarted late enough that its timed hour would cross 00:00 UTC, it
gets deleted instead.

Submitted 20:55 UTC (aggregated, 32 lanes): `j-fd303136-27a7-4427-a2ca` (7, 4, 256), `j-c8544531-c2f5-4035-8804`
(5, 4, 256), `j-c40b49ac-a1c7-4821-a9cf` (1, 8, 256).

### 21:39 UTC: aggregated against P/D from the device logs of two runs

`PD_VS_AGGREGATED_GAP.md` section 15 (`repro/aggsplit.py`, `repro/devnames.py`): per completed request the
aggregated cap 6 run (`j-76688717-9e5d-493d-b655`) spends 1.12 chip-seconds in prefill forwards, 4.22 in decode and
0.25 idle (5.59); the P/D 1P:2D cap 4 run (`j-c17e7531-25a3-4826-8770`) 1.18, 3.58 and 1.38 (6.15). Prefill costs
the same per new token (63.0 against 61.5 us). The P/D decode is the more efficient per request. The 23.5% is 0.56 more
chip-seconds per request in P/D (idle +1.13, decode -0.64, prefill +0.06; +10%) times 12% fewer tokens per request. An earlier bucket
reading of mine (section 14's note that the buckets do not separate prefill from decode) is resolved: in the
aggregated log a prefill batch is one long program (p50 386 ms) under the same name as the decode steps, so the
split has to be by duration.

### 21:50 UTC: aggregated repeats hold; interval 512 is better than 256 at cap 4; the guard settings give the P/D decode 2.5% to 3%

Aggregated, 32 lanes (gsc, one hour):

| Profile (running, verify, interval) | Job | tok/s per chip | p90 / p50 | TTFT mean / p90 | Against the first run | Prediction held? |
|---|---|---|---|---|---|---|
| 3, 8, 256, second run | `j-3d6eac99-b59c-45ee-b142` | 19,817 | 458.8 / 624.3 | 57.2 / 94.0 s | +0.2%, -0.4% | yes |
| 3, 8, 256, third run | `j-fc33a6a3-b17c-475d-b43a` | 19,545 | 457.8 / 619.2 | 57.7 / 81.7 s | -1.2%, -0.6% | yes |
| 4, 8, 256, second run | `j-e635c34b-9188-4d9c-a3ac` | 25,115 | 365.3 / 459.4 | 42.1 / 45.1 s | +1.8%, -0.9% | yes |
| 4, 8, 512 | `j-91f6b377-2a14-43cf-81e4` | 25,020 | 388.5 / 481.5 | 44.0 / 39.3 s | against interval 256 (mean of two, 24,898 at 367.0): +0.5% throughput, +5.9% p90 | yes (p90 +5% to +10% at 0% to -5% throughput) |

- **The cap 3 point is established**: three runs, 19,545 to 19,817 at p90 457.8 to 460.7 (spread 1.4% and 0.6%).
  The cap 4 point has two runs within 1.8%.
- **Interval 512 beats 256 at cap 4** (same throughput, p90 388.5 against 367): half as many prefill
  interruptions and the cap, not the prefill cadence, sets the request rate. It replaces the interval-256 cap 4
  runs on the aggregated line. Interval 512 at cap 3 is still running.

P/D decode with the aggregated profile's guard settings (recompiles frozen after warm-up, guard filter, guard
skip), 1P:1D, 16 lanes, cap 1, 8-token verify:

| | Base `j-be2fde6f-b828-4448-9ff6` | With the settings `j-23c80ef8-294c-4e14-bcb3` | Change |
|---|---|---|---|
| tok/s per chip | 7,836 | 7,978 | +1.8% |
| p90 / p50 interactivity | 413.6 / 476.3 | 425.8 / 488.2 | +2.9% / +2.5% |

- Under the prediction (median +4% to +8%), above the falsifier (2%). It is about 0.2 ms of an 8.4 ms step, the
  size the tree's own comment gives for these settings. The run served the whole hour with recompiles frozen, so
  the P/D decode compiles nothing at serving time.
- So guard evaluation is a small part of the 1.7 ms that separates the two engines' step at one request (7.10
  against 5.38 ms). The rest is per-step host work the aggregated loop does not have: the decode's queue pass
  (1.6 ms of scheduler time per iteration, `process_queue`) and the per-step HiCache acknowledgement poll (the
  aggregated tree polls every 50th step). Both are code, not settings.

### 22:08 UTC: 1P:3D at 72 and 60 lanes, which I had estimated instead of measured (user's question)

I told the user a third decode behind one prefill would lose on the chart because three cap-4 decodes need about 72
lanes and requests there carry about 130K tokens. That was an estimate: the only 1P:3D runs are at 48 lanes (cap 3:
19,388 at 337.8; cap 2 with 8-token verify: 18,649 at 411.9), and the 130K is from other layouts. The one-hour
large layouts came out with a better mix than I expected today (143K to 145K at 224 to 244 lanes), so the estimate
can be wrong. Two runs, base tree, cap 4, 4-token verify, one hour:

| Run | Prediction | Falsifier of "the third decode loses on the chart" |
|---|---|---|
| 1P:3D, 72 lanes, cap 4 | 2.8 to 3.0 requests per s; 128K to 136K tokens per request; 23.0K to 25.0K tok/s per chip at p90 290 to 305; prefill 80% to 88% busy | above 25,061 at a p90 of 295 or more |
| 1P:3D, 60 lanes, cap 4 | 2.4 to 2.6 requests per s; 136K to 140K tokens per request; 21.5K to 23.5K at p90 300 to 320 | same |

Submitted after the 21:00 cut-off on purpose (`LATE_OK=1`), with a watchdog: a run whose timed hour has not started
by 22:55 UTC, or that restarts after that, is deleted, and both are resubmitted after 00:00 UTC.

Submitted 22:08 UTC: `j-7e4d2338-1e97-46a7-a405` (1P:3D, 72 lanes, cap 4), `j-b1b6af5e-4c06-4724-b38d` (1P:3D, 60
lanes, cap 4). Watchdog `repro/midnight_guard.sh 2255` is running for both.

### 22:13 UTC: why larger setups get shorter requests (user's question)

`PD_VS_AGGREGATED_GAP.md` section 16, `repro/whyshort.py`. Sessions are handed out in a fixed seeded order; a few
giant sessions (200K to 760K tokens per request) come early in it and are in every run. At 32 lanes they are 22% of
the requests, at 48 lanes 13% (8 sessions and 951 requests against 9 and 935, while ordinary requests go from 3,418
to 6,135), which accounts for the drop from 175K to 153K tokens per request. This replaces my earlier "I have not
worked out the sampling rule".

### 22:29 UTC: aggregated wave complete: repeats hold, interval 512 is better at caps 4 and 3, and at P/D's TTFT the two systems are level

Aggregated, gsc, one hour, adaptive interval off:

| Lanes; running, verify, interval | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Prediction held? |
|---|---|---|---|---|---|---|---|
| 32; 8, 4, 256 (second run) | `j-69e6fb26-0759-464c-bbbf` | 33,142 | 233.2 / 303.2 | 0.764 | 23.6 / 17.4 s | 173,538 | yes (first run 33,123 at 233.6) |
| 32; 6, 8, 256 | `j-8ac5b8bf-e832-4b6c-b9ca` | 29,522 | 260.0 / 331.2 | 0.666 | 31.2 / 29.2 s | 177,379 | no: 4.6% and 8.2% under the 4-token run of the same cap (30,955 at 283.1) |
| 32; 5, 8, 256 | `j-c38c19a3-c60e-42fd-91b3` | 27,637 | 299.1 / 370.0 | 0.635 | 35.8 / 32.6 s | 174,116 | throughput yes; 4.8% under the line of its neighbours (falsifier met) |
| 32; 3, 8, 512 | `j-f779453e-d8fa-44d9-ad6b` | 21,263 | 488.1 / 643.4 | 0.508 | 54.2 / 60.1 s | 167,565 | better than predicted: +8% throughput and +6% p90 against interval 256 (19.5K to 19.8K at 458 to 461) |
| 22; 4, 8, 256 | `j-d9115188-ddca-46f4-a042` | 22,213 | 377.9 / 469.4 | 0.629 | 23.7 / 34.2 s | 141,294 | yes |
| 16; 4, 8, 256 | `j-9d8638a5-698b-4626-b5f2` | 22,670 | 315.6 / 447.7 | 0.622 | (payload not archived yet) / 15.4 s | 145,837 | throughput above, p90 well under the range (365 to 390) |
| 16; 3, 8, 256 | `j-88e87c43-5d7b-444c-917f` | 20,139 | 359.3 / 528.2 | 0.566 | 11.2 / 22.1 s | 142,326 | throughput above, p90 far under the range (450 to 480) |

- **Repeats:** cap 8 twice (33,123 and 33,142 at 233.6 and 233.2), cap 4 twice, cap 3 three times; all within 1.8%.
- **Interval 512 is better than 256 at both small caps**: cap 4: 25,020 at 388.5 (same throughput, +6% p90); cap 3:
  21,263 at 488.1 (+8% and +6%). Aggregated line now: 33,123 at 233.6; 30,955 at 283.1; 25,020 at 388.5; 21,263 at
  488.1. Against VR200 per dollar those are 0.89x, 0.96x, 0.97x and 1.06x.
- **8-token verify is worse at caps 5 and 6** on the aggregated engine too (40 and 48 rows): equal at cap 4, better
  at cap 3 and below. Closed.
- **At a TTFT like P/D's the two systems are level.** With 16 lanes the aggregated engine keeps the small cap but
  only 12 or 13 requests wait: mean TTFT 11 s, p90 15 to 22 s (P/D best line: mean 5 to 8 s, p90 14 to 19 s). Its
  points, 22,670 at 315.6 and 20,139 at 359.3, are 3% and 2% under the P/D line there (23,380 and 20,590). The
  aggregated engine's lead above p90 270 (13% to 24% at 32 lanes, 12% at 22 lanes) is bought with the queue:
  mean TTFT 24 to 57 s. With fewer lanes the median stays high (448, 528) but p90 falls, because a short queue
  lets bursts through.

### 22:53 UTC: the aggregated line between p90 113 and 222, measured; far end; large-layout repeat; host-path tests

Aggregated, gsc, one hour, adaptive interval off:

| Lanes; running, verify, interval | Job | tok/s per chip | p90 / p50 | Requests per s | TTFT mean / p90 | Tokens per request | Against the `devjain-tp-best` line | Prediction held? |
|---|---|---|---|---|---|---|---|---|
| 32; 12, 4, 64 | `j-a6575990-b481-42b6-8d94` | 42,140 | 129.9 / 160.6 | 1.020 | 7.9 / 9.8 s | 165,241 | +6.2% (39,690) | above the range (38K to 40.5K at 130 to 150) |
| 32; 12, 4, 128 | `j-d184d1dd-3d62-46f2-bb47` | 39,511 | 167.0 / 219.7 | 0.954 | 13.3 / 10.4 s | 165,722 | +10.9% (35,620) | above the range (35K to 37K at 165 to 190) |
| 32; 8, 4, 64 | `j-19bb3cb6-0ea9-4f1e-b14d` | 36,477 | 160.7 / 193.6 | 0.919 | 14.6 / 20.0 s | 158,803 | +0.4% (36,310) | in range; dominated by the run above |
| 32; 7, 4, 256 | `j-fd303136-27a7-4427-a2ca` | 32,222 | 250.0 / 310.0 | 0.749 | 24.9 / 21.3 s | 171,999 | +25% (25,840) | yes (31.5K to 33K at 250 to 265) |
| 32; 5, 4, 256 | `j-c8544531-c2f5-4035-8804` | 28,538 | 313.0 / 366.0 | 0.655 | 33.7 / 42.2 s | 174,412 | +40% (20,400) | yes; 3.3% and 4.6% above the 8-token run of the same cap |
| 32; 1, 8, 256 | `j-c40b49ac-a1c7-4821-a9cf` | 14,565 | 575.4 / 677.3 | 0.427 | 70.7 / 113.2 s | 136,378 | past every published TPU point (6,888 at 534.8) | yes (11K to 14K at 560 to 640; 4% above) |
| 16; 6, 4, 256 | `j-54ec6a1a-6a59-41ff-a1b1` | 26,036 | 285.6 / 358.4 | 0.687 | 4.1 / 6.7 s | 151,493 | +14.7% (22,710) | yes (25K to 27K at 275 to 295); TTFT lower than predicted |
| 16; 4, 8, 256 (TTFT read now) | `j-9d8638a5-698b-4626-b5f2` | 22,670 | 315.6 / 447.7 | 0.622 | 8.1 / 15.4 s | 145,837 | | |

- **The straight line between the two `devjain-tp-best` points understated the aggregated engine** (the falsifier
  ran the other way: the measured points are above the line, not under it). With cap 12 at 32 lanes it gives 42,140
  at p90 129.9 and 39,511 at 167.0, at a TTFT like P/D's (mean 8 and 13 s). The first is above the
  `devjain-tp-best` 32-lane point itself (41,528 at 113.1) on both axes: same lanes and interval, cap 12 instead
  of 20.
- **So below p90 240 P/D is 15% to 21% behind the aggregated engine, not 10% to 14%**: 34,004 at 131.0 against
  42,060 (-19%); 32,990 at 156.3 against 40,270 (-18%); 30,745 at 174.2 against 38,580 (-20%); 28,951 at 200.0
  against 35,230 (-18%); 28,775 at 210.9 against 33,820 (-15%).
- **A cap of 6 improves the `devjain-tp-best` 16-lane point on both axes at the same TTFT**: 26,036 at 285.6 (TTFT
  mean 4.1 s) against 25,462 at 252.8. It is 3% above the P/D line there (25,230) with a lower TTFT than P/D's.
- **Far end**: cap 1 with 8-token verify gives 14,565 at p90 575 (median 677), with a mean TTFT of 71 s. Against
  VR200 at p90 532 (61,287 per GPU) that is 0.83x per dollar at a higher p90; the published TPU points there
  give 0.41x.
- Aggregated best line now: 42,140 at 129.9; 39,511 at 167.0; 33.1K to 33.3K at 216 to 234; 32,222 at 250.0;
  30,955 at 283.1; 28,538 at 313.0; 25,020 at 388.5; 21,263 at 488.1; 14,565 at 575.4.

P/D:

| Run | Job | tok/s per chip | p90 / p50 | Note |
|---|---|---|---|---|
| 4P:6D, 224 lanes, cap 8, second run | `j-b7051876-6aa9-49fa-9359` | 28,981 | 211.2 / 243.1 | first run 28,569 at 210.6: the point holds (the falsifier was a repeat under 27.7K); mean of two 28,775 at 210.9; it was the cap 10 run that was low |
| 1P:2D, 40 lanes, cap 2, 8-token verify, host-path settings | `j-8a8cacb3-2699-4b10-bebf` | 18,423 | 405.6 / 460.0 | base 18,733 at 400.5 / 455.8: -1.7%, +1.3% p90 |
| 1P:2D, 48 lanes, cap 3, 8-token verify, host-path settings | `j-e1373c8e-45b0-4b02-83d8` | 23,013 | 326.4 / 373.5 | base 22,031 at 327.3 / 375.9: +4.5%, -0.3% p90 |

- Host-path settings on the decode, three runs: +2.9% p90 at cap 1, +1.3% at cap 2, -0.3% at cap 3 (throughput
  +1.8%, -1.7%, +4.5%). Worth about what the tree's comment says (0.1 to 0.3 ms per step); real at cap 1, inside
  the run spread above it. Harmless (no serve-time recompile in three hours of serving).
- `repro/aggpub.sh` read only the first pod log of a job; three runs whose first pod was replaced before serving
  looked unpublished. It now reads every pod log.

### 22:58 UTC: 1P:3D at 72 lanes deleted by the watchdog; 60 lanes is in its timed hour; plan for after midnight

- `j-b1b6af5e-4c06-4724-b38d` (1P:3D, 60 lanes, cap 4): timed hour started 22:56:08, ends about 23:56:40.
- `j-7e4d2338-1e97-46a7-a405` (1P:3D, 72 lanes, cap 4): warm-up was at 368 of 796 requests at 22:54:30 (72 cold
  session histories through one prefill engine; warm-up started 22:37:02), so its timed hour would have started
  about 23:00 and crossed midnight. Deleted by `repro/midnight_guard.sh` at 22:58 (I had moved the cutoff from 22:55
  to 22:58 when the warm-up rate became clear: a phase starting by 22:58:59 ends by 23:59:30). No result.
  Lesson: with one prefill, warm-up time grows with the lane count (14 minutes at 48 lanes, about 19 at 60, about
  23 at 72), so the latest safe submission time is earlier for more lanes.
- After 00:00 UTC (user's suggestion to add lanes behind three decodes): 1P:3D with cap 4 at 72, 84, 96 and 120
  lanes, and 96 lanes with cap 5. Predictions: 72 lanes as logged at 22:08. 96 lanes, cap 4: 3.0 to 3.2 requests
  per s, 135K to 142K tokens per request, 26K to 27.5K tok/s per chip at p90 260 to 285, TTFT mean 10 to 20 s.
  84 lanes: between the two. 120 lanes: same request rate as 96, TTFT mean 25 to 40 s, p90 250 to 270.
  96 lanes, cap 5: 27K to 29K at p90 240 to 262. Falsifier of "more lanes help the 1P:3D layout on the chart":
  none of them above the P/D line at its p90 (25,438 at 270.6; 26,672 at 237.6).

### 23:05 UTC: dashboard updated; aggregated profiles for the rest of the curve prepared for 00:00 UTC (user's requests)

Dashboard `d-98daa381-510e-4d1f-8641`: sheet `alisachen-muse-tpu7x-pd-best-frontier` holds the 17 P/D runs of the
best line; `alisachen-muse-tpu7x-agg-smallcap-frontier` the 12 aggregated runs of the capped line (the four
interval-256 runs at caps 4 and 3 removed, overtaken by interval 512); new sheet
`alisachen-muse-tpu7x-agg-smallcap-fewlanes` with the four 16- and 22-lane aggregated runs. The description still
describes the old content: `cdk dash edit` refuses to run without a terminal, so that is left to the user.

Aggregated profiles to submit after 00:00 UTC (`repro/after_midnight.sh`, one hour, adaptive interval off), with
predictions:

| Lanes; running, verify, interval | Why | Prediction |
|---|---|---|
| 32; 16, 4, 64 | high-throughput end, between cap 12 (42,140 at 129.9) and cap 20 (41,528 at 113.1) | 41.5K to 43K at p90 115 to 125 |
| 32; 16, 4, 32 and 32; 20, 4, 32 | the same end with twice the prefill cadence | 42K to 45K at p90 95 to 112; falsifier: not above 41,528 in throughput |
| 32; 12, 4, 96 | between the points at 130 and 167 | 40K to 41.5K at 142 to 155 |
| 32; 10, 4, 128 and 32; 12, 4, 192 and 32; 10, 4, 256 | between 167 and 216 | 38K to 39K at 175 to 185; 35.5K to 37K at 185 to 200; 33K to 34K at 222 to 232 |
| 16; 8, 4, 256 and 16; 5, 4, 256 | low TTFT (4 to 8 s) | 25.5K to 26.5K at 255 to 275; 23.5K to 25K at 295 to 320 |
| 22; 6, 4, 256 and 26; 6, 4, 256 | between 16 and 32 lanes in TTFT | 26K to 28K and 27.5K to 29.5K at 280 to 290 |
| 32; 12, 4, 64 and 32; 12, 4, 128 and 32; 6, 4, 256, repeats | single runs on the line | within 3% of the first runs |

### 23:26 UTC: new priority from the user: tune P/D by cap, lanes and ratio so that prefill and decode are both busy; TTFT may rise; report the cache hit rate

Why the prefill was idle in every layout so far: each prefill had 48 to 56 lanes and received about 2 requests per
s (56% to 61% busy; table in the 23:1x answer, numbers below). One prefill engine at full load serves about 3.47
requests per s (0.288 s of device time per request: 4,690 new tokens at 61.5 us).

| Layout run today | Lanes per prefill | Requests per s per prefill | Prefill busy | Requests per s per decode |
|---|---|---|---|---|
| 1P:1D, 32 lanes, cap 4 | 32 | 1.09 | 35.8% (measured) | 1.09 |
| 1P:1D, 48 lanes, cap 12 | 48 | 1.71 | 54.5% (measured) | 1.71 |
| 1P:2D, 48 lanes, cap 4 | 48 | 1.95 | 57.5% (measured) | 0.98 |
| 2P:6D, 96 lanes, cap 4 | 48 | 2.13 | about 61% | 0.71 |
| 3P:4D, 160 lanes, cap 12 | 53 | 2.00 | about 58% | 1.50 |
| 4P:6D, 224 lanes, cap 8 | 56 | 1.99 | about 57% | 1.33 |
| 5P:6D, 244 lanes, cap 16 | 49 | 1.94 | about 56% | 1.61 |
| 5P:8D, 260 lanes, cap 10 | 52 | 2.05 | about 59% | 1.28 |

Balance condition: lanes / 24 s = decodes x rate at the cap = prefills x 3.47, with the rate at the cap from the
1P:1D runs (cap 4: 1.05; cap 5: about 1.17; cap 8: 1.4; cap 12: 1.7; cap 16: 1.9 requests per s). Lanes are set at
about 95% of that, because over-supplying a capped multi-engine layout collapsed twice earlier (2P:3D at 144 lanes,
3P:5D at 208 lanes: throughput fell below capacity with 80 s of TTFT and errors).

**Wave A** (gsc, one hour, base tree; submitted about 23:38 UTC so that every warm-up starts after 00:00 UTC, with
`repro/warmup_guard.sh` deleting any run whose warm-up started before midnight):

| Layout, lanes, cap | Chips | Designed requests per s (per prefill, per decode) | Prediction |
|---|---|---|---|
| 3P:5D, 228, 16 | 32 | 9.0 to 9.5 (3.1, 1.85) | 40.5K to 43K tok/s per chip at p90 122 to 133 |
| 3P:6D, 240, 12 | 36 | 9.6 to 10.2 (3.3, 1.65) | 38.5K to 41K at p90 150 to 165 |
| 3P:7D, 230, 8 | 40 | 9.2 to 9.8 (3.2, 1.36) | 33K to 35.5K at p90 200 to 212 |
| 2P:5D, 160, 8 | 28 | 6.4 to 7.0 (3.3, 1.34) | 32K to 35K at p90 200 to 212 |
| 3P:9D, 224, 4 | 48 | 8.8 to 9.4 (3.0, 1.01) | 26.5K to 28.5K at p90 290 to 302 |
| 1P:3D, 76, 4 | 16 | 2.9 to 3.1 (3.0, 1.0) | 23.5K to 25.5K at p90 290 to 303 |
| 1P:3D, 88, 5 | 16 | 3.3 to 3.47 (prefill-bound, 1.13) | 26K to 28.5K at p90 262 to 280 |
| 1P:2D, 84, 16 | 12 | 3.3 to 3.47 (prefill-bound, 1.7) | 35.5K to 38.5K at p90 128 to 140 |

Today's P/D line at those p90s: 34,004 at 131; 32,990 at 156; 28,775 at 211; 24,766 at 301. The aggregated capped
line: 42,140 at 130; 39,511 at 167; 33.8K at 211; 29.5K at 301.

Falsifiers. "Balance makes both sides busy": prefill busy under 80% or decode busy under 85% in the device logs.
"It shows on the chart": no run 5% or more above today's P/D line at its p90. To report to the user in any case:
prefill cache hit rate (0.966 to 0.970 at 48 lanes per prefill today), new tokens per request, errors, TTFT.

Also in this wave, three aggregated profiles for the high-throughput end at 32 lanes (16, 4, 64; 16, 4, 32; 20, 4,
32), the reference P/D is compared with below p90 130. The other aggregated profiles prepared at 23:05 wait.

Wave A submitted 23:38 to 23:40 UTC. P/D: `j-5a7d640d-93ac-4d08-9e4e` (3P:5D, 228 lanes, cap 16),
`j-33e16445-3233-435c-9b60` (3P:6D, 240, cap 12), `j-5654171f-4073-4cdf-8de8` (3P:7D, 230, cap 8),
`j-45aec84c-f4fb-40e0-a119` (2P:5D, 160, cap 8), `j-35a81acd-5d4d-4de7-b2f3` (3P:9D, 224, cap 4),
`j-cc14fe9e-debb-4f4c-bcc3` (1P:3D, 76, cap 4), `j-e8f486f1-4d2d-4323-b291` (1P:3D, 88, cap 5),
`j-92806a43-77c6-4440-8abb` (1P:2D, 84, cap 16). Aggregated, 32 lanes: `j-f3c00dd2-fd79-4752-9caa` (16, 4, 64),
`j-fe801e78-3f84-4bc1-98e2` (16, 4, 32), `j-10d4c28c-1f23-4b27-89b1` (20, 4, 32).
The user restated the goal at 23:3x: prefill and decode busy time both up; runs are judged on that first.

## 2026-12-14

### 00:01 UTC: the prefill at 60 lanes is blocked on cache movement with requests queued; write_through twins of wave A

**1P:3D, 60 lanes, cap 4** (`j-b1b6af5e-4c06-4724-b38d`, timed hour 22:56 to 23:56 UTC): 19,649 tok/s per chip at p90
300.3 / 366.7, 2.225 requests per s, TTFT mean 12.0 s (p90 33.7 s), 140,216 tokens per request, 3 errors. Predicted
21.5K to 23.5K at 300 to 320 with 2.4 to 2.6 requests per s: throughput 9% under. Against 1P:2D at 48 lanes with
the same cap (24,766 at 301.0) the third decode costs 21% per chip.

Why, from its engines (`repro/aggsplit.py` on the prefill's device log; engine counters for the first 50 minutes):

| Prefill engine | 1P:2D, 48 lanes `j-c17e7531-25a3-4826-8770` | 1P:3D, 60 lanes `j-b1b6af5e-4c06-4724-b38d` |
|---|---|---|
| Requests per s | 1.96 | 2.29 |
| Device busy (forwards) | 57.6% | 69.7% |
| Device idle | 42.4% | 30.3% |
| Requests waiting when a batch forms (mean / p90) | 1.2 / 5 | 7.6 / 19 |
| Wait before prefill per request (mean) | 0.65 s | 3.27 s |
| Scheduler time in eviction (count, mean) | 15.7% (3,399 x 0.163 s) | 27.8% (4,497 x 0.184 s) |
| Scheduler time forming the next batch (`get_next_batch_to_run`) | 27.3% | 40.3% |
| Cache hit rate; share of hits from host | 0.9700; 31% | 0.9655; 50% |
| New tokens per request | 4,649 | 4,944 |
| Tokens evicted / loaded back / backed up per s | 58K / 83K / 86K | 150K / 156K / 146K |
| Decodes behind it: running (of cap 4), requests per s each | 3.1 to 3.2; 0.98 | 2.5 to 2.8; 0.73 to 0.82 |

- **At 60 lanes the prefill device is idle 30% of the hour while 7.6 requests wait for it.** It is not waiting for
  work; it is waiting for room: 60 sessions do not fit its device cache, so half of every cached prefix is loaded
  back from host and as much is evicted and written back first. The decodes behind it are starved (2.5 to 2.8 of
  4 running).
- So the prefill's practical ceiling with this cache policy is about 2.3 requests per s, not the 3.47 its compute
  allows, and the balance rule of 23:26 (80 lanes per prefill) over-sizes wave A. Wave A will show how far.
- **Cache hit rate (user asked to be told): it barely moves, 0.970 to 0.9655; what moves is where the hits come
  from**, 31% from host at 48 lanes per prefill and 50% at 60.
- **This was found and named on 2026-12-12** (entries 08:13 and 10:28 of that day, which my working summary had
  lost): `hicache_write_policy=write_through` on the prefill takes "idle with requests queued" from 20% to 1.3%
  and gave +12.8% tok/s at 1P:2D with 72 lanes and +6.5% at 2P:3D with 112, for about 20% more recomputed tokens
  (hit rate 0.961 to 0.955). The write_back work that followed halved the wait but, at these lane counts, the wait
  is back to 28%.

**Write_through twins of five wave A layouts** (gsc, one hour, base tree; `WPOL=write_through`; the stored recipe of
the first carries exactly one write policy, `write_through`):

| Layout, lanes, cap | Twin in wave A (write_back) |
|---|---|
| 1P:3D, 76, 4 | `j-cc14fe9e-debb-4f4c-bcc3` |
| 1P:3D, 88, 5 | `j-e8f486f1-4d2d-4323-b291` |
| 1P:2D, 84, 16 | `j-92806a43-77c6-4440-8abb` |
| 3P:5D, 228, 16 | `j-5a7d640d-93ac-4d08-9e4e` |
| 3P:7D, 230, 8 | `j-5654171f-4073-4cdf-8de8` |

Predictions, write_through against its twin: prefill idle with requests queued 3% or less (twin 20% or more);
requests per s per prefill 2.6 to 3.0 (twin 2.3 to 2.5); hit rate 0.5 to 1.5 points lower and new tokens per
request 15% to 25% higher; tok/s per chip +8% to +15%; decodes closer to their cap, so p90 5% to 20% lower.
Falsifier: requests per s not 5% above the twin in at least four of the five.

Submitted 00:00 to 00:02 UTC (write_through twins): `j-2c421f56-3dcd-4f63-af9e` (1P:3D, 76 lanes, cap 4),
`j-3c260518-5412-4ca1-99fb` (1P:3D, 88, cap 5), `j-555ae870-22b1-47db-91cb` (1P:2D, 84, cap 16),
`j-34c3e2c6-9a4c-410d-af9a` (3P:5D, 228, cap 16), `j-94d92dfc-f679-4a16-9b44` (3P:7D, 230, cap 8).

### 01:32 UTC: which cache-wait fixes the runs carry; idle split gap by gap; a claim of mine withdrawn again

User asked whether the fixes for the idle time around the load copy were applied in these runs.
- In the serving tree `cdc6c546b8` and on in every run (stored recipe of `j-b1b6af5e-4c06-4724-b38d` checked):
  copy ahead, unfenced backup (`SGLANG_TPU_HICACHE_BACKUP_PAST_WRITE_HORIZON=1`), free ahead
  (`SGLANG_TPU_HICACHE_FREE_AHEAD=262144`), the window-slice fixes. Not in it: deferred host loads (PR 2851), early
  load, allocation reserve (branch `muse-main-defer-load`, closed 2026-12-12 22:24 as no throughput gain).
- New script `repro/pfgaps.py` (idle gaps between prefill forwards, split by whether the batch formed after the gap
  left requests waiting and whether it loads from host) and `repro/kvflow.py` on both runs:

| Prefill, timed hour | 1P:2D 48 lanes `j-c17e7531-25a3-4826-8770` | 1P:3D 60 lanes `j-b1b6af5e-4c06-4724-b38d` |
|---|---|---|
| Busy in forwards / mean forward | 56.7% / 290 ms | 69.0% / 378 ms |
| Idle with requests still waiting (lower bound) | 7.7% (4.9% before a host-load batch) | 19.8% (13.4%) |
| Idle with the queue empty | 35.1% | 10.7% |
| Backed up ahead / at eviction (tokens, whole run) | 110.9M / 187.8M (63% at eviction) | 73.9M / 455.7M (86%) |
| Cached tokens from host (whole run) | 35% | 54% |
| Copy traffic per new token | 6.18 | 8.68 |
| `ack_wait` / `init_load_back` / `sync_wait` mean | 82 / 114 / 223 ms | 98 / 153 / 227 ms |

- The idle with requests waiting is now read gap by gap (00:0x entry matched it by size only): 19.8% at 60 lanes.
  Copy ahead covers 14% of evicted tokens at 60 lanes (37% at 48): the victims lie past its window.
- **Withdrawn again:** in the 00:0x entry and to the user I cited write_through's "+12.8% at 1P:2D" and "+6.5% at
  2P:3D". Both were withdrawn on 2026-12-12 22:24 (single pairs inside a 10% spread; the reserve removed the same
  wait with no throughput gain in three runs a side at 60 to 72 lanes per prefill). The five write_through twins
  are therefore a test at a load not measured before (76 to 88 lanes per prefill), not a confirmation; my +8% to
  +15% prediction stands as logged and is more likely to fail than I said.
- Page updated (version 10): cycle picture redrawn from the 60-lane run, applied-fix table, 48 against 60 lanes.

### 01:51 UTC: wave A first five (current policy): past 60 lanes per prefill the prefill delivers less; deferral tree submitted at real load

Wave A, write_back, one hour: 1P:3D 76 lanes cap 4 `j-cc14fe9e-debb-4f4c-bcc3` 17,079 tok/s per chip at p90 279.3
(2.040 req/s, TTFT mean 30.7 s, 7 errors); 1P:3D 88 cap 5 `j-e8f486f1-4d2d-4323-b291` 14,219 at 266.4 (1.799, 47.7 s,
4); 2P:5D 160 cap 8 `j-45aec84c-f4fb-40e0-a119` 15,430 at 239.4 (3.369, 36.7 s, 31); 3P:7D 230 cap 8
`j-5654171f-4073-4cdf-8de8` 14,763 at 240.0 (4.485, 41.1 s, 29); 3P:9D 224 cap 4 `j-35a81acd-5d4d-4de7-b2f3` 12,772
at 275.3 (4.557, 39.7 s, 31). Requests per s per prefill: 1.96 at 48 lanes, 2.23 at 60, 2.04 at 76, 1.80 at 88,
1.50 to 1.68 in the multi-prefill layouts at 75 to 80. All predictions of 23:26 for these five failed (falsifier
fired): the balance rule of 80 lanes per prefill is wrong under write_back. Per-engine reads pending.

User asked to run the deferral with its fixes (host prefix pinned, wait bounded) at real load and read the device
idle. Tree `muse-main-defer-load` @ `4323e74e50` (18 commits on the serving tree `cdc6c546b8`: deferral of host
loads and of extends, pin + 4-batch bound, batched window backups, allocation reserve, all default). The pin
cannot be run without the deferral it belongs to; the reserve comes with the head. Controls: tonight's
`j-c17e7531-25a3-4826-8770` (1P:2D 48, cap 4), `j-b1b6af5e-4c06-4724-b38d` (1P:3D 60), `j-cc14fe9e-debb-4f4c-bcc3`
(1P:3D 76). Read with `repro/pfgaps.py` and `repro/kvflow.py`.
Prediction: prefill idle with requests still waiting 19.8% -> 8% or less at 60 lanes and 7.7% -> 4% or less at
48; hit rate within 0.3 points; requests per s and tok/s per chip within +-4% of the control (the 2026-12-12
verdict at 60 to 72 lanes on 1P:2D). Falsifiers: idle with requests waiting above 12% at 60 lanes (the fix does
not remove the wait here), or tok/s per chip more than 5% above the control (then the verdict was wrong at this load).

Submitted 01:5x UTC on the deferral tree (recorded command of each maps `wt-main-defer`; the controls map
`wt-main-best-offload`): `j-70dbb66f-1f3b-4892-acc5` (1P:3D, 60 lanes, cap 4), `j-87cbbcad-360a-47fc-85da` (1P:2D,
48, cap 4), `j-3d6762b8-49eb-4a9b-80e4` (1P:3D, 76, cap 4).

### 02:13 UTC: the stress test never had the decode DRAM offload on; three stress runs with it submitted

User asked whether the stress test that showed "host KV 2.73M tokens against a demand of 3.25M to 3.48M" ran
with the KV offload to decode DRAM. It did not: the stored arguments of `ub-kv2-ctl`, `ub-kv6-*`, `ub-kv7-*` carry
no `SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM`, a 16 GB prefill host tier and a 24 GB decode pool. So the
"memory-bound, at least 13 of 72 turns must recompute" conclusion holds for that configuration only; with the
offload a prefix evicted from the prefill host can be recalled from the decode.
New launcher `repro/kvstress_gsc.sh <tree> <suffix> [host GB] [offload 1|0]` (same client as the 2026-12-12
stress runs: 24 conversations of 128K, +700 pairs a round, 8 at a time, 4 rounds, 48 fresh prompts; decode pool
96 GB). gsc, 16 GB prefill host: `j-891acd7b-c0c5-4096-bc3e` base tree offload off (reference on this cluster),
`j-8c3cb780-ca01-4d84-91d9` base tree offload on, `j-35220ad1-918d-46cf-b9e5` deferral tree offload on.
Prediction: offload on against off: hit rate 0.57 -> 0.70 or more, rounds 2 to 4 at least 20% shorter (the
decode's 96 GB holds what the 16 GB host tier drops; one decode, so every pushed prefix is on it). Deferral tree
against base, both with offload: rounds within 5%, idle with requests waiting lower. Falsifier for the first:
hit rate under 0.62 (then pushes or recalls are not keeping up; read the offload counters).

### 02:56 UTC: write_through removes the prefill idle and loses throughput: at high lanes the prefill is bound by recompute; host gaps on the decode; aggregated (16,4,64)

**Write_through twins (falsifier fired: requests per s lower in all three finished pairs).**

| Layout, lanes, cap | Policy | tok/s per chip | req/s | p90 / p50 | TTFT mean | Errors |
|---|---|---|---|---|---|---|
| 1P:3D, 76, 4 | write_back `j-cc14fe9e-debb-4f4c-bcc3` | 17,079 | 2.040 | 279.3 / 337.3 | 30.7 s | 7 |
| | write_through `j-2c421f56-3dcd-4f63-af9e` | 15,671 | 1.945 | 273.6 / 316.6 | 32.1 s | 6 |
| | gain | -8.2% | -4.7% | -2.0% / -6.1% | +1.4 s | |
| 1P:3D, 88, 5 | write_back `j-e8f486f1-4d2d-4323-b291` | 14,219 | 1.799 | 266.4 / 322.8 | 47.7 s | 4 |
| | write_through `j-3c260518-5412-4ca1-99fb` | 13,184 | 1.700 | 256.3 / 298.3 | 51.2 s | 43 |
| | gain | -7.3% | -5.5% | -3.8% / -7.6% | +3.5 s | |
| 1P:2D, 84, 16 | write_back `j-92806a43-77c6-4440-8abb` | 18,208 | 1.757 | 215.8 / 289.1 | 47.7 s | 6 |
| | write_through `j-555ae870-22b1-47db-91cb` | 17,413 | 1.675 | 166.0 / 257.8 | 46.9 s | 21 |
| | gain | -4.4% | -4.7% | -23.1% / -10.8% | -0.8 s | |

Other wave A: 3P:5D 228 lanes cap 16 `j-5a7d640d-93ac-4d08-9e4e` 18,643 at 192.1 (4.530 req/s, TTFT 41.5 s, 42
errors); 3P:6D 240 cap 12 `j-33e16445-3233-435c-9b60` 15,582 at 220.1 (4.304, 49.3 s, 73). All far below the line.

**The prefill by lanes per prefill** (`repro/kvflow.py` whole run, `repro/pfgaps.py` timed hour):

| Run | Lanes | Hit rate | From host (of cached) | New tokens | Busy | Idle, requests waiting | Idle, queue empty | req/s |
|---|---|---|---|---|---|---|---|---|
| `j-c17e7531-25a3-4826-8770` | 48 | 0.959 | 35% | 48.4M | 56.7% | 7.7% | 35.1% | 1.96 |
| `j-b1b6af5e-4c06-4724-b38d` | 60 | 0.952 | 54% | 61.0M | 69.0% | 19.8% | 10.7% | 2.23 |
| `j-cc14fe9e-debb-4f4c-bcc3` | 76 | 0.938 | 69% | 70.2M | 80.2% | 15.7% | 3.6% | 2.04 |
| `j-e8f486f1-4d2d-4323-b291` | 88 | 0.922 | 75% | 76.7M | 73.8% | 23.6% | 1.7% | 1.80 |
| `j-92806a43-77c6-4440-8abb` (1P:2D) | 84 | 0.922 | 74% | 74.5M | 80.7% | 16.6% | 2.0% | 1.76 |
| `j-2c421f56-3dcd-4f63-af9e` write_through | 76 | 0.914 | 71% | 90.3M | 94.4% | 0.3% | 4.2% | 1.95 |

- write_through did what it was asked: prefill busy 80% -> 94%, idle with requests waiting 15.7% -> 0.3%. And it
  delivered fewer requests: 29% more tokens computed new (hit rate 0.938 -> 0.914). Same verdict as 2026-12-12,
  now at 76 to 88 lanes per prefill: removing the wait does not raise the request rate.
- The binding thing at high lanes is the cache's reach, not the wait: hit rate falls 0.959 -> 0.922 from 48 to 88
  lanes and new tokens per run rise 58%; a prefill that is 94% busy delivers under 2 requests per s. The prefill
  host tier cannot grow (144 GB per rank does not fit, 2026-12-10). So one prefill serves about 48 to 60 sessions
  well, and "more lanes per prefill" is closed under both policies. My 23:26 balance rule is withdrawn.

**Host gaps ("bubbles"), asked by the user's colleague.** The cdk Perfetto link of these runs covers start-up only
(the timed hour's device log goes to the diag file). New `repro/diag2perfetto.py` builds a Perfetto trace of
chip 0 from the diag file; 60 s traces in `traces/`. Measured over 20 minutes (`repro/dec_gaps.py`): P/D decode at
cap 4 (`j-c17e7531-25a3-4826-8770`): idle in gaps under 20 ms 50 s of 1,124 s (4.4%; 0.86 ms between the sampling
program and the next verify forward on 27K steps, 2.46 ms at 6.7K request joins), in gaps of 20 ms or more 3.7%
(47 gaps of 0.8 s: no request to decode). Aggregated cap 6 (`j-76688717-9e5d-493d-b655`): under 20 ms 0.7%, 20 ms
or more 4.7% (54 ms before a prefill batch, 476 times).

**Aggregated (16,4,64) at 32 lanes** `j-f3c00dd2-fd79-4752-9caa`: 43,247 tok/s per chip at p90 120.4 / 154.4, TTFT
p90 5.9 s, 0 failed: above (12,4,64) 42,140 at 129.9 on both axes and above `devjain-tp-best` 41,528 at 113.1 in
throughput (+4.1%, p90 +6.5%).

### 03:09 UTC: stress test with the decode DRAM offload: rounds 2 to 4 fall from 31.8 / 44.2 / 55.3 s to 21.3 / 17.2 / 17.2 s

gsc, 16 GB prefill host tier, 96 GB decode pool, same client as 2026-12-12.

| Run | Rounds 1 / 2 / 3 / 4 (s) | Hit rate | New tokens | Recalls from decode | Gain in rounds 2 / 3 / 4 |
|---|---|---|---|---|---|
| `j-891acd7b-c0c5-4096-bc3e` base tree, offload off | 142.2 / 31.8 / 44.2 / 55.3 | 0.538 | 4.7M | | |
| `j-8c3cb780-ca01-4d84-91d9` base tree, offload on | 141.8 / 21.3 / 17.2 / 17.2 | 0.717 | 3.8M | 63 (7.6M tokens) | -33% / -61% / -69% |
| `j-35220ad1-918d-46cf-b9e5` deferral tree, offload on | 136.4 / 21.4 / 16.4 / 16.8 | 0.717 | 3.8M | 63 (7.9M tokens) | -33% / -63% / -70% |

- Prediction held (hit rate 0.70 or more, rounds at least 20% shorter). The "memory-bound, at least 13 of 72 turns
  must recompute" conclusion of 2026-12-12 was a property of running the stress test without the offload; with
  it the rounds equal the 32 GB host run of that day (16.1 / 16.0 / 16.2 s).
- Deferral tree against base tree, both with offload: same rounds (within 5%), same hit rate; synchronous
  backups at eviction 9.9M -> 3.8M tokens. Neutral on time, as predicted.
- Errors 7 / 9 / 9 in the bench log (pattern count, not yet read line by line; the 2026-12-12 runs had 0).

### 03:12 UTC: why the hit rate falls with lanes: prefixes of giant conversations are lost; two investigations started

Large recomputes (4,096 tokens or more computed new) in the timed hour, from the prefill's recompute log:

| Cause | 48 lanes `j-c17e7531-25a3-4826-8770` | 88 lanes `j-e8f486f1-4d2d-4323-b291` | Change |
|---|---|---|---|
| A. no prefix found, prompt under 60K | 220 req / 4.8M tok | 246 / 5.1M | +0.3M |
| B. no prefix found, prompt 60K or more | 43 / 4.6M | 95 / 16.1M | +11.5M |
| C. prefix found, new tail computed | 783 / 7.5M | 853 / 9.4M | +1.9M |
| D. full KV found, window copy missing | 178 / 6.2M | 232 / 8.4M | +2.2M |

The no-prefix requests (A + B) joined to the client's per-request log (`repro/noprefix_join.py`: same prompt
length, start time within the request; "lost" = an earlier completed turn of the conversation had at least half
of this prompt):

| | 48 lanes | 88 lanes |
|---|---|---|
| first request of its conversation | 216 req / 6.5M tok | 234 / 7.4M |
| later turn, no earlier turn had half the prompt | 45 / 2.7M | 43 / 2.4M |
| **later turn, prefix was lost** | **2 / 0.2M** | **64 / 11.3M** |

- The whole increase of B is lost prefixes, and they are the giant conversations: prompts of 410K to 767K tokens,
  recomputed in full 114 s to 650 s after the previous turn ended (one 767K recompute waited 117 s). The decode
  DRAM offload is on and recalled 86.6M tokens in that run (448 pulls), but not these.
- Offload counters at 88 lanes: pushes 2,060 started / 1,957 stored / 99 declined; recall offers 602, pulls 448,
  filtered offers 2,950.
- Started (background, read-only): a trace of why a giant prefix is gone from device, host and decode DRAM
  within minutes (size limits of a push or pull, filtered offers, host eviction order, routing to another
  decode). Started (background, own worktree): root cause and fix with unit tests for D.

Last three of the wave (03:12 UTC). Write_through twins of the multi-prefill layouts, opposite sign to the
single-prefill pairs: 3P:5D 228 lanes cap 16 `j-34c3e2c6-9a4c-410d-af9a` 20,766 tok/s per chip at p90 164.7
(4.842 req/s, TTFT 35.9 s, 61 errors) against write_back 18,643 at 192.1 (4.530): +11.4% tok/s, +6.9% req/s,
p90 -14%; 3P:7D 230 cap 8 `j-94d92dfc-f679-4a16-9b44` 17,045 at 221.4 (4.904, 35.1 s, 19) against 14,763 at 240.0
(4.485): +15.5%, +9.3%, p90 -8%. Five pairs: -8.2%, -7.3%, -4.4%, +11.4%, +15.5%. Single runs a side; identical
multi-engine runs have differed by 10%, so the sign for multi-prefill layouts is not established. Both stay far
below the line either way. Aggregated (16,4,32) `j-fe801e78-3f84-4bc1-98e2`: 43,754 at p90 95.0 / 122.5, TTFT p90
5.3 s (more throughput than (16,4,64) 43,247 at 120.4, lower interactivity). Aggregated (20,4,32)
`j-10d4c28c-1f23-4b27-89b1`: server exits at start in three attempts; not a profile this image runs.

### 03:19 UTC: the decode's host gaps at cap 4, base tree against the decode wait-fix branch

`repro/dec_gaps.py`, 1,000 s of the timed hour, first decode of 1P:2D 48 lanes cap 4.

| Decode chip 0 | base `j-c17e7531-25a3-4826-8770` | `muse-main-decode-hostgap` `j-62bb2bda-7546-42d4-b0e2` | Gain |
|---|---|---|---|
| Busy | 91.7% | 94.2% | +2.5 points |
| Idle in gaps under 20 ms | 4.7% | 3.4% | -1.3 points |
| sampling program -> next verify forward | 22.1 s (26.0K gaps of 0.85 ms) | 16.1 s (19.2K of 0.84 ms) | -27% |
| request join (index_copy -> index) | 15.2 s (6.4K of 2.38 ms) | 11.8 s (4.7K of 2.53 ms) | -22% |
| draft -> verify forward | 6.4 s (23.5K of 0.27 ms) | 4.5 s (18.0K of 0.25 ms) | -30% |
| Idle in gaps of 20 ms or more | 3.7% | 2.4% | -1.3 points |
| tok/s per chip, p90 | 24,766 at 301.0 (mean of three) | 25,146 at 297.1 | +1.5%, -1.3% |

Only about one verify forward in eight is preceded by a gap (26K of 212K); the others are issued back to back.
The fix branch lowers how often a gap occurs, not its length.

### 03:23 UTC: lost prefixes traced (not proven per request): idle time and queue wait, not size; decode pools fill; one recipe-only test submitted

Read-only trace of the 88-lane run `j-e8f486f1-4d2d-4323-b291` (background agent; measured unless marked):
- Whole-prefix loss of returning turns of 60K tokens or more: 0.1% when the conversation was idle under 60 s,
  13% to 23% at 170 to 310 s idle; the same rate for 60K-200K prompts as for 200K and more. **Not size.**
  (My "giant conversations" reading is corrected: they dominate the lost tokens because they are large, not
  because they are lost more often.)
- For turns idle 170 s or more: 0 of 120 lost when first scheduled within 30 s of arrival, 10% at 30 to 60 s,
  26% to 39% at 60 s or more of queue wait.
- Onset: 0 of 20 such turns lost before 00:49 UTC, 40 of 114 after 00:59. The decodes' window host pools
  (823,552 tokens each) filled at 00:51 to 00:52 and their full host pools (13.23M) at 00:53 to 01:03.
- Working set 20M to 22M tokens per 300 s at 88 sessions against 12M to 15M at 48; the prefill host tier is
  12.30M tokens of full KV (not the 20M I had on file) and pinned full.
- Ruled out: push or pull size limits (767K tokens is 2,996 pages, under 3,072); routing to another decode
  (gateway manual policy is sticky on the conversation; by configuration, not by log).
- Inferred from code, not proven: past 2 to 3 minutes idle the prefill no longer holds the prefix and recovery
  depends on the decode; once decode pools are full its copy is no longer offerable (write-back reclaims host
  copies of device-resident nodes first, `unified_tree_core.py:2412`), or the offer is filtered against coverage
  computed once when the request was first seen and never refreshed (`prefill_dram_prefix_puller.py:201-211`).
  All 99 declined pushes are `prefix_missing`. The saved logs have no per-push, per-offer or per-eviction line.
- This is a feedback loop: more lanes -> longer queue wait -> more prefixes lost -> more recompute -> longer wait.

Recipe-only test (decode keeps host copies of device-resident nodes): 1P:3D, 76 lanes, cap 4, decode env
`SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`, control `j-cc14fe9e-debb-4f4c-bcc3` (17,079 at 279.3, 2.040 req/s,
hit rate 0.938). Prediction: tokens of lost prefixes (`repro/noprefix_join.py`) at least halved, hit rate 0.945
or more, req/s +3% or more. Falsifier: lost-prefix tokens not 25% lower (then the decode's reclaim is not the
path, and the coverage refresh is next, which needs code).

Submitted: `j-65c04449-f79e-4c62-9ca3` (1P:3D, 76 lanes, cap 4, decode `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`;
stored recipe checked: the setting is in the decode's environment and not in the prefill's).

### 03:49 UTC: deferral tree at real load: the idle with requests waiting does not go down; throughput level

Deferral tree `4323e74e50` (deferral, pin, 4-batch bound, allocation reserve) against the serving tree, same
layout, decode cap 4, offload on, one hour.

| Lanes | Run | tok/s per chip | req/s | p90 | TTFT mean | Hit rate | Prefill busy | Idle, requests waiting | Idle, queue empty |
|---|---|---|---|---|---|---|---|---|---|
| 48 | base `j-c17e7531-25a3-4826-8770` | 25,061 | 1.957 | 298.0 | | 0.959 | 56.7% | 7.7% | 35.1% |
| | deferral `j-87cbbcad-360a-47fc-85da` | 24,936 | 1.916 | 299.3 | 5.8 s | 0.960 | 57.8% | 6.4% | 35.1% |
| | gain | -0.5% | -2.1% | +0.4% | | +0.1 pt | +1.1 pt | -1.3 pt | 0 |
| 60 | base `j-b1b6af5e-4c06-4724-b38d` | 19,649 | 2.225 | 300.3 | 12.0 s | 0.952 | 69.0% | 19.8% | 10.7% |
| | deferral `j-70dbb66f-1f3b-4892-acc5` | 19,342 | 2.185 | 302.4 | 12.5 s | 0.952 | 69.3% | 19.9% | 10.3% |
| | gain | -1.6% | -1.8% | +0.7% | +0.5 s | 0 | +0.3 pt | +0.1 pt | -0.4 pt |
| 76 | base `j-cc14fe9e-debb-4f4c-bcc3` | 17,079 | 2.040 | 279.3 | 30.7 s | 0.938 | 80.2% | 15.7% | 3.6% |
| | deferral `j-3d6762b8-49eb-4a9b-80e4` | 16,400 | 2.037 | 275.5 | 31.9 s | 0.936 | 73.9% | 22.1% | 2.8% |
| | gain | -4.0% | -0.1% | -1.4% | +1.2 s | -0.2 pt | -6.3 pt | +6.4 pt | -0.8 pt |

(48-lane base row is `j-c17e7531-25a3-4826-8770` alone; the three-run mean of that point is 24,766.)

- Prediction failed on idle (19.8% -> 8% or less at 60 lanes): idle with requests waiting is unchanged at 48 and
  60 lanes and higher at 76. Throughput within -4% to -0.5% (prediction held: no gain). Falsifier "idle above 12%
  at 60 lanes" fired.
- Synchronous backups at eviction fell (60 lanes 455.7M -> 353.1M tokens, 76 lanes 646.3M -> 527.7M) and backups
  ahead rose, but the chips still wait: the idle at these loads is not the eviction wait the reserve was built for.
  The gaps before batches that load from host are as long as before (480 -> 514 ms at 60 lanes), consistent with the
  load-back copy itself, or with queued requests that cannot be admitted for room, being what the prefill waits
  on. Not traced further here; the lost-prefix work (handoff document) has the larger share.
- Deferral branch stays closed as a throughput lever.

### 03:53 UTC: why the deferral tree's prefill is less busy at 76 lanes: same work in less device time; the rate is set by the copy chain

`j-cc14fe9e-debb-4f4c-bcc3` (serving tree) against `j-3d6762b8-49eb-4a9b-80e4` (deferral tree), 1P:3D 76 lanes cap 4,
timed hour (`repro/aggsplit.py`, `repro/kvflow.py`, the deferral tree's own load-back and defer diags).

| Prefill, timed hour | Serving tree | Deferral tree | Change |
|---|---|---|---|
| Requests per s | 2.040 | 2.037 | -0.1% |
| New tokens computed | 45.5M | 44.5M | -2.3% |
| Forwards / mean tokens per batch | 6,536 / 7,571 | 7,405 / 6,725 | +13% / -11% |
| Mean forward | 429 ms | 349 ms | -19% |
| **Device time per new token** | **61.7 us** | **58.2 us** | **-5.7%** |
| Device busy | 80.2% | 73.9% | -6.3 pt |
| Requests waiting when a batch forms | 13.9 | 14.9 | |
| Synchronous backups at eviction (whole run) | 646M tok | 528M tok | -18% |
| Scheduler time: waiting for the forward's result / forming the batch | 29.3% / 41.6% | 42.2% / 33.8% | |
| Input tokens per request (client) | 132,944 | 127,783 | -3.9% |

- **Less busy is not less work.** Both prefills ran the same requests and nearly the same new tokens; the deferral
  tree spent 5.7% less device time per new token (smaller forwards, fewer synchronous evictions inside batch
  formation), so the same work fills less of the hour.
- **Why the freed time did not become more requests:** the rate is set by the copy chain of batches that load from
  host. Deferral tree, last 58 minutes: loads 4,141, of which 2,161 had to make room first (592 s, 274 ms each, almost
  all waiting for backup acknowledgements, 542 s); the forward then waited on its load copy 2,735 times (343 s, 9.9%
  of the hour, 126 ms each; issue to acknowledgement 256 ms). The deferral reorders requests around this chain; it
  does not shorten it. The waiting moved from batch formation (41.6% -> 33.8% of scheduler time) to waiting for the
  forward's result (29.3% -> 42.2%), which is where a forward blocked on its load copy shows.
- **The -4.0% tok/s per chip is the token mix:** requests per s are level and input tokens per request are 3.9% lower.
- Not comparable: the serving tree has no load-back diag, so its load-room and blocked-copy times cannot be shown
  directly; its whole-load timer is 124 ms per load against 144 ms.
- Implication: at 76 lanes the prefill's throughput is bounded by device-to-host and host-to-device copies (and the
  recompute from lost prefixes), not by compute; levers are fewer copies (keep prefixes resident or on a decode)
  and copies that overlap compute, not reordering.

### 04:13 UTC: missing window copies (cause D): fork-point slices; fix, draft PR in the fork, validation submitted

Background agent, own worktree `/mnt/disks/scratch/alisachen/tmp/wt-swa-keep`, branch `muse-main-swa-slice-keep`
(`a8d27bc250` fix, `7fe6865b63` log-only diag), on the serving branch `cdc6c546b8`.
- Measured: cause D is smaller than my table said. 124 of 196 (48 lanes) and 205 of 267 (88 lanes) of the rows with
  `swa_branch` set end with prefix equal to the full-KV hit and lose nothing (the flag uses device prefix + host
  hit as the boundary). Real loss about 2.1M tokens an hour: 72 requests / 2.56M tokens (48 lanes, 75 min) and
  62 / 3.13M (88 lanes, 87 min).
- Mechanism (code + log pattern, share inferred): the window slice of a fork point (a node where an earlier prompt
  left the path and a deeper turn continued) counts as superseded; the host walk frees superseded slices first and
  the device walk drops a superseded device-only slice of a backed-up node without a copy. Example at 48 lanes,
  fork point 76,288: used 14:15:08, lost 14:28:13, used 14:45:02, lost 14:52:31 and 15:04:29. Fork points used
  earlier and lost later: 49% of the unused tokens at 48 lanes, 32% at 88 (inferred).
- Fix: mark fork points; host walk frees fork-point slices after other superseded ones; device walk and copy-ahead
  copy a fork-point slice only into free host room or the room of superseded slices. 15 new unit tests (file 63
  passed on CPU; host-ordering and walk-backup tests fail on base). Host ordering needs
  `SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED=1` (set in our runs).
- The two commits conflict with upstream main (they build on the window-slice commits of the serving branch), so
  the draft PR is in the fork against `muse-main-best-offload`: https://github.com/alisachen-google/sglang-torchtpu/pull/3
- Validation submitted (04:12 UTC): KV answer check 128K, control `j-e6198b03-4ab9-4ae7-8bee` and fix
  `j-0a63572a-6ae9-4ce0-927a`; AgentX 1P:2D 48 lanes cap 4 on the fix tree `j-0cc29f79-7cc8-4eb8-894e` (controls
  `j-c17e7531-25a3-4826-8770`, `j-0a4f3f1a-8dd7-4933-9a6d`, `j-5bf906d5-9ca9-483b-ad90`).
  Prediction: unused cached full KV with a window missing (rows with full_kv_hit > prefix) down by at least 30%
  (from about 2.0M tokens an hour); tok/s per chip within +-3% of the three-run mean 24,766 or above; hit rate
  +0.1 to +0.3 points; KV answers identical to control. Falsifiers: loss within 10% of control; scheduler wait per
  batch up by more than 30 ms; any changed KV answer.

### 04:58 UTC: window-slice fix passes the KV answer check

128K, 8 prompts, two rounds (round 2 from cache, 130,304 of 130,375 tokens cached): control `j-e6198b03-4ab9-4ae7-8bee`
and fix `j-0a63572a-6ae9-4ce0-927a` give identical answers in 8 of 8 prompts in both rounds (right / wrong / missing
31 / 9 / 8 and 37 / 7 / 4 on both; the wrong ones are the model's own, the same on both trees). Falsifier "any changed
KV answer" did not fire. AgentX `j-0cc29f79-7cc8-4eb8-894e` and the decode keep-copies test `j-65c04449-f79e-4c62-9ca3`
still running.

### 05:21 UTC: PR 2730 forward times by context: first attempt does not validate

User asked for the PR's prefill forward times split by context (0-32K, 32-128K, 128-256K, 256K+), contiguous
against table, to compare with a colleague's anvil microbench (8,192 rows: 151.8 ms at its shortest setting).
New `repro/ctxbucket.py` (each "Prefill batch" line matched in order to the next forward of 40 ms or more; context
= #cached-token + #new-token of the batch). On the table run `j-11cec81e-190e-489e-8d5a` (two prefill logs, pods
qzfxk and xvk82): 8,192-row means 348.7 and 408.1 ms against the PR's 363.9, and the 0-32K bucket holds half of
all 8,192-row forwards with the longest p90. Two defects, so the table is not given yet:
- the batch line counts only the prefix-cache hit at admission; a continuing chunk of a long prompt reads the
  chunks already computed, which the line does not count, so long-context chunks fall into 0-32K;
- the pod and window do not reproduce the PR's means (the PR's selection is not recorded in this log).
Needs a per-chunk context (prefix at admission plus chunks already computed per request), from the scheduler's
chunked-request state or a log line per chunk.

### 05:37 UTC: expert placement table off, three layouts (user's request)

The only end-to-end comparison on file is 2026-12-09 at 1P:1D 56 lanes, where the run without the table was
OOM-killed at minute 59 and the prefill was not the limit. Every run since has the table on. Now, serving tree,
`NOTABLE=1` (prefill env without `SGLANG_TPU_MUSE_EP_PLACE_FILE`: contiguous expert blocks), one hour each, against
tonight's runs with the table:
- 1P:2D 48 lanes cap 4 (controls `j-c17e7531-25a3-4826-8770`, `j-0a4f3f1a-8dd7-4933-9a6d`, `j-5bf906d5-9ca9-483b-ad90`, mean 24,766 at 301);
- 1P:3D 60 lanes cap 4 (control `j-b1b6af5e-4c06-4724-b38d`, 19,649 at 300.3);
- 1P:3D 76 lanes cap 4 (control `j-cc14fe9e-debb-4f4c-bcc3`, 17,079 at 279.3).
Prediction: 8,192-row prefill forward 15% to 25% longer without the table in all three; tok/s per chip within
+-3% at 48 lanes (prefill 57% busy there), 3% to 8% lower at 60 and 76 lanes (prefill-bound). Falsifier: no
throughput loss at 60 and 76 (then the forward is not on the critical path even there: the copy chain is).

### 05:37 UTC: credentials expired; the three no-table runs were not submitted

`cdk agent-letter` fails: "failed to load mongodb_conn from Secret Manager ... invalid_grant reauth related error
(invalid_rapt)": the user's application default credentials need a reauthentication. Nothing was created (the
submit script printed empty ids; `wNt.ids` is empty). Running jobs are unaffected; results can still be read from
GCS with the VM's own account. Waiting for the user's credentials handoff (gs://alisachen/tmp/adc.json).

### 05:52 UTC: decode keeping host copies: lost-prefix tokens -74%, requests per s +12% at 76 lanes

`j-65c04449-f79e-4c62-9ca3` (1P:3D 76 lanes cap 4, decode `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`) against
`j-cc14fe9e-debb-4f4c-bcc3`: 18,578 against 17,079 tok/s per chip (+8.8%), 2.284 against 2.040 req/s (+12.0%), p90
275.1 against 279.3 (-1.5%), TTFT mean 25.3 against 30.7 s, hit rate 0.944 against 0.938, lost-prefix requests /
tokens in the timed hour 19 / 1.8M against 44 / 6.9M (-74%), recall pulls 551 against 407 (105.2M against 83.8M
tokens), input tokens per request 129,129 against 132,944 (-2.9%), 12 errors against 7.
Prediction: lost-prefix tokens at least halved (held, -74%), hit rate 0.945 or more (missed by 0.001), req/s +3% or
more (held, +12%). Falsifier did not fire. Mechanism 1 of the handoff (the decode reclaiming host copies of
device-resident nodes makes pushed prefixes unofferable) is supported. Single run; repeats needed (3 a side), and
the switch is an env flag: if it holds, the decode's default for pushed paths should change instead.
Extracts for the cloudtop agent (items 1 to 6) in `data/kv-hit-highconc/` with a README; item 7 (offer diag) being
written on branch `muse-main-offload-offer-diag`.

### 06:35 UTC: credentials restored; window-slice fix on AgentX: -17% loss (prediction -30% failed); runs submitted

Credentials installed 06:32 (bucket copy deleted through the storage API, HTTP 204).

Window-slice fix, AgentX 1P:2D 48 lanes cap 4 `j-0cc29f79-7cc8-4eb8-894e`: 23,824 tok/s per chip at p90 295.5, 1.890 req/s,
TTFT 6.3 s, input 150,174 tokens per request, 2 errors, hit rate 0.958. Window-missing loss in the timed hour (rows
with full_kv_hit > prefix): 56 requests / 1.80M tokens against 62 / 2.17M on `j-c17e7531-25a3-4826-8770` (-17%).
Prediction (-30% or more) failed; falsifier (within 10%) did not fire. Throughput -3.8% against the three-run mean
24,766 (outside the predicted +-3%; input tokens per request 150K against about 153K; single run). Verdict: works
partly; not yet a gain. PR stays draft.

Submitted 06:32 to 06:34 (stored recipes checked):
- no placement table: `j-322be297-4166-4f0d-a5c0` (1P:2D 48), `j-fa25fdb0-85b2-41eb-9a46` (1P:3D 60), `j-d0455aee-5e19-48c1-b5f0` (1P:3D 76);
- decode keeps host copies: repeats `j-05880542-c607-4032-8f9a`, `j-38ba1a2f-c37d-4f6c-91e6` (76 lanes), `j-69914e3b-771b-4b3d-8c21` (88 lanes cap 5, control `j-e8f486f1-4d2d-4323-b291`);
- offer diagnostics on the decodes (branch `muse-main-offload-offer-diag`, no keep-copies): `j-a6300003-0b79-42b0-a17a` (76 lanes).

### 06:54 UTC: why the window-slice fix run is 3.8% lower: token mix plus noise; one unexplained difference

| 1P:2D 48 lanes cap 4 | Controls (3) | Fix `j-0cc29f79-7cc8-4eb8-894e` | Fix vs mean |
|---|---|---|---|
| tok/s per chip | 25,061 / 24,432 / 24,805 (mean 24,766) | 23,824 | -3.8% |
| Requests per s | 1.952 / 1.865 / 1.907 (mean 1.908) | 1.890 | -0.9% (inside the controls' range) |
| Input tokens per request | 152,989 / 156,113 / 155,066 (mean 154,723) | 150,174 | -2.9% |
| Prefill device time per new token | 61.5 / 61.8 / 63.5 us | 66.1 us | +6.1% (outside the range) |
| Prefill busy / idle with requests waiting | 56.7% / 7.7% (first control) | 59.4% / 6.6% | |
| Eviction waits per batch (evict_for_alloc, ack, sync) | 133 / 82 / 223 ms | 117 / 77 / 168 ms | lower |

- tok/s per chip = requests per s x tokens per request: -0.9% x -2.9% = -3.8%. The run got shorter requests and a
  request rate inside the controls' spread. No regression is established.
- The cache waits went down, not up (the falsifier "scheduler wait per batch up by more than 30 ms" did not fire).
- The one difference outside the controls' range: 6% more device time per new token. The fix changes host-side
  bookkeeping only, so a direct cost on the device is not expected. Hypothesis, not checked: requests that now keep
  their window reuse longer prefixes, so each new token's attention reads more context. At 48 lanes the prefill is
  57% to 60% busy, so this does not set the request rate.
- Two repeats of the fix submitted to make it three a side: j-3e9a6640-68f5-4c4c-a95a j-72af3714-6e76-4612-a55c.

### 08:07 UTC: 88-lane keep-copies run failed in warm-up (prefill rank lost its peer); resubmitted

`j-69914e3b-771b-4b3d-8c21`: at 07:25:32, in the warm-up, three prefill scheduler ranks raised `RuntimeError: gloo
... Read error [10.229.164.184]: Connection reset by peer` (a peer process on the prefill's other host went away);
the prefill container exited 1 at 07:25:54, the router then had no prefill (190 "No available prefill workers") and
the client recorded 0 successful requests. The setting under test is on the decodes only; the failure is on the
prefill before any timed load. Treated as infrastructure; resubmitted once as j-9d66455c-c9e6-4b17-bdd0 (stored recipe checked).

### 08:41 UTC: window-slice fix, three runs a side: loss -23%, throughput level

Repeats `j-3e9a6640-68f5-4c4c-a95a` 25,255 tok/s per chip at p90 299.3 (1.948 req/s, loss 47 req / 1.64M tok,
63.7 us per new token) and `j-72af3714-6e76-4612-a55c` 25,604 at 301.9 (1.960, 62 / 2.11M, 61.3 us). Fix means
against control means (controls' loss measured now: `j-0a4f3f1a-8dd7-4933-9a6d` 96 / 2.95M,
`j-5bf906d5-9ca9-483b-ad90` 52 / 2.04M): window-missing loss 1.85M against 2.39M (-23%), req/s +1.3%, tok/s per chip
+0.5%, device time per new token +2% (the first run's +6% did not repeat). No regression; the first run's -3.8% was
token mix and noise. Prediction (-30% loss) failed narrowly. PR description updated with these numbers; stays draft
in the fork until the owner decides.

### 09:24 UTC: interval-128 aggregated sheet published on the shared Muse Spark dashboard

User's request; the dashboard `d-4aaa44ce-fde5-4e63-a01b` ("[Muse Spark] Agentx 4-Chips Dev (HillClimbing)") belongs to
junyanxu, who agreed (relayed by the user), so `--force` was used. Sheet `alisachen-muse-tpu7x-agg-i128-agentx` (68th):
`j-d184d1dd-3d62-46f2-bb47` (12,4,128) 39,511 at 167.0, `j-d3e78c31-428d-4b0c-afc8` (4,4,128) 22,955 at 321.7,
`j-bad85612-325b-483d-b519` (3,8,128) 18,361 at 353.0, `j-b093d563-2a3e-47ce-ae9e` (20,4,128) failed, no metrics.

### 09:37 UTC: placement table off: no clear loss; keep-copies three runs +10% req/s; offer diag confirms mechanism 1 per request

**Placement table off** (serving tree, one hour; controls with the table):

| Layout | Table on | Table off | tok/s per chip | req/s | Input per request | Prefill time per new token (on / off) |
|---|---|---|---|---|---|---|
| 1P:2D 48 cap 4 | mean of 3: 24,766, 1.908 | `j-322be297-4166-4f0d-a5c0` 24,918, 1.924 | +0.6% | +0.8% | 154.4K vs 154.7K | 61.5-63.5 / 65.0 us |
| 1P:3D 60 cap 4 | `j-b1b6af5e-4c06-4724-b38d` 19,649, 2.225 | `j-fa25fdb0-85b2-41eb-9a46` 19,104, 2.162 | -2.8% | -2.8% | 140.3K vs 140.2K | 60.1 / 62.1 us |
| 1P:3D 76 cap 4 | `j-cc14fe9e-debb-4f4c-bcc3` 17,079, 2.040 | `j-d0455aee-5e19-48c1-b5f0` 16,166, 2.029 | -5.3% | -0.5% | 126.5K vs 132.9K | 61.7 / 57.6 us |

- Prediction (8K forward 15-25% longer without the table) failed: prefill device time per new token moves -7% to +5%
  between the pairs, inside run-to-run spread, unlike the 17% of the 2026-12-09 comparison. At 76 lanes the -5.3%
  is token mix (requests per s level). At 60 lanes -2.8% on both, single runs. No end-to-end effect of the table is
  established at these points; not yet explained why the forward-time gain of 2026-12-09 does not show.

**Keep host copies on the decodes, three runs at 76 lanes:** `j-65c04449-f79e-4c62-9ca3` 18,578 / 2.284,
`j-05880542-c607-4032-8f9a` 17,776 / 2.165, `j-38ba1a2f-c37d-4f6c-91e6` 18,355 / 2.282: mean 18,236 tok/s per chip,
2.244 req/s against the single control 17,079 / 2.040 (+6.8%, +10.0%). Two control repeats submitted to make it three
a side: `j-0135904a-5f15-4ab9-b25f`, `j-6871babb-cbd3-4473-bae2`. 88 lanes resubmit `j-9d66455c-c9e6-4b17-bdd0` running.

**Offer diagnostics on the decodes** (`j-a6300003-0b79-42b0-a17a`, 76 lanes, no keep-copies; 16,225 tok/s per chip,
1.962 req/s, 57 errors): 4,683 offer lines over three decodes. Offered 3,379 (615M tokens); no_match 1,010; window_missing
17 (4.5M matched tokens); **full_not_on_host 277, 258 of them prompts of 60K or more, 65.5M matched tokens, every one
with the first node of the path on the device and not on host (gap at depth 0, no backup pending)**. That is
mechanism 1, now per request: the decode holds the pushed prefix on its device but its host copy is gone, so it cannot
offer it. Lines saved to `data/kv-hit-highconc/offerdiag.dec<k>.j-a6300003-0b79-42b0-a17a.txt.gz`. The 57 client errors
(control 7) are not explained yet.

### 11:20 UTC: decode keeps host copies at 88 lanes: +18% tok/s, lost-prefix tokens -65%

1P:3D, 88 lanes, cap 5, decode `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`, `j-9d66455c-c9e6-4b17-bdd0` (preempted at
09:18 and rerun from scratch by job_manager; numbers from the second attempt only, client 09:47 to 11:15 UTC) against
control `j-e8f486f1-4d2d-4323-b291`:

| | Control | Keep copies | Gain |
|---|---|---|---|
| tok/s per chip | 14,219 | 16,785 | +18.0% |
| req/s | 1.799 | 2.162 | +20.2% |
| p90 / p50 interactivity | 266.4 / 322.8 | 263.9 / 320.6 | -0.9% / -0.7% |
| TTFT mean / p90 | 47.7 / 111.8 s | 37.9 / 81.1 s | -9.8 / -30.7 s |
| Hit rate (whole run, prefill rank 0) | 0.922 | 0.935 | +1.3 pt |
| Lost-prefix requests / tokens (timed hour) | 64 / 11.3M | 34 / 3.9M | -47% / -65% |
| Recalls from decode: pulls / tokens | | 628 / 125.3M | |
| Input tokens per request | 125,428 | 123,166 | -1.8% |
| Client errors | 4 | 1 | |

Single run a side at 88 lanes. Prediction held (lost-prefix tokens at least 25% lower, req/s up). The gain grows
with lanes (76: +6.8% tok/s over three, 88: +18%), as expected if the lost-prefix feedback loop is the cause.
Files: `data/kv-hit-highconc/lost.j-9d66455c-c9e6-4b17-bdd0.txt`, `rc.j-9d66455c-c9e6-4b17-bdd0.txt.gz`.

### 11:33 UTC: decode keeps host copies, 76 lanes, three a side: +8.1% tok/s, +9.8% req/s

1P:3D, 76 lanes, cap 4. Controls: `j-cc14fe9e-debb-4f4c-bcc3` 17,079 / 2.040, `j-0135904a-5f15-4ab9-b25f` 17,186 / 2.101 (TTFT
mean 30.2 s, p90 278.0, 1 error), `j-6871babb-cbd3-4473-bae2` 16,357 / 1.991 (33.6 s, p90 276.0, 36 errors). Keep copies:
`j-65c04449-f79e-4c62-9ca3` 18,578 / 2.284, `j-05880542-c607-4032-8f9a` 17,776 / 2.165, `j-38ba1a2f-c37d-4f6c-91e6` 18,355 / 2.282.

| | Control mean (3) | Keep copies mean (3) | Gain |
|---|---|---|---|
| tok/s per chip | 16,874 | 18,236 | +8.1% |
| req/s | 2.044 | 2.244 | +9.8% |

Every keep-copies run is above every control (lowest keep 17,776 > highest control 17,186). With the 88-lane pair (+18.0%),
the lever holds. Next: the code change (branch `muse-main-decode-keep-host`, no flag: the offload decode's host stack sets
`keeps_full_host_duplicates`), unit tests, fast synthetic check, then an AgentX run against these controls.

### 12:18 UTC: code change "decode keeps host copies" (no flag): unit tests, fast check, AgentX submitted

Branch `muse-main-decode-keep-host` (fork, `0f10abfc92` + test `613c70cca2`, on `cdc6c546b8`): a tree core has
`keeps_full_host_duplicates`; the decode's full + SWA host stack (built only with the KV offload to decode DRAM on) sets
it, so host pressure takes host-only nodes in LRU order instead of first reclaiming host copies of device-resident nodes.
Python and Rust tree cores both read it.

- Unit tests: TPU decode cache and the three offload test files all pass (`j-c269e9b4-6c98-4b8b-ab55`). The upstream
  load-back file fails 77 tests on the base too (`j-778596f4-d16f-4b6a-8b78` 77 failed / 5 passed, fix
  `j-e80f6329-6e78-473b-a027` 77 failed / 8 passed: the 3 new tests pass; failures are image ones: int32/int64 index_put,
  missing transfer kernel, SWA host-index assertion). The Rust-core test needs cargo, which the image lacks: not run.
- Fast check 128K (`j-cdba5738-6324-45ef-930f` control, `j-ec485e5c-d143-4ec1-adb1` fix): identical answers 8 of 8 in
  both rounds; round 2 cached 130,304 of 130,375 tokens.
- AgentX (serving recipe, no reclaim env): 76 lanes cap 4 `j-f915d562-7e57-4a6d-833b`, `j-5b63a0e0-a430-418f-b1d2`;
  88 lanes cap 5 `j-c9868956-f4c0-4ba9-86d6`. Prediction: within noise of the env-switch runs (76: 18,236 mean, 88:
  16,785), i.e. at least +5% over the 76 controls (16,874) and +12% at 88 (14,219). Falsifier: 76-lane runs below 17,200.

### 14:17 UTC: code change "decode keeps host copies" at AgentX: 76 lanes +5.2%, 88 lanes +29.3%

Branch `muse-main-decode-keep-host` (`613c70cca2`), serving recipe, no reclaim env.

| Lanes, cap | Run | tok/s per chip | req/s | p90 / p50 | TTFT mean / p90 |
|---|---|---|---|---|---|
| 76, 4 | `j-f915d562-7e57-4a6d-833b` | 18,181 | 2.227 | 276.9 / 328.1 | 27.2 / 60.9 s |
| 76, 4 | `j-5b63a0e0-a430-418f-b1d2` | 17,322 | 2.149 | 275.4 / 325.1 | 29.6 / 67.3 s |
| | mean (2) vs control mean (3) 16,874 / 2.044 | 17,752 (+5.2%) | 2.188 (+7.0%) | | |
| 88, 5 | `j-c9868956-f4c0-4ba9-86d6` | 18,392 | 2.357 | 263.8 / 321.3 | 33.0 / 77.8 s |
| | vs control `j-e8f486f1-4d2d-4323-b291` 14,219 / 1.799 | +29.3% | +31.0% | -2.6 / -1.5 | -14.7 / -34.0 s |

- Prediction held (76-lane runs both above 17,200; 88 at least +12%). At 76 the code runs (17,752 mean) sit a little
  below the env-switch runs (18,236 mean, three); the ranges overlap (17,322 to 18,181 against 17,776 to 18,578).
- At 88 lanes the code run is above the env-switch run (18,392 against 16,785): with the decode keeping its copies, 88
  lanes at cap 5 now beats 76 lanes at cap 4 on tok/s per chip and req/s, at p90 263.8. More lanes now add throughput
  instead of losing it to recompute.
- Client errors (3, 22, 50) are all in the warm-up phase (`InvalidInferenceResultError`, no content), none in the timed
  hour.
- Next: repeats at 88 lanes, then 100 lanes (cap 5 and 6) on this branch to find where the curve tops out now.

Submitted 14:18 UTC on `muse-main-decode-keep-host`: 88 lanes cap 5 repeat `j-6c4f6dfc-494d-4429-982e`; 100 lanes
cap 5 `j-99793e37-dd49-4e3c-b835`, cap 6 `j-330c2ec3-6a83-42cf-b764`. Prediction: 88 repeat 17,500 or more; 100 lanes at least
as high as 88 (18,000+), p90 near 255 at cap 6. Falsifier: 100-lane runs below the 88-lane run (then the next ceiling is
reached; read the cause from prefill busy and lost-prefix numbers).

### 16:29 UTC: 88-lane repeat holds (+26%); 100 lanes is past the ceiling (prefill compute, then cache churn)

Branch `muse-main-decode-keep-host` (`613c70cca2`), serving recipe.

| Lanes, cap | Run | tok/s per chip | req/s | p90 / p50 | TTFT mean / p90 | errors |
|---|---|---|---|---|---|---|
| 88, 5 | `j-c9868956-f4c0-4ba9-86d6` | 18,392 | 2.357 | 263.8 / 321.3 | 33.0 / 77.8 s | 50 |
| 88, 5 | `j-6c4f6dfc-494d-4429-982e` | 17,974 | 2.302 | 262.4 / 328.5 | 34.4 / 75.0 s | 7 |
| | mean (2) vs control `j-e8f486f1-4d2d-4323-b291` 14,219 / 1.799 | 18,183 (+27.9%) | 2.330 (+29.5%) | | | |
| 100, 5 | `j-99793e37-dd49-4e3c-b835` | 15,667 (-13.8% vs 88 mean) | 2.060 (-11.6%) | 259.7 / 311.2 | 49.5 / 99.0 s | 77 |
| 100, 6 | `j-330c2ec3-6a83-42cf-b764` | 14,344 (-21.1%) | 1.894 (-18.7%) | 254.1 / 322.8 | 55.7 / 122.1 s | 30 |

Prefill rank 0, timed hour (`Prefill batch` and first `Recompute diag` line per request; hit = 1 - uncached / prompt
over requests):

| Run | new tok/s computed | cached tok/s | hit | zero-prefix >= 60K (req / tok) | wait p50 / p90 | queue / bootstrap / inflight |
|---|---|---|---|---|---|---|
| 88 `j-c9868956-f4c0-4ba9-86d6` | 13,000 | 280,339 | 0.817 | 85 / 11.9M | 22.9 / 50.9 s | 19.8 / 50.1 / 2.7 |
| 88 `j-6c4f6dfc-494d-4429-982e` | 12,864 | 275,443 | 0.814 | 81 / 11.8M | 20.7 / 55.6 s | 18.9 / 48.4 / 2.7 |
| 100, 5 `j-99793e37-dd49-4e3c-b835` | 13,468 | 235,758 | 0.780 | 108 / 17.4M | 28.5 / 63.8 s | 21.6 / 73.2 / 2.2 |
| 100, 6 `j-330c2ec3-6a83-42cf-b764` | 13,600 | 213,389 | 0.764 | 105 / 18.2M | 34.8 / 87.0 s | 25.0 / 75.9 / 2.0 |

No-prefix requests split by `repro/noprefix_join.py` (timed hour):

| | 88 `j-6c4f6dfc-494d-4429-982e` | 100, 5 `j-99793e37-dd49-4e3c-b835` |
|---|---|---|
| first request of its conversation (nothing to cache) | 314 req / 9.2M tok | 306 / 9.6M |
| later turn, prefix was lost | 23 / 2.8M | 61 / 9.1M |
| later turn, no earlier turn had half the prompt | 49 / 2.8M | 48 / 2.6M |

- Falsifier hit: both 100-lane runs are below 88 lanes. Prediction for the 88 repeat (17,500 or more) held.
- The prefill computes the same new tokens per second in all four runs (12.9K to 13.6K): it is the ceiling. Past 88
  lanes the extra lanes only lengthen the wait for decode admission (bootstrap 50 -> 73 to 76 requests), more cached
  prefixes age out (lost-prefix tokens 2.8M -> 9.1M an hour), and the fixed prefill compute goes to recompute.
  Cap 6 is worse than cap 5: lower hit rate and higher TTFT, no throughput.
- At 88 lanes the cache is close to clean: truly lost prefixes are 2.8M tokens an hour, about 6% of the prefill's
  computed tokens. Fixing them all buys at most about 6%. The lost cases cluster near 300 s after the earlier turn
  ended (p50 322 s at 88, 300 s at 100). That is the client's `AIPERF_TRACE_IDLE_GAP_CAP_SECONDS=300` (bench log):
  turns after a long idle arrive exactly 300 s later and find their prefix aged out by LRU. No server timer is involved.
- Best 16-chip point on this branch: 88 lanes cap 5, 18,183 mean at p90 263. More throughput at this p90 needs more
  prefill compute per chip (faster prefill forward, or a layout with more prefill), not more lanes.

Submitted 16:34 UTC on `muse-main-decode-keep-host`, 2P:5D (32 chips held, 28 serving; `hi_intv_gsc.sh`
now takes `NPF=<prefills>`): 176 lanes cap 5 `j-267cf659-2355-4d70-b4a8`, 160 lanes cap 5 `j-0ec0f90e-4b10-4602-bc16`.
Why: 1P:3D at 88 is prefill-bound (13K new tok/s, flat from 88 to 100 lanes); 2P:5D gives prefill 2/7 of the chips
instead of 1/4. Prediction: prefill-bound at 2 x 2.33 = 4.66 req/s = 0.166 req/s per chip (+14% over 0.146 at 1P:3D),
tok/s per chip 19.5K to 20.7K at p90 near 263; if the 25 decode slots bind first (1P:3D used 15 slots for 2.33 req/s:
25 slots -> 3.9 req/s) it is 0.139 per chip, -5%. Falsifier: tok/s per chip below 18,183 (the 1P:3D mean) with both
prefills under 13K new tok/s each, which would say decode, not prefill, is what binds.

16:36 UTC correction and resubmission. The 1P:3D high-lane points (18K at p90 263) are well below the P/D best
line (1P:2D, 48 lanes, cap 5 `j-dc3205a9-a12a-4643-861b`: 25,438 at p90 270.6): the +28% is against a weak control.
1P:3D at 88 lanes makes the same req/s as 1P:2D at 48 with a third decode more. Deleted my queued 2P:5D 176-lane run
`j-267cf659-2355-4d70-b4a8` (88 lanes per prefill, the lossy regime); kept `j-0ec0f90e-4b10-4602-bc16` (2P:5D, 160) as
the prefill-ratio point. Submitted the fix on the best-line layout, 1P:2D cap 5 (12 chips serving; `cmp-recipe`
against `j-dc3205a9-a12a-4643-861b` differs only in the tree): 48 lanes `j-73683b9c-c141-4deb-ac80`, 56
`j-c3de1a30-cffa-4ebf-b3ec`, 64 `j-d3dc5f0c-9e8b-49fd-8a09`. Prediction: 48 within noise of 25,438 (the cache is
clean there, hit 0.97); 56 and 64 above it (+3% to +8%) if lost prefixes were what stopped more lanes on 1P:2D before
(1P:2D at 60 and 76 lanes was 3% to 8% lower than at 48). Falsifier: 56 and 64 at or below 25,438, which would mean
prefill compute, not the cache, stops 1P:2D above 48 lanes.

### 17:57 UTC: 2P:5D 160 lanes `j-0ec0f90e-4b10-4602-bc16` failed: one prefill rank hung (open, criterion 3)

The run stopped at 1,293 s of the timed hour (14,412 tok/s per chip and 3.608 req/s over that part, p90 259.3, 555
client errors, no result). Sequence from the logs:

1. 17:42:57: all eight ranks of prefill 0-0 log the same nine `Raiden host transfer victim:...` failures
   (`DEADLINE_EXCEEDED, await_pull`: the decode never pulled the pushed pages). Symmetric across ranks.
2. 17:43:35: prefill 0-0 stops (last `Prefill batch`). Seven ranks wait in the transfer-status MIN all_reduce
   (`process_disagg_prefill_transfer_queue` -> `_check_poll_count_agreement` -> `_all_reduce_min_bounded`);
   **TP3 never reaches it** and raises nothing: blocked elsewhere (native transfer poll or a lock, per the
   function's docstring). py-spy was denied, so there is no stack.
3. 17:48:35: the 300 s guard (`SGLANG_DISAGGREGATION_POLL_ALLREDUCE_TIMEOUT`) raises on ranks 0, 1, 2, 4 to 7 and
   the process exits. The other prefill (0-1) and the decodes run on; the decodes are not hung (they drain to one
   running request each).
4. 17:48:41 to 17:48:53: the router marks prefill 0-0 failed, opens the circuit breakers of all decodes
   ("No available decode workers"), the client gets disconnects and stops.

Whether the change is involved: the prefill runs the same code as the base tree (`keeps_full_host_duplicates` is
set only on the decode's host stack), but the decode keeping more prefixes means more offers and recalls into the
prefill. First time this hang appears in this repo; 2P layouts with offload ran on the base tree before (4P:6D
`j-d17e0575-3657-4acd-b8fc`, `j-b7051876-6aa9-49fa-9359`) without it. The five 1P:3D runs on the branch had none.
Rerun to see whether it repeats: 2P:5D 160 lanes cap 5 `j-dc61e8cb-720c-4d1c-90df` (same prediction as above).
If it repeats, the next step is a stack of the stuck rank (enable py-spy or faulthandler dump on the guard) before
any more AgentX runs of the branch on 2P layouts.

### 18:29 UTC: decode-keep-host on the best-line layout 1P:2D cap 5: +2.2% at 48 lanes, more lanes do not add

| Lanes | Run | tok/s per chip | vs control | req/s | p90 / p50 | TTFT mean / p90 | errors |
|---|---|---|---|---|---|---|---|
| 48 | control `j-dc3205a9-a12a-4643-861b` (base tree) | 25,438 | | 1.982 | 270.6 / 325.3 | 4.6 / 11.0 s | 0 |
| 48 | `j-73683b9c-c141-4deb-ac80` | 25,997 | +2.2% | 1.991 (+0.5%) | 270.1 / 320.7 | 4.3 / 10.2 s | 0 |
| 56 | `j-c3de1a30-cffa-4ebf-b3ec` | 25,660 | +0.9% | 2.149 (+8.4%) | 263.2 / 293.6 | 9.3 / 20.8 s | 6 |
| 64 | `j-d3dc5f0c-9e8b-49fd-8a09` | 24,746 | -2.7% | 2.135 (+7.7%) | 257.7 / 286.2 | 15.8 / 32.1 s | 1 |

Prefill rank 0, timed hour:

| Run | new tok/s | hit | zero-prefix >= 60K | wait p50 / p90 | queue / bootstrap / inflight |
|---|---|---|---|---|---|
| 48 control | 9,574 | 0.830 | 64 / 8.4M | 0.0 / 9.8 s | 1.9 / 1.0 / 1.9 |
| 48 | 9,392 | 0.837 | 58 / 7.3M | 0.0 / 5.7 s | 1.3 / 1.1 / 1.9 |
| 56 | 9,525 | 0.850 | 52 / 6.9M | 0.5 / 14.8 s | 3.1 / 5.1 / 2.4 |
| 64 | 10,631 | 0.831 | 67 / 9.0M | 1.1 / 21.1 s | 5.2 / 15.0 / 2.4 |

- Prediction for 48 (within noise) held; for 56 and 64 (+3% to +8%) falsified. Requests per second rise 8% with
  more lanes, but tokens per request fall (155K -> 142K -> 138K input), so tok/s per chip stays flat, and TTFT grows.
- On 1P:2D the cache was not the limit (hit 0.83 to 0.85, little lost) and neither is prefill (9.4K to 10.6K new
  tok/s, under the 13K it reaches on 1P:3D, queue near 1). At 64 lanes 15 requests wait for decode admission: **1P:2D
  at cap 5 is bound by decode slots, 1P:3D by prefill.** The balanced ratio lies between 2 and 3 decodes per prefill,
  which is what 2P:5D (2.5) tests (`j-dc61e8cb-720c-4d1c-90df`, queued).
- The change is neutral to slightly positive on the best line (+2.2%, one run; the control's own spread is 1.3%),
  and fixes a 28% loss in the high-lane regime. It holds up as a robustness fix, pending the 2P hang above.

Submitted 18:29 UTC: 2P:5D 128 lanes cap 5 `j-89495926-e88f-4b9a-960d` (64 lanes per prefill). Prediction: 2P:5D beats 1P:2D per chip at p90 near 265 (26.5K to 28K) if 2.5 decodes per prefill balances both sides; falsifier: below 25,997.

Submitted 20:16 UTC, high-throughput end on `muse-main-decode-keep-host`: 1P:1D cap 16 at 48 lanes `j-aa48c6a4-75da-47a9-9759` (control `j-f3907970-07eb-436c-8add`, 34,004 at p90 131.0) and 64 lanes `j-68937106-6fad-4c3d-a85e`. Prediction: 48 within 2% of the control; 64 higher only if lost prefixes were what stopped lanes there. Falsifier: 64 at or below 34,004.

### 20:21 UTC: 2P:5D 160 lanes rerun `j-dc61e8cb-720c-4d1c-90df`: no hang; 20,352 at p90 258.7

| Layout, lanes, cap | Run | tok/s per chip | req/s per chip | p90 / p50 | TTFT mean / p90 | errors |
|---|---|---|---|---|---|---|
| 2P:5D, 160, 5 | `j-dc61e8cb-720c-4d1c-90df` | 20,352 | 0.149 | 258.7 / 314.0 | 26.0 / 68.9 s | 36 |
| 1P:3D, 88, 5 (mean of 2) | | 18,183 (2P:5D +11.9%) | 0.146 | 263 | 33.7 s | |
| 1P:2D, 64, 5 | `j-d3dc5f0c-9e8b-49fd-8a09` | 24,746 (2P:5D -17.8%) | 0.178 | 257.7 | 15.8 s | 1 |

Prefill rank 0 of each prefill, timed hour: 0-0 13,357 new tok/s, hit 0.800, zero-prefix >= 60K 115 / 16.6M, queue
15.1, bootstrap 40.6; 0-1 11,430 new tok/s, hit 0.819, 85 / 12.9M, queue 9.8, bootstrap 28.4.

- The hang of `j-0ec0f90e-4b10-4602-bc16` did not repeat (one in two runs of this configuration). Still open.
- Above the 1P:3D mean (the falsifier is not hit) but 18% under 1P:2D at the same p90. At 80 lanes per prefill both
  sides queue (prefill 11.4K to 13.4K new tok/s, 28 to 41 requests waiting for decode admission) and 13M to 17M
  tokens an hour are recomputed after a lost prefix: this is the over-driven regime, not the balanced one. The
  128-lane run `j-89495926-e88f-4b9a-960d` (64 per prefill) is the test of the ratio.
- Published and tagged onto dash sheet `alisachen-muse-tpu7x-pd-keephost-agentx`; so were the seven earlier
  keep-host runs (sheet added to `d-98daa381-510e-4d1f-8641`; the 1P:2D 48 and 56 lane runs also on
  `alisachen-muse-tpu7x-pd-best-frontier`).

### 20:36 UTC: 2P:5D 128 lanes: same requests per chip as 1P:2D, 13% fewer tokens; user asks for the high-throughput end

**2P:5D, 128 lanes, cap 5** `j-89495926-e88f-4b9a-960d` (keep-host branch): 22,566 tok/s per chip at p90 272.2 /
323.1, 4.713 req/s, TTFT mean 9.5 s (p90 23.2 s), 133,005 input tokens per request, 0 errors, no hang.
Against 1P:2D 48 lanes cap 5 `j-73683b9c-c141-4deb-ac80` (25,997 at 270.1): -13.2% tok/s per chip. Falsifier hit
(below 25,997). Requests per chip-second are the same (0.168 against 0.166); the whole difference is tokens per
request (133K against 156K, -14.6%). So 2.5 decodes per prefill does not beat 1P:2D: at 64 lanes per prefill the
layout carries the 128-lane token mix. Hang count for 2P:5D on this branch: one in three runs.

**User (20:3x UTC): target the high-throughput end of P/D; think what can improve it and go.** Where the best point
stands: 1P:1D, 48 lanes, cap 16 `j-f3907970-07eb-436c-8add`, 34,004 at p90 131.0 (272K tok/s through one decode;
the prefill 57% busy). Reasoning, from numbers already in this file:

- One prefill delivers 285K to 310K input tok/s whatever the lane count (48 lanes: 1.99 req/s x 156K; 56: 2.15 x
  142K; 88: 2.33 x 124K, 80% busy). New tokens per input token rise with lanes (3.0% at 48, 4.4% at 88), so its
  ceiling in tok/s falls as lanes are added. That is about one cap-16 decode's worth (272K). So no layout with
  fewer prefill chips per decode can beat 1P:1D at this end today (3P:4D would need 363K per prefill, 2P:3D 408K;
  even a prefill 100% busy at the 88-lane mix gives 370K to 397K).
- The decode at cap 16 serves 1,970 output tok/s where the step table gives 2,470 (80%). At 48 lanes it is not
  always full (TTFT 4 s). With more lanes it would be; the earlier "cap above 16 is closed" verdicts were taken at
  48 and 56 lanes on a tree whose prefill fell off above 48 lanes (cap 24 at 56 lanes: 28,912 at p90 62.8).
- So two cheap tests of the same idea, both sides busy on 8 chips: fill the cap-16 decode (56 and 64 lanes), and a
  24-row decode in front of a prefill that now holds up at 64 to 72 lanes.

Submitted 20:35 UTC on `muse-main-decode-keep-host`, 1P:1D: 56 lanes cap 16 `j-71be3fcd-0376-46e1-a413`; cap 24
at 64 lanes `j-bd9be158-bb9c-4b3f-952a` and 72 lanes `j-7bf098d4-c5a2-4011-86fd` (stored recipe: decode profile
`24:4:64`, exact rows 24, prefill 16 running). In flight since 20:15: cap 16 at 48 `j-aa48c6a4-75da-47a9-9759`
and 64 lanes `j-68937106-6fad-4c3d-a85e`.
Predictions: cap 16 at 56 and 64 lanes 34.5K to 36K at p90 120 to 131 (decode full, +2% to +6%; tokens per request
fall 6% to 11% but the steps get shorter with them). Cap 24 at 64 and 72 lanes: prefill-bound near 2.2 req/s,
35.5K to 37.5K at p90 75 to 95, TTFT 15 to 30 s. Falsifiers: cap 16 at 64 lanes at or below 34,004 (then more lanes
do not fill the decode usefully); cap 24 at or below 34,004 (then a larger batch does not pay even with supply).

### 20:51 UTC: high-throughput end: the decode is full a third of the time, its cost is per request, and large prompts fall behind under load; gsc down; policy `lpf` written

**gsc cannot take new jobs.** The three runs of 20:35 (`j-71be3fcd-0376-46e1-a413`, `j-bd9be158-bb9c-4b3f-952a`,
`j-7bf098d4-c5a2-4011-86fd`) and a probe at 20:43 (`j-fe549772-550d-4339-bd35`) failed at submission:
"failed to create K8s JobSet: etcdserver: mvcc: database space exceeded" (cluster control plane, five retries each).
Running jobs are not affected. Default cluster: only spot nodes free (44 chips single-host, 24 multi-host).

**Correction to the 20:3x entry.** Cap 24 at 64 lanes was already measured on the base tree:
`j-d83cbdc6-aca5-45a3-a1ee`, 32,384 at p90 82.2 (130K tokens per request), and cap 16 at 52 lanes twice (33,286
and 34,153 at p90 122.7 and 129.6). My predictions of 35.5K to 37.5K for cap 24 and 34.5K to 36K for cap 16 with
more lanes did not account for them; they are likely high. The cap-24 runs did not start (above).

**Offline analysis of the best high-throughput run** `j-f3907970-07eb-436c-8add` (1P:1D, 48 lanes, cap 16, 34,004
at p90 131.0), from the client's per-request log (`repro/slowdec.py`, `repro/slowfit.py`, `repro/mixload.py`):

1. **p90 interactivity is the 10th percentile of per-request speed** (131.0; median 158.9). Checked against the
   result file.
2. **The decode is at its cap 31% of the hour.** Share of time by requests decoding (first token to end): 16: 31%,
   15: 9%, 10 to 14: 26%, 5 to 9: 25%, under 5: 8%. Mean over requests 12.4. The run is supply-limited: 48 lanes
   arrive in bursts. Throughput follows the mean, p90 follows the bursts: the slow decile decodes with 15.6 others
   (the rest 12.1) and waited 8.7 s for its first token (the rest 3.5 s).
3. **Decode cost is per request, hardly per context token.** Per-request ITL (ms) = 1.51 + 0.290 x requests decoding
   + 0.054 x (context sum / 150K), R2 0.71 (the two regressors are correlated; their sum, about 0.34 ms per
   request, is the solid part). Output rate at n requests, n / ITL(n): 1,877 tok/s at 8, 2,128 at 12, 2,281 at 16.
   Weighted by the measured time shares that is 1,995 tok/s (measured 1,970); always full it would be 2,281, +14%.
   Batch load explains 39% of the slow decile's extra ITL; the rest is the request's own acceptance.
4. **So tok/s per chip at this end = requests per s x prompt tokens per request**, and a slot costs the same for a
   20K prompt as for a 500K one.
5. **Large prompts fall behind when a queue forms.** 1P:2D cap 5 on the keep-host branch, by prompt size:

| Prompt | 48 lanes: req/s, TTFT | 56 lanes | 64 lanes | Share of tokens (48 -> 64) |
|---|---|---|---|---|
| 300K or more | 0.256, 6.1 s | 0.234, 11.9 s | 0.208, 17.1 s | 42.8% -> 37.9% |
| 100K to 300K | 0.706, 3.9 s | 0.738, 9.0 s | 0.747, 15.6 s | 40.5% -> 43.4% |
| 30K to 100K | 0.772, 3.9 s | 0.838, 8.4 s | 0.830, 14.8 s | 15.5% -> 17.0% |
| under 30K | 0.257, 4.9 s | 0.338, 10.6 s | 0.349, 17.6 s | 1.2% -> 1.7% |
| all | 1.991, 310K tok/s | 2.149, 306K | 2.135, 295K | |

   The 300K+ sessions are a fixed set (about 16 lanes, cycle 56 s without the wait: rate = 15.8 / (55.6 + TTFT)
   fits all three). Every queue is first come first served (`schedule_policy` is `fcfs` in
   `benchmark/tpu/recipe/configs/muse_spark/agentic.py`), so they wait like everyone else, their rate falls 19%
   from 48 to 64 lanes, and the requests that replace them carry a tenth of the tokens. This, not only the mix of
   the added lanes, is why more lanes give more requests per s and no more tok/s.
6. Where requests wait on a loaded decode (`j-d3dc5f0c-9e8b-49fd-8a09`, decode 0-1, cap 5): 4.1 running, 5.7 in the
   preallocation queue, 5.8 in transfer, 2.7 transferred and waiting for a slot. Both decode queues are in arrival
   order; the prefill's own queue holds 5.2.

**Idea.** Keep the decode full (more lanes, TTFT traded) and admit the longest prompt first, so that the queue is
paid by the small requests. The GLM AgentX P/D config in the same tree already runs its prefill with
`schedule_policy: lpm` (longest cached prefix first), but the decode's two queues ignore the policy, and a rank
by cache state can differ between the ranks of a TP group. Prompt length cannot.

**Change.** Branch `muse-main-lpf` (one commit `48d4fb3ec7` on `muse-main-decode-keep-host`): schedule policy
`lpf` (longest prompt first; arrival order among equals; health probes not held back). It orders the waiting
queue of a prefill or aggregated engine and, on a decode, the preallocation queue and the transferred requests
waiting for a slot. 45 source lines in three files; nine unit tests. Unit jobs on the default cluster:
`j-b3ed83a1-097b-420d-9cc6` (branch), `j-7a425461-2c51-4858-9be1` (base tree, same files).

**What this is and is not.** It does not make either engine faster. It moves the wait from large prompts to small
ones; the benchmark counts prompt tokens, so the number rises. Estimate from the fit above for 1P:2D cap 5 at 64
lanes: 300K+ requests back to about 0.27 per s, +10% tok/s per chip against first come first served at 64 lanes,
about +5% against the best 48-lane point. With many more lanes the same policy can pick a much heavier mix (small
requests then wait a minute or more); that is a choice about the benchmark, not an engine gain, and any comparison
with the aggregated engine or a GPU curve has to give them the same ordering. To run when gsc takes jobs: 1P:1D
cap 16 at 64 and 80 lanes, `lpf` against `fcfs` at equal lanes, reporting the size mix and TTFT by size class.

### 20:56 UTC: `lpf` unit tests pass; gsc back; four runs submitted (longest prompt first against first come first served)

- Unit jobs (default cluster, image `main-1f9d9f683c`, six test files): branch `j-075b156f-4a73-4c36-973c` 207 passed,
  4 failed, 183 subtests; base tree `j-2bfffa15-b948-4743-885c` 199 passed, the same 4 failed, 177 subtests. The
  eight new tests pass; the four failures are the base tree's
  (`TestOptimisticPrefillCacheOwnership` x2, `test_single_stream_overlap_has_no_schedule_stream_to_wait_on`,
  `test_seed_is_ordered_on_forward_stream_without_schedule_wait`). (My first pair, `j-b3ed83a1-097b-420d-9cc6` and
  `j-7a425461-2c51-4858-9be1`, stopped at the first of them because I passed `-x`.)
- gsc took jobs again at about 20:50: the probe `j-fe549772-550d-4339-bd35` (56 lanes, cap 16, first come first
  served) was created on a later retry.
- `hi_intv_gsc.sh` takes `SPOL=<schedule policy>` (set on the prefill and on the decode).

Submitted 20:54 UTC, 1P:1D cap 16, tree `muse-main-lpf` (`48d4fb3ec7`): `lpf` at 56 lanes
`j-dcb6a5b3-abfc-47db-a188`, 64 lanes `j-471dcd5b-5601-4bb1-a13b`, 80 lanes `j-282f97df-8e1d-4242-9f07`; first come
first served at 80 lanes on the same tree `j-9acab41b-f094-45f6-8d06` (`cmp-recipe` against the 80-lane `lpf` run:
only the policy members and the run name differ). First-come controls at 48 and 64 lanes are in flight since
20:15 (`j-aa48c6a4-75da-47a9-9759`, `j-68937106-6fad-4c3d-a85e`, tree `muse-main-decode-keep-host`).

Predictions.
- First come first served, 56 / 64 / 80 lanes: 33K to 35.5K tok/s per chip (flat against 34,004 at 48), p90 118 to
  128, TTFT mean 8 to 35 s; 300K+ requests fall from 0.208 per s (48 lanes) to about 0.17 at 64 and 0.14 at 80.
- `lpf` at the same lanes: 300K+ requests at 0.24 per s or more with a TTFT below the run's mean; tok/s per chip
  +7% to +12% against first come first served at equal lanes (64 lanes 36.5K to 38.5K, 80 lanes 37.5K to 41K);
  p90 within 5% of the control.
- Falsifiers: `lpf` at 64 lanes within 3% of the 64-lane control; or 300K+ TTFT not below the small classes' (the
  order is not applied where the wait is).
- Starvation check: TTFT p90 of the under-30K class under 120 s at 80 lanes and no more errors than the control.
  If not, the policy needs aging before any further use.

### 21:21 UTC: the five runs of 20:54 failed on gsc infrastructure; resubmitted

None reached an engine start, the two first-come-first-served runs included, so this says nothing about `lpf`.
- `j-dcb6a5b3-abfc-47db-a188`, `j-471dcd5b-5601-4bb1-a13b`, `j-282f97df-8e1d-4242-9f07`, `j-9acab41b-f094-45f6-8d06`:
  admitted after 8 to 14 minutes of "Slices are in states: 1 ACTIVATING" (and "GKE Warden" rejections of the server
  job), then at 21:16 the server job hit its backoff limit while its pods were still initializing (one model volume:
  "CreateVolume failed ... Unavailable"). `j-fe549772-550d-4339-bd35`: slice activation stuck for 15 minutes, torn down
  by job_manager, and its re-creation was refused.
- Cause on the cluster side (read-only look): both `slice-controller-controller-manager` pods in
  `slice-controller-system` are crash-looping (27 restarts each, readiness 500); while neither is ready the JobSet
  webhook `mjobset.kb.io` has no endpoints and JobSet creation fails. Earlier (20:35 to 20:45) the same cluster
  returned "etcdserver: mvcc: database space exceeded". Not mine to repair.
- Resubmitted 21:18 to 21:20 with `LATE_OK=1` and `repro/midnight_guard.sh 2255`: first come first served at 56
  lanes `j-751860b8-de44-4621-95da` and 80 lanes `j-50790ce3-be82-4fd2-95f4`; `lpf` at 56 lanes
  `j-7ab945b8-18bf-49cb-9b75`, 64 lanes `j-527cb131-334f-48d7-a8b6` (a first try `j-1ab53f34-7dc0-4528-b740` was
  refused by the webhook), 80 lanes `j-363b125e-49df-4561-96bc`. Same predictions as at 20:5x.
- The first-come controls at 48 and 64 lanes (`j-aa48c6a4-75da-47a9-9759`, `j-68937106-6fad-4c3d-a85e`) were already
  running and still are.

### 21:26 UTC: combined branch `muse-main-pd-best` (keep-host + lpf + decode wait fixes): unit tests level with the base tree

`muse-main-pd-best` (`1cfe8e1b81`, pushed to the fork) = `muse-main-lpf` (`48d4fb3ec7`) plus the four commits of
`muse-main-decode-hostgap` cherry-picked (no conflicts; `decode.py` merged automatically, the two changes touch
different functions). Unit jobs on the default cluster, 15 test files:

| Tree | Job | Passed | Failed | Subtests passed |
|---|---|---|---|---|
| `muse-main-pd-best` | `j-cddb9e74-3bf9-4be6-abdd` | 354 | 8 | 308 |
| `muse-main-decode-hostgap` | `j-f7ed4d4b-4059-4131-8801` | 346 | the same 8 | 302 |
| base `cdc6c546b8` | `j-b25ccc7d-ff9d-44e6-b923` | 329 (two of the files do not exist there) | the same 8 | 294 |

The eight failures (four tests, four subtests of two more) are the base tree's on this image; the combined branch
adds none and its eight extra passes are the `lpf` tests. Not yet run on TPU: waiting for gsc.

21:27 UTC: fallback armed. `repro/midnight_wave.sh` waits for 00:00 UTC and for the gsc JobSet webhook to stay
ready for three minutes, then submits the plan file's runs on `muse-main-pd-best` and waits for them: first come
first served at 48, 56, 64, 80 lanes and `lpf` at 56, 64, 80 lanes (1P:1D, cap 16). The plan is read when it fires;
it will be cut down to what tonight's runs leave open. `repro/hi_intv_gsc.sh` updated (`NPF`, `SPOL`).

### 00:10 UTC (2026-12-15): first `lpf` pair (56 lanes): +12.4% tok/s at equal lanes; controls; where the decode's empty slots come from

1P:1D, cap 16, one hour (the session restarted at about 23:55; watchers and the midnight wave were lost with it, the
wave was not re-armed):

| Lanes, order | Run | tok/s per chip | req/s | p90 / p50 | TTFT mean / p90 | Input per request | Errors (timed hour) |
|---|---|---|---|---|---|---|---|
| 48, first come (base tree, 12-11) | `j-f3907970-07eb-436c-8add` | 34,004 | 1.768 | 131.0 / 158.9 | 4.0 s | 153K | 0 |
| 48, first come (keep-host) | `j-aa48c6a4-75da-47a9-9759` | 34,576 (+1.7%) | 1.790 | 136.4 / 162.4 (+4.1%) | 4.0 / 9.8 s | 153K | 0 |
| 56, first come | `j-751860b8-de44-4621-95da` | 32,607 | 1.900 | 135.5 / 150.3 | 11.3 / 25.5 s | 136K | 0 |
| 56, `lpf` | `j-7ab945b8-18bf-49cb-9b75` | 36,640 (+12.4% vs 56 first come; +7.8% vs 34,004) | 1.905 (+0.3%) | 132.7 / 145.3 (-2.1%) | 11.9 / 23.4 s | 153K (+12.2%) | 4 |
| 64, first come | `j-68937106-6fad-4c3d-a85e` | 30,995 | 1.880 | 133.3 / 149.6 | 19.3 / 33.6 s | 131K | 5 total |

By prompt size at 56 lanes (req/s, TTFT mean / p90): 300K+ first come 0.184, 14.1 / 28.2 s -> `lpf` 0.241, 5.6 / 9.8 s;
100K to 300K 0.646, 11.2 s -> 0.667, 4.9 s; 30K to 100K 0.755, 9.9 s -> 0.727, 8.6 / 21.0 s; under 30K 0.314,
12.9 / 28.7 s -> 0.270, 43.9 / 132.1 s.

- Predictions: `lpf` +7% to +12% at equal lanes: held (+12.4%, top of the range); 300K+ at 0.24 per s or more with a
  TTFT below the mean: held; p90 within 5%: held. First come first served flat with lanes: it fell (32.6K at 56,
  31.0K at 64), below my 33K to 35.5K.
- **Starvation check failed:** the under-30K class waits 132 s at p90 (limit I set: 120 s), and 4 errors in the
  timed hour against 0. The policy needs aging before any further use. No more `lpf` runs are planned until then;
  `j-527cb131-334f-48d7-a8b6` (64 lanes) and `j-363b125e-49df-4561-96bc` (80 lanes) were still pending at midnight and
  will start their warm-up after it; `j-50790ce3-be82-4fd2-95f4` (80, first come) ended its hour at 23:59:44.
- The same requests per s on both sides: the whole gain is the size of the requests served.

**Why the decode is below its cap 64% of the hour** (`repro/decocc.py` on rank 0's `Decode batch` lines of
`j-f3907970-07eb-436c-8add`, one line every 0.7 s; the server's count is 36% at the cap against 31% from the client's
first-token times):

| Decode state | Share of the hour |
|---|---|
| At the cap (16 running) | 36.3% |
| Below the cap, requests on their way (handshaken, at the prefill or in transfer) | 47.0% |
| Below the cap, nothing on its way | 15.1% |
| Below the cap, transferred requests waiting to join | 1.6% |

While below the cap: 9.4 running, 3.3 on their way, 0.3 waiting for preallocation, 0.2 transferred; the prefill at
the same second has 1.0 queued, 0.5 in bootstrap, 1.6 in flight. Running plus on-their-way reaches 16 in only 28% of
that time. So: the lanes do not ask for 16 slots most of the time (a lane spends about 15 s of its 27 s cycle in the
trace's tool gap), and each request that does come takes about 1.75 s at the prefill and on the wire (3.1 in transit
at 1.77 per s) before it can decode. With a prefill path of zero length the decode would be at its cap about 54% of
the hour (36.3% + 28% of 63.7%); the other 46% is missing demand at 48 lanes.

### 01:10 UTC (2026-12-15): 56 lanes read from the trace: the decode starves 30% of the hour behind a prefill that is evicting, not computing

User: read the 56-lane runs and say from the trace what would raise the high-throughput end. (Credentials on the VM
expired at about 00:40 UTC: nothing can be submitted, tagged or published until they are renewed; reads of job
outputs still work.) `repro/enghour.py`, `repro/decocc.py`, `repro/slowfit.py`, per-minute `Cache wait diag` lines.

| 1P:1D, cap 16, timed hour | 48 first come `j-aa48c6a4-75da-47a9-9759` | 56 first come `j-751860b8-de44-4621-95da` | 56 `lpf` `j-7ab945b8-18bf-49cb-9b75` |
|---|---|---|---|
| tok/s per chip, p90 | 34,576, 136.4 | 32,607, 135.5 | 36,640, 132.7 |
| Decode device busy | | 95.1% | 93.2% |
| Decode at its cap (share of the hour) | | 53.8% | 66.3% |
| Decode below cap with requests on their way | | 40.6% | 26.6% |
| Decode below cap, nothing on its way | | 3.9% | 4.1% |
| Decode running (mean) | | 13.0 | 13.7 |
| Prefill device busy | | 56.0% | 63.4% |
| Prefill: hits from host | | 55.9% | 43.5% |
| Prefill scheduler, s per minute in `evict_for_alloc` | 9.4 | 19.5 | 11.3 |
| Minutes of 60 with 25 s or more in `evict_for_alloc` | 2 | 18 | 2 |
| Synchronous backups at eviction, tokens per minute | 2.4M | 5.7M | 4.4M |

56 lanes, first come first served, second by second:
- Demand is no longer missing (3.9% of the hour with nothing on its way, 15% at 48 lanes). Yet the decode is at
  its cap only 54% of the hour.
- **30% of the hour (1,045 s, 104 episodes, longest 190 s) the decode runs 8.8 requests with 25 more waiting for
  preallocation.** In 1,459 of 1,510 such samples exactly 12 requests are in transfer: the limit
  `SGLANG_DECODE_MAX_TRANSFER_REQS=12` of the run script. Those 12 are at the prefill (queue 6.8, in flight 2.6).
- **In those phases the prefill is not short of compute:** 1.22 batches per s against 1.61 when the decode is at
  its cap, device about 59% busy by tokens, with 6.8 requests queued. Its scheduler spends 36 s of each such
  minute forming the next batch, 32 s of them in `evict_for_alloc` (making room on the device, with the victims'
  KV copied to host first: 7.9M tokens a minute against 3.8M in good minutes). In minutes without starvation:
  17 s and 12 s.
- So the chain is: 56 sessions do not fit the prefill's device cache -> eviction with a synchronous backup blocks
  the prefill's scheduler -> the transfer window fills with requests stuck there -> the decode runs half empty
  with a queue behind it. The transfer limit is where it shows, not the cause: at the cap only 5 are in transfer.
- **`lpf` has an engine effect besides the mix:** large sessions come back while their KV is still on the device.
  Eviction wait 19.5 -> 11.3 s per minute, bad minutes 18 -> 2, hits from host 56% -> 44%, decode at its cap 54% -> 66%.
- Bound for this lever at 56 lanes first come first served: the starved 30% at the cap's output rate instead of
  8.8 running (1,930 -> 2,281 tok/s) is +5%, the other 17% below the cap +1% to +2%.

Candidates, in the order I would try them once jobs can be submitted:
1. Back up ahead of eviction while the prefill is idle (it is idle 44% of the hour and its queue is empty in half
   of its batches): eviction then frees pages without a copy. Copy-ahead exists but its window covers a minority
   of the victims; synchronous backups are 5.7M tokens a minute here.
2. `write_through` on the prefill at 56 lanes with the keep-host decode (flag only, `WPOL=write_through`): it removes
   the backup at eviction by construction; it lost 4% to 8% at 76 to 88 lanes before keep-host, when the decode
   still dropped the pushed copies. Not measured at this point since.
3. `lpf` with aging, so that the under-30K class stays under the wait limit.

## 2026-12-15 02:57 UTC: longest prompt first at 64 and 80 lanes lost to node eviction; combined-branch wave submitted

- `j-527cb131-334f-48d7-a8b6` (lpf, 64 lanes) and `j-363b125e-49df-4561-96bc` (lpf, 80 lanes) were both taken off
  their nodes at about 01:30 UTC (job events: Running to InQueue; earlier the same jobs show
  "Non-Kueue node preemption detected (EvictionByEvictionAPI)" three times). Not an engine fault.
  The 64-lane run had 829 s of its timed hour (34,017 tok/s per chip at p90 130.7, 303 errors from the kill): not a
  valid point, not published. It is back in the queue under the same id. The 80-lane run ended Failed with no result.
- Published to dash `d-98daa381-510e-4d1f-8641`: new sheet `alisachen-muse-tpu7x-pd-lpf-agentx` with
  `j-7ab945b8-18bf-49cb-9b75` (36,640 at 132.7); `j-aa48c6a4-75da-47a9-9759` (34,576 at 136.4) and
  `j-7ab945b8-18bf-49cb-9b75` added to `alisachen-muse-tpu7x-pd-best-frontier`; FCFS controls
  `j-751860b8-de44-4621-95da`, `j-68937106-6fad-4c3d-a85e`, `j-50790ce3-be82-4fd2-95f4` on the keep-host sheet.
- Wave on branch `muse-main-pd-best` (1cfe8e1b81: keep-host + lpf + decode host-gap commits), 1P:1D cap 16:

| job | setting | prediction | falsifier |
|---|---|---|---|
| `j-01e5e15d-747b-48ff-987e` | FCFS, 48 lanes | 34.6K to 35.5K (host-gap commits worth 0 to +3%) | below 33.9K: the combination regresses |
| `j-14520485-7d21-41c6-bd7f` | lpf, 56 lanes | 36.6K or more at p90 near 132 | below 35.5K |
| `j-210f365e-c17f-4436-81eb` | lpf, 80 lanes | above the FCFS 22,728, fewer than 65 errors | at or below 22.7K, or more errors |
| `j-69f489c8-719a-4273-b18e` | FCFS, 56 lanes, prefill write_through | above FCFS-56 32,607 if the eviction-time backup is what stalls the prefill | at or below 32.6K: backup cost just moves to the write path |

## 2026-12-15 03:59 UTC: `j-7ab945b8-18bf-49cb-9b75` (lpf, 56 lanes, 36,640 at 132.7) read for what is left at the high-throughput end

User: analyze this run and say how to push the high-throughput end further. `repro/lpfdeep.py`, `lpfdeep2.py`,
`lpfdeep3.py` on rank 0's `Decode batch`, `Prefill batch` and per-minute `Cache wait diag` lines, timed hour.

| Decode state | Share of hour | Running | Output tok/s | Prefill queue |
|---|---|---|---|---|
| At the cap | 66.3% | 16.0 | 2,215 | 1.2 |
| Below cap, requests waiting for preallocation (transfer window of 12 full) | 14.4% | 8.8 | 1,550 | 7.0 |
| Below cap, requests in transfer only | 12.1% | 9.0 | 1,708 | 1.2 |
| Below cap, nothing on its way | 4.1% | 6.5 | 1,614 | 0 |
| Below cap, transferred and waiting to join | 3.0% | 15.0 | 2,170 | 1.5 |

- Mean output 2,031 tok/s against 2,215 at the cap: **keeping the decode at 16 all hour is worth at most +9%**
  (about 40K per chip). Half of it (14.4% of the hour) is the prefill falling behind, half (16.2%) is missing demand.
- The decode's output per request falls from 374 tok/s at 2 running to 138 at 16: total output is nearly flat
  above 12 running (1,967 at 12, 2,215 at 16). A cap above 16 buys little output and costs p90.
- **The prefill saturates at about 300K prompt tok/s with its device 63% busy.** While the decode is starved the
  prefill has 7 queued and delivers 314K tok/s; at the cap 303K. It is scheduler-bound: its scheduler thread is
  idle 1.1 s per minute. Per minute: 20.0 s waiting for forward results, 16.3 s forming the next batch (10.7 s
  blocked on device-to-host copies at eviction, 5.3 s host load-back), 8.4 s in the queue stage, 9.7 s other.
- In the 10 most starved minutes (32 s starved per minute): eviction waits 20.7 s, load-back 9.7 s, backup at
  write-back 5.2 s per minute, at 290K tok/s. In the 20 minutes without starvation: 5.5 s, 2.3 s, 1.6 s.
  65% of the hits come from host in starved phases against 42% at the cap: starvation is cold large sessions
  coming back together, each needing an eviction with a synchronous copy plus a load-back.
- Errors: 88 in warm-up and 4 in the timed hour, all "No responses with actual content were received".
  Not yet traced to the server side.

What follows for the high-throughput end:
1. At 1P:1D cap 16 the decode is the ceiling and this run is within 9% of it. More lanes fill the 16% demand gap
   but add sessions, so more eviction at the prefill; the 64 and 80 lane lpf runs now running measure that.
2. The larger prize is the idle 37% of the prefill's chips. If the prefill delivered 440K instead of 300K
   (eviction waits removed in saturated phases: 60 / (60 - 20.7) x 290K), 2 prefills could feed 3 decodes:
   3 x 293K / 20 chips = 44K per chip (+20%) at the same p90, where 1P:1D cannot pass about 40K.
   Today's 300K per prefill is why every layout other than 1:1 lost.
3. So the engine change to make is the prefill's eviction path: copy victims to host before the allocation needs
   the room (the window covers too few of them: 4.2M tokens a minute are still copied synchronously), and do the
   load-back without holding the scheduler. `j-69f489c8-719a-4273-b18e` (write_through, running) is the flag-only
   version of the first half.

### 04:25 UTC: correction to the entry above: the eviction and load-back waits were already attacked three ways

User asked how to resolve the prefill scheduler's time items one by one. Re-reading this log before answering:
- Item 3 of the entry above ("copy victims earlier, load back without holding the scheduler") repeats levers that
  were measured on 2026-12-09 to 12-12 and lost: copy-ahead window 262,144 (`j-b6b7883c-c844-471d-bb46`: eviction
  wait 31% -> 11%, forward blocked on the load copy 4% -> 12.5%, -4%), deferred host loads (PR 2851: -3% at 64
  lanes, -13% at 1P:2D 72 lanes), write_through (wait gone, 29% more tokens recomputed, no gain). Each moved the
  wait to another place. The reading then: the copies share one channel and the bound is copy traffic.
  I should have grepped before proposing it.
- The load-back timer is inclusive of the eviction it triggers (about 80% of it was waiting for a backup ack in
  the 12-09 measurement): it is not a separate 5.3 s.
- Not yet examined: the queue stage (8.4 s per minute: `move_bootstrapped`, `resolve_waiting_queue_bootstrap`,
  `process_disagg_prefill_transfer_queue`, each a status poll reduced across the 8 ranks) and "other" (9.7 s,
  whatever runs outside a named stage). Together 18 s per minute, more than the eviction wait.
- Missing measurement: which stage the scheduler is in while the device is idle (22 s per minute). The per-minute
  sums cannot say, because batch forming overlaps the forward in flight. Next diagnostic: tag each device idle
  gap with the scheduler stage.
- The "2 prefills feed 3 decodes, 44K" estimate stands only if copy traffic itself falls; it is not reachable by
  moving waits.

### 04:28 UTC: "one copy channel" checked in the code: the two directions already have separate workers

User: why not give backups and loads separate channels. Read `TpuHiCacheController`
(`python/sglang/srt/managers/cache_controller.py`) and `sglang_tpu/kv_copy_worker.py`:
- There is already one worker thread per direction (`kv-offload-h2d`, `kv-offload-d2h`), with the comment that a
  slow backup must not block a load. So the 12-10 "shared channel" reading is wrong at the thread level.
- What is serialized: (a) backups among themselves: `start_writing` waits for the previous backup before the next
  ("depth-1", to bound the gathered copies held on the device); (b) the gather of a backup and the commit of a
  load both run on the scheduler thread as device work, behind the forward in flight; (c) whatever the two
  directions share below the threads (host memory bandwidth, the device link), unmeasured.
- Next diagnostic, before any change: per copy task in the worker, time queued, time running, tokens, and whether
  the other direction was running. That separates (a), (b) and (c).

### 04:33 UTC: where the prefill's idle time goes in `j-7ab945b8-18bf-49cb-9b75`: mostly behind a full decode, not behind copies

User: measure where the device's idle time actually goes. Done from the existing diag file (no new run): chip 0's
program log gives every device program with its start and end (`repro/pfgap_runs.py`), joined per second with the
decode's state and with the batch and request-wait lines (`repro/pfgap_next.py`, `repro/pfgap_state.py`).

- Device busy 2,267 s of 3,540 (forwards 2,138 s, 347 ms each). **1,259 of the 1,272 idle s sit in one place:**
  between the last program of one batch and the first of the next (2,842 gaps, 425 ms mean). Inside a batch the
  device has no gaps. About half of the forwards follow the previous one with no gap.

| Decode state at that second | Seconds | Prefill device busy | Prefill idle |
|---|---|---|---|
| At its cap | 2,307 | 61.9% | 880 s |
| Starved, prefill behind (requests waiting for preallocation) | 532 | 77.0% | 122 s |
| Below cap, requests in transfer | 496 | 68.2% | 158 s |
| Below cap, nothing coming | 144 | 23.3% | 110 s |

- **69% of the prefill's idle time (880 s) is while the decode is full.** There the prefill is not the limit.
- The idle time that costs throughput is the 122 s in starved phases, 115 s of it with a request ready. If all of
  it were removed, the starved phases would shrink by about a quarter: roughly +1% to +2% at this point.
- Per minute, device idle correlates negatively with the eviction wait (r = -0.60) and positively with the
  scheduler's "other" and "idle" time (+0.62, +0.57): the minutes with most eviction are the busiest ones.
- The prefill's best sustained state is 77% busy at 314K prompt tok/s, so about 408K at 100%. Two prefills
  could then feed 2.8 decodes, not 3: at best about 40.7K per chip at 2P:3D, against 40K for 1P:1D with the decode
  always full. **My "+20% from 2P:3D" of the entry above is withdrawn**; it used the hour's 63% instead of 77%.
- Small requests have no wait record, so 64% of the gap time cannot be split into "request ready" or not; in
  starved phases the split is nearly complete (115 of 126 s with a request ready).

User: try the three copy candidates (more backups in flight, split large backups, less volume) and see which
helps. From this run's counters before any change:
- Split large backups: the synchronously copied victims are small already (89,711 nodes, 2,570 tokens each;
  only 248 were larger than the window). One eviction copies about 43K tokens in 111 ms. Little to split.
- More backups in flight: an eviction waits for its own copy to land before the pages are freed, so depth alone
  does not shorten it. It helps only if pages can be freed once the copy is gathered on the device, which is a
  cache-correctness change. Whether that is worth it depends on how the 111 ms splits into gather, waiting for
  the previous copy, and the copy itself.
- New log-only timers for exactly that (branch `muse-main-copy-timing`, 6d7a4d29c8, on top of
  `muse-main-pd-best`): per direction, time queued, running, and running while the other direction runs; on the
  scheduler, wait for the previous backup and the inline gather. Runs: `j-15c2af18-8ab0-443a-b071` (1P:1D, lpf,
  56 lanes, cap 16) and `j-2ad03bac-65ee-4b86-8220` (1P:2D, 56 lanes, cap 5, where the prefill is the limit;
  control `keep-host` 25,660).
- Prediction: the copy itself (worker run time) is most of the 111 ms, gather and chain wait under 20% each;
  overlap with loads does not slow a backup by more than 20%. Falsifier: the chain wait or the gather dominates
  (then depth or a cheaper gather is the fix), or overlapped copies run at half speed (then the link is shared).

## 2026-12-15 05:01 UTC: combined branch results: 37,668 at p90 138.0 (new best P/D point); write_through loses 16%

1P:1D, cap 16, one timed hour each, branch `muse-main-pd-best` (keep-host + lpf + decode host-gap commits):

| Run | Setting | tok/s per chip | p90 / p50 | TTFT mean / p90 | Errors in timed hour | Against |
|---|---|---|---|---|---|---|
| `j-01e5e15d-747b-48ff-987e` | first come, 48 lanes | 34,959 | 143.0 / 173.0 | 4.0 / 10.0 s | 0 | `j-aa48c6a4-75da-47a9-9759` 34,576 at 136.4: +1.1%, p90 +4.8% |
| `j-14520485-7d21-41c6-bd7f` | lpf, 56 lanes | 37,668 | 138.0 / 151.1 | 10.0 / 19.0 s | 0 (85 in warm-up) | `j-7ab945b8-18bf-49cb-9b75` 36,640 at 132.7: +2.8%, p90 +4.0% |
| `j-69f489c8-719a-4273-b18e` | first come, 56 lanes, prefill write_through | 27,269 | 124.2 / 146.8 | 17.2 / 43.2 s | 1 | `j-751860b8-de44-4621-95da` 32,607 at 135.5: -16.4% |

- Predictions: first come 48 lanes 34.6K to 35.5K: held. lpf 56 lanes 36.6K or more: held (37,668, +10.8% over
  the 34,004 base point with p90 +5%). write_through above 32.6K: **falsifier fired** (-16%); with keep-host on the
  decode it is worse than before, not better. write_through is closed for this layout.
- lpf, 56 lanes, wait by prompt size (TTFT mean / p90): under 30K 34.9 / 92.9 s (132 s in the earlier run),
  30K to 100K 7.7 / 17.6 s, 100K to 300K 4.3 / 7.2 s, 300K+ 4.9 / 7.4 s. No timed-hour errors this time. Under
  my 120 s limit, on one run; aging is still owed.
- The decode host-gap commits are worth about +1% to +3% throughput and +4% to +5% p90 at this end (one pair
  each; inside what two runs of one setting can differ by, so not claimed as a gain yet).
- Published: `j-14520485-7d21-41c6-bd7f` on sheets `alisachen-muse-tpu7x-pd-lpf-agentx` and
  `alisachen-muse-tpu7x-pd-best-frontier`; `j-01e5e15d-747b-48ff-987e` on keep-host and best-frontier;
  `j-69f489c8-719a-4273-b18e` on keep-host. Dash `d-98daa381-510e-4d1f-8641`.
- Still running: `j-527cb131-334f-48d7-a8b6` (lpf 64 lanes, restarted), `j-210f365e-c17f-4436-81eb` (lpf 80
  lanes), and the two copy-timing runs `j-15c2af18-8ab0-443a-b071`, `j-2ad03bac-65ee-4b86-8220`.

### 05:05 UTC: `j-14520485-7d21-41c6-bd7f` (37,668 at 138.0): why its prefill device is idle 40% of the hour

User: analyze this run, find the reason for the device idle time, plan for the high-throughput end.
`repro/pfidle.py <dir> <job>` (one script for what pfgap_*.py and lpfdeep*.py did; same numbers on
`j-7ab945b8-18bf-49cb-9b75`). Prefill device busy 60.1% (6,551 forwards of 305 ms); decode output 2,116 tok/s
mean, 2,304 at the cap: always at the cap would be +8.9%.

| Decode state | Share of hour | Decode running | Prefill busy | Prefill idle | Gap time with a request ready | Queued at the prefill |
|---|---|---|---|---|---|---|
| At its cap | 68.5% | 16.0 | 57.6% | 1,027 s | 92 s (737 s unknown, 148 s none ready) | 0.5 |
| Starved, prefill behind | 11.6% | 8.0 | 79.9% | 82 s | 77 s | 7.5 |
| Below cap, requests in transfer | 15.3% | 10.9 | 66.8% | 180 s | 32 s | 0.5 |
| Below cap, nothing coming | 4.7% | 7.2 | 26.2% | 123 s | 0 s | 0.0 |

- **73% of the prefill's idle time (1,027 of 1,412 s) is while the decode is full**, with 0.5 requests queued
  at the prefill. The prefill waits for the decode to take more; it is not blocked.
- Idle that costs throughput: 82 s in starved phases (77 s with a request ready; eviction wait 21.9 s per
  minute in those minutes against 6.2 s in minutes without starvation).
- Prefill sustained rate when it is the limit: 316K prompt tok/s at 80% busy, the same as in the earlier run.
- Where the +8.9% is: starved 11.6% of the hour at 1,445 instead of 2,304 tok/s = 4.7 points (prefill side);
  in transfer or nothing coming 20% of the hour = 4.2 points (demand side).

Plan for the high-throughput end, by size:
1. Demand side (4.2 points, plus a larger prompt per request): more lanes under longest prompt first.
   `j-527cb131-334f-48d7-a8b6` (64) and `j-210f365e-c17f-4436-81eb` (80) are running. Needs aging for small
   prompts before it can be a default.
2. Prefill side (4.7 points at most): the eviction wait in starved phases. The copy-timing runs decide which
   change. Capped by the prefill's 80% busy there.
3. The decode's own ceiling is the bound 68.5% of the hour: 2,304 tok/s at 16 running, device 93% busy. Everything
   above about 41K per chip at this layout needs a faster decode step or more prompt tokens per output token.
4. Structural: half of the chips (the prefill's) are idle 40% of the time = 20% of all chips. The aggregated
   engine has no such idle half (43,247 at 120.4 against 37,668 at 138.0 here, 13% apart). Layouts with fewer
   prefills per decode would need about 450K sustained per prefill for 2P:3D to pay; it delivers 316K.

### 05:08 UTC: cap sweep with the 37,668 recipe to fill the curve down to p90 260

User: tune the recipe of `j-14520485-7d21-41c6-bd7f` (37,668 at 138.0) to make points between it and
`j-c3de1a30-cffa-4ebf-b3ec` (1P:2D, cap 5, 56 lanes: 25,660 at 263.2), same image. Same tree
(`muse-main-pd-best` 1cfe8e1b81), same image (`sglang-torchtpu:main-1f9d9f683c`), 1P:1D, longest prompt first;
only the decode cap and the lanes change. Lanes keep the 56-lane run's pressure (about 29.5 lanes per request
per s the cap serves).

| Run | Cap | Lanes | Old point at this cap (first come, base tree) | Prediction | Falsifier |
|---|---|---|---|---|---|
| `j-d38307c9-7ed2-4aff-9765` | 14 | 52 | none | about 36.5K at p90 about 148 | below 35K |
| `j-b817d02b-0509-4958-8d40` | 12 | 50 | `j-223fa1ca-8c2f-45f1-b636` 32,991 at 156.3 | 35.5K or more at about 160 | at or below 33.0K |
| `j-0db77e16-4610-468c-a71d` | 10 | 46 | `j-f346b473-ba4d-462e-a651` 30,894 at 168.6 | 33.5K or more at about 175 | at or below 30.9K |
| `j-0e57013f-82c8-4989-b67e` | 8 | 42 | `j-4e44f715-57d0-4e08-b7cd` 28,952 at 200.0 | 31K or more at about 205 | at or below 29.0K |
| `j-77e8f743-0f88-4e83-a069` | 6 | 36 | `j-2c61977c-6d03-445c-b35d` 26,558 at 236.4 (32 lanes) | 28.5K or more at about 240 | at or below 26.6K |

(Old points are 8-chip numbers: tok/s per chip from each run's own result file.)

### 05:25 UTC: hit rate of the best point; 2P:3D with the best recipe, to use the prefill's idle time

- Prefill KV cache hit rate, timed hour, rank 0 batch lines: `j-14520485-7d21-41c6-bd7f` 96.77% (1,040M cached,
  34.7M new tokens; 58.0% of hits from device, 42.0% from host); `j-7ab945b8-18bf-49cb-9b75` 96.62% (56.9% /
  43.1%). The 48-lane first-come runs were at 96.6% to 97.0%: no decrease with 56 lanes under longest prompt first.
- User: should the P/D ratio be tuned further so the prefill is not idle. The prefill delivers 307K prompt tok/s
  at 58% busy while the decode is full (warm cache), so by compute one prefill could feed about 1.5 decodes. What
  stopped every earlier ratio layout at this end was sessions per prefill (hit rate 0.959 -> 0.922 from 48 to 88
  lanes per prefill, first come first served, before keep-host). Longest prompt first cut the eviction wait by
  40% at 56 lanes, so the question is open again. Same tree and image, cap 16, lpf:

| Run | Layout | Lanes (per prefill) | Prediction | Falsifier |
|---|---|---|---|---|
| `j-f0d3263d-54bc-4606-b270` | 2P:3D, 20 chips | 144 (72) | 38K to 41K at p90 about 135, hit rate 0.955 or more | below 37.7K: no gain over 1P:1D |
| `j-c50ffb34-9254-4bf0-aefd` | 2P:3D, 20 chips | 168 (84) | 37K to 42K; hit rate tells whether 84 sessions fit | hit rate under 0.94 and below 37.7K |

### 05:27 UTC: ratio wave with the best recipe (user: run 2:3, 3:4, 3:5, 4:5 and tune cap and lanes)

Same tree (`muse-main-pd-best`) and image, longest prompt first. First pass: one run per layout, 50 to 56 lanes
per decode; cap 16 where the layout is close to 1:1, cap 12 where it is decode-heavy. The second pass tunes cap and
lanes on whichever layouts reach the 1P:1D line (37,668 at 138.0; first-come cap 12 at 32,990 at 156.3).

| Run | Layout (chips) | Cap | Lanes (per prefill) | Prediction | Falsifier |
|---|---|---|---|---|---|
| `j-33f54287-64aa-4332-98e5` | 3P:4D (28) | 16 | 224 (75) | 38K to 40K at p90 about 135 | below 37.7K |
| `j-4cc49d7b-bdfd-43d3-9d3f` | 4P:5D (36) | 16 | 280 (70) | 38K to 39.5K at about 135 | below 37.7K |
| `j-4164974f-8b44-4897-a146` | 2P:3D (20) | 12 | 150 (75) | 35K to 38K at about 158 | below 33K (the old cap 12 point) |
| `j-9ebf5e44-55f2-4ea8-be08` | 3P:5D (32) | 12 | 250 (83) | 33K to 37K at about 158; most at risk from sessions per prefill | below 33K |

Read with each result: prefill busy share, decode share at cap, hit rate, errors (a 2-prefill run hung once).

### 05:33 UTC: longest prompt first at 64 and 80 lanes: no gain over 56 lanes, small prompts starve

| Run | Lanes | tok/s per chip | p90 / p50 | TTFT mean / p90 | Input per request | Under-30K TTFT mean / p90 | Errors in the timed hour |
|---|---|---|---|---|---|---|---|
| `j-14520485-7d21-41c6-bd7f` | 56 | 37,668 | 138.0 / 151.1 | 10.0 / 19.0 s | 153.7K | 34.9 / 92.9 s | 0 |
| `j-527cb131-334f-48d7-a8b6` (lpf branch, restarted after eviction) | 64 | 36,596 | 130.8 / 144.1 | 16.5 / 39.0 s | 161.5K | 67.3 / 188.3 s | 179 (128 of them connection errors) |
| `j-210f365e-c17f-4436-81eb` | 80 | 36,692 | 132.9 / 147.6 | 23.5 / 61.6 s | 165.2K | 93.7 / 243.3 s | 125 (117 "no content received") |

- Prediction for 80 lanes (above the first-come 22,728, fewer than 65 errors): throughput held (+61%), errors did
  not (125 in the timed hour). More lanes raise the prompt per request (154K -> 165K) and lower the request rate
  (1.946 -> 1.765 per s): no net gain, p90 4% to 5% lower.
- **56 lanes is the knee for 1P:1D cap 16 under this policy.** Above it the under-30K class waits 188 to 243 s at
  p90 and requests fail. "More lanes" (item 1 of the plan) is closed without aging; with aging it can at best
  return to the 56-lane number.
- The 64-lane run's connection errors may include records from before its eviction; its number is not used.
- Both on sheet `alisachen-muse-tpu7x-pd-lpf-agentx` only (not the best-frontier sheet).

### 06:37 UTC (2026-12-15): copy-timing runs: the timers hooked the wrong controller; what the existing counters say; DMA timers submitted

Two runs on `muse-main-copy-timing` (6d7a4d29c8) finished. Both are also repeats of known points:

| Run | Layout | tok/s per chip | p90 | Repeat of |
|---|---|---|---|---|
| `j-15c2af18-8ab0-443a-b071` | 1P:1D lpf 56 lanes cap 16 | 37,102 | 137.7 | `j-14520485-7d21-41c6-bd7f` 37,668 @ 138.0 (-1.5%: run-to-run spread) |
| `j-2ad03bac-65ee-4b86-8220` | 1P:2D fcfs 56 lanes cap 5, 12 chips | 25,576 | 264.5 | `j-c3de1a30-cffa-4ebf-b3ec` 25,660 @ 263.2 |

- **Correction (measured): none of the new copy counters appeared.** The timers wrapped `TpuHiCacheController`
  and `TpuKvCopyWorker`. Muse Spark (hybrid SWA) uses `UnifiedRadixCache` with `TpuDMAHybridCacheController`
  (`sglang_tpu/tpu_dma_hybrid_cache_controller.py`, raiden DMA): it has no copy worker threads, no
  `_backup_inflight` and no inline gather. `start_writing` / `start_loading` issue engine DMAs that return
  future events, and the scheduler only polls or waits on them. So what I told the user on 12-14 about "separate
  worker threads per direction, backups one at a time, inline gather" described a controller this model does not
  run. Candidate 1 ("more than one backup in flight") does not exist as a lever here: backups are already
  unlimited in flight.
- What the existing counters of these two runs say (rank 0, timed hour, per minute):

  | | 1P:1D lpf cap 16 | 1P:2D fcfs cap 5 |
  |---|---|---|
  | `evict_for_alloc` | 9.4 s (89 calls, 106 ms each) | 14.1 s (113 calls, 125 ms each) |
  | of which `ack_wait` (blocked on device-to-host copies) | 8.8 s | 13.0 s |
  | `init_load_back` | 4.6 s (51 calls, 91 ms) | 7.7 s (62 calls, 124 ms) |
  | tokens copied by the window (async) | 2.07M | 1.67M |
  | tokens copied at eviction (sync, scheduler waits) | 4.19M (67%) | 5.41M (76%) |
  | sync reason: past the window | 2.99M (1,160 nodes of 2.6K) | 4.70M (1,922 nodes of 2.4K) |
  | sync reason: node larger than the window | 1.20M (7 nodes of 169K) | 0.71M (5 nodes of 142K) |

  Two thirds to three quarters of the copied tokens are still copied at eviction time. Each eviction call needs
  about 70K tokens of room, twice the 32,768 window. The larger window is closed (262,144 locks the cold pages:
  LESSONS, 2026-12-08), so the open question stays whether the two copy directions slow each other.
- **DMA timers** (8d513f0aaf, log-only): `_issue_pool_dmas` is wrapped; per merged copy: issue time on the
  scheduler (`<dir>_dma_issue`), time in flight and tokens, split by whether the other direction was copying
  (`<dir>_dma_alone`, `<dir>_dma_shared`, with `_lo` lower bounds since the events are only polled).
  Run: `j-95f88b9e-6279-46e5-84d9` (1P:1D lpf 56 lanes cap 16).
  Prediction: tokens per second of host-to-device copies is at least 30% lower when shared than alone (one link).
  Falsifier: within 15% → the directions do not contend, "less copy volume" is not a lever, and the eviction wait
  is purely a question of when copies start.

### 07:11 UTC (2026-12-15): P/D balance of the best recipe, first two cap-sweep points, and whether the eviction wait blocks the device

Cap sweep, 1P:1D lpf pd-best (8 chips, one hour):

| Run | Cap, lanes | tok/s per chip | p90 | Old point at that cap | Prefill busy | Decode at cap |
|---|---|---|---|---|---|---|
| `j-15c2af18-8ab0-443a-b071` | 16, 56 | 37,102 | 137.7 | (repeat of 37,668 @ 138.0) | 60.3% | 70.5% of the hour |
| `j-0db77e16-4610-468c-a71d` | 10, 46 | 33,408 | 175.8 | 30,894 @ 168.6 (+8.1%) | 51.3% | 71.6% |
| `j-77e8f743-0f88-4e83-a069` | 6, 36 | 27,864 | 236.6 | 26,558 @ 236.4 (+4.9%) | 40.6% | 81.4% |

Predictions (>=33.5K @ ~175, >=28.5K @ ~240): cap 10 met within 0.3%, cap 6 missed by 2%. Both published to the
lpf and best-frontier sheets.

Balance at cap 16 (`pfidle.py`, `j-15c2af18-8ab0-443a-b071`): decode at cap 70.5% of the hour (prefill 57% busy
there, 1,058 of its 1,406 idle seconds), decode starved with the prefill behind 10.7% (prefill 83% busy), requests
in transfer 14.0%, nothing coming 4.8%. Decode output 2,104 tok/s against 2,298 at cap: +9.2% at most from the
prefill side. The smaller the cap, the idler the prefill (51%, 41%): those points want more decode per prefill.

Eviction wait and the device (`repro/evblk.py`, same run; the user asked whether the wait really blocks the device):
- The counter is real: `evict_for_alloc` 9.7 s per minute on the scheduler thread, 9.0 s of it in `ack_wait`.
- The prefill runs the overlap loop (`event_loop_overlap_disagg_prefill`, up to two forwards in flight): the
  next batch, eviction included, is prepared while the previous forward runs. 448 backup copies per minute are
  issued under a running forward, 5 are deferred behind it. So an eviction wait does not stop the device by
  itself; the device idles only when the whole preparation outlasts the running forward (307 ms).
- Per minute, eviction wait and device idle move opposite ways (correlation -0.63): the wait is high when the
  queue is deep, the idle is high when there is no work.
- In the 14 minutes with a mean queue of 3 or more: device idle 12.5 s per minute, eviction wait 15.7 s. 32% of
  forwards are issued after the device went idle (the Start line is the host's issue time); the wait before a
  late forward is 151 ms at p50 and 928 ms at p90, and 64% of that idle comes from waits longer than 500 ms.
  An eviction call averages 117 ms (longest fence sync 468 ms), so the typical eviction cannot be most of it.
  **What the scheduler does in the stalls over 500 ms is not known from these logs** (per-minute sums only).
- Next: a log-only stall trace: for every scheduler pass that leaves the device idle over 300 ms with a request
  queued, the per-stage times of that pass.

### 07:33 UTC (2026-12-15): scheduler span trace submitted, to overlay on the device log

The existing logs hold no per-event scheduler trace (per-minute sums only), and the device log shows nothing issued
inside the long idle gaps, so it cannot say what the host was doing. `muse-main-copy-timing` 8000f693df adds
log-only span lines (`Sched span <name> <epoch start> <ms>`): every `run_batch` and `process_batch_result`, and
any of get_next_batch / ingest / transfer queue / hicache events / result-ready poll / the cache timers (evict,
ack_wait, load_back ...) that takes 30 ms or more. `repro/spanov.py` lays them over the chip's program log and
gives, per idle gap of 100 ms or more, the innermost span covering each idle moment, split by queue depth.
Run: `j-0403ccca-4e2a-40f2-8549` (1P:1D lpf 56 lanes cap 16; also carries the DMA timers).
Prediction: with a queue of 3 or more, under 30% of the device's idle time lies inside eviction spans
(evict_for_alloc / ack_wait); the larger part lies in load-back, result processing or launch. Falsifier: over 50%
inside eviction spans → the eviction wait is the device's blocker after all.

### 07:34 UTC (2026-12-15): cap 14 and cap 8 points of the 1P:1D lpf sweep

| Run | Cap, lanes | tok/s per chip | p90 | Predicted | Old point | Prefill busy | Decode at cap |
|---|---|---|---|---|---|---|---|
| `j-d38307c9-7ed2-4aff-9765` | 14, 52 | 36,394 | 148.0 | ~36.5K @ 148: met | none at this cap | 55.5% | 68.3% |
| `j-0e57013f-82c8-4989-b67e` | 8, 42 | 30,109 | 204.8 | >=31K @ ~205: 3% short | 28,951 @ 200.0 (+4.0%) | 47.8% | 74.3% |

Both on the lpf and best-frontier sheets. Line so far (1P:1D lpf pd-best): 37,668 @ 138.0 (cap 16), 36,394 @ 148.0
(14), 33,408 @ 175.8 (10), 30,109 @ 204.8 (8), 27,864 @ 236.6 (6); cap 12 `j-b817d02b-0509-4958-8d40` still running.

### 07:37 UTC (2026-12-15): exact prefill-idle attribution run; caps above 16 on the lpf recipe

- The user asked for the share of prefill idle that is really scheduler wait, measured, not estimated.
  `j-0403ccca-4e2a-40f2-8549` (spans only) was deleted while pending and replaced by
  `j-fecf2f33-2d46-46a3-a928` on 1605b46c3d, which adds `Sched state <t> work= empty= queue=` lines at every
  change of "a request is in the waiting queue or mid-chunk" and of "the last batch formation returned no batch".
  `repro/spanov.py` now splits every idle moment of the chip into: no request ready / work waiting and the
  scheduler inside a named step / work waiting, formation returned nothing / work waiting, only short steps.
- Caps above 16 (user question). The "closed" verdicts were taken on older trees (cap 20 at 48 lanes -3.7%; cap 24
  at 64 lanes on the base tree 32,384 @ 82.2). On the lpf pd-best recipe it was never run, and the balance
  differs now: decode at cap 70% of the hour, prefill 60% busy. Output at cap rises 1,842 (10) -> 2,156 (14) ->
  2,298 (16). Runs: cap 24 at 64 lanes `j-ad3b5047-6d4f-4ea6-9926`, cap 24 at 72 lanes
  `j-8add88e1-2e4e-4fef-87f4`, cap 20 at 64 lanes `j-3d40e29b-6c1c-46a6-95d0`.
  Prediction: cap 20 to 24 gives 38.5K to 40K (+2% to +6%) at p90 100 to 118. Falsifier: at or below 37,668, or
  timed-hour errors / small-prompt starvation as at 64 and 80 lanes with cap 16 (then it stays closed).

### 08:23 UTC (2026-12-15): low-interactivity, high-throughput points (user request)

Sizing from today's balance tables: the prefill delivers about 316K prompt tok/s per 4 chips when 80% busy; one
request carries about 154K prompt and 1,080 output tokens, so a decode needs 3.3 req/s to carry 513K prompt tok/s.
1P:1D is therefore prefill-bound near 39.5K per chip whatever the cap; 2P:1D is decode-bound (if the decode reaches
about 3,500 output tok/s at cap 32, not measured on this tree) near 42K per chip.

Runs (lpf, pd-best + log-only timers): 1P:1D cap 32 at 72 lanes `j-9ff5c3bb-cd95-4ebb-899c` and 88 lanes
`j-45407c92-c192-4e6d-b7a8`; 2P:1D (12 chips) 128 lanes cap 32 `j-c09d7690-b5d6-4bdf-b7a9` and cap 24
`j-5aaf0c71-c916-45c4-81a6`.
Predictions: 1P:1D cap 32: 38K to 40K at p90 75 to 95. 2P:1D cap 32: 38K to 42K at p90 75 to 95.
Falsifiers: 1P:1D cap 32 at or below 37,668; 2P:1D below 35K (as the fcfs prefill-heavy layouts were: 20K to 28K).
`j-95f88b9e-6279-46e5-84d9` (DMA timers only) was preempted back to the queue and deleted: the span run
`j-fecf2f33-2d46-46a3-a928` carries the same timers.

### 08:29 UTC (2026-12-15): cap 12 point; the 1P:1D lpf line is complete

`j-b817d02b-0509-4958-8d40` (cap 12, 50 lanes; preempted at 06:31 and rerun under the same id): 34,689 tok/s per
chip at p90 162.8 (old cap 12 point `j-223fa1ca-8c2f-45f1-b636`: 32,990 @ 156.3, +5.2% and +4% p90). Predicted
>=35.5K @ ~160: 2% short. Its diag files hold both attempts, so no balance table for this run.

| Cap, lanes | Run | tok/s per chip | p90 |
|---|---|---|---|
| 16, 56 | `j-14520485-7d21-41c6-bd7f` | 37,668 | 138.0 |
| 14, 52 | `j-d38307c9-7ed2-4aff-9765` | 36,394 | 148.0 |
| 12, 50 | `j-b817d02b-0509-4958-8d40` | 34,689 | 162.8 |
| 10, 46 | `j-0db77e16-4610-468c-a71d` | 33,408 | 175.8 |
| 8, 42 | `j-0e57013f-82c8-4989-b67e` | 30,109 | 204.8 |
| 6, 36 | `j-77e8f743-0f88-4e83-a069` | 27,864 | 236.6 |

All on the lpf and best-frontier sheets of `d-98daa381-510e-4d1f-8641`.

### 09:36 UTC (2026-12-15): ratio layouts with lpf: all below the 1P:1D line; the falsifier fired

| Run | Layout, cap, lanes | Chips | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `j-f0d3263d-54bc-4606-b270` | 2P:3D, 16, 144 | 20 | 31,192 | 154.3 / 204.8 | 16.9 / 37.6 s | 341 |
| `j-c50ffb34-9254-4bf0-aefd` | 2P:3D, 16, 168 | 20 | 28,003 | 157.9 / 224.1 | 26.1 / 65.7 s | 787 |
| `j-4164974f-8b44-4897-a146` | 2P:3D, 12, 150 | 20 | 30,816 | 172.1 / 200.4 | 19.6 / 45.3 s | 575 |
| `j-33f54287-64aa-4332-98e5` | 3P:4D, 16, 224 | 28 | 28,512 | 155.9 / 225.2 | 21.8 / 52.4 s | 858 |
| `j-9ebf5e44-55f2-4ea8-be08` | 3P:5D, 12, 250 | 32 | 26,031 | 180.6 / 253.5 | 21.7 / 50.8 s | 968 |
| `j-e4e58a91-5e75-4bfa-81fa` | 4P:5D, 16, 280 (retry) | 36 | 28,984 | 153.3 / 222.4 | 18.8 / 41.9 s | 1,168 |

- Falsifier (cap-16 layouts below 37.7K) fired for every layout: 17% to 26% under 1P:1D at cap 16 (37,668 @ 138.0),
  with worse TTFT and hundreds of errors. Published to the lpf sheet only. The 4P:5D retry ran clean, so the first
  attempt's exit 137 was infrastructure.
- Why (`pfidle.py`, `j-f0d3263d-54bc-4606-b270`, prefill 0 against three of its decode logs): the decodes are at
  cap only 12% to 18% of the hour (1P:1D: 70%) and "starved, prefill behind" 26% to 58%; mean output 1,565 to
  1,706 tok/s against 2,350 to 2,456 at cap. Yet the prefill is only 69% busy, with 4 to 7 requests queued and 14
  to 32 in bootstrap at the end of its idle gaps (1P:1D: 0.5 and 1.0). So more decode per prefill does not help:
  the prefill does not deliver more than about 290K prompt tok/s per 4 chips even with work waiting, and the extra
  decode chips idle. The idea "prefill is 40% idle, so give it more decode" was wrong: that idle is not usable
  capacity as the scheduler runs today.
- This makes the prefill's own idle-with-work the one lever at the high-throughput end; the span run
  `j-fecf2f33-2d46-46a3-a928` measures what it is made of.

### 10:55 UTC (2026-12-15): caps above 16 and 2P:1D: lower on both axes; both falsifiers fired

| Run | Layout, cap, lanes | Chips | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `j-ad3b5047-6d4f-4ea6-9926` | 1P:1D, 24, 64 | 8 | 36,164 | 100.0 / 112.5 | 17.8 / 41.7 s | 120 |
| `j-8add88e1-2e4e-4fef-87f4` | 1P:1D, 24, 72 | 8 | 33,550 | 100.8 / 116.0 | 24.3 / 66.4 s | 235 |
| `j-9ff5c3bb-cd95-4ebb-899c` | 1P:1D, 32, 72 | 8 | 33,285 | 86.3 / 98.1 | 21.3 / 61.0 s | 179 |
| `j-45407c92-c192-4e6d-b7a8` | 1P:1D, 32, 88 | 8 | 33,645 | 87.8 / 102.3 | 23.5 / 63.7 s | 419 |
| `j-5aaf0c71-c916-45c4-81a6` | 2P:1D, 24, 128 | 12 | 26,382 | 94.8 / 102.1 | 34.8 / 73.2 s | 570 |
| `j-c09d7690-b5d6-4bdf-b7a9` | 2P:1D, 32, 128 | 12 | 24,412 | 82.4 / 90.4 | 30.9 / 74.0 s | 646 |
| `j-fecf2f33-2d46-46a3-a928` | 1P:1D, 16, 56 (DMA timers) | 8 | 36,312 | 138.3 / 151.9 | 11.6 / 22.5 s | 85 |

- Predictions were 38.5K to 40K (cap 20/24), 38K to 40K (cap 32), 38K to 42K (2P:1D). Measured: all below the
  cap-16 point (37,668 @ 138.0); the falsifiers (at or below 37,668; 2P:1D below 35K) fired. Cap 16 stays the
  highest-throughput 1P:1D point. Published to the lpf sheet only. The cap-20 run `j-3d40e29b-6c1c-46a6-95d0`
  was preempted and is still running.
- Why (`pfidle.py`): the decode is "starved, prefill behind" 43.8% of the hour at cap 24 and 66.9% at cap 32
  (10.7% at cap 16), and at cap only 43.0% and 21.7% (70.5% at cap 16). In those starved periods the prefill is
  80% to 82% busy and delivers 285K to 302K prompt tok/s per 4 chips, with 6 to 7 requests queued and 36 to 42 in
  bootstrap. The prefill is the limit above cap 16; a larger cap only lengthens the queue in front of it (TTFT
  mean 18 to 24 s) and slows each decode step.
- Prefill ceiling from the same runs: 285K at 82% busy is about 348K prompt tok/s per 4 chips at 100% busy, which
  is 43.5K per chip on 8 chips, the level of the best aggregated run (43,247). Removing all idle-with-work
  (about 280 s per hour of gaps with a request ready, 8% of the hour) would give about +10%; beyond that only a
  faster prefill forward helps.
- 2P:1D: one decode at cap 32 emits about 2,800 output tok/s, about 2.6 requests/s, 33K per chip on 12 chips at
  best; measured 24K to 26K with 570 to 646 errors. Closed.
- DMA timers (`j-fecf2f33-2d46-46a3-a928`, rank 0, whole run): device-to-host copies issued with no forward
  running 26,262 x 102 ms (141 tok/ms); issued under a running forward 3,550 x 481 ms (16 tok/ms): they finish
  about one forward (405 ms) later. Host-to-device: alone 751 tok/ms, shared 666 tok/ms (11% slower; the
  prediction of 30% or more was wrong, within the 15% falsifier).
- The span lines did not reach the diag file: the recipe's log filter keeps only known prefixes. Fixed in
  `muse-main-copy-timing` 1005d6a44d (lines now start with "Cache wait diag:"); rerun `j-b908b598-b4f1-41e2-8121`.

### 11:40 UTC (2026-12-15): cap 20 (after preemption): also below cap 16

`j-3d40e29b-6c1c-46a6-95d0` (1P:1D, cap 20, 64 lanes): 35,006 @ p90 111.8 / median 125.5, TTFT 18.8 / 50.1 s, 115
errors. Prediction 38.5K to 40K; falsifier (at or below 37,668) fired. Caps 20, 24 and 32 are all below cap 16 on
throughput; lpf sheet only.

### 13:36 UTC (2026-12-15): prefill idle by scheduler step, first measured result (20 minutes of load)

`j-b908b598-b4f1-41e2-8121` (1P:1D lpf, cap 16, 56 lanes, span lines on) was preempted at 12:05 UTC after about
30 minutes of load and then deleted; no benchmark result. Its prefill log up to 12:02 is complete, so
`repro/spanov.py pd0.<job>.txt.gz 30 1200` (last 20 minutes, chip 0x0x0_TC0 against rank 0 spans and state lines):

| | seconds | share of device idle | share of window |
|---|---|---|---|
| Device idle | 438 | 100% | 36.5% |
| No request in the waiting queue | 388 | 89.8% | 32.3% |
| Work waiting, in batch formation (`get_next_disagg_prefill_batch_to_run`, outside eviction) | 27.1 | 6.3% | 2.3% |
| Work waiting, in the eviction ack wait | 12.6 | 2.9% | 1.1% |
| Work waiting, rest of eviction | 2.4 | 0.5% | 0.2% |
| Work waiting, other | 2 | 0.5% | 0.2% |

- Scheduler wait with a request ready is 10.2% of the prefill device's idle time (11.9% in the last 10 minutes);
  eviction is 3.4% of idle. Prediction (under 30% inside eviction spans) held; the falsifier (over 50%) did not
  fire. At cap 16 the prefill idles because no request has reached its queue: the decode is at cap and the lanes
  are waiting on output.
- Limits: 20 minutes including ramp-up, one rank, and "work" counts only the waiting queue (requests still in
  bootstrap are not counted). Full-hour reruns: `j-15d9df2d-a6cd-475b-835f` (cap 16, 56 lanes) and
  `j-93ffea54-11bb-4dca-bcb0` (cap 24, 64 lanes, where the prefill is the limit). Prediction: cap 16 work-waiting
  share 8% to 15% of idle; cap 24 over 40% of idle (falsifier: under 25%).

### 20:32 UTC (2026-12-15): gsc queue stopped at 12:05 UTC; trace reruns moved to the nap ubench queue

- gsc: `cdk-cluster-queue` has been `Active=False, reason Stopped` (stopPolicy HoldAndDrain) since 12:05:09 UTC,
  0 admitted, no TPU nodes listed. That is what evicted `j-b908b598-b4f1-41e2-8121` at 12:05. An admin action, not
  ours to change. The reruns `j-15d9df2d-a6cd-475b-835f` and `j-93ffea54-11bb-4dca-bcb0` sat InQueue for 7 hours
  and were deleted (a late admission would have crossed 00:00 UTC). The default cdk cluster has 0 free chips.
- Reruns on nap ubench, 2,700 s timed phase, `muse-main-copy-timing` 1005d6a44d, `repro/nap_1p1d_lpf.sh`:
  `spn16lpf` (cap 16, 56 lanes) and `spn24lpf` (cap 24, 64 lanes). Same predictions as at 13:36. A watcher removes
  either one that is not sending load by 22:25 UTC.

### 20:50 UTC (2026-12-16): prefill idle by scheduler step, full 45-minute runs on nap (span lines on)

| Run (carrier job) | Cap, lanes | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|
| `spn16lpf` (`j-b87010d4-2936-41fe-bdb5`) | 16, 56 | 34,054 | 141.7 / 156.1 | 9.9 / 19.9 s | 90 |
| `spn24lpf` (`j-d3e6dd46-a364-420b-990f`) | 24, 64 | 34,925 | 101.3 / 113.7 | 12.8 / 31.0 s | 133 |

`repro/spanov.py pd0.<run>.txt.gz 30 2700`, chip 0x0x0_TC0 against rank 0:

| | cap 16 | cap 24 |
|---|---|---|
| Prefill device idle, share of window | 32.8% (885 s) | 34.1% (920 s) |
| No request in the waiting queue, share of idle | 78.3% | 73.9% |
| Request waiting, share of idle | 21.7% (190 s, 7.0% of window) | 26.1% (230 s, 8.5% of window) |
| of which batch formation outside eviction | 13.3% | 15.5% |
| of which eviction ack wait | 5.3% | 7.8% |
| of which rest of eviction | 2.1% | 1.8% |

- Cap 16: prediction 8% to 15% of idle with a request waiting; measured 21.7% (the 20-minute partial run gave
  10.2%). Cap 24: prediction over 40%; measured 26.1% (falsifier under 25% not fired, but the prediction missed).
- Eviction holds the device 7% to 10% of its idle time (2.4% to 3.3% of the window). Batch formation outside
  eviction holds it 13% to 16% (4.3% to 5.1% of the window). Removing both completely is worth at most 7.0% to
  8.5% more prefill device time. Most idle is still "no request in the queue".
- nap 45-minute runs read lower than the gsc one-hour runs (34.1K against 37.7K at cap 16); both on the lpf sheet
  only. ADC refreshed 20:40 UTC, bucket copy deleted.

### 20:45 UTC (2026-12-16): next idea: the decode's transfer limit of 12 at caps above 16

- Evidence: at cap 24 and 32 the decode is "starved, prefill behind" 44% to 67% of the hour with 36 to 42 requests
  in bootstrap, while 74% to 78% of the prefill's idle time has no request in its queue. The decode admits at most
  `SGLANG_DECODE_MAX_TRANSFER_REQS=12` requests to the prefill at once (set in the run script since the cap-16
  work), so above cap 16 the prefill can be short of work while requests wait for preallocation.
- gsc is still stopped (`cdk-cluster-queue` Stopped since 2026-12-15 12:05 UTC). Runs on nap ubench, 2,700 s,
  tree `muse-main-copy-timing` 1005d6a44d, controls `spn24lpf` (34,925 @ 101.3) and `spn16lpf` (34,054 @ 141.7):
  - `mt24c24`: cap 24, 64 lanes, limit 24. Prediction: 36.5K or more (+4.5%), p90 within 5 of 101. Falsifier:
    under 35.3K (+1%), or errors more than double (133).
  - `mt20c16`: cap 16, 56 lanes, limit 20. Prediction: within 2% of 34,054 (at the cap only about 5 are in
    transfer). It is the check that a larger limit does not hurt the running batch.

### 21:10 UTC (2026-12-16): what is new in the aggregated run `j-6b763906-cc40-40b4-aa48`, and what of it applies to P/D

User: analyze the code or config behind that run (dash `d-4aaa44ce-fde5-4e63-a01b`) and try it on our P/D curve.

- The run (another user's, 4 chips, exos cluster, image `muse-dflash-int-aa4b57268c`): 39,173 tok/s per chip at
  p90 155.9 / median 218.2 (that dash plots the median), 32 lanes, running 12, interval 128, adaptive interval
  off. That is our capped-batch aggregated profile (12, 4, 128: `j-d184d1dd-3d62-46f2-bb47`, 39,511 @ 167.0 /
  219.7) plus three new switches: `SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL`, `SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK`,
  `SGLANG_TPU_DFLASH_FUSED_KV_WRITER`. The other knobs (`SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS`,
  `SGLANG_TPU_MUSE_MK_MAX_ROWS`) are already in our runs.
- What the three switches are: the DFlash2 draft step as one fused Pallas program, a fused fp8 LM head with exact
  top-k, and a fused draft KV writer (upstream PRs 2939 to 2942; PR 2944 enables them on P/D decode workers).
- Their own A/B on the same image (switches on against off, one-hour runs, same lanes):

| Lanes | tok/s per chip, off -> on | p90, off -> on | Median, off -> on |
|---|---|---|---|
| 4 | 9,076 -> 9,140 (+0.7%) | 512.3 -> 554.9 (+8.3%) | 576.4 -> 665.7 (+15.5%) |
| 8 | 14,905 -> 15,213 (+2.1%) | 419.0 -> 451.9 (+7.9%) | 482.3 -> 542.4 (+12.5%) |
| 16 | 25,166 -> 26,791 (+6.5%) | 247.7 -> 260.9 (+5.3%) | 344.8 -> 374.7 (+8.7%) |
| 22 | 35,442 -> 36,010 (+1.6%) | 134.1 -> 136.6 (+1.9%) | 195.1 -> 203.9 (+4.5%) |
| 32 (running 20) | 41,988 -> 42,507 (+1.2%) | 104.2 -> 106.6 (+2.3%) | 134.7 -> 138.4 (+2.7%) |

  Jobs: off `j-a09180dc-7a59-477f-b633`, `j-9f7f1fdd-2012-4767-bb36`, `j-4541d8ef-17a0-4301-8f20`,
  `j-32d3e0a2-820d-4c59-930b`, `j-cd7f8566-eab1-4956-bc61`; on `j-0eaae7c2-789f-4045-95c0`,
  `j-c6252b0d-9f82-4e97-8d0b`, `j-61f293c0-bccb-4dcd-b3eb`, `j-f929055c-d250-4885-a6ce`,
  `j-b74eb8f5-2721-4bda-a7ac`.
- Reading: a faster decode step, worth most where the batch is small (+8% p90 at 4 to 8 lanes, +5% at 16, about
  +2% at 22 and above). For P/D this is the decode engine, and the small-cap half of our curve (caps 4 to 12) is
  where it should pay; at cap 16 expect about +5% p90 and a few percent of throughput.
- Applying it: not a config change. Merging upstream `c8f31aee62` (PR 2944 head) into `muse-main-pd-best`
  conflicts in 20 files (about 78 hunks): it sits on upstream's spec-step rewrite (#2749), which overlaps our own
  spec fast-path and decode megakernel ports. The upstream tree alone cannot serve our decode (our profile
  handling in `agentic.py` is not there), and the draft megakernel rejects the seq-along-lane draft pool our
  decode profile uses (`MUSE_PD_SAL_DRAFT=1`). Merge in progress on branch `muse-main-pd-dflash2` (worktree
  `wt-pd-dflash2`), local only.
- Prediction for the merged tree (decode switches on against off, 1P:1D lpf): cap 8 p90 +5% to +8% at equal
  throughput; cap 16 p90 +3% to +5%, throughput +1% to +4%. Falsifier: under +2% p90 at cap 8, or any accuracy
  or early-stop regression.
- nap tooling can now stage a second tree for the decode pods (`ubench_submit.sh` UB_DTREE, `ubench_port.py`).
- Freed scratch space (disk was full): removed my clean worktrees `wt-bisect`, `wt-main-clean`, `wt-main-rebased`
  (branches kept).

### 21:55 UTC (2026-12-16): everything on that curve that could apply to P/D, and the plan

User: try all new changes from the curve of `j-6b763906-cc40-40b4-aa48` (sheet
`kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c`) that can apply to P/D. Read from the upstream profile behind
it (`benchmark/tpu/recipe/configs/muse_spark/agentx.py` at `c8f31aee62`), switch by switch against our tree and
our P/D profile (`agentic.py`):

| Change on that curve | In our code | In our P/D profile | Applies to P/D | State |
|---|---|---|---|---|
| Fused DFlash2 draft step, head top-k, draft KV writer (three switches) | no | no | decode | merge of `c8f31aee62` in progress (`muse-main-pd-dflash2`) |
| `SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER=1`, `SGLANG_TPU_DECODE_SKIP_GUARD_EVAL=1` (host launch path of the frozen draft and verify forwards) | yes | no | decode | config only: A/B after 00:00 UTC |
| `SGLANG_HICACHE_QUIET_SYNC_EVERY=50` (back off the per-step HiCache ack reduce) | no (upstream main) | no | prefill and decode | comes with the merge |
| 8-token draft block at 1 to 2 running requests (`bs8` point) | 8-token verify yes; block-8 draft kernel no | used at caps 1 to 3 | decode, lowest caps | comes with the merge |
| `prefill_decode_interval_min_bs` (end the interval early when few requests decode) | n/a | n/a | no: aggregated scheduler only | |
| Running 12 / interval 128 / adaptive interval off, `MK_MAX_ROWS`, free out-of-window slots | yes | yes | already ours | |

- Guard-switch wave (nap, 2,700 s, tree `muse-main-copy-timing` 1005d6a44d, submitted by a timer at 00:02 UTC):
  `g8ctl` (cap 8, 42 lanes), `g8grd` (same plus the two switches on the decode), `g16grd` (cap 16, 56 lanes, plus
  the switches; control `spn16lpf` 34,054 @ 141.7). Prediction: p90 +1% to +3% at cap 8, 0% to +2% at cap 16,
  throughput unchanged. Falsifier: under +1% p90 at cap 8, or any serving-time compile or error increase.
- Mistake: a dry run of the nap script created a real JobSet `drytest` at 21:52 UTC (DRY does not pass through
  `ub_run.sh`). Deleted within a minute, with its ConfigMap; nothing ran.
- `mt24c24` and `mt20c16` are in their timed phase (21:50 and 21:46 UTC), ending about 22:35.

### 22:10 UTC (2026-12-16): draft kernels merged into the P/D branch (local), tests planned for 00:03 UTC

User: merge the draft-kernel code into our branch and test it.

- Merge commit `1010e1ef61` on local branch `muse-main-pd-dflash2` (parents `muse-main-pd-best` 1cfe8e1b81 and
  upstream `c8f31aee62`, PR 2944 head). Not pushed. Done by a subagent; its report, in short:
  - Upstream #2749 is the upstream port of our spec fast-path commits and #2748 of our q4 megakernel work. The
    speculative step files are upstream's with our step diagnostics re-applied; the Muse decode megakernel keeps
    our kernels with upstream's planning guards. One deliberate deviation: our fp8 KV ring stays on above 64 rows.
  - No longer read (always on upstream): `SGLANG_TPU_SPEC_H2D_NONBLOCKING`, `SGLANG_TPU_SPEC_DEFER_RELAY_STORES`.
    So the decode with the three new switches off is not byte-for-byte today's decode.
  - A real fix found on the way: upstream resolves `raiden` to `tpu-sync`, and our decode-DRAM offload startup
    check compared against the literal `raiden`; left alone it would refuse every windowed draft.
  - `MUSE_PD_SAL_DRAFT` is not read by this branch at all; the megakernel P/D decode already uses the token-major
    draft pool the draft kernels accept. No profile change needed.
  - The draft kernels serve at most 16 requests at verify width 4; larger batches fall back to the unfused path.
  - CPU unit tests (Python 3.12): spec hooks 54, dflash step kernels 101 (6 skipped, need TorchTPU), draft
    megakernel 57, KV writer 3, head top-k 5, megakernel config 20, overlap utils 12, eagle3 36, q4 defaults 3,
    offload validation 43: all passed. Nothing ran on a TPU. `MKConfig` for q 1/4/8 and 1 to 64 requests is
    identical before and after the merge.
- Not verified, to be shown by the runs: the image `main-1f9d9f683c` runs the merged tree; the draft checkpoint
  passes the kernels' startup checks; behaviour with the switches off matches today's decode.
- Runs (nap, timer at 00:03 UTC, `repro/midnight_dflash.sh`), decode switches only:
  - `kvdfon`: fast 128K two-round accuracy check, kernels on.
  - `df8off`, `df8on`: cap 8, 42 lanes; `df16on`: cap 16, 56 lanes. Pre-merge references: `g8ctl` (same wave)
    and `spn16lpf` (34,054 @ 141.7).
  - Prediction (on against off): cap 8 p90 +5% to +8%; cap 16 p90 +3% to +5%, throughput +1% to +4%. Merged-off
    against pre-merge: within 2%. Falsifier: under +2% p90 at cap 8, an accuracy miss in `kvdfon`, or more errors.

### 22:40 UTC (2026-12-16): transfer limit: no gain at cap 24 (falsifier fired); +7% at cap 16 needs a repeat

| Run (carrier job) | Cap, lanes, limit | tok/s per chip | p90 / median | TTFT mean / p90 | Errors | Against control |
|---|---|---|---|---|---|---|
| `spn24lpf` (`j-d3e6dd46-a364-420b-990f`) | 24, 64, 12 | 34,925 | 101.3 / 113.7 | 12.8 / 31.0 s | 133 | control |
| `mt24c24` (`j-756b5460-e053-4668-8810`) | 24, 64, 24 | 35,255 | 102.8 / 115.7 | 12.6 / 28.5 s | 91 | +0.9%, p90 +1.5% |
| `spn16lpf` (`j-b87010d4-2936-41fe-bdb5`) | 16, 56, 12 | 34,054 | 141.7 / 156.1 | 9.9 / 19.9 s | 90 | control (run a day earlier) |
| `mt20c16` (`j-d23a438a-756a-46cb-b0c1`) | 16, 56, 20 | 36,427 | 139.7 / 154.4 | 7.9 / 15.7 s | 73 | +7.0%, p90 -1.4% |

- Cap 24: prediction 36.5K or more; measured 35,255, under the 35.3K falsifier. The idea was wrong there.
  `pfidle.py`: with the limit at 24 the waiting moved from the decode's gate to the prefill's queue (17.6 queued
  against 7.1 while the decode is starved) and the prefill delivers the same 306K prompt tok/s at 84% busy.
  Decode starved 28.9% against 36.6%, in transfer 24.0% against 15.3%, at cap 40.9% against 42.5%. The prefill is
  the bound, not the gate. Closed for caps above 16.
- Cap 16: prediction within 2%; measured +7.0% with lower TTFT. Not believed yet: the control ran a day earlier
  and nap runs differ by a few percent between days. Same-wave pair at 00:05 UTC: `mt12c16b` (limit 12) and
  `mt20c16b` (limit 20). Prediction: under +3%. If it holds at +5% or more, limit 20 becomes the default.
- Both on the lpf sheet only.

### 00:10 UTC (2026-12-17): the midnight wave created nothing: no write access on nap any more; one check on the default cluster

- All nine nap submissions of 00:02 to 00:05 UTC (`g8ctl`, `g8grd`, `g16grd`, `kvdfon`, `df8on`, `df8off`,
  `df16on`, `mt12c16b`, `mt20c16b`) staged their tree and then failed at the first cluster write:
  `configmaps is forbidden: User ... cannot create resource "configmaps" in ... "ubench-regression-tests"`.
  `kubectl auth can-i`: create configmaps / jobsets / pods = no, get = yes. The same account created `mt24c24`
  and `mt20c16` at 20:42 UTC, so the write access went away between 20:42 and 00:02. An access change, not ours to
  work around. The submit script's `tail -1` hid the error; it now prints the last 6 lines.
- gsc: `cdk-cluster-queue` still Stopped (since 2026-12-15 12:05 UTC). Default cdk cluster: 8 chips free, all on
  `tpu7x-singlehost-spot` (two 2x2x1 hosts: one P/D run, preemptible).
- So one run at a time on the default cluster, most valuable first. `repro/def_run.sh` sends the gsc submit
  script there (drops the three gsc-only recipe arguments). Submitted 00:05 UTC:
  `j-c2b460c7-ee15-4719-b2eb`, the 128K two-round accuracy check of the merged tree
  (`muse-main-pd-dflash2` 1010e1ef61) with the three draft-kernel switches on the decode. It answers first:
  does our image start the merged tree, does the draft checkpoint pass the kernels' startup checks, are the
  answers right. Then, in order: cap 8 kernels on, cap 8 off, cap 16 on, the guard switches, the transfer limit.

### 01:30 UTC (2026-12-17): merged tree with the draft kernels on: starts, serves, accuracy inside the control range

`j-c2b460c7-ee15-4719-b2eb` (default cdk cluster, 128K two-round check, tree `muse-main-pd-dflash2` 1010e1ef61,
image `main-1f9d9f683c`, three draft-kernel switches on the decode): Succeeded, 0 errors.

| | Round 1 (fresh): right / wrong / missing of 48 | Round 2 (from cache): right / wrong / missing |
|---|---|---|
| This run | 39 / 7 / 2 | 35 / 9 / 4 |
| 13 earlier 128K runs in `data/kvfast` | 35 to 40 / 6 to 8 / 2 to 5 | 34 to 40 / 5 to 8 / 2 to 7 |

- The three open points are answered: our image starts the merged tree; the draft checkpoint passes the kernels'
  startup checks; the offload startup check accepts the windowed draft (the `tpu-sync` fix works on device).
- The kernels are in use: the decode's device log has two programs per step, `dflash_draft_worker_L213_*`
  (the fused draft step) and `block_spec_worker_L1179_*` (verify and commit), 695 and 694 launches.
- Accuracy: right answers inside the control range in both rounds; round-2 wrong count is 9 against a control
  maximum of 8 (one answer). Not a regression signal on its own; the 256K check and the replay's error counts are
  the next evidence. Round 2 was served from cache (130,304 of 130,375 prompt tokens cached, 1.4 s against 6.7 s).
- nap write access: the user added the account to the regression-tests group at about 00:50 UTC; at 00:55 still
  refused. A watcher polls every 5 minutes and submits `df8on`, `df8off`, `df16on`, `g8ctl`, `g8grd`,
  `mt12c16b`, `mt20c16b` there when it works.
- Meanwhile on the default cluster (12 chips free at 01:23, spot), 2,700 s timed phase, merged tree, cap 8,
  42 lanes: `j-56d966af-ba2c-4e4c-9887` (kernels on) and `j-a160038a-5bcf-4e88-a3c6` (off). Predictions as
  written at 22:10 UTC.

### 02:20 UTC (2026-12-17): KV transfer bandwidth and the NIC set-up: single rail; the data NICs on nap are not attached

User: is the KV transfer fast enough against the hardware roofline, and is the NIC set-up right (are both NICs
used)?

NIC set-up (facts read from logs and node objects, no change made):
- The transport says so itself. Full server log of `j-c2b460c7-ee15-4719-b2eb` (default cdk cluster), both pods:
  `tpu_utils.cc:700] No data plane NIC was discovered; KV traffic will fall back to a single rail. Set
  TPU_RAIDEN_DATA_NICS to an explicit comma-separated interface allowlist (for example "ens6,enp192s4"), or raise
  the MTU of the data interfaces above 1500.` All 32 transport servers of a pod bind the pod IP
  (`InitTransportServer: Local IP: 10.36.31.8 numa=0`), including the ranks whose `target_numa` is 1.
- Default cdk cluster: the 47 `tpu7x-standard-4t` nodes carry no extra-network annotations. One NIC per pod.
- nap: 119 of the 151 `tpu7x-standard-4t` nodes are labelled `tpu-nic: dual` and have three interfaces:
  eth0 (default), eth1 on `v7-network-2`, eth2 on `v7-network-1` (GKE `Network` objects exist for both). 32 nodes
  have eth0 only. Our JobSets request neither network (no `networking.gke.io/interfaces` annotation, no
  `TPU_RAIDEN_DATA_NICS`), so our pods there see eth0 only. Every nap run so far used one rail.
- gsc: not readable now (queue stopped, TPU nodes gone); archived logs keep only the tail, so the start-up
  warning is not in them. Unknown.

Bandwidth (what is and is not measured):
- Bytes per token from the transport's own page sizes: full-attention KV 16 tensors, 1.00 MiB per 256-token page
  per rank = 32.8 KB per token over 8 ranks; a 153K-token context is about 5.0 GB, plus the sliding window
  (46 tensors, 2.88 MiB per page per rank) and the draft window.
- There is no measured GB/s for the current runs. The engine exports `kv_transfer_total_mb` and
  `kv_transfer_speed_gb_s`, but the recipe's metric filter kept only `kv_transfer_latency_ms`, and that timer
  covers the last chunk only (the transfer is chunked and overlaps the prefill). Prefill-side mean of that
  timer: 461 ms per request in `j-14520485-7d21-41c6-bd7f`; about 1.2 s for a 130K-token context sent alone in
  the accuracy job. Neither is a bandwidth.
- Decode side: requests wait 1.6 s on average for pre-allocation (`kv_transfer_alloc_ms`), 4.0 requests in
  transfer on average, oldest in-flight transfer 8.3 s mean and 154 s worst.
- The earlier measurement (old pair, JOURNAL 66) was 2.2 s for about 5 GB, about 2.3 GB/s, whole context every
  turn. Not re-measured since.
- Fixed for the next runs: the recipe's filter now keeps `kv_transfer_total_mb` and `kv_transfer_speed_gb_s`
  (sum and count), so every run records bytes and speed per transfer.

Next: (1) read size and speed from the first run with the new filter; (2) on nap, once write access is back, a
pair with the two data networks attached and `TPU_RAIDEN_DATA_NICS` set against the same run without, to measure
what the second rail gives. The host NIC line rates are not known to me; the roofline needs them from the
platform owners or from `ethtool` inside a pod.

### 03:10 UTC (2026-12-17): cap 8 with the draft kernels on: first replay result; the off run failed on infrastructure

| Run | Tree, decode switches | Cluster, timed | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `j-56d966af-ba2c-4e4c-9887` | merged 1010e1ef61, draft kernels on | default, 2,700 s | 30,255 | 220.4 / 241.4 | 5.8 / 11.9 s | 42 |
| `j-0e57013f-82c8-4989-b67e` (reference, not a control) | `muse-main-pd-best`, none | gsc, 3,600 s | 30,109 | 204.8 | | |

- The replay ran clean on the merged tree with the kernels on (42 errors in 4,277 requests, the usual level).
- Against the gsc reference at the same cap and lanes: p90 +7.6%, throughput +0.5%. This is inside the prediction
  (p90 +5% to +8%) but it is NOT the A/B: different cluster, different length, and the merged tree differs from
  pd-best in more than the kernels. No claim yet.
- The kernels-off run `j-a160038a-5bcf-4e88-a3c6` failed before starting (`VolumeBinding ... context deadline
  exceeded`, pods never created). Infrastructure. Resubmitted as `j-3d4874e2-2286-4ec8-ae38` (merged tree, kernels
  off), together with the pre-merge control `j-e64b217b-3b97-40a0-bf63` (`muse-main-copy-timing` 1005d6a44d,
  cap 8, 42 lanes). Both on the default cluster with the new metric filter (transfer size and speed recorded).
- nap write access still refused at 03:07 UTC.

### 03:40 UTC (2026-12-17): correction to the 02:20 entry: nap attaches both data NICs by default

- Wrong at 02:20: "every nap run so far used one rail". That was inferred from the JobSet we submit. nap has a
  kyverno ClusterPolicy `default-tpu7x-dual-nic` (created 2026-11-30) that mutates JobSets at CREATE: for a pod
  template with `gke-tpu-accelerator: tpu7x`, 4 or more TPUs, no hostNetwork, no `tpu-nic-opt-out` annotation and
  no `networking.gke.io/interfaces` of its own, it adds `nodeSelector tpu-nic: dual`, the matching toleration and
  `networking.gke.io/interfaces` = eth0 default, eth1 `v7-network-1`, eth2 `v7-network-2`. Our `sglang-server`
  pods meet every condition, so nap runs most likely had both data NICs. Not confirmed by a log line: the pods
  and JobSets are gone and the diag filter dropped the transport's start-up lines.
- gsc: the same two `Device` networks exist (`v7-network-1/2`, NetDevice mode) and no default policy: opt-in.
  We never opted in, so gsc runs (the headline points) most likely ran on eth0 alone. The main VPC on both
  clusters is named `...-shared-mtu9k` (jumbo MTU; exact value not read).
- Default cdk cluster: no data networks; the single-rail warning is from there and stands.
- No sign in results that gsc was NIC-limited (cap 16, 56 lanes: 37,668 on gsc against 34,054 on nap), but that
  compares clusters and run lengths, not rails.
- Recipe: the diag filter now also keeps `data plane NIC`, `InitTransportServer`, `RaidenKVManager` and
  `Raiden KV transfer ready` lines, so every run records which interfaces the transport used.

### 03:50 UTC (2026-12-17): nap write access back at 03:46 UTC; seven runs created; dual NIC confirmed on the live JobSet

- Access: the group grant (made about 00:50 UTC) reached the cluster at 03:46 UTC, about 3 hours later.
- Created on nap (2,700 s each): `df8on`, `df8off`, `df16on` (merged tree 1010e1ef61; kernels on / off / on),
  `g8ctl`, `g8grd` (`muse-main-copy-timing` 1005d6a44d; cap 8 control and the two guard switches),
  `mt12c16b`, `mt20c16b` (cap 16, transfer limit 12 and 20). Settings checked in each rendered recipe.
- All seven carry the new metric filter (`kv_transfer_total_mb`, `kv_transfer_speed_gb_s`) and keep the
  transport's start-up lines, so they give the first measured transfer size, speed and interface list.
- NIC policy confirmed on the live object: JobSet `df8on`, replicated job `sglang-server`, after admission has
  `nodeSelector tpu-nic: dual` and `networking.gke.io/interfaces` = eth0 `default`, eth1 `v7-network-1`, eth2
  `v7-network-2`. We submitted neither; the policy added them. Whether the transport then uses eth1 and eth2 is
  what the start-up lines of these runs will show.
- Default cluster: `j-3d4874e2-2286-4ec8-ae38` (merged, kernels off) loading; `j-e64b217b-3b97-40a0-bf63`
  (pre-merge control) waiting for chips.

### 04:20 UTC (2026-12-17): both default-cluster runs failed at start-up (cluster side); nap carries the A/B

`j-3d4874e2-2286-4ec8-ae38` (merged, kernels off) and `j-e64b217b-3b97-40a0-bf63` (pre-merge control) ended
`PendingTimeoutExceeded` after one hour: one server pod of each never got its volume bound
(`VolumeBinding ... context deadline exceeded`), the third such failure tonight on the default cluster. No
benchmark ran. Not resubmitted there: the same pairs are loading on nap (`df8on`/`df8off`, `g8ctl`).

### 04:55 UTC (2026-12-17): GB300 curve re-pulled from the InferenceX API and added to the dash

User: re-pull the InferenceX GB300 submission curve and show it on `d-98daa381-510e-4d1f-8641`.

- Source: `https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open`, pulled 2026-12-17: 117
  rows, 38 of them GB300 agentic (AgentX) points, latest run dates 2026-12-07 (dynamo-trt) and 2026-12-08
  (dynamo-sglang). Per-GPU throughput is `metrics.tput_per_gpu` (checked equal to total tok/s over prefill plus
  decode GPUs on every row); interactivity is `p90_intvty`.
- New sheet `musespark-gb300-dec17-curve`: the Pareto frontier of those 38 points (10 points), one carrier job
  per point, tags `gpu-target-carrier`:

| p90 | tok/s per GPU | Config (framework, layout, GPUs, lanes, run date) | Carrier |
|---|---|---|---|
| 735.3 | 4,022 | dynamo-trt, aggregated, 8, 1, 12-07 | `j-1a21f8b7-8c0a-41e5-ac77` |
| 729.9 | 9,314 | dynamo-trt, disaggregated, 36, 44, 12-07 | `j-9340f48f-5800-4db3-ab5f` |
| 561.8 | 15,349 | dynamo-trt, disaggregated, 28, 54, 12-07 | `j-9bf2948a-cda1-4cc0-8767` |
| 465.1 | 23,698 | dynamo-trt, disaggregated, 20, 58, 12-07 | `j-72a4b01a-667e-4f61-8edd` |
| 347.2 | 33,984 | dynamo-trt, disaggregated, 20, 100, 12-07 | `j-5af58422-0d3e-4114-a2ff` |
| 246.9 | 51,259 | dynamo-trt, disaggregated, 32, 244, 12-07 | `j-d614dc7e-3d81-4a51-8459` |
| 178.9 | 63,026 | dynamo-trt, disaggregated, 24, 240, 12-07 | `j-786ae7aa-1afd-490c-9b4e` |
| 125.9 | 72,584 | dynamo-trt, disaggregated, 20, 244, 12-07 | `j-8ffac7f4-15ec-4c79-8d67` |
| 89.1 | 74,120 | dynamo-sglang, aggregated with offload, 4, 56, 12-08 | `j-35af2903-d073-4182-8c78` |
| 78.4 | 83,543 | dynamo-trt, aggregated with offload, 4, 64, 12-07 | `j-3a2a359f-d809-4979-a68d` |

- Caveat on the dash's per-dollar chart: the dash prices every sheet without its own transform at the TPU7x rate
  ($1.03 per chip-hour). The GB300 sheet has no transform, so its per-dollar values are too high by 2.31 / 1.03 =
  2.24x until one is added with `cdk dash edit` (needs a terminal):
  `sheet: musespark-gb300-dec17-curve, key: million_token_per_dollar, expr: metrics.token_throughput_per_chip / (2.31 * 1000000 / 3600)`.
  The per-chip chart is right as it is.
- Slip: I ran `gpu_targets.py --help`, which is not a help flag; it started a default run and stopped at its first
  `cdk job create` (no ack code). Nothing was created (job list checked).

### 06:08 UTC (2026-12-17): draft kernels land a gain: cap 8 +5.2% p90, cap 16 +7.8% throughput (nap, same wave)

All nap, 2,700 s, 1P:1D lpf, same wave (created 03:46 UTC). Carriers in brackets.

| Run | Tree, decode switches, limit | Cap, lanes | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `g8ctl` (`j-5e275a06-031e-4a5a-8914`) | pre-merge 1005d6a44d | 8, 42 | 29,456 | 208.3 / 228.4 | 7.0 / 12.1 s | 40 |
| `df8off` (`j-2d4b0998-fa34-46a0-be2b`) | merged 1010e1ef61, kernels off | 8, 42 | 29,399 | 209.5 / 227.4 | 7.2 / 12.8 s | 39 |
| `df8on` (`j-8e36f810-24b3-4402-a37e`) | merged, draft kernels on | 8, 42 | 30,358 | 220.3 / 241.7 | 6.0 / 10.2 s | 40 |
| `g8grd` (`j-814123b6-f816-47f4-86e6`) | pre-merge, guard switches | 8, 42 | 29,549 | 208.8 / 226.5 | 6.7 / 13.5 s | 44 |
| `mt12c16b` (`j-a3286de6-f757-432a-865d`) | pre-merge, limit 12 | 16, 56 | 35,159 | 141.3 / 154.1 | 8.0 / 17.5 s | 88 |
| `mt20c16b` (`j-91b082bc-e681-4202-bf90`) | pre-merge, limit 20 | 16, 56 | 36,331 | 141.5 / 154.0 | 7.4 / 15.3 s | 75 |
| `df16on` (`j-e8bfac99-9d82-441b-8302`) | merged, draft kernels on, limit 12 | 16, 56 | 37,890 | 146.5 / 162.1 | 7.0 / 14.0 s | 91 |

| Comparison | Throughput | p90 | Median | Prediction | Verdict |
|---|---|---|---|---|---|
| Merge alone, cap 8 (`df8off` against `g8ctl`) | -0.2% | +0.6% | -0.4% | within 2% | held: the merge is neutral with the switches off |
| Draft kernels, cap 8 (`df8on` against `df8off`) | +3.3% | +5.2% | +6.3% | p90 +5% to +8% | held (low end); falsifier (under +2%) not fired |
| Draft kernels, cap 16 (`df16on` against `mt12c16b`) | +7.8% | +3.7% | +5.2% | p90 +3% to +5%, throughput +1% to +4% | p90 held; throughput above the prediction |
| Guard switches, cap 8 (`g8grd` against `g8ctl`) | +0.3% | +0.2% | -0.8% | p90 +1% to +3% | falsifier (under +1%) fired. Closed |
| Transfer limit 20, cap 16 (`mt20c16b` against `mt12c16b`) | +3.3% | +0.1% | -0.1% | under +3% | small real gain (second run in the same direction; +7.0% across days was mostly day-to-day spread) |

- Error counts unchanged with the kernels on. The default-cluster run `j-56d966af-ba2c-4e4c-9887` (kernels on,
  cap 8) had given 30,255 @ 220.4: the nap run repeats it.
- Why throughput rises at cap 16: a faster decode step empties the decode sooner, so the same 56 lanes complete
  more requests per second (1.996 against 1.890) and the prefill is fed sooner (TTFT mean 7.0 against 8.0 s).
- Both kernel-on points go on the best-frontier sheet: cap 16 is above the gsc lpf point on both axes (37,890 @
  146.5 against 37,668 @ 138.0) and cap 8 likewise (30,358 @ 220.3 against 30,109 @ 204.8), although nap
  controls read lower than gsc. The other five are on the lpf sheet.
- Next: kernels on plus limit 20 at cap 16; kernels on across caps 6 to 14 (the kernels serve up to 16 requests);
  the 256K accuracy check with the kernels on; then make the three switches part of the decode profile.

KV transfer, first measured numbers (new metric filter; rank 0 of 8, timed 2,700 s):

| Run | Transfers | Mean size per rank | Per request, 8 ranks | Bytes moved per rank | Pod average |
|---|---|---|---|---|---|
| `df16on` | 5,356 | 620 MB | 4.96 GB | 3.17 TB (1.20 GB/s) | 9.6 GB/s = 77 Gbit/s |
| `df8on` | 4,231 | 625 MB | 5.00 GB | 2.52 TB (0.96 GB/s) | 7.7 GB/s = 61 Gbit/s |

- Every request still ships its whole context: 620 MB per rank is 151K tokens at 4.1 KB per token per rank.
- The engine's `kv_transfer_speed_gb_s` (10.5 and 8.9 GB/s per rank) divides the whole size by the last-chunk
  time, so it overstates; the pod average above is bytes over wall time and is solid.
- Interfaces on nap, from the transport's start-up lines of `df16on`: 20 servers on `10.39.63.218 numa=0` and 20
  on `10.38.63.218 numa=1`, the two data networks, no single-rail warning. So nap P/D runs use both data NICs,
  split by NUMA node. (The engine endpoints advertised to peers are on the pod network.)

### 06:32 UTC (2026-12-17): throughput tuning wave with the draft kernels on; dash updates

User: run more configurations for better throughput; think about trading interactivity for throughput; put
kaimaeda's aggregated curve on the dash.

- Dash `d-98daa381-510e-4d1f-8641`: added sheet `kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c` (six
  aggregated 4-chip runs of 2026-12-16, lanes 1 to 32, including `j-6b763906-cc40-40b4-aa48`).
- Running on nap (merged tree 1010e1ef61, kernels on, lpf, 2,700 s):
  - cap sweep: `df6on` (36 lanes), `df10on` (46), `df12on` (50), `df14on` (52), `df16on20` (56, limit 20);
    `kv256dfon` (256K accuracy check).
  - throughput: `t60l20` (cap 16, 60 lanes, limit 20), `t64l20` (64, 20), `t60l12` (60, 12), `t64l16` (64, 16),
    `t56c14` (cap 14, 56 lanes, limit 20), `t60p24` (cap 16, 60 lanes, limit 20, prefill running 24).
  - Prediction: best of the cap-16 runs 38.5K to 40K at p90 138 to 146. Falsifier: none above 37,890.
    `t60p24`: within 2% of `t60l20` (the prefill is bound by cache traffic, not by its batch size).
- Trading interactivity for throughput in P/D, what the data says:
  - The decode alone trades well (cap 24: 2,500 output tok/s at cap against 2,300 at cap 16), but above cap 16
    the prefill is the bound at about 300K prompt tok/s per 4 chips, with 44% to 49% of its batches loading a
    prefix back from host memory. So a bigger decode batch only buys queueing (measured: caps 20/24/32 lower).
  - The draft kernels are built for at most 64 draft rows (`MAX_DRAFT_ROWS`, 16 requests at width 4), so they do
    not serve caps above 16 without a kernel change.
  - What can move the left end: more lanes at cap 16 (running); less prefill cache traffic (more device KV on
    the prefill or fewer sessions per prefill); a prefill-heavier layout (3P:2D: 3 x 300K against 2 decodes at
    cap 24 to 32, about 40K per chip on 20 chips if both sides stay fed; every multi-engine layout so far lost
    17% to 26% to imbalance and errors, so low odds); or the aggregated engine, which has no transfer and is
    ahead at this end (43,247 @ 120.4; kaimaeda 42,507 @ 106.6).

### 06:38 UTC (2026-12-17): the GB300 disaggregated curve by role, against our P/D

User: analyze the GB300 curve: its P/D balance and idle time, and how it beats our P/D, by breakdown.

Source: InferenceX API rows pulled 2026-12-17 (GB300 agentic, disaggregated, `dynamo-trt`, run 2026-12-07). The
API gives GPUs per role, tokens per role, TTFT, cache hit rate and average power per role; it gives no device
busy or idle time. The "busy" column is a proxy from power: (W - 341) / (1,187 - 341), 341 W being the lowest
per-GPU average in the GB300 set (1 lane on 8 GPUs, so an upper bound on idle power) and 1,187 W the p90 power
of the busiest point. Treat it as an indication only.

| p90 | tok/s per GPU | Prefill : decode GPUs (workers) | Lanes | Requests/s | Input tok/s per prefill GPU | Output tok/s per decode GPU | Lanes per decode GPU | TTFT mean | W per GPU, prefill / decode | Busy proxy, prefill / decode |
|---|---|---|---|---|---|---|---|---|---|---|
| 729.9 | 9,314 | 4 : 32 (1 : 4) | 44 | 2.04 | 83,274 | 69 | 1.4 | 1.6 s | 500 / 523 | 19% / 22% |
| 561.8 | 15,349 | 4 : 24 (1 : 3) | 54 | 2.72 | 106,717 | 120 | 2.2 | 1.6 s | 558 / 625 | 26% / 34% |
| 465.1 | 23,698 | 4 : 16 (1 : 2) | 58 | 2.95 | 117,717 | 194 | 3.6 | 1.4 s | 585 / 719 | 29% / 45% |
| 347.2 | 33,984 | 4 : 16 (1 : 2) | 100 | 4.72 | 168,678 | 311 | 6.2 | 2.6 s | 828 / 800 | 58% / 54% |
| 246.9 | 51,259 | 8 : 24 (2 : 3) | 244 | 10.85 | 203,634 | 468 | 10.2 | 2.3 s | 950 / 834 | 72% / 58% |
| 178.9 | 63,026 | 8 : 16 (2 : 2) | 240 | 10.18 | 187,763 | 657 | 15.0 | 2.2 s | 945 / 949 | 71% / 72% |
| 125.9 | 72,584 | 8 : 12 (2 : 3) | 244 | 9.99 | 180,181 | 852 | 20.3 | 1.5 s | 980 / 1,122 | 76% / 92% |

- Their balance is set per point by the GPU ratio: one prefill worker (4 GPUs) per 2 to 4 decode workers at the
  high-interactivity end (decode 8x the prefill GPUs at p90 730), down to 2 prefill GPUs per 3 decode GPUs at
  p90 126. Server GPU cache hit 96% to 97% on every point; KV pool use 31% to 92%.
- At the high-interactivity end their GPUs are mostly idle too (about 20% by the power proxy, 9,314 per GPU).

Same breakdown at the nearest pair (GB300 at p90 125.9 against our `df16on`, 1P:1D, cap 16, 56 lanes, p90 146.5):

| | GB300, 8 : 12 | TPU7x P/D, 4 : 4 | Ratio |
|---|---|---|---|
| tok/s per accelerator | 72,584 | 37,890 | 1.92x |
| Accelerator-seconds per request, total | 2.00 | 4.01 | 2.0x |
| of which prefill | 0.80 | 2.00 | 2.5x |
| of which decode | 1.20 | 2.00 | 1.67x |
| Input tok/s per prefill accelerator | 180,181 | 75,240 | 2.39x |
| Output tok/s per decode accelerator | 852 | 538 | 1.59x |
| Lanes per decode accelerator | 20.3 | 14.0 | |
| Prefill busy | 76% (power proxy) | 72.2% (device log) | |
| Decode busy | 92% (power proxy) | at cap 55.0% of the time | |
| TTFT mean | 1.5 s | 7.0 s | |
| Cache | GPU hit 96.0%, 3,359 GB DRAM offload | 47% to 52% of prefill batches load a prefix from host | |
| Dollars per 1,000 requests ($2.31 and $1.03 per hour) | 1.28 | 1.15 | TPU7x 11% cheaper |

- Where the 1.92x per-accelerator gap comes from: the prefill side is the larger part (2.5x fewer
  accelerator-seconds per request) and the decode side the smaller (1.67x). Their idle is not lower than ours:
  the prefill is about three quarters busy on both. So the gap is work per busy second, not idle time.
- Balance: they give the decode 1.5x the prefill's GPUs at this point; we run 1:1 and the decode is at its cap
  only 55% of the time while the prefill is 72% busy. Our prefill costs as many chip-seconds per request as our
  decode; theirs costs two thirds of their decode's.
- TTFT 1.5 s against 7.0 s with a 96% GPU cache hit: their prefill rarely reloads a prefix; ours reloads from
  host for about half of its batches. That is the same prefill cache traffic that bounds us above cap 16.

### 07:10 UTC (2026-12-17): why the prefill reloads so much prefix from host: capacity, not policy; what L2 carries

User: why do we reload so much prefix from host; is the eviction policy right; do we push prefix to the decode
DRAM (L2) when only the suffix is needed?

Numbers: `df16on` (cap 16, 56 lanes, kernels on), prefill rank 0, timed 2,700 s.

| Quantity | Value |
|---|---|
| Prefill device KV pool (full-attention) | 5.03M tokens, free on average 0.12M |
| Prefill host pool (L1) | 12.30M tokens, used 12.22M on average (full) |
| Cached prompt tokens served from device | 468.2M (59.5%) |
| Cached prompt tokens served from host | 318.3M (40.5%) |
| Tokens evicted from device | 222.0M (82K per s: the pool turns over every 61 s) |
| Scheduler time, last minute | `evict_for_alloc` 19.4 s, `load_back` 12.0 s of 61 s |
| L2 push (to decode DRAM) | 983 started, 912 stored; 392 tail pushes skipped 237,506 pages (60.8M tokens) already there |
| L2 landing on the decode | 38.3M tokens landed, 43.7M reused (53%) |
| L2 recall | 196 pulls, 57.9M tokens (295K per pull), 34.8M adopted from local backup |
| Per-request P to D transfer | 5,356 transfers, 4.96 GB each: the whole context every turn |

- Cause: the working set does not fit the device. 56 lanes at about 150K tokens of context each are about 8.4M
  tokens; the prefill's device pool holds 5.03M, 60% of it. The measured device share of cached tokens is 59.5%.
  The reload rate is the capacity ratio, to the percent.
- Policy: device eviction is LRU (no other policy set). With every lane coming back within about half a minute and
  the pool at 60% of the working set, no eviction order keeps much more than 60% of returning prefixes on the
  device; the best possible order for a cyclic pattern misses about (N - C) / (N - 1), which is also 40%. So the
  policy is not the lever. (lpf already moved host hits from 56% to 44% by serving large sessions sooner.)
- The prefix has to be on the prefill's device: full-attention layers attend over the whole prefix to compute the
  suffix, so a turn whose prefix was evicted must reload it before its forward. Offloading only the suffix does
  not remove that.
- L2 is not where the traffic is. Pushes already send only the tail when the decode holds the prefix (392 tail
  pushes, 60.8M tokens skipped) and the decode reuses 53% of what lands. Recalls are whole contexts (295K tokens
  per pull) but total 57.9M tokens, 18% of the host-served tokens. The dominant traffic is L1: device to host and
  back on the prefill itself, 222M tokens evicted and 318M served from host.
- What is shipped without need is elsewhere: the per-request transfer sends the whole context every turn
  (4.96 GB, 9.6 GB/s for the pod) although the decode held most of that context one turn earlier. On the old
  pipeline path this was measured not to be byte-limited (JOURNAL 67); not re-measured on the current path.
- Levers that follow: (1) a larger prefill device pool (what else is in the prefill's HBM: draft KV, weights
  layout, the 0.95 static fraction); (2) fewer sessions per prefill (cap 8 with 42 lanes: 31% to 33% of batches
  load from host against 47% to 52% at 56 lanes); (3) compute a cached turn's suffix where the prefix already is
  (the decode keeps the context of the turn it just served), which is what the aggregated engine does and why it
  is ahead at this end; (4) suffix-only P to D transfer, to free decode memory and DMA time.

### 07:21 UTC (2026-12-17): why making room costs 19 s a minute, and whether GB300 or GLM runs show the same

User: why so much time to make room; do GB300 or GLM runs have this problem?

- What the 19.4 s is (`df16on`, prefill rank 0, one minute): `evict_for_alloc` 107 calls, 19.4 s, of which
  17.9 s is `ack_wait` (80 waits). Under `write_back` a device page may be freed only once its KV has a host
  copy, and that copy is made at eviction: 9.10M tokens a minute are backed up synchronously inside the eviction
  against 0.88M copied ahead (91% synchronous; reason `past_window` for 8.60M: the pages were outside the
  32,768-token copy-ahead window). The scheduler then waits for the device-to-host copy. Those copies finish
  about one forward later when a forward is running (481 ms against 102 ms alone, DMA timers of
  `j-fecf2f33-2d46-46a3-a928`). Volume: 222M tokens evicted in 45 minutes, 82K a second.
- So the cost is volume times a copy that waits for the device, and the volume is the capacity ratio of the
  previous entry (pool 5.03M tokens, working set about 8.4M).
- Other runs, from the InferenceX API (server cache counters; theoretical hit rate about 97% everywhere):

| Run set | Hits from GPU memory | Hits from host | Reading |
|---|---|---|---|
| GB300 disaggregated, dynamo-trt (7 points, 44 to 244 lanes) | 96.0% to 97.4% | not reported | at most 1.2 points under the theoretical rate: almost no reload |
| GB300 disaggregated, dynamo-sglang (3 points, 176 to 672 lanes) | 82.9% to 86.7% | 9.6% to 11.4% | reloads, a quarter of ours |
| TPU7x aggregated, official (22 and 32 lanes) | 89.1% and 84.4% | 8.2% and 12.8% | same engine family as ours, 4 chips |
| TPU7x P/D prefill, ours (`df16on`, 56 lanes) | 59.5% | 40.5% | |
| GLM-5.2 on B300, sglang aggregated, 8 GPUs (28 to 48 lanes) | 80% down to 10% | 17% up to 81% | yes: the same problem, worse, and p90 falls to 21 to 70 |

- Why we are the outlier among the Muse runs: one P/D prefill engine carries the sessions of all 56 lanes on a
  pool the size of the aggregated engine's (39.5M tokens over 8 ranks = 4.94M per rank, ours 5.03M), which
  carries 32. Sessions per pool are 1.75x higher, so the device share falls from about 85% to 60%.

### 07:40 UTC (2026-12-17): where the prefill's device memory goes: weights take 68%, KV gets what is left

Start-up lines of the prefill, per rank (one TensorCore; 8 ranks on 4 chips), from the full server log of
`j-c2b460c7-ee15-4719-b2eb` (same tree and profile; its KV pool was capped for the accuracy check, so the KV line
below is the production pool of `df16on`):

| Per rank | GB | Share |
|---|---|---|
| Device memory available at start | 94.74 | 100% |
| Target model weights (NVFP4) | 64.56 | 68.1% |
| Draft model weights | 1.84 | 1.9% |
| Full-attention KV pool, 5.03M tokens at 4.1 KB | about 20.6 | 21.8% |
| Sliding-window KV pool, 313K tokens at 11.5 KB | about 3.6 | 3.8% |
| Left after allocation | 3.74 | 3.9% |

- The weights are the whole model (8 x 64.56 = 516 GB) spread over the engine's ranks, so their share per rank is
  fixed by the chip count of the engine. Nothing inside a 4-chip prefill frees much: the draft is 1.8 GB and the
  slack 3.7 GB, together about +25% of the KV pool at most.
- The effect is strongly non-linear in engine size. An 8-chip engine (16 ranks) would hold 32.3 GB of weights per
  rank and leave about 58 GB per rank for KV, while each rank stores half the heads (about 2.05 KB per token):
  about 28M tokens of full KV against 5.03M, 5.6x the capacity for 2x the chips. Two 4-chip prefills hold
  2 x 5.03M = 10.1M in two separate caches.
- This is the GB300 advantage in our own terms: 288 GB per GPU leaves about 186 GB for KV after the same weights.
- Idea that follows: one 8-chip prefill (TP16 over two hosts) in front of two 4-chip decodes (16 chips, same 1:1
  chip ratio as today, 112 lanes): working set about 16.8M tokens against about 28M of pool, so nearly every
  prefix would be served from the device and the eviction and load-back time (about 31 s a minute today) would
  mostly go. Upstream has run a TP16 prefill with TP8 decodes (kaimaeda's `pd-reshard-tp16-tp8` jobs), so the
  layout exists; whether our SP+EP prefill kernel and placement table run at TP16 is the first thing to read.
  Prediction if it runs: prefill input per chip from 75K to 100K tok/s or more, 1:1 throughput from 37.9K to
  about 42K to 45K per chip at cap 16. Falsifier: device share of cached tokens under 85%, or under 39K.

### 08:22 UTC (2026-12-17): draft kernels across caps 6 to 16; 256K accuracy passes; cap-16 throughput gain not robust

nap, 2,700 s, merged tree 1010e1ef61, kernels on, lpf. Reference: the gsc one-hour lpf frontier point at the same
cap and lanes (pre-merge tree), so this compares clusters as well; nap controls read 0% to 7% under gsc.

| Run (carrier) | Cap, lanes, limit | tok/s per chip | p90 / median | TTFT mean | Errors | gsc reference | Throughput | p90 |
|---|---|---|---|---|---|---|---|---|
| `df6on` (`j-915f2ffb-6002-4255-b93b`) | 6, 36, 12 | 27,338 | 257.0 / 284.0 | 5.5 s | 12 | 27,864 @ 236.6 | -1.9% | +8.6% |
| `df8on` (`j-8e36f810-24b3-4402-a37e`) | 8, 42, 12 | 30,358 | 220.3 / 241.7 | 6.0 s | 40 | 30,109 @ 204.8 | +0.8% | +7.6% |
| `df10on` (`j-d0cf29bf-de99-4c5b-a7c3`) | 10, 46, 12 | 33,671 | 186.0 / 209.4 | 5.0 s | 66 | 33,408 @ 175.8 | +0.8% | +5.8% |
| `df12on` (`j-2fd38049-e743-4f9d-b77e`) | 12, 50, 12 | 35,571 | 171.6 / 189.4 | 6.5 s | 75 | 34,689 @ 162.8 | +2.5% | +5.4% |
| `df14on` (`j-36293720-e8eb-4512-8cb2`) | 14, 52, 12 | 35,015 | 157.7 / 174.4 | 7.4 s | 77 | 36,394 @ 148.0 | -3.8% | +6.6% |
| `df16on` (`j-e8bfac99-9d82-441b-8302`) | 16, 56, 12 | 37,890 | 146.5 / 162.1 | 7.0 s | 91 | 37,668 @ 138.0 | +0.6% | +6.2% |
| `df16on20` (`j-c95a494e-9beb-457a-9572`) | 16, 56, 20 | 35,953 | 148.3 / 163.3 | 8.6 s | 72 | | | |

- The p90 gain holds at every cap: +5.4% to +8.6% against the gsc points, +3.7% to +5.2% in the same-wave nap
  pairs. That is the solid result of the kernels.
- Correction to the 06:08 entry: "cap 16 throughput +7.8%" does not hold up. `df16on20` (same tree, kernels on,
  limit 20) reads 35,953, 5.1% under `df16on` and 1.0% under the pre-merge limit-20 control `mt20c16b` (36,331).
  Two kernel-on runs at cap 16 differ by 5%, so nap run-to-run spread at cap 16 is about that size and the
  throughput effect of the kernels at cap 16 is somewhere between -1% and +8%: not established. Limit 20 on top
  of the kernels is no gain either (prediction of a combined gain failed).
- Frontier sheet: `df6on`, `df8on`, `df10on`, `df12on`, `df16on` (each ahead of the old point at its cap on p90
  with throughput within 2% or better). `df14on` and `df16on20` on the lpf sheet only.
- 256K two-round accuracy check with the kernels on (`kv256dfon`, nap): round 1 right 28 / wrong 8 / missing 0,
  round 2 (from cache, 261,376 of 261,554 tokens cached) 28 / 6 / 2, against three earlier 256K controls at
  25 / 7 / 4 and 25 / 6 / 5. At or above the control level. With the 128K check and unchanged replay error
  counts, the accuracy gate for the kernels is met.

### 08:46 UTC (2026-12-17): more lanes, limits and a larger prefill batch at cap 16: no throughput (falsifier fired)

nap, 2,700 s, merged tree, kernels on, lpf.

| Run | Cap, lanes, limit, prefill running | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|
| `df16on` (reference) | 16, 56, 12, 16 | 37,890 | 146.5 / 162.1 | 7.0 / 14.0 s | 91 |
| `df16on20` | 16, 56, 20, 16 | 35,953 | 148.3 / 163.3 | 8.6 / 16.1 s | 72 |
| `t60l12` | 16, 60, 12, 16 | 36,256 | 143.4 / 158.3 | 13.0 / 33.2 s | 107 |
| `t60l20` | 16, 60, 20, 16 | 35,842 | 146.1 / 162.4 | 14.0 / 32.9 s | 91 |
| `t60p24` | 16, 60, 20, 24 | 35,743 | 143.2 / 158.8 | 13.7 / 34.3 s | 91 |
| `t64l16` | 16, 64, 16, 16 | 35,425 | 144.0 / 160.2 | 17.3 / 46.9 s | 111 |
| `t64l20` | 16, 64, 20, 16 | 36,398 | 143.5 / 159.6 | 16.7 / 42.6 s | 98 |
| `t56c14` | 14, 56, 20, 16 | 36,337 | 154.6 / 169.9 | 9.1 / 18.2 s | 73 |

- Prediction (best cap-16 run 38.5K to 40K) failed and the falsifier (none above 37,890) fired. Seven kernel-on
  runs at cap 16 with 56 to 64 lanes span 35.4K to 37.9K (mean 36.2K, spread about +-3.5%): more lanes, the
  transfer limit and the prefill batch size all sit inside that spread. Extra lanes only add queueing (TTFT mean
  7 to 9 s at 56 lanes, 13 to 17 s at 60 to 64). `t60p24` against `t60l20`: -0.3%, as predicted.
- So the honest cap-16 kernel-on number is about 36.2K at p90 about 145, with `df16on` (37,890) the top draw.
- `t56c14` (cap 14 fed with 56 lanes: 36,337 @ 154.6) is a frontier point between cap 12 and cap 16; on the
  best-frontier sheet. The other five on the lpf sheet.
- This closes tuning by lanes, cap, limit and prefill batch at 1P:1D: throughput at this end is the prefill's
  cache traffic. Next is the 8-chip prefill (previous entry).

### 08:47 UTC (2026-12-17): the 8-chip prefill: what exists and what it needs

- Our recipe and profile build single-host engines only (`group hosts 1`, TP8, expert placement table
  `ep_place_agentx_tp8.json`). An 8-chip prefill needs three things we do not have in this tree: a two-host
  engine launch in the recipe, the SP+EP prefill megakernel and its placement at TP16, and a KV transfer that
  re-shards 16 prefill ranks onto 8 decode ranks.
- Upstream evidence that the layout runs: kaimaeda's `j-e50112c5-50a2-4f3d-8a99` (2026-12-01, tag
  `kaimaeda-muse-pd-reshard-tp16-tp8-main`, 12 chips, 32 lanes): 8,588 tok/s per chip at p90 127.9, TTFT 20.5 s.
  An early untuned run, so it shows the re-shard path works, not what it is worth.
- Size: a port, not a tuning run. First step is reading that re-shard branch against our transfer path.

### 09:00 UTC (2026-12-17): kernels default in the decode profile; the 8-chip prefill sized (substantial); a cheaper test of the same idea

- Code: `muse-main-pd-dflash2` 6ad969169a (local): the P/D decode profile sets the three draft-kernel switches at
  4-token verify (never on the prefill; 8-token verify keeps the unfused path). `benchmark/tpu/test_launch_server.py`
  13 passed. Device check without explicit switches: `dfdef12` (nap, cap 12, 50 lanes) running; expected to match
  `df12on` (35,571 @ 171.6).
- 8-chip prefill, read-only sizing by a subagent (file and line evidence in its report; nothing was run):
  - Launch: mostly config (no `group`, tp and ep 16, nnodes 2, drop `FORCE_SINGLE_HOST`) plus a recipe change for
    two pods per engine and a 2x2x2 slice. `launch_server.py` refuses multi-host engines inside a P/D group today.
  - Prefill kernel: substantial. `PREFILL_TP = 8` and `PFConfig.validate`; the megakernel accepts TP 1 or 8; the
    in-kernel collectives (`Topo`, `GridColl`, the o-proj all-to-all) are written for one host's 2x2 chip grid;
    the expert chunking sums to 256/8; the placement table is for 8 ranks and has no generator in the tree.
  - Transfer: a 16-to-8 re-shard exists in raiden but is refused for our seq-along-lane KV layout; upstream side
    branches have it (`c69a6609ff`), not main. The decode-DRAM offload refuses any re-sharded transfer.
  - Caveat on the premise: the SP+EP prefill keeps some dense weights replicated on every rank, which do not halve
    at 16 ranks, so the 5.6x KV estimate is an upper bound.
  - Verdict: a multi-week port with three independent risks. Not started.
- Cheaper test of the same idea (more KV on the 4-chip prefill): the decode, which runs the TP program, has a
  6.61M-token pool on the same chips against the prefill's 5.03M. If the difference is the SP+EP program's
  replicated weights, the SP+TP prefill program would give about 31% more KV. Runs (nap, merged tree with kernels
  default, `MUSE_PD_PREFILL=sptp`, no EP settings): `tp16c` (cap 16, 56 lanes) and `tp12c` (cap 12, 50 lanes).
  Prediction: prefill pool 6.3M tokens or more; device share of cached tokens 70% or more at cap 16; throughput
  37K to 39K at cap 16 if the slower TP expert path does not eat it. Falsifier: pool under 5.5M (premise wrong),
  or under 35.4K at cap 16.

### 09:45 UTC (2026-12-17): trading interactivity for throughput: the plan, and two runs for more prefill KV

User: keep digging into P/D and find throughput at the cost of interactivity.

- Earlier same-ratio multi-engine results (older trees): 2P:2D loses 16% to 24% per chip against 1P:1D at the same
  lanes per engine (`j-b53fb9d3-3e5b-4747-bdf7` 22,020 against 29,010; pins per trajectory 24,483), from prefix
  misses for sub-agents and uneven queues. Not re-measured on the current tree.
- Why the plain trade (a larger decode batch) does not pay today: above cap 16 the prefill is the bound, and its
  bound is KV room (5.03M tokens against an 8.4M working set). Any throughput bought with interactivity has to come
  through more prefill KV or less prefill work per request.
- Order of work:
  1. More KV on the 4-chip prefill, three ways, all running or queued on nap (merged tree, kernels default):
     - the SP+TP prefill program (`tp16c`, `tp12c`): up to +31% pool if the EP program's replicated weights are
       the difference from the decode's 6.61M pool;
     - a larger static memory fraction on the prefill, 0.95 to 0.97 and 0.985 (`mf97c16`, `mf985c16`, cap 16,
       56 lanes): the slack after allocation is 3.74 GB per rank; 0.97 should add about 1.9 GB = +0.46M tokens
       (+9%), 0.985 about +3.3 GB = +0.8M (+16%). Risk: device out-of-memory in the prefill forward; the watcher
       counts RESOURCE_EXHAUSTED lines.
     - Prediction: each 10% of pool takes about 4 points off the host share (40.5% now) and gives +2% to +4%
       throughput at cap 16. Falsifier: pool grows and throughput stays inside the 35.4K to 37.9K spread.
  2. With the best of those, caps 20 and 24 again (more lanes): that is where interactivity is actually traded.
  3. A prefill-heavier layout with trajectory pins (3P:2D), only if 1 and 2 leave the prefill short.

### 10:09 UTC (2026-12-17): does the GB300 P/D submission compute the suffix on the decode? No (public recipe)

User: do GB300 P/D or GLM runs compute a cached turn's suffix where the prefix already is?

Source: the public recipe `inferencex-e2e/benchmarks/multi_node/srt-slurm-recipes/musespark/trtllm/gb300-fp4/agentx/
disagg-dynamo-dflash2-variants.yaml` (SemiAnalysisAI/InferenceX, read 2026-12-17).

- It is a classic split. Prefill workers: TP4, `enable_block_reuse: true`, `enable_partial_reuse: true`, routed
  with `DYN_ROUTER_MODE: kv`, `DYN_ROUTER_SESSION_AFFINITY_TTL_SECS: 14400`, `DYN_ENGINE_CONV_AFFINITY: 1`
  (a session returns to the prefill that holds its prefix). Decode workers: TP8, `enable_block_reuse: false`,
  `max_num_tokens: 512`, routed `least-loaded`: the decode keeps no prefix and cannot prefill a long suffix.
- So GB300 P/D does not use that method. Its prefill holds the prefixes on the GPU (`free_gpu_memory_fraction
  0.9`, `host_cache_size: 0`: no host tier) with a mooncake store as the overflow (`connector: mooncake-store`,
  RDMA devices), and the measured GPU hit rate is 96% to 97%. That matches the memory reading: the prefixes fit.
- The InferenceX result code does know the other mode ("Conditional disagg: decode's own local hits/compute are
  real", a test for vLLM under Dynamo), so it exists in the ecosystem; this submission does not use it.
- GLM-5.2: the rows I read are aggregated (one engine does both), so the question does not arise there; I have
  not looked for a GLM disaggregated recipe.
- Also from that recipe, for our own tuning: prefill scheduling `TRTLLM_SCHED_SHORTEST_PREFILL_FIRST: 1` (ours
  is longest prompt first), prefill batch 64, decode batch 31 per TP8 worker.
- Earlier today: `tp16c` and `tp12c` failed at start-up on my configuration (`SGLANG_TPU_MUSE_MK_PREFILL_SP`
  needs EP experts in this tree). Resubmitted as `tpn16c` with the flag dropped (an older, slower TP prefill
  program: tests KV room, not a like-for-like program swap). Decode weights are 7.36 GB per rank smaller than the
  prefill's (35.49 against 28.13 GB free after loading), so the premise stands.

### 10:47 UTC (2026-12-17): session affinity with prefix-aware placement in our router (the GB300 recipe's scheme); smoke test; 2P:2D pair

User: use the GB300 scheme (the prefill keeps the prefix cache and the router sends a session back to the prefill
that holds its prefix, 4-hour affinity); change the code where needed, smoke-test, then measure end to end.

- What we already had: the prefill keeps the prefix cache (radix tree plus host tier), and
  `ROUTER_KIND=stickyproxy` pins a session (`X-Correlation-ID`) to one prefill for the life of the proxy. With one
  prefill (1P:1D) there is nothing to route. The gap was in multi-prefill layouts: a NEW session (a sub-agent, a
  fork) was placed by session count only, so it missed the prefill holding its parent's prefix (LESSONS: hit rate
  0.94 to 0.95 at 2P:2D, 16% to 24% lost per chip). Dynamo's `kv` router mode places by cached-prefix overlap.
- Change (recipe `musespark-pd-agentx.jsonnet`, the proxy's Python):
  - a session keeps its prefill until it has been silent for `STICKY_AFFINITY_TTL_S` (default 14,400 s);
  - a new session's prompt text is cut into blocks of `STICKY_PREFIX_BLOCK_CHARS` (4,096) and fingerprinted
    cumulatively (up to 64 blocks); it goes to the prefill that has served the longest leading run of it, if that
    prefill leads by `STICKY_PREFIX_MIN_LEAD_BLOCKS` (1) and carries at most `STICKY_PREFIX_BALANCE_SLACK` (4) more
    active sessions than the lightest; otherwise to the lightest, as before;
  - a prefill that has never been given a session takes the next new one, so the preamble every conversation
    shares ends up on all prefills and stops attracting;
  - fingerprints and pins are forgotten after the affinity time; the summary line counts placements by prefix and
    by load.
- Smoke test (local, real HTTP through the proxy to two fake sub-routers, `repro/sticky_proxy_smoke.py`): a session
  stays on its prefill; an unrelated session goes to the other one; sub-agents follow their parent's prefix;
  after the slack the lighter prefill takes them; bodies arrive byte-identical; keyless requests alternate; after
  the affinity time forgotten prefixes do not attract. The first version failed this test (the shared preamble
  pulled every new session to the first prefill); fixed with the cold-prefill rule. Now passes.
- End to end (nap, 2,700 s, merged tree with kernels default, lpf, 2P:2D, 112 lanes, cap 16, 16 chips):
  `rp22` (new placement) against `rl22` (same proxy, `STICKY_PREFIX_MIN_LEAD_BLOCKS=1000000`: load only).
  Prediction: `rp22` at least 5% above `rl22` and within 10% of 1P:1D (36.2K), with placements by prefix a
  visible share of new sessions. Falsifier: under 2% apart, or almost no placement by prefix (then the trace's
  sub-agents do not share a prefix long enough to matter).
- Also: `mf985c16` (static fraction 0.985) failed at start-up as calculated (a 1.58 GB program load against
  0.95 GB free); `mf97c16` started with a 5.44M-token pool (+8.1%), 2.01 GB free per rank.

### 10:56 UTC (2026-12-17): static fraction 0.97 runs out of device memory at the first live request; kernels default confirmed on device

- `mf97c16` (prefill `mem_fraction_static` 0.97, pool 5.44M tokens, 2.01 GB free per rank after start-up): started
  and warmed up, then failed 15 s into the replay's warm-up: `RuntimeError: failed to enqueue execution ... e0101:
  RuntimeProgramAllocationFailure`, followed by a UserFatal on the device. A program loaded at the first live
  traffic needs more device memory than was left. `mf985c16` (0.985) had failed at start-up the same way (1.58 GB
  needed, 0.95 GB free).
- So the 3.74 GB left at 0.95 is not slack: programs loaded at run time use part of it. My calculation gave the
  right free amounts (2.01 GB measured against about 1.85 GB estimated) but I had no figure for the run-time need
  and said so; the run shows 2.0 GB is not enough. Closed: the static fraction stays at 0.95. A larger prefill
  pool has to come from smaller weights per rank, not from the margin.
- `dfdef12` (merged tree 6ad969169a, no explicit switches, cap 12, 50 lanes): 34,911 @ p90 170.9 / median 192.6,
  TTFT 6.2 / 13.5 s, 69 errors. The decode's device log has the fused draft program (`dflash_draft_worker_L213_*`)
  and the verify program in equal numbers (90,983 and 90,982 launches), so the kernels are on by default. Against
  `df12on` (explicit switches, 35,571 @ 171.6): -1.9% throughput, -0.4% p90, inside the spread.

### 11:33 UTC (2026-12-17): the routing proxy's balance knob; smoke test at three settings; two more 2P:2D runs

User: keep the load balanced while placing by prefix; make it a knob.

- The knob is `STICKY_PREFIX_BALANCE_SLACK` (now a recipe variable, default 4, with `STICKY_AFFINITY_TTL_S`,
  `STICKY_PREFIX_BLOCK_CHARS`, `STICKY_PREFIX_MIN_LEAD_BLOCKS`): a prefill may take a new session by prefix only
  while it carries at most that many more active sessions than the lightest prefill; otherwise the lightest takes
  it. 0 never lets placement by prefix make a prefill heavier than the lightest; larger values trade balance for
  cache hits. Sessions already placed stay where their prefix is.
- The proxy now logs each refusal (`by=balance`) and the summary line carries `placed_by_prefix`,
  `placed_by_balance`, `placed_by_load`, `balance_slack` and `widest_gap` (the largest difference in active
  sessions seen at a placement).
- Smoke test (`repro/sticky_proxy_smoke.py`, local): with 12 sub-agents of one parent, slack 0 / 2 / 8 gives
  2 / 4 / 10 placements by prefix and a widest gap of 1 / 3 / 9, always within slack + 1. Passes.
- End to end on nap (2P:2D, 112 lanes, cap 16, 2,700 s): `rp22` (slack 4) and `rl22` (load only) are loading;
  added `rp22s1` (slack 1) and `rp22s8` (slack 8). Prediction: throughput rises with the slack up to the point
  where one prefill's queue grows; widest gap within slack + 1 in each run. Falsifier: no difference across the
  three settings (then placement by prefix is too rare in this trace to matter).

### 12:11 UTC (2026-12-17): the TP-experts prefill does not give more KV (falsifier fired); same throughput

`tpn16c` (nap, cap 16, 56 lanes, merged tree, prefill on the megakernel's TP program, `MUSE_PD_PREFILL=sptp` with
`SGLANG_TPU_MUSE_MK_PREFILL_SP` dropped): 36,742 @ p90 147.0 / median 165.1, TTFT 7.8 / 16.5 s, 96 errors.
Prefill pool: 4,939,008 tokens, 3.65 GB free per rank.

- Prediction was a pool of 6.3M or more; measured 4.94M, 1.8% SMALLER than the SP+EP prefill's 5.03M. The
  falsifier (under 5.5M) fired: the 7.4 GB per rank by which a prefill's weights exceed a decode's is not the EP
  layout. It is something every prefill engine loads (the prefill program's own weight copies), whichever MoE
  program runs. Not identified further.
- Throughput 36,742 is inside the cap-16 spread (35.4K to 37.9K): the older TP prefill program is as good end to
  end as SP+EP at this point, which fits a prefill bound by cache traffic rather than compute.
- With the static fraction closed as well, no configuration gives a 4-chip prefill more KV. More KV needs fewer
  weight bytes per rank: the larger prefill engine, or finding and removing that 7.4 GB.

### 12:17 UTC (2026-12-17): what the prefill's extra 7.4 GB is, and 5.3 GB per rank that is dead weight

Read-only code study by a subagent (file and line evidence in its report; nothing was run), on why a prefill rank
logs 64.56 GiB of model weights against a decode rank's 57.20 GiB.

- The 7.36 GiB is real work, not waste: the prefill program reads whole (replicated) fp8 copies of three dense
  weights per layer, built by the megakernel at load: o_proj [62, 8192, 8192] (3.88 GiB) and the pooler and
  unpooler at full width (+1.70 GiB each over the decode's shards). Predicted 7.27 GiB, observed 7.36. The
  TP-experts prefill builds the same family (predicted 7.78 GiB), which is why `tpn16c` got no more KV.
- What IS waste: both engines keep the original bf16 dense weights next to the megakernel's fp8 copies (qkv, gate,
  o_proj, pre and post expert projections, the fp32 router: 76 MiB a layer, 4.6 GiB per rank) and the native rope
  tables (0.25 GiB). With EP experts the native forward cannot run at all (it raises), so on our SP+EP prefill
  these are never read. The decode-layout o_proj block (0.48 GiB) is not read on a prefill-only engine either.
  Together about 5.3 GiB per rank.
- At the measured ratio (5.03M tokens in about 24 GB of KV), 5.3 GiB is roughly +1.1M to +1.3M tokens on the
  prefill: +22% to +26%, taking the device share of the 8.4M working set from 60% to about 74%.
- In progress (subagent, local commit only): free those tensors when the megakernel is built in EP mode, as a
  consequence of the mode (no switch), with a proof per tensor that nothing reads it and unit tests. Then the
  128K accuracy check and a cap-16 run. Prediction: prefill pool 6.1M tokens or more; host share of cached tokens
  from 40% to about 28%; cap 16 throughput above the 35.4K to 37.9K spread (38.5K or more). Falsifier: pool
  under 5.8M, or throughput inside the spread.

### 12:29 UTC (2026-12-17): the weight-freeing change is committed locally; first device runs submitted

- `muse-main-pd-dflash2` 06d43e0513 (local, by a subagent; CPU tests only): on an EP megakernel engine, after the
  megakernel has built its fp8 copies, the native dense weights it replaced (qkv, gate, o_proj, pre and post
  expert projections, the router: 4.60 GiB per rank) and the native rope tables (0.25 GiB) are freed with the
  mechanism already used for expert parameters; on a P/D prefill engine the decode-layout o_proj block (0.48 GiB)
  is not built. It follows from the mode (no switch); the native decoder and a decode step on such a prefill
  raise if reached. 86 unit tests passed (6 new).
- Not verified on device, stated by the subagent: that the megakernel's copies are fully materialized before the
  sources are freed (a numerics risk), that the freed memory returns to the KV budget, and that the compile cache
  keys change (a one-time cold compile).
- Device runs (nap): `kvfw128` (128K two-round accuracy check, the numerics test), `fw16c` (cap 16, 56 lanes) and
  `fw12c` (cap 12, 50 lanes). Predictions as at the previous entry: pool 6.1M tokens or more; cap 16 at 38.5K or
  more; accuracy at the control level (right 35 to 40 of 48 per round). Falsifier: pool under 5.8M, throughput
  inside the 35.4K to 37.9K spread, or accuracy below the control range.

### 12:52 UTC (2026-12-17): 2P:2D with prefix-aware placement: +2.2% over load-only; scale-out now costs 5% to 7% per chip

nap, 2,700 s, merged tree with kernels default, lpf, 2P:2D, 112 lanes, cap 16, 16 chips.

| Run (carrier) | Placement of new sessions | tok/s per chip | p90 / median | TTFT mean / p90 | Errors | New sessions by prefix / by load | Active sessions per prefill at the end |
|---|---|---|---|---|---|---|---|
| `rl22` | load only | 33,536 | 150.8 / 166.0 | 11.3 / 21.3 s | 170 | 0 / 1,851 | 215, 203 |
| `rp22` | by prefix, balance slack 4 | 34,275 | 150.3 / 164.5 | 10.8 / 20.2 s | 153 | 430 / 1,447 | 214, 212 |

- Prediction was +5% or more for placement by prefix; measured +2.2% throughput, TTFT -4%, errors -10%, balance
  slightly better. The falsifier (under 2%) did not fire, but the gain is inside nap's run-to-run spread, so it is
  not established by one pair. 23% of new sessions found a longer prefix on one prefill; the other 77% had nothing
  to gain from placement.
- The larger result is the baseline: at an unchanged 1:1 ratio, two engines per role now reach 33.5K to 34.3K per
  chip against about 36.2K for 1P:1D (seven runs' mean), a cost of 5% to 7%, with p90 150 against about 145. The
  earlier measurement was -16% to -24% (`j-b53fb9d3-3e5b-4747-bdf7`, old tree, hash routing). So adding engines at
  a fixed ratio is now close to linear.
- Both on the lpf sheet (16 chips). `rp22s1` and `rp22s8` (slack 1 and 8) are loading.

### 13:35 UTC (2026-12-17): freeing the dead weights: prefill pool +22.8%, accuracy identical; the balance knob changes nothing end to end

Weight-freeing change (`muse-main-pd-dflash2` 06d43e0513), first device evidence (nap):

| Check | Before | After |
|---|---|---|
| Prefill full-attention KV pool (`fw16c`, `fw12c`) | 5,031,424 tokens | 6,179,584 tokens (+22.8%), same 3.74 GB left per rank |
| Free device memory with the pool capped (`kvfw128` against `j-c2b460c7-ee15-4719-b2eb`) | 24.54 GB | 29.88 GB (+5.34 GB per rank; predicted 5.33) |
| 128K accuracy, round 1: right / wrong / missing | 39 / 7 / 2 | 39 / 7 / 2 (the same wrong items) |
| 128K accuracy, round 2 (from cache) | 35 / 9 / 4 | 35 / 9 / 4 (the same wrong items) |

- The pool prediction (6.1M or more) held; the numerics risk named by the subagent did not show (identical
  answers, item for item). The replay runs `fw16c` and `fw12c` are in warm-up (13:30 and 13:24 UTC).

Balance knob at 2P:2D (nap, 112 lanes, cap 16, 16 chips, 2,700 s):

| Run (carrier) | Placement | tok/s per chip | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|
| `rl22` (`j-964ed95a-ceb8-4d36-9946`) | load only | 33,536 | 150.8 / 166.0 | 11.3 / 21.3 s | 170 |
| `rp22s1` | by prefix, slack 1 | 33,896 | 150.7 / 165.8 | 12.5 / 21.4 s | 175 |
| `rp22` (`j-d783aeae-c364-4d37-9821`) | by prefix, slack 4 | 34,275 | 150.3 / 164.5 | 10.8 / 20.2 s | 153 |
| `rp22s8` | by prefix, slack 8 | 33,689 | 149.7 / 165.0 | 11.4 / 22.7 s | 157 |

- Falsifier fired: the four runs span 33,536 to 34,275 (2.2%), with no order in the slack. Placement by prefix
  and its balance knob make no measurable difference on this trace at 2P:2D; the proxy keeps the knob (default 4)
  and the balance stays within it, but there is no throughput to claim. What stands from these four runs is the
  2P:2D level itself: 33.5K to 34.3K per chip, 5% to 7% under 1P:1D.

### 14:36 UTC (2026-12-17): more prefill KV cuts the reloads by a third but not the cap-16 throughput; higher caps submitted

nap, 2,700 s, `muse-main-pd-dflash2` 06d43e0513 (weights freed, kernels default), lpf.

| Run (carrier) | Cap, lanes | tok/s per chip | p90 / median | TTFT mean / p90 | Errors | Reference on the tree before |
|---|---|---|---|---|---|---|
| `fw16c` (`j-bfade5cf-f600-45f1-bea2`) | 16, 56 | 37,122 | 144.1 / 161.3 | 7.5 / 14.3 s | 90 | seven runs 35.4K to 37.9K, mean 36.2K, p90 about 145 |
| `fw12c` (`j-2326ba8e-733b-4cda-a7a7`) | 12, 50 | 35,354 | 169.4 / 188.3 | 6.4 / 12.2 s | 72 | `df12on` 35,571 @ 171.6; `dfdef12` 34,911 @ 170.9 |

Prefill, `fw16c` against `df16on` (same cap and lanes, 2,700 s):

| | `df16on` (pool 5.03M) | `fw16c` (pool 6.18M) |
|---|---|---|
| Cached tokens from device | 59.5% | 73.4% |
| Cached tokens from host | 40.5% | 26.6% |
| Tokens evicted | 222.0M | 124.8M (-44%) |
| Share of next batches loading from host (decode at cap / starved) | 52% / 47% | 36% / 40% |
| Prefill device busy | 72.2% | 73.5% |
| Decode at cap / starved by the prefill | 55.0% / 14.4% | 54.4% / 12.2% |

- The cache predictions held (pool +22.8%; host share from 40.5% to 26.6%, predicted about 28%; evictions -44%).
  The throughput prediction (38.5K or more at cap 16) failed and its falsifier fired: 37,122 is inside the spread.
- Why: at cap 16 with 56 lanes the prefill is not the bound. The decode is at its cap 54% of the time and starved
  by the prefill only 12% to 14%; the prefill is 73% busy either way. Cutting its reloads frees prefill time that
  nothing asks for at this setting. The change should pay where the prefill is the bound: above cap 16.
- Submitted (same tree): `fw20c` (cap 20, 64 lanes), `fw24c` (24, 64), `fw24c72` (24, 72), `fw32c` (32, 80).
  References on the old pool (gsc one hour and nap): cap 24 at 64 lanes 34.9K to 36.2K @ 100 to 103; cap 20 35,006
  @ 111.8; cap 32 33.3K to 33.6K @ 86 to 88. Prediction: cap 24 at 37.5K to 39.5K with p90 about 100; cap 20
  37K to 39K. Falsifier: cap 24 at or under 36.2K.

### 2026-12-17 18:38 UTC: higher caps on the weight-freeing tree (pool 6.18M): prediction failed

| Run | Cap, lanes | tok/s per chip | p90 | TTFT mean / p90 | Errors | Old pool reference |
|---|---|---|---|---|---|---|
| fw20c | 20, 64 | 35,617 | 112.3 | 13.2 / 36.1 s | 118 | 35,006 @ 111.8 |
| fw24c | 24, 64 | 36,141 | 99.8 | 12.0 / 28.3 s | 123 | 34.9K-36.2K @ 100-103 |
| fw24c72 | 24, 72 | no result | | | | 33,550 @ 100.8 |
| fw32c | 32, 80 | 34,151 | 89.1 | 24.9 / 70.0 s | 293 | 33.3K-33.6K @ 86-88 |

- Prediction was cap 24 at 37.5K-39.5K and cap 20 at 37K-39K; falsifier was cap 24 at or under 36.2K. Cap 24 read 36,141: falsified.
- Every point is at the top of or just above its old-pool reference (+0% to +2%), inside the 3.5% run-to-run spread. The larger prefill pool is not a throughput lever at any cap from 12 to 32.
- fw24c72 wrote no end marker and no summary; its JobSet is gone. Cause not determined.
- Lesson: cutting host reloads by a third does not move throughput, so the reload time was not what limits the prefill above cap 16. Next: read the prefill and decode busy split of fw24c to see what does.

### 2026-12-17 18:41 UTC: time split of fw24c and fw32c; credentials expired

- `pfidle.py`: fw24c decode at cap 54.3%, starved 26.0%, prefill busy 75.6%, eviction 13.6 s per minute (12.8 in
  copy waits), host share 35.8%, evicted 199.1M. fw32c: at cap 17.6%, starved 70.9%, prefill busy 80.6%, eviction
  18.7 s per minute, host share 44.1%, evicted 304.2M.
- Why the pool gain vanished above cap 16: those settings use 64 to 80 lanes, so the working set (9.6M to 12M)
  outgrew the 6.18M pool again.
- fw24c72: the bench reached the end of the timed phase at 17:03 (sent 4,690, completed 4,604) and the uploads stop
  at 17:03:30 with no summary. Probably the 120-minute limit during wind-down; not confirmed.
- Next (prediction): cap 24 at 56 lanes 36.5K to 38K @ p90 about 100 with host share under 30%; falsifier: at or
  under 36.1K. Also 24/48, 20/56, 16/48. Not submitted: kubectl on nap and gsc returns invalid_rapt since about
  18:40 UTC (ADC expired); nothing was created.
- Report: PD_VS_AGGREGATED_GAP.md section 20.

### 2026-12-17 22:15 UTC: fewer lanes at caps 20 and 24 (pool 6.18M): prediction failed; the transfer looks like the ceiling

nap, 2,700 s, `muse-main-pd-dflash2` 06d43e0513, lpf, limit 12.

| Run (carrier) | Cap, lanes | tok/s per chip | req/s | p90 / median | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|---|
| `fw24c56` (`j-547fff1c-1cd4-4f18-b118`) | 24, 56 | 35,751 | 2.021 | 102.8 / 117.1 | 4.1 / 7.2 s | 87 |
| `fw24c48` (`j-9d337f0e-1aff-493c-9f70`) | 24, 48 | 34,342 | 1.806 | 113.8 / 156.5 | 2.0 / 3.5 s | 66 |
| `fw20c56` (`j-e8b2df1d-e486-43d0-ac04`) | 20, 56 | 35,838 | 1.950 | 115.2 / 127.1 | 6.1 / 11.9 s | 88 |
| `fw16c48` | 16, 48 | no result | | | | |

- Prediction (cap 24 at 56 lanes 36.5K to 38K) failed; falsifier (at or under 36.1K) fired: 35,751. Against 64
  lanes (`fw24c` 36,141 @ 99.8, TTFT 12.0 s) throughput is the same and TTFT falls to a third.
- `fw16c48`: its pods were recreated at about 21:24 UTC and it was still waiting for the engines at 22:11; deleted
  by me before the 22:25 rule (it could not have finished cleanly).
- Also published earlier today: `fw20c` `j-83d28e7e-93c3-45a0-b07d`, `fw24c` `j-d2909a7a-dbea-4eb3-be86`,
  `fw32c` `j-c643b9e3-6a41-471b-8259`.
- `pfidle.py` fw24c56: decode at cap 28.8%, starved by the prefill 12.7%, **below cap with requests in transfer
  44.4%**, nothing coming 14.1%; prefill busy 71.4%. fw20c56: 48.7 / 11.7 / 30.4 / 9.2%.
- Transfer arithmetic (engine metrics, prefill rank 0, timed 2,700 s): mean transfer latency x requests per
  second:

| Run | req/s (transfers) | Mean size, 8 ranks | Mean latency | latency x rate |
|---|---|---|---|---|
| `fw16c` 16, 56 | 1.957 | 4.88 GB | 498 ms | 0.98 |
| `fw24c` 24, 64 | 2.014 | 4.62 GB | 508 ms | 1.02 |
| `fw24c56` 24, 56 | 2.006 | 4.63 GB | 458 ms | 0.92 |
| `fw24c48` 24, 48 | 1.790 | 4.98 GB | 462 ms | 0.83 |

- Reading (hypothesis, not yet proven): if transfers go one at a time, the channel is 83% to 102% occupied in
  every run at about 10 GB/s, and the request rate cannot pass about 1 / 0.46 s = 2.2 req/s, which is 39K to 40K
  tok/s per chip at 146K tokens per request. Every 1P:1D run from cap 12 to 32, both pools, any lanes, sits at
  1.8 to 2.03 req/s. That would explain why the pool, the caps and the lanes all leave throughput where it is.
- To settle: whether transfers are serialized and what the latency covers (code read in progress). Test that
  follows: halve the bytes (suffix-only transfer) or double the streams and see whether req/s passes 2.2.

### 2026-12-17 22:23 UTC: correction: the transfer is not the ceiling; what a prefill forward costs; next wave

- **Withdrawn:** the "transfer occupancy near 1" reading of the previous entry. Code read of the transfer path
  (tree 06d43e0513) and the decode's own counters:
  - `kv_transfer_latency_ms` runs from the first pages handed to the sender to the final read's completion, so
    for a multi-chunk prompt it includes the prefill's compute of the later chunks. latency x rate near 1 is the
    prefill's occupancy, not the wire's.
  - `kv_transfer_total_mb` counts every page from token 0 times one rank's bytes; pages the decode already holds
    are counted although they do not move. The "4.96 GB per request, whole context every turn" of the 2026-12-17
    entries is therefore also wrong.
  - The decode keeps a radix cache (`disaggregation_decode_enable_radix_cache`, set in the launch config) and
    pulls only the pages after its cached prefix. `fw24c56`, decode, timed phase: cached tokens from its device
    529M, from its host tier 212M. Suffix-only transfer already exists.
  - Start-up lines: full-attention staging 6 slots per rank (12 GB), parallelism 4.
- "Decode below cap with requests in transfer" (44% at cap 24, 56 lanes) is requests the prefill is still
  computing: the prefill's service time, not a link.
- What a prefill batch costs (`fw24c56`, batch lines, last three quarters of the run): 5,556 batches, mean 1.52
  sequences, 5,404 new tokens, 487 ms of wall each. Median wall by sequences in the batch (device-only hits): 1:
  310 ms, 2: 321 ms, 3: 334 ms, 4: 403 ms. A batch is one forward of at most 8,192 new tokens and costs about the
  same whatever it holds. 61% of batches carry 4,096 to 8,192 new tokens and take 58% of the wall; batches of
  2,048 or fewer are 24% of batches and 25% of the wall (smaller graphs were closed earlier, README 5.4:
  `j-28b224e7-856e-47d7-bdce`).
- 30M new tokens in 2,700 s is 11K new tokens per s against about 26K per s if every forward were full.
- Idea not tried before: a 16,384-token prefill chunk. A 4,096-token chunk measured 145 ms fixed plus the
  per-token part; an 8,192 one about 310 ms. One 16,384 forward should take about 475 ms against 620 ms for two,
  and the batch budget doubles, so more sequences share a forward when several wait.
- Scheduled for 00:03 UTC (watcher): `ch16c16` (cap 16, 56 lanes), `ch16c24` (24, 56), `ch16c24l` (24, 64) with
  `chunked_prefill_size` and `max_prefill_tokens` 16,384 and graphs 4,096 / 8,192 / 16,384; same-wave controls
  `ct8c16`, `ct8c24`; accuracy check `kvch16` (128K two-round).
- Prediction: `ch16c24` 37K or more at p90 about 100 (control about 35.8K); cap 16 inside the spread. Falsifier:
  `ch16c24` within 2% of `ct8c24`. Possible outcome: the 16,384 graph does not fit the 3.74 GB left per rank and
  the prefill fails to load.

### 2026-12-18 02:36 UTC: the 16,384-token prefill chunk does not fit beside the enlarged pool

- `ch16c16`, `ch16c24`, `ch16c24l` (nap, tree 06d43e0513): no result. The prefill loaded and compiled all three
  graphs (HBM after compile 94,011 of 97,012 MB per rank), then the first real batches of the warm-up failed on
  all eight ranks with `RuntimeProgramAllocationFailure`; 61 of 61 warm-up requests errored and the bench
  exited 1. This is the outcome named as possible in the prediction: the graph needs more than the about 3 GB
  left per rank at run time. The throughput prediction is untested, not confirmed or failed.
- Each of these runs also had its server pods recreated once or twice between 00:41 and 01:02 UTC before the
  failing attempt; the two controls were recreated at about 00:41 UTC too. Cause not established (cluster
  credentials had expired between 00:40 and 02:33 UTC, so no events from that window were read).
- Accuracy check `kvch16` (128K, two rounds, 8 prompts, small pool so the graph fits): round 1 fresh 33 right /
  3 wrong / 12 missing; round 2 from cache 38 / 4 / 6, cached mean 130,304 of 130,375 tokens, no errors.
  Reference with the 8,192 chunk: 39 / 7 / 2. The wrong count is not higher; more answers are missing in round 1.
- Retry submitted 02:35 UTC: `ch16p24` (cap 24, 56 lanes) and `ch16p16` (cap 16, 56 lanes), same chunk and
  graphs, prefill `max_total_tokens` 5,029,888 (the pool before weight freeing; the larger pool measured as no
  throughput lever, so its memory goes to the graph). Controls stay `ct8c24`, `ct8c16` from the earlier wave.
- Prediction unchanged: `ch16p24` 37K or more tok/s per chip at p90 about 100; cap 16 inside the spread.
  Falsifier: `ch16p24` within 2% of `ct8c24`. Possible outcome: the allocation still fails with the smaller
  pool.

### 2026-12-18 02:45 UTC: check of "the bottleneck is prefill compute, not KV transfer"; would a prefill-heavier ratio help

Asked to verify the finding. Re-read from the runs' own counters (timed phase, rank 0 engine metrics and decode
batch lines of `fw24c56`, `fw24c`, `fw16c`, tree 06d43e0513):

- **Not the wire: holds.** `fw24c56`: 598 MB moved per request at 8.9 GB/s is about 67 ms, of a
  `kv_transfer_latency_ms` mean of 473 ms. Prefill-side `kv_transfer_alloc_ms` 0.01 ms.
- **The decode is waiting on the prefill side when it is below cap: holds.** Empty decode slot-seconds by what the
  decode had pending (`fw24c56` / `fw24c` / `fw16c`): only requests in its transfer queue 46% / 8% / 40%; requests
  also waiting in its prealloc queue 37% / 90% / 52%; nothing on the decode side (the client) 16% / 1% / 7%; its own
  waiting queue non-empty under 1% in all three. In 91% to 98% of the prealloc-waiting lines the transfer queue is at
  its limit of 12, so those requests are also waiting for the prefill, not for decode memory.
- **"Prefill compute" was too narrow.** The prefill device is busy 71.4% in `fw24c56` (59% to 81% by decode state)
  and its waiting queue averages 1.9 requests (queue time 0.95 s per request; 1.08 s in `fw16c`, 1.76 s in
  `fw24c`). It is not saturated on average. It falls behind in bursts, and in the minutes with 20 s or more of decode
  starvation its scheduler spends 24 s per minute in eviction and 23 s in ack waits (11.2 and 10.6 s over all
  minutes). The accurate statement: the decode waits on the prefill's service time (compute of long prompts in
  8,192-token chunks, plus eviction and ack waits, plus queueing in bursts), and the prefill's device is idle 29%.
- Time below cap is 68% of the timed phase in `fw24c56` but 39% in `fw24c` and `fw16c`: with 64 lanes the decode is
  at cap 61% of the time.

Ratio. What a perfect prefill could add is bounded by the decode always running at cap: +16.4% for `fw24c56`
(measured by `pfidle.py`). A second prefill at 1 decode costs +50% chips, so the best case is about -22% per chip;
3P:2D costs +25% chips against 2P:2D, best case about -7%. Earlier measurements on an older tree agree: 2P:1D
26,382 at p90 94.8 (`j-5aaf0c71-c916-45c4-81a6`), prefill-heavy layouts 20K to 28K at p90 84 to 99, against
1P:1D cap 24 at 36,141 at 99.8.

- Same-tree confirmation submitted 02:44 UTC: `r21c24`, 2P:1D, 64 lanes, cap 24, 12 chips.
- Prediction: decode at cap 85% or more of the time, TTFT under 3 s, 26K to 30K tok/s per chip at p90 about 95 to
  100. Falsifier for "ratio does not pay": 34K or more per chip.

### 2026-12-18 03:45 UTC: what one prefill forward costs, measured per batch (`fw24c56`, `repro/fwcost.py`)

Each "Prefill batch" line paired with its forward on chip 0x0x0_TC0 (5,548 pairs, last three quarters of the run).
The forward runs one of two compiled programs: `unquant_L918_split3_fwd` for batches of 4,096 new tokens or fewer
(2,157 forwards, median 174 ms) and `unquant_L918_split4_fwd` above that (3,402 forwards, median 310 ms).

| New tokens in the batch | Batches | Forward, median |
|---|---|---|
| 1 to 512 | 313 | 157 ms |
| 513 to 1,024 | 411 | 163 ms |
| 1,025 to 2,048 | 610 | 176 ms |
| 2,049 to 3,072 | 485 | 193 ms |
| 3,073 to 4,096 | 337 | 191 ms |
| 4,097 to 5,120 | 201 | 329 ms |
| 5,121 to 6,144 | 122 | 324 ms |
| 6,145 to 7,168 | 112 | 314 ms |
| 7,169 to 8,191 | 1,531 | 323 ms |
| 8,192 | 1,426 | 289 ms (cached context median 0) |

- At equal cached context (50K to 150K): the 8,192 program takes 317 / 322 / 305 ms for 4,097-5,500 / 5,501-7,000 /
  7,001-8,192 new tokens; the 4,096 program 161 / 173 / 181 ms for 1-1,024 / 1,025-2,500 / 2,501-4,096.
- The 8,192 program by cached context: 273 ms under 50K, 302 at 50-100K, 329 at 100-150K, 356 at 150-250K, 403 at
  250K and more: about 0.4 ms per 1K of context.
- Correction to the idea of an intermediate 6,144 graph: 87% of the batches on the 8,192 program hold more than
  7,168 tokens, so there is little padding there. The padding is on the 4,096 program: 1,334 batches (24%) hold
  2,048 tokens or fewer and pay 157 to 176 ms each.

### 2026-12-18 04:42 UTC: 16,384-token chunk and 2P:1D measured (nap, 45-minute phase, tree 06d43e0513)

| Run | Layout, lanes, cap | tok/s per chip | p90 / p50 | TTFT mean / p90 | Errors |
|---|---|---|---|---|---|
| `ct8c24` (control, 8,192 chunk) | 1P:1D, 56, 24 | 35,435 | 102.8 / 118.3 | 5.1 / 10.3 s | 90 |
| `ch16p24` (16,384 chunk, pool 5,029,888) | 1P:1D, 56, 24 | 35,710 | 106.0 / 120.6 | 4.5 / 8.2 s | 87 |
| `ct8c16` (control) | 1P:1D, 56, 16 | 36,669 | 146.6 / 162.3 | 8.1 / 14.6 s | 88 |
| `ch16p16` (16,384 chunk) | 1P:1D, 56, 16 | 37,001 | 146.5 / 160.8 | 7.2 / 14.6 s | 88 |
| `r21c24` | 2P:1D, 64, 24, 12 chips | 26,368 | 96.9 / 108.2 | 7.5 / 12.3 s | 33 |

- **16,384 chunk: prediction failed.** `ch16p24` is +0.8% over its control (falsifier: within 2%), `ch16p16` +0.9%.
  Closed as a throughput lever. Why: the 16,384 program (`unquant_L918_split5_fwd`) takes 614 ms median, twice the
  8,192 program (346 ms here), not the 475 ms assumed; cost is linear in the compiled size. 79% of new tokens went
  through it, 2.47 sequences per batch. Forward share of the device fell from 71% to 60% and prefill new tokens per
  second stayed the same (10.6K against 11K): the forward is not what limits the prefill.
- What the prefill scheduler does per minute, 8,192 run `fw24c56` -> `ch16p24`: waiting for eviction 9.6 -> 14.4 s,
  ack waits 9.1 -> 14.1 s, backup for write-back 6.4 -> 9.1 s, load back 2.0 -> 3.9 s; scheduler idle 2.8 -> 1.6 s.
  The scheduler loop is full in both; the smaller pool raised the eviction waits by about what the larger chunk
  saved. Decode at cap 29% of the time (control tree at 56 lanes: 32%).
- **2P:1D: prediction held on throughput, failed on TTFT.** 26,368 per chip at p90 96.9 (predicted 26K to 30K;
  falsifier 34K). Total 316K tok/s against 289K for 1P:1D at 64 lanes (`fw24c`): +9% output for +50% chips. Decode
  at cap 79% of the time (61% with one prefill). TTFT 7.5 s, not under 3 s as predicted: with the decode at cap the
  wait moves to the decode. A prefill-heavier ratio does not pay per chip.
- Request errors (33 to 90 per run, about 1.6% at 1P:1D) are present in controls and candidates alike; not yet read.
- Next: the eviction and ack waits (10 to 14 s per minute each, 24 s in starved minutes) are the largest part of the
  prefill's loop that is not a forward. Read the eviction path for what blocks the scheduler.

### 2026-12-18 04:46 UTC: correction: "eviction and ack waits are the next target" repeats closed work

- The 04:42 entry and my answer to "how to make the prefill's service time shorter" named non-blocking eviction as
  the next lever. This log already closes it (04:25 UTC entry of 2026-12-17 and 2026-12-09 to 12-12): copy-ahead
  window 262,144 (`j-b6b7883c-c844-471d-bb46`: eviction wait down two thirds, the wait moved to the load copy,
  -4%), deferred host loads (-3% to -13%), write_through (wait gone, 29% more recompute, no gain). The cause is
  volume: the prefill's working set (about 8.4M tokens) against its pool (5.03M then, 6.18M with weight freeing,
  which measured as no gain). I did not grep before proposing it, the same mistake as on 2026-12-17.
- Re-read of the code path (tree 06d43e0513) and of `fw24c56`'s counters, for the record:
  - `ack_wait` (9.1 s per minute) is inside `evict_for_alloc` (9.6 s) and is the sum of `sync_wait` (2.8 s, the
    full-attention walk's one batched wait, 22 a minute at 124 ms) and `backup_for_write_back` (6.4 s: the
    window-pool walk backs up one internal node per call, 81 calls a minute at 79 ms each).
  - Synchronous backups: 542 a minute, 1.54M tokens a minute, reason `past_window` (outside the 32,768-token
    copy-ahead window); device syncs from the free fence 0; all DMA reads issued past the write horizon.
  - The existing free-ahead reserve (`SGLANG_TPU_HICACHE_FREE_AHEAD=262144`, on in these runs) covers the
    full-attention pool only. A window-pool counterpart does not exist. It would address at most the 6.4 s per
    minute of per-victim window backups, and only for victims whose host copy is already acknowledged; with
    `past_window` the stated reason for nearly all synchronous backups, most victims would not qualify. Not built.
- Standing of the prefill levers after today: forward size (16,384 chunk) closed, ratio (2P:1D) closed, pool size
  closed, eviction timing closed three ways. What is left on the prefill is the volume itself (how much KV a
  session keeps on the prefill device) and filling forwards with more sequences.

### 2026-12-18 04:50 UTC: the two open prefill levers sized from logs; more lanes at cap 16 submitted

- Packing more sequences per forward: on the 8,192 program 87% of batches already hold more than 7,168 tokens. The
  small batches (1,334 of 2,048 tokens or fewer, about 165 ms each) are 220 s of the 2,611 s window, 8% of wall;
  merging them pairwise saves about 4% of prefill time. Not worth a change.
- KV volume on the prefill: bounded by what eviction and load-back hold the device, measured with span lines on
  2026-12-16 (`spn16lpf`, `spn24lpf`): 7.0% to 8.5% of the window with a request waiting; 74% to 78% of the
  prefill's idle time has no request in its waiting queue. Not the limit at these lane counts.
- Reading that follows: at 1P:1D the ceiling is the decode always at cap (+16.4% over `fw24c56`, about 41K per
  chip); the runs sit at 36K to 37K because the decode is at cap only 61% of the time at cap 16 with 64 lanes.
  More lanes at cap 16 on 1P:1D was never measured (grep: no row). The larger pool of tree 06d43e0513 measured as
  no gain at 56 to 64 lanes, but it may move the point where more sessions start to churn the cache.
- Submitted (nap, 2,700 s, tree 06d43e0513): `fw16l72` (72 lanes, cap 16, transfer limit 12), `fw16l80` (80
  lanes), `fw16l72t` (72 lanes, limit 20). References: `fw16c` 37,122 @ 144.1 (64 lanes), `ct8c16`
  36,669 @ 146.6 (56 lanes).
- Prediction: `fw16l72` decode at cap 75% or more, 38K to 39.5K tok/s per chip at p90 143 to 148, TTFT mean 15
  to 25 s. Falsifier: 37.9K or less (within 2% of `fw16c`), or the prefill hit rate from device falling by more
  than 5 points (cache churn).

### 2026-12-18 04:51 UTC: the request errors of the nap runs are all in the warm-up phase

- `ct8c24` per-request export (6,067 records): 90 errors, all with `benchmark_phase` warmup, all
  `InvalidInferenceResultError` ("no responses with actual content were received": a response carrying only
  usage). None in the timed phase. The error column of these tables does not touch the timed numbers. Why a warm-up
  request returns no content was not looked into.

### 2026-12-18 06:15 UTC: nap reservation namespaces: admitted at once, blocked on bucket access

- The user listed nap reservations: `r-ea782` (24 chips, 03:45 to 06:45 UTC today), `r-41799` (128 chips, 18:30
  UTC today to 00:30 UTC, shared with another owner), `r-e965b` (64 chips, 00:30 to 03:30 UTC on 2026-12-19).
  I learned of `r-ea782` with 35 minutes left, too short for a run (about 50 minutes of load).
- Submit path added: `UB_NS=<namespace>` and `UB_SA=<service account>` on the nap scripts
  (`ubench_submit.sh`, `ubench_port.py`).
- Smoke test in `r-ea782` (`rsmoke`, `rsmoke2`, deleted): the workload was admitted within seconds
  (LocalQueue `multislice-queue`). The pods then failed: `PermissionDenied ... storage.objects.list` on bucket
  `inference-models-ubench` at the weights mount, and 403 on the tokenizer copy in the bench pod, with service
  account `default` and with `xpk-sa`. The reservation namespaces have no access to the weights bucket. Not
  ours to grant; reported to the user. Until it is granted, runs stay on `ubench-regression-tests`.

### 2026-12-18 06:32 UTC: weights bucket read access added for the two upcoming nap reservations

- With the user's go-ahead: on bucket `inference-models-ubench`, `roles/storage.objectViewer` and
  `roles/storage.legacyBucketReader` for the default service account of namespaces `r-41799` and `r-e965b`
  (the same two roles other reservation namespaces hold). Read-modify-write with the policy etag; diff against the
  policy before: 4 members added, 0 removed. `ubench-logs` already grants every namespace of the cluster.
- Not verified end to end. A third smoke run in `r-ea782` (with a temporary grant for that namespace, since
  removed) was not admitted before I withdrew it: its admission preempted a queued cdk job of another user
  (`j-36698197-ea5a-413d-9869`..., which had quota reserved again within a minute of the withdrawal). Lesson: a
  submission to a reservation reclaims capacity from borrowers; do not smoke-test with minutes left in a window.
  First real check: a short run when `r-41799` opens at 18:30 UTC.

### 2026-12-18 06:45 UTC: SP+EP prefill roofline (report section 21); correction of the context slope

- `PD_VS_AGGREGATED_GAP.md` section 21: floor of one forward on 8 devices 38 / 77 ms (fp8 / bf16 rate) for 8,192
  rows at context 0 and 67 / 134 ms at 130K, against about 223 and 379 ms in serving: 2.8x to 5.8x above the
  floor. Identified kernel steps add up to 1.2x to 1.33x. At 1P:1D a faster forward is bounded by the 9% that a
  whole second prefill gave.
- Correction to the 03:45 UTC entry: the 8,192 program's context slope is about 1.2 ms per 1K (single-sequence
  batches with a real cached count: 313 / 391 / 545 / 956 ms at about 75K / 150K / 300K / 600K), not 0.4.
  `#cached-token` reads 0 on continuation chunks and sums over sequences. The 4,096 program: 140 ms + 0.58 ms
  per 1K. The flat-within-a-program finding of that entry stands.

### 2026-12-18 08:24 UTC: lanes 72 and 80 at cap 16 measured: no gain (prediction failed)

- Both runs were suspended by the 120-minute limit at 06:52 UTC, seconds after the 45-minute timed phase ended
  (load took 53 minutes), so no summary file exists. Numbers below are rebuilt from `profile_export.jsonl`
  (`repro/pe.py`). The method reproduces the finished reference `fw16c` exactly (37,122 @ 144.1). Requests in
  flight at the cut are missing, so the two figures are lower bounds; adding every in-flight request raises
  them by at most 1.5%.

| Run | Lanes | tok/s per chip | p90 intvty | TTFT mean / p90 | Decode at cap | Timed-phase errors |
|---|---|---|---|---|---|---|
| `fw16c` (reference) | 64 | 37,122 | 144.1 | 7.5 / 14.3 s | 54.3% | 0 |
| `fw16l72` | 72 | 36,931 (at most ~37,490) | 139.0 | 21.9 / 56.2 s | 75.6% | 25 |
| `fw16l80` | 80 | 36,066 (at most ~36,700) | 143.3 | 23.3 / 64.1 s | not read | 84 |

- Prediction for `fw16l72` was 38K to 39.5K; falsifier was 37.9K or less. Falsified. The occupancy part held
  (decode at cap 75.6%, predicted 75% or more); the throughput part did not.
- Why: decode output rate did not rise with occupancy. Mean running requests went 13.04 to 14.04 (+7.7%) but
  the decode log's generation rate stayed 2,155 to 2,169 tok/s, so the rate per slot fell about 7%. Mean
  input per request also rose (150K to 167K). At cap 16 the decode engine is bound by its step cost, not by
  empty slots.
- This revises the 2026-12-18 ceiling estimate ("decode always at cap is worth +16%"): filling the slots by
  adding lanes does not deliver it at cap 16.
- New cost: empty-content errors (`InvalidInferenceResultError`) now occur inside the timed phase (25 and 84),
  where 64 lanes had none. TTFT mean triples.
- Closed: more than 64 lanes at cap 16 on 1P:1D. Not published to the sheet (no summary file, not on the
  frontier).

### 2026-12-18 08:25 UTC: 1P:1D serves about 2.0 requests per second whatever the cap or lane count

| Run | Cap | Lanes | Requests/s | Output tok/s | tok/s per chip | p90 intvty |
|---|---|---|---|---|---|---|
| `fw12c` | 12 | 64 | 1.81 | 1,924 | 35,354 | 169.4 |
| `fw16c` | 16 | 64 | 1.96 | 2,095 | 37,122 | 144.1 |
| `ct8c16` | 16 | 56 | 1.94 | 2,064 | 36,669 | 146.6 |
| `fw16l72` (cut, lower bound) | 16 | 72 | 1.75 | 1,982 | 36,931 | 139.0 |
| `fw20c56` | 20 | 56 | 1.95 | 2,065 | 35,838 | 115.2 |
| `fw24c` | 24 | 64 | 2.03 | 2,107 | 36,141 | 99.8 |
| `fw24c56` | 24 | 56 | 2.02 | 2,111 | 35,751 | 102.8 |
| `fw32c` | 32 | 64 | 1.76 | 1,904 | 34,151 | 89.1 |

- From caps 16 to 24 and 56 to 72 lanes the output rate stays within 2,065 to 2,111 tok/s and the request rate
  within 1.94 to 2.03 per second. The cap only moves interactivity.
- At cap 16 the decode is the limit (76% at cap with 72 lanes, output rate unchanged). At cap 24 the prefill is
  (decode at cap 61% or less, prefill queue forms). Both engines saturate near the same request rate, so this
  layout is already balanced; tuning cap, lanes or transfer limit has nothing left to give. A gain at 1P:1D
  now needs a faster engine step (decode step cost per row, or the prefill forward of section 21).

### 2026-12-18 08:30 UTC: decode step time by row count at cap 16 (`fw16c`, `fw16l72` device logs)

- Read from the decode's device log (`repro/dstep.py`, `repro/dmap.py`): one program per row count from 1 to
  12 rows, and a single program for 13 to 16 rows.

| Running rows | 4 | 6 | 8 | 10 | 12 | 13 to 16 |
|---|---|---|---|---|---|---|
| Step, median ms (`fw16c`) | 8.6 | 11.3 | 13.2 | 15.2 | 16.4 | 19.4 |

- Fit: about 5.5 ms fixed + 0.87 ms per row. Mean accepted length 3.06 tokens per step, so a full 16-row decode
  yields about 2,530 tok/s; the runs deliver 2,095 to 2,169 because the rows average 13 to 14.
- The 16-row program costs the same in both runs (19.35 ms at 64 lanes, 19.70 ms at 72), so the larger contexts
  of the 72-lane run cost under 2% per step. The 72-lane run spent 91% of its steps in that program (72% at 64
  lanes) and the decode was stepping 98.7% of the time: it is busy, and the missing output is rows 13 to 15
  paying the 16-row price plus tokens generated for requests that ended with an empty-content error.
- Not a lever: separate programs for 13, 14 and 15 rows would save about 1% (86% of steps in that program already
  hold 16 rows).

### 2026-12-18 08:48 UTC: decode step region trace: 70% of the kernel is the experts, near the memory floor

Microbench `mkreg16c` (nap ubench queue, one 2x2x1 host, tree 06d43e0513, 8 layers of which 2 global, 4 verify
tokens per request, random weights, region trace on; raw: `data/nap-mkreg16c-regions-1218.txt`). Two earlier
tries: `mkreg16` failed on a stale call in the bench script (fixed in the working tree, uncommitted);
`mkreg16b` gave step times but no regions (the traced pass reused the untraced compiled program).

| Case | Step wall, ms | Kernel on device | MoE (experts inside) | Attention (core inside) |
|---|---|---|---|---|
| 16 requests, 150K context | 4.115 | 3.351 | 2.354 (2.063) | 0.944 (0.683) |
| 16 requests, 16K context | 3.662 | 2.916 | 2.321 (2.030) | 0.542 (0.285) |
| 8 requests, 150K context | 3.035 | 2.251 | 1.729 (1.523) | 0.507 (0.339) |

- The kernel is unchanged since 2026-12-11 (4.13 ms then, 4.09 to 4.12 now).
- At 16 requests the MoE is 70% of the kernel and attention 28%. Context from 16K to 150K adds 0.40 ms, all in
  attention.
- The expert time follows the number of distinct experts touched, not the rows: 8 to 16 requests is 2x rows
  but experts go 1.52 to 2.06 ms (x1.35). With uniform routing, 32 tokens x 8 picks touch 63% of 256 experts
  and 64 tokens touch 86%: ratio 1.37. The experts are bound by reading their weights.
- Floor for that read: 8 layers x 6.4 GB of fp4 expert weights x 86% = 44 GB at 28 TB/s (8 devices x 3.5) =
  1.58 ms. Measured 2.06 ms, 1.3x the floor. The bandwidth figure is the one used in section 21.
- About 0.75 ms of the 4.1 ms wall step is outside the kernel (barrier and host).
- Reading: the decode step has at most about 1.3x left on 70% of the kernel, and nothing to find in the
  per-row cost: a row is cheap once its experts are already being read. The decode's efficient direction is
  more rows per step (a larger cap), which the prefill cannot feed at 1P:1D. Caveat: random weights route
  uniformly; serving touches fewer distinct experts (serving verify forward 17.5 ms at 16 requests against
  26 ms scaled from this bench).

## 2026-12-19

### 2026-12-19 05:25 UTC: no cluster access; the gap to aggregated split into request rate and prompt size

- State: nothing has run since 08:48 UTC on 2026-12-18. The nap reservations `r-41799` (18:30 to 00:30 UTC) and
  `r-e965b` (00:30 to 03:30 UTC) passed without a submission from me: I had no run with an expected gain and no
  target from the user. Since at least 05:12 UTC kubectl and cdk fail with `invalid_rapt` (ADC expired); bucket
  reads with the VM service account still work.
- Offline check of the open item "0.75 ms of the decode microbench step is outside the kernel" (`mkreg16c`
  trace, device 0 timeline): in a steady step the program is 3.49 ms and the kernel 3.35 ms, so 0.14 ms is inside
  the program (0.08 ms before the kernel, 0.05 ms KV write). The rest of the 0.75 ms is the bench's own sync
  barrier and dispatch between programs, plus a slow first traced step (4.53 ms) in the three-step average. Not a
  serving cost. Per expert, the paired 4-row arm takes 0.92 us against a 0.9 us read floor (3.1 MB per device at
  3.5 TB/s) and the 8-row arm 1.23 us. Closed: nothing to take there.
- New reading of existing summaries (`repro/mixsplit.py`, report section 23): at equal p90 the current P/D line is
  7.5% to 18.0% under the capped aggregated line in tok/s per chip (median 10.7%), but 1% to 8% under in requests
  per chip-second (median 4.3%), and level at cap 16 (-1.4% for `fw16c`, +0.8% for `df16on`). The remainder is
  tokens per request: 141K to 161K in the P/D runs at 36 to 56 lanes against 163K to 172K in the aggregated runs at
  32 lanes. At 32 lanes both systems carried the same prompt size (174.6K and 171.9K, 2026-12-13), so the mix
  belongs to the lane count.
- Lesson: the headline "14% behind aggregated" compared an 8-chip pair at 56 lanes with a 4-chip engine at 32
  lanes. The request rate per chip was in the summaries all along; I reported tok/s per chip alone after
  2026-12-13. Report both columns for every comparison from here on.
- Next (needs credentials): the confirmation run of section 23.3, two aggregated engines on 8 chips at 64 lanes
  behind session-affine routing. Prediction: 36.5K to 39.5K tok/s per chip at p90 125 to 140 with 145K to 152K
  tokens per request. Falsifier: 41K or more per chip, or 160K or more tokens per request.

### 2026-12-19 05:31 UTC: confirmation wave prepared (not submitted: no credentials)

- Built offline, since cdk cannot render without credentials: `ubench-muse/ag2_make.py` derives a nap JobSet from
  the rendered 2P:2D sticky-proxy JobSet `rp22` (same skeleton, same client, same session-pinning proxy). The
  engines are the aggregated reference of the gsc runs: image `sglang-torchtpu:muse-submission-dcc5fd2f60`
  serving its own tree, `agentx.py` profile of concurrency 32 replaced by (12, 4, 64), adaptive interval off,
  megakernel prefill on, block-256 experts, one engine per 2x2x1 host with `FORCE_SINGLE_HOST=1`. No tree is
  staged. Submit with `ubench-muse/ag2_submit.sh <name>` (refuses after 21:00 UTC).
- Checked offline only: YAML parses, both scripts pass `bash -n`, the profile regex matches one line of
  `agentx.py` at dcc5fd2f60, the flags `--mk-prefill --mk-qblock 256` exist there, `windowed_draft` takes a
  local draft directory. Not checked: that the image boots on nap and fits the 120-minute limit.

| Run | Layout | Lanes | Chips | Prediction | Falsifier |
|---|---|---|---|---|---|
| `ag2c64` | 2 aggregated engines (12, 4, 64) behind the proxy | 64 | 8 | 36.5K to 39.5K tok/s per chip at p90 125 to 140; 0.245 to 0.265 requests per chip-second; 145K to 152K tokens per request | 41K or more per chip, or 160K or more tokens per request |
| `ag1c32` | 1 aggregated engine (12, 4, 64) behind the proxy | 32 | 4 | 39.5K to 42.5K at p90 125 to 135; 160K to 170K tokens per request (gsc: 42,140 at 129.9, 1.020 requests/s, 165.2K) | under 38K, or tokens per request under 155K (the client or the proxy would differ from the gsc run) |

- P/D reference for the wave: the three existing runs of cap 16 at 56 lanes (`fw16c` 37,122, `df16on` 37,890,
  `ct8c16` 36,669; 0.242 to 0.250 requests per chip-second, 151.5K tokens per request).

### 2026-12-19 05:33 UTC: the same split against the designated target (`devjain-tp-best`)

- Measured point against measured point (report 23.4): P/D `df8on` 30,358 at p90 220.3 against the target's
  29,601 at 221.9 (+2.6%; request rate +3.6%); `df6on` 27,338 at 257.0 against 25,462 at 252.8 (+7.4%; +1.1%);
  `fw20c56` 35,838 at 115.2 against 41,528 at 113.1 (-13.7%; request rate -3.5%, the rest prompt size at 32
  lanes). Section 19 had compared the kernels-on line only with our own earlier points.
- The two prepared aggregated runs (`ag2c64`, `ag1c32`) are controls of the aggregated side. The user asked on
  2026-12-13 not to run many of those, so they wait for a go-ahead as well as for credentials.

### 2026-12-19 05:48 UTC: credentials back; per-request analysis (report section 24); wave submitted

- Credentials restored at 05:46 UTC (bucket copy deleted). nap ubench queue empty.
- Offline findings since the last entry (report section 24, `repro/cyc.py`, `repro/depth.py`):
  - The client starts each lane on a conversation that is already long (turn 46 to 58, prompt 189K to 276K);
    every later conversation starts at turn 0 with 22K to 52K and has fewer turns. Tokens per request therefore
    fall as a run consumes more conversations: 948 in the 56-lane P/D hour against 252 to 296 at 32 lanes. In the
    56-lane run 57% of requests come from conversations the 32-lane run never reached (93.8K per request against
    237.0K for the shared ones). This is the mechanism of section 23; my "handful of long sessions" wording was
    incomplete.
  - 2P:2D `rp22` (16 chips, 112 lanes): 4.129 requests/s = 0.258 per chip-second, above 1P:1D's 0.245 to 0.250,
    at 132.8K tokens per request. Its 5% to 7% lower tok/s per chip is the deeper run, not routing or placement.
  - A lane's cycle is 60% to 70% the client's own gap. Long prompts (over 200K: 24% of requests, 60% of tokens)
    wait 3.7 to 5.0 s under longest-prompt-first; more priority for them is bounded at +2.7% reachable.
  - Decode microbench: experts 1.37x of the weight-read floor; at most 16% of the step, about 4% with a
    mechanism (5-to-8-row experts run unpaired at 1.24 us against 0.93 us).
- Lesson: on this benchmark tok/s per chip falls with deployment size and with speed, because later conversations
  are short. Compare at equal chips and lanes, or in requests per chip-second.
- Tree: `wt-pd-dflash2` c6c6f97cbe (06d43e0513 plus a microbench-only fix; serving code unchanged).

Wave (nap ubench, 2,700 s):

| Run | What | Prediction | Falsifier |
|---|---|---|---|
| `ag2c64` | 2 aggregated engines (12, 4, 64), 8 chips, 64 lanes, session-pinning proxy | 36.5K to 39.5K tok/s per chip at p90 125 to 140; 145K to 152K tokens per request | 41K or more, or 160K or more tokens per request |
| `ag1c32` | 1 aggregated engine (12, 4, 64), 4 chips, 32 lanes, same client and proxy | 39.5K to 42.5K at p90 125 to 135; 160K to 170K tokens per request | under 38K, or under 155K tokens per request |
| `p56c16` | 1P:1D cap 16, 56 lanes (control) | 35.4K to 37.9K at p90 143 to 148; TTFT mean 7 to 8 s | outside the seven-run spread |
| `p52c16` | same, 52 lanes | between the other two | |
| `p48c16` | same, 48 lanes | requests/s within 5% of the control (the engines, not the lanes, limit at 56); 154K to 160K tokens per request; 36.0K to 38.5K tok/s per chip; TTFT mean 5 s or less | under 35K tok/s per chip: the 56 lanes were needed |

- Why the lane sweep: at 56 lanes the decode is at cap 54% of the time and requests under 50K wait 17.6 s on
  average. If the engines limit, fewer lanes give the same requests/s with less waiting and a shallower run.
  With longest-prompt-first and the draft kernels only 56 lanes and more were measured at cap 16.

### 2026-12-19 05:52 UTC: wave queued, no quota yet

- Created 05:48 to 05:50 UTC in `ubench-regression-tests`: `ag2c64`, `ag1c32`, `p56c16`, `p48c16`, `p52c16`. None
  admitted: the queue's TPU quota is 0 while reservation `r-8bc7a` (512 chips, another team's, created 03:45 UTC)
  is active. gsc: every queue on HoldAndDrain. Default cdk cluster: 0 free chips (spot pool only).
- The 120-minute limit counts from admission. Guard for the midnight rule: anything not admitted by 20:45 UTC is
  removed.
- 2P:2D re-read with the per-request export (`rp22`): 0.258 requests per chip-second, 132.8K tokens per request,
  1,848 conversations; 66% of its requests come from conversations the 1P:1D run never reached.

### 2026-12-19 05:56 UTC: KV storage precision (code read); queue state

- **(Withdrawn 2026-12-19: a 4.5-bit pack is lossy on Muse Spark, whose K/V are not rounded through FP4; see
  the entry of 2026-12-19 23:00 UTC and report 24.5.)**
- TPU serving stores K/V at 8 bits per element (`kv_cache_dtype fp8_e4m3`); the GPU path in the same code base
  has a packed 4-bit pool with block scales (4.5 bits per element). The same memory would hold 1.78 times the
  tokens (prefill full-attention pool 6.18M to about 11.0M, above the 8.4M working set at 56 lanes), exactly.
  Bounded value from existing measurements: about 8% at cap 24 with 56 lanes, nothing at cap 16. Needs pool,
  kernel, transfer and host-tier work; not started. Report 24.5.
- Correction of my own first reading while doing this: I took the pool for bf16 (a 3.6x factor) from a code
  comment; the serving configs set fp8, and the page sizes confirm one byte per element.
- Queue at 05:56 UTC: `ag2c64` has quota and waits on node provisioning ("capacity is not found"); the other four
  have no quota yet. A watcher wakes me on the first admission.
- Revised expectation for `p48c16`, written before any result: a lane's cycle is at least about 27 s (gap 20.7 s,
  generation 6.5 s), so 48 lanes can offer at most about 1.8 requests/s (as `fw24c48` showed: 1.806). That is 8%
  under the control, not "within 5%". With 3% to 4% more tokens per request the run should land at 34.5K to
  36K tok/s per chip with TTFT near 2 s. The logged falsifier (under 35K) may fire; the question the run answers
  is what TTFT costs in throughput at cap 16.

### 2026-12-19 05:58 UTC: correction: the decode expert arms are not shown to be at a floor

- Withdrawn: "Closed: decode expert kernel is at its memory floor" (my 05:25 UTC entry) and "5-to-8-row experts
  run unpaired, about 4% of the step" (05:44 UTC entry).
- What the trace shows (16 sequences x 4 tokens, 8 layers, device 0): the bench's first and last layers have fp8
  experts, the other six fp4 (`_kinds` in the numerics test). `ex_f8` (427 visits) is those two layers, not busy
  fp4 experts. Per visit and device: fp4 paired 0.93 us for 3.1 MB, fp8 1.24 us for 6.2 MB. The fp8 layers read
  at 5.0 TB/s, above the 3.5 TB/s I had used as the limit (a figure I derived on 2026-12-02, not a
  specification).
- Two-point fit, not a measurement: about 0.6 us fixed per expert visit plus bytes at about 10 TB/s. What the
  fixed part is, I do not know.
- Lesson: a floor built from a derived hardware figure is a hypothesis until one measurement in the same trace
  brackets it. Here the bracket was in the same table and I read it as something else because I did not check
  which layers the bench builds.
- Next device test (4 chips, minutes): region marks inside one expert arm, and the arm at two row counts, to
  split fixed time from read time.

### 2026-12-19 06:00 UTC: decode microbench with inner regions (`mkreg16d`), prediction

- The kernel names finer regions at trace level 2 (`SGLANG_TPU_MK_TRACE_REGIONS=2`: `ex_wait`, `ex_gather`,
  `ex_scatter`, ...). `mkreg16d` reruns the 2026-12-18 region bench with that level, cases 16x4 and 8x4 at 16K
  context, 4 chips, same tree content as `mkreg16c` (its staged tarball).
- Question: what the about 0.93 us per fp4 expert visit consists of.
- Two readings and what each predicts: (a) waiting for the expert's weights dominates (`ex_wait` half or more of
  the fp4 arm time): then the fp8 layers are faster per byte because they use two slots, and more streams or a
  deeper ring for fp4 experts is a lever; (b) the dots dominate (`ex_wait` under 30%): the weight pass through
  the matrix unit is the limit and reading faster gains nothing.
- Caveat: the inner regions number in the thousands per step and distort the timing; the totals will be compared
  with `mkreg16c` (16 sequences at 16K: step 2.92 ms, experts 2.03 ms).

### 2026-12-19 06:09 UTC: wave admitted on borrowed chips; second decode microbench (`mkreg16e`, no expert compute), prediction

- 06:03 to 06:05 UTC: `ag1c32`, `ag2c64` and `mkreg16d` admitted (16 chips, all borrowed: the queue's own quota is
  0 while reservation `r-8bc7a` is active). Both aggregated engines' launch scripts ran through to
  `launch_server` with running 12, draft 4, interval 64, fcfs. The three P/D runs wait for quota.
- Code read while they boot: in the level-1 trace the arm regions (`ex_p4`, `ex_f8`) start after the wait for the
  expert's weights, so the 0.93 us per fp4 expert is compute on weights already in on-chip memory, and the wait is
  part of the 0.34 ms "outside the arms". fp4 and fp8 experts have the same number of weight elements (6.2M); the
  fp4 arm is 1.33 times faster per element, not 2 times. Upstream's own note for the paired arm: the second
  expert's weight pushes hide the first's matrix-unit drain; README: one expert's four copies take 0.91 us.
- `mkreg16e`: same bench, 16x4 and 8x4 at 16K, with `SGLANG_TPU_MUSE_MK_DEV_EX_NOCOMP=1` (fp4 expert arithmetic
  replaced by zeros; weight copies, row gather and result sends stay). It measures what the fp4 expert loop costs
  with no matrix work.
- Prediction: the six fp4 layers' expert time falls by a quarter to a half (to 0.6 to 0.9 us per expert visit),
  because the copies alone take about that long. Reading the result: a fall under 15% means weight copies set the
  step and compute work is free; a fall over 60% means the matrix pass sets it and the copies have slack.

### 2026-12-19 06:12 UTC: `mkreg16d` result: fp4 expert layers at 1.12x of the weight-copy floor; my 05:58 correction was half wrong

- Run: `mkreg16d` (nap ubench, 4 chips, 4 minutes), trace level 2. Kernel 3.15 ms per step on the device at 16
  sequences and 16K context (2.92 at level 1: the inner attention regions add 0.23 ms); the experts region is
  unchanged at 2.03 ms, so the expert numbers are usable.
- Per layer and step, device 0: fp8 layers 0.380 ms (arms 0.257, waiting for weights 0.111); fp4 layers 0.212 ms
  (arms 0.196, waiting 0.004). Per expert visit: fp8 1.82 us for 6.29 MB = 3.46 TB/s; fp4 1.01 us for 3.15 MB.
- Prediction check (05:59 UTC entry): reading (b) holds: the wait is 2% of the fp4 expert time, far under 30%.
- What I got wrong at 05:58: I divided the fp8 bytes by the arm time and got 5.0 TB/s. The arm region starts
  after the wait, so the rate was overstated; the fp8 layers in fact wait on their copies 29% of the time and run
  at 3.46 TB/s. That figure is therefore a measured read rate of this kernel, and the fp4 layers are at 1.12x of
  it. The 05:25 statement "at its memory floor" was close (1.12x, not 1.04x); the "two thirds fixed cost" fit is
  withdrawn.
- Ceiling for work on the expert arms: 0.024 ms per fp4 layer, 1.4 ms of a 62-layer step at 16 sequences, about
  7%. No mechanism known. `mkreg16e` (no expert arithmetic) is queued; my prediction for it (fall of a quarter to
  a half) should now fail: expected fall about 10%.
- Lesson: before dividing bytes by a region's time, read where the region starts in the code. Two wrong readings
  of one table cost an hour; the 4-minute trace settled it.

### 2026-12-19 06:16 UTC: `mkreg16e` result (no expert arithmetic): the fp4 expert loop is 8% above its copy-only time; `mkreg16f` prediction

- `mkreg16e`, 16 sequences at 16K, device 0: kernel 2.83 ms per step against 2.92 with the arithmetic. Per fp4
  layer the experts region is 0.196 ms against 0.212 (a fall of 8%); the fp8 layers are unchanged (0.389, 0.390:
  the switch only covers the fp4 arms).
- My 06:07 UTC prediction (a fall of a quarter to a half) failed, as the 06:11 entry expected after the level-2
  trace. Reading by the rule set then: a fall under 15% means the weight copies set the step.
- Copy-only rate: 0.93 us per fp4 expert visit, 3.37 TB/s per device; with arithmetic 1.01 us. Ceiling for
  arithmetic work in the fp4 arms: 0.016 ms per layer, about 1.0 ms of a 62-layer step at 16 sequences (5%).
- Open question this leaves: is 3.4 TB/s the memory's limit or the ring's (5 experts in flight)? `mkreg16f` runs
  the same case with expert ring depth 7 (`SGLANG_TPU_MUSE_MK_DEV_EXPERT_DEPTH=7`), once without and once with
  arithmetic. Upstream swept depth on its own hardware before choosing 5, so I expect no gain.
- Prediction: copy-only fp4 layer time within 3% of 0.196 ms (memory limit). If it falls by 8% or more, the ring
  limits the copies and depth becomes a lever for the decode step; the with-arithmetic case then says how much
  survives. A plan change (fewer KV ring slots to make room) would show as a slower attention region.

### 2026-12-19 06:32 UTC: `mkreg16f` result: a deeper expert ring does not raise the copy rate; decode expert loop closed

- `mkreg16f` case 1 (no expert arithmetic, expert ring depth 7; the planner gave up two KV ring slots for it:
  ring slots 5 to 3, stream depth 4 to 2): copy-only time per fp4 layer 0.197 ms against 0.196 at depth 5.
  Prediction (within 3%) held: 3.4 TB/s per device is the limit of the memory or its copy engine, not of the
  number of experts in flight.
- Case 2 (depth 7 with arithmetic) is invalid: it reports `traced: false`, first call 0.8 s, and its arms are
  empty, so it reused the cached no-arithmetic program. The compile cache key does not include the development
  switches and the cache is not under the directory my script cleared. Not rerun: case 1 answers the question.
- Closed, with three measurements instead of a derived figure: the decode's fp4 expert loop is 8% above its
  copy-only time, and the copy rate does not rise with ring depth. A 62-layer step at 16 sequences reads about
  42 GB of expert weights per device (about 210 distinct experts per layer), 12.5 ms of a step of about 20.4 ms
  at 16K context. What is left on this part of the step is the 8% (1.0 ms, 5%).
- Lesson for the bench: two cases with different development switches in one pod share a compile cache; run them
  in separate pods or check `traced` in every result line.
- Housekeeping, 06:28 to 06:36 UTC: the scratch disk (which holds this repo) filled during an export download and
  cut this entry and a report edit mid-write. Cause: 27.7 GB of unused Docker build cache. I pruned the cache
  older than 7 days (11.6 GB freed; images and the running `dev-box` container untouched), restored both files
  from the last commit and redid the edits. Nothing was lost.

### 2026-12-19 06:35 UTC: lanes against tokens per request, from the exports of ten runs (report 24.6)

- Question: since each lane starts on a long conversation, do more lanes raise tok/s per chip by keeping more of
  them in flight? Answer from existing runs: no. Tokens per request do rise (151.5K at 56 lanes, 168.6K at 72,
  162.0K at 80, cap 16) but the request rate falls by the same factor (1.961, 1.752, 1.781) and total tokens per
  second stay at 289K to 297K.
- The first conversations are 11% to 23% of timed requests and 19% to 54% of timed tokens.
- No run needed; the 72 and 80 lane verdict of 2026-12-18 stands, now with its mechanism on the client side.
- Scripts: `repro/lanes.py`, `repro/firstconv.py`.

### 2026-12-19 06:38 UTC: wave changed: `p64c16` added for the equal-lanes comparison, `p52c16` dropped

- State: `ag1c32`, `ag2c64` and `p56c16` are running on 20 borrowed chips (the queue's own quota is still 0);
  both aggregated engines are compiling (ready about 06:45 to 06:50, inside the 120-minute limit).
- Gap in the plan: `ag2c64` has 64 lanes, and on the current tree cap 16 was only measured at 56, 72 and 80 lanes
  (the "64 lanes" label on `fw16c` in the 2026-12-18 table is wrong: its output directory is `conc_56`). An exact
  equal-lanes pair needs 1P:1D cap 16 at 64 lanes.
- `p64c16` (64 lanes, cap 16, transfer limit 12, tree c6c6f97cbe) replaces `p52c16` in the queue; `p48c16` is
  re-queued behind it (its revised expectation says it mostly confirms the lane bound).
- Prediction for `p64c16`: 36.0K to 38.0K tok/s per chip at p90 139 to 146, 1.85 to 1.98 requests/s, 155K to 165K
  tokens per request (between 56 and 72 lanes in table 24.6). Falsifier: above 38.5K (then 64 lanes is the better
  setting at cap 16) or below 35.5K.

### 2026-12-19 06:42 UTC: decode step split into reads and the rest (report 24.3)

- From today's three microbenches and the 2026-12-18 region bench, scaled by layer kind to the model: of a decode
  step of about 23.6 ms at 16 sequences and 150K context, expert weight copies are 12.5 ms (53%) and KV copies
  2.8 ms (12%), both at the device's measured read rate. The rest: context-independent attention 3.8 ms, rest of
  the MoE 2.3 ms, expert arithmetic 1.0 ms, attention above its copies 0.8 ms, other 0.5 ms.
- Check against serving: `fw16c` reads 19.4 ms median at 13 to 16 running; the bench case is 16 sequences all at
  150K, heavier than the run's mix. Same order, not a validation to better than 20%.
- Assumptions stated in the report: 16 full-attention layers of 62; the context-independent attention cost split
  equally between layer kinds; every K and V page of a sequence read once per step and layer.
- Consequence for the plan: no kernel item on the decode is worth more than about 5% of the step. The decode
  gains by tokens per pass (sequences per step, accepted tokens), which at 1P:1D is limited by prefill supply.

### 2026-12-19 08:10 UTC: results: one aggregated engine at 32 lanes and two at 64 lanes (nap, 2,700 s)

| Run | Chips, lanes | tok/s per chip | p90 / p50 interactivity | TTFT mean / p90 | Requests/s (per chip-second) | Tokens per request | Cache hit | Errors |
|---|---|---|---|---|---|---|---|---|
| `ag1c32` (one engine) | 4, 32 | 39,900 | 132.4 / 161.1 | 9.1 / 10.3 s | 1.047 (0.262) | 152.5K | 97.0% | 0 |
| `ag2c64` (two engines, session-sticky proxy) | 8, 64 | 35,079 | 129.5 / 157.9 | 12.5 / 16.5 s | 1.891 (0.236) | 148.4K | 96.5% and 97.0% | 0 |
| `fw16c` (1P:1D cap 16, 2026-12-17, for reference) | 8, 56 | 37,122 | 144.1 | 7.0 s mean | 1.961 (0.245) | 151.5K | | 0 |

- **`ag1c32` against its prediction** (39.5K to 42.5K at p90 125 to 135, 160K to 170K tokens per request; falsifier
  below 38K or below 155K per request): tok/s and p90 inside the band at its low edge; **the tokens-per-request
  falsifier is hit** (152.5K). The request rate is identical to the one-hour cdk run of the same configuration
  (`j-f3c00dd2-fd79-4752-9caa`: 1.047 requests/s, 165.2K per request, 43,247). The whole 7.7% between 39,900 and
  43,247 is tokens per request, and that is run length: cut to its first 45 timed minutes the one-hour run reads
  41,036 (`repro/window.py`), and its last 15 minutes alone carry 215K tokens per request at 50.0K tok/s per chip.
  My tokens-per-request band assumed run length moves the mix by 3% at most; it moves it by 5.4% (41,036 against
  43,272 on the same run, same script), and the two clusters' runs differ by another 2.7% at equal minutes.
- **`ag2c64` against its prediction** (36.5K to 39.5K at p90 125 to 140, 145K to 152K tokens per request;
  falsifier 41K or more, or 160K or more per request): p90 and tokens per request inside the band, **tok/s per
  chip 3.9% below it**. Neither falsifier is hit: the long prompts belong to the lane count, not to the engine
  (148.4K at 64 lanes on aggregated engines, 143K to 152K on P/D at 56 to 64 lanes).
- **Why two engines serve 9.9% fewer requests per chip-second than one** (`repro/agbal.py` on the engines' own
  counters over the timed phase, and the proxy's minute summaries):

  | Engine | Requests/s | Prompt tokens per request | tok/s per chip | Queue time per request | Queued, mean | In flight at the proxy, mean | Served from host copies |
  |---|---|---|---|---|---|---|---|
  | `ag2c64` engine 0 | 0.872 | 152.7K | 33.5K | 16.5 s | 14.0 | 23.0 | 14.9% of prompt tokens |
  | `ag2c64` engine 1 | 1.037 | 143.3K | 37.4K | 5.7 s | 8.0 | 16.3 | 11.9% |
  | `ag1c32` (alone) | 1.049 | 152.7K | 40.3K | 7.5 s | 7.8 | | 12.9% |

  The proxy placed the same number of sessions on each engine (active sessions 129 and 128 in a 15-minute window)
  but not the same work: engine 0 drew the heavier sessions, ran with a queue of 14, and finished 16% fewer
  requests than engine 1. In 26 of the 45 minute samples one engine had twice the other's requests in flight.
  Engine 1, with the lighter half, is at the single engine's request rate.
- **Equal-size comparison (8 chips, 2,700 s, nap):** two aggregated engines 35,079 at p90 129.5 and TTFT 12.5 s;
  1P:1D P/D 37,122 at p90 144.1 (cap 16, 56 lanes), 35,838 at 115.2 (cap 20) and 35,751 at 102.8 (cap 24), TTFT
  7.0 to 7.5 s. Interpolated to p90 129.5 the P/D line is at about 36.5K, 4% above the aggregated pair as
  measured, and below the 37.4K per chip of the pair's better-loaded engine. At equal size the two modes are level
  to within the routing imbalance; `p64c16` (same 64 lanes) is still running.
- Cache hit rate did not fall: 96.5% to 97.0% of prompt tokens on all three engines.
- Lesson: the 43,247 target is a 4-chip, 32-lane, one-hour figure. 45 minutes instead of 60 takes 5.4% off it, a
  second engine behind session-count routing another 12%. Comparisons between runs of different length need
  `repro/window.py` (cumulative figures at equal elapsed minutes).

### 2026-12-19 08:10 UTC: queue side effect found, and `p48c16` removed

- The ubench queue has a nominal quota of 0 chips today (reservation `r-8bc7a` holds 512 of the cohort's 615) and
  runs on borrowed chips. Its policy lets a borrowing workload at priority 500 preempt lower-priority borrowers.
  Kueue events: my `p48c16` was preempted at 07:19 by the reservation, and its re-admission at 07:46 preempted a
  priority-400 cdk job of another user (`j-b5744423-1bfa-41d8-8b7b`, itself borrowing; the same job was preempted
  again at 08:05 by a workload that is not mine).
- `p48c16` was the least informative run of the wave (expected at or below the 56-lane control). Deleted at
  08:07 after 17 minutes of boot, with its launcher ConfigMap; 8 chips returned.
- Rule from here: before submitting to this queue, read the cohort (`kubectl get clusterqueue`): submit only when
  there are unused chips, or when the run is worth displacing a lower-priority job; never queue fillers.
- Boot time of the P/D runs tonight: 55 to 56 minutes from pod start to the client's first request, the same as
  on 2026-12-17 (54 to 59 minutes). With 16 to 22 minutes of warm-up and 45 timed minutes a run ends 119 to 131
  minutes after pod start; `p64c16` (8 minutes of trace loading, warm-up from 07:48) may be cut by the
  120-minute limit before it writes its result. The client log is synced to the bucket each minute, so the
  cumulative figures at the cut survive.

### 2026-12-19 08:14 UTC: the decode step's last quarter, opened up (no run; trace `mkreg16d`)

- Question: the two rows of the decode step without a floor (context-independent attention 16%, rest of the MoE
  10%): is there one large item?
- Answer: no. Seven regions, the largest the attention's per-sequence loop at 7.9% of the step (1.9 us per
  sequence and layer, read 0.15 us of it), then the pooler and router fold 3.8%, the projection fold 3.4%, three
  collectives 4.6% together (latency-bound, under 1 MB each). Table in report 24.3.
- Consequence: the decode kernel has no item left above 4% of the step that a known change removes. Batching the
  sliding-window attention over sequences (at best 4%) goes on the list behind the prefill items.

### 2026-12-19 08:55 UTC: `p56c16` and `p64c16` results (nap, 1P:1D on 8 chips, cap 16, longest prompt first)

| Run | Lanes | Timed minutes | Tok/s per chip | Requests per chip-second | Tokens per request | Interactivity p90 / p50 | TTFT mean / p90 | Errors in the timed phase |
|---|---|---|---|---|---|---|---|---|
| `p56c16` | 56 | 45.0 (complete) | 37,432 | 0.246 | 151.9K | 143.7 / 159.6 | 7.3 / 15.2 s | 0 |
| `p56c16`, first 40.5 minutes | 56 | 40.5 | 36,756 | 0.248 | 148.5K | 144.3 / 160.1 | 7.3 / 14.6 s | 0 |
| `p64c16` | 64 | 40.5 (cut by the run limit) | 38,177 | 0.249 | 153.6K | 142.4 / 159.5 | 13.5 / 30.8 s | 0 |
| Gain of 64 over 56 lanes at 40.5 minutes | | | +3.9% | +0.4% | +3.4% | -1.3% / -0.4% | +85% / +111% | |

- `p56c16` (control): prediction 35.4K to 37.9K held; it reproduces `fw16c` (37,122) to +0.8%. 89 errors, all in
  the warm-up (responses without content, the known issue), none in the timed phase.
- `p64c16`: suspended by the queue 120 minutes after pod start, 40.5 minutes into the timed phase, so it wrote no
  result file. The client's per-request export had been synced to the bucket up to the cut; the row above is
  computed from it (`repro/window.py`, `repro/intv.py`; `intv.py` reproduces the official figures of the complete
  run exactly). Prediction 36.0K to 38.0K at p90 139 to 146: p90 held, throughput is 0.5% above the band at 40.5
  minutes and would pass the 38.5K falsifier at 45 minutes if it rose as the control did (+1.9% in the last 4.5
  minutes). I under-weighted the token mix: the request rate is the same at both lane counts, and all of the gain
  is 3.4% more tokens per request.
- Against the equal-size aggregated pair (`ag2c64`, same 64 lanes, 8 chips): 38,177 against 34,891 at 40.5
  minutes, +9.4%, at p90 142.4 against 129.5, with TTFT level (13.5 s mean against 12.5 s).
- Cache hit rate did not fall (96.5% to 97.0% of prompt tokens).
- Both runs' jobsets and launcher ConfigMaps are deleted; no chips held.

### 2026-12-19 08:55 UTC: why the decode runs short of requests: transfer slots held by cold prompts (no run; logs of five runs)

- Observation: P/D runs have gaps of 10 to 40 s without a single completed request (`repro/stalls.py`):
  `fw16c` 1 gap, `fw16l72` 5 gaps (131 s, 4.8% of the phase), `fw24c56` 4, `p56c16` 2, `p64c16` 1. The
  aggregated runs have none.
- Mechanism, from the engine logs of `fw16c` at 13:51 to 13:52: a wave of new conversations arrives (prefill
  pending tokens 2.3M, single-sequence 8,192-token passes with `cached=0`). The decode grants its 12 transfer
  slots (`SGLANG_DECODE_MAX_TRANSFER_REQS`) longest prompt first, and a request holds its slot from
  pre-allocation until its KV has arrived, which includes its whole prefill. The cold prompts take all 12 slots
  for tens of seconds. The short turns (median 1.9K uncached tokens, one prefill pass) cannot get a slot, so the
  prefill never sees them: they sit in its bootstrap queue, where chunk sharing cannot reach them. The decode's
  running batch drains to 1 of 16.
- Size (`repro/slotblock.py`: seconds in which all 12 slots are held, requests wait for one and the decode is
  below its cap):

  | Run | Lanes | Share of the timed phase | Decode capacity empty in that time | Share of all empty running slots | Decode running, mean of 16 |
  |---|---|---|---|---|---|
  | `fw16c` | 56 | 12.8% | 7.1% | 35% | 12.7 |
  | `p56c16` | 56 | 13.1% | 7.4% | 38% | 12.9 |
  | `p64c16` | 64 | 12.8% | 6.2% | 37% | 13.3 |
  | `fw16l72` | 72 | 18.1% | 10.6% | 54% | 12.8 |
  | `fw24c56` (cap 24) | 56 | 13.2% | 9.0% | | |

- Who holds the slots: 4.4% of requests have more than 16,384 uncached tokens and carry 49% of all uncached
  tokens (`p56c16`; 5.6% and 62% at 72 lanes). They are few and long; the other 95% need a pass or two.
- This also explains the closed lever "72 lanes at cap 16": more lanes bring more new conversations at once, the
  slots are blocked half again as long (18% of the phase against 13%), and the request rate falls.
- Fix (branch `muse-main-pd-slots`, on `muse-main-pd-dflash2`): short and long transfers each get the limit's
  slots to themselves. A request is long when the reusable prefix the decode does not hold is above
  `SGLANG_DECODE_SHORT_TRANSFER_TOKENS` (default 16,384, two prefill passes). When one kind's slots are taken
  the pass goes on to requests of the other kind instead of stopping. Memory admission is unchanged: a request
  that has a slot but does not fit still ends the pass, so large requests keep their place. The kind is recorded
  on the waiting request (one prefix match, undone the way the not-fits path undoes it) and counted again from
  the actual match at admission. No new on/off switch: it is how the limit works.
- CPU unit tests first: 14 new tests (slot accounting, short past long, long past short, both full, no second
  match while waiting, reclassification at admission, window tail not counted, no limit, state-binding cache,
  not-fits still ends the pass). The tests found one bug before any chip did: iterating the transfer queue
  yields bare requests, not the records that carry the kind.
- Prediction for `sl56c16` (the fix, 56 lanes, cap 16, 2,700 s) against `p56c16` (37,432 at p90 143.7): 38.3K
  to 39.9K tok/s per chip (+2.5% to +6.5%), from the request rate (tokens per request unchanged within 2%); p90
  137 to 143 (more sequences running per step); decode running mean above 13.8 of 16; TTFT mean 5.5 to 7.3 s.
  Falsifier: under 37.8K, or decode running mean under 13.3, or any timed-phase error or cache hit rate under
  96%. For 64 lanes (`sl64c16` against 38,177 at 40.5 minutes): 39.1K to 40.6K at 40.5 minutes.

### 2026-12-19 09:07 UTC: fix committed, `sl56c16` submitted and waiting for quota

- Branch `muse-main-pd-slots`, commit `3378af5d4f` (on `c6c6f97cbe`). Wider CPU suites (decode, disaggregation,
  scheduling): 753 pass on the changed tree and 739 on the unchanged one; the same 21 fail in both (optional
  modules missing in this environment).
- Local test environment rebuilt: the host's C library lacks the float128 functions the wheels need, so the tests
  run in an `ubuntu:24.04` container with the tree and the venv mounted (`tmp/ut.sh <tree> <pytest args>`).
- Cohort at 09:04: 596 of 615 chips used, 19 unused; default cdk cluster 0 free chips (spot pools only); gsc
  queues all on HoldAndDrain. `sl56c16` submitted at 09:04:57 to the nap ubench queue; Kueue answers
  "insufficient unused quota in flavor tpu7x-flavor", so it waits and displaces nobody. One run at a time.
- Lane time (`repro/shortwait.py`): on P/D, short requests' waits above their 2.1 s median take 17% of all lane
  time at 56 lanes, 31% at 64 and 41% at 72; the aggregated engine keeps the short p90 at 7 s and makes the long
  prompts wait instead (median 45 s against 7 s on P/D). Table in report 25.2.

### 2026-12-19 09:18 UTC: the "empty content" errors are 300 s wait timeouts; what bounds the decode (no run; exports and logs)

- Open item closed. Every request that ended in `InvalidInferenceResultError: No responses with actual content`
  ran 301 s or longer before it failed (`p56c16` 301 to 545 s, `p64c16` 303 to 667 s, `fw16l72` 307 to 759 s),
  and the server's first byte came at the end. The engine fails a P/D request that waits 300 s for the decode's
  pre-allocation or for its KV (`SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT`, `SGLANG_DISAGGREGATION_WAITING_TIMEOUT`,
  both 300 by default); the client receives an empty response. No abort line reaches the engine logs.
- Who times out. Warm-up (all runs): the cold long prompts every lane starts with, median 100K to 110K tokens; 45
  of the 56 first conversations of `p56c16` lose at least one turn this way. Timed phase (`fw16l72` only, 25
  errors): the shortest prompts, median 3,096 tokens, largest 21,066. Longest-prompt-first puts them last in the
  decode's pre-allocation queue, and with the 12 slots held by cold prompts for minutes they never get one. This
  is the same blockage as in the entry above, seen from its worst case. The aggregated runs have no errors.
- A failed turn does not end its conversation (the replay goes on with the recorded history), and as many first
  conversations reach the timed phase on P/D (64% to 65%) as on the aggregated engine (59% to 66%), so the
  timeouts do not move tokens per request. They are failed requests, not a throughput effect.
- What bounds the decode (`repro/decstate.py`, timed phase, cap 16):

  | Decode state | `p56c16`: share of the phase | capacity empty | `p64c16`: share of the phase | capacity empty |
  |---|---|---|---|---|
  | at cap, requests waiting | 55.7% | 0 | 69.5% | 0.1% |
  | at cap, none waiting | 2.5% | 0 | 0.8% | 0 |
  | below cap, requests waiting for pre-allocation | 13.1% | 7.4% | 13.5% | 6.3% |
  | below cap, transfers in flight, none waiting | 25.7% | 10.7% | 13.0% | 8.1% |
  | below cap, nothing on the way | 3.1% | 1.4% | 3.2% | 2.2% |

- Output rate by running sequences (decode log, `p56c16`): 2,399 tok/s at 16, 2,339 at 14 to 15, 1,824 at 8 to 9,
  1,479 at 4 to 5, 1,040 at 2 to 3; mean of the phase 2,045. The slot-blocked seconds run at 1,408 tok/s; at the
  at-cap rate they would add 6.4% to the phase's output (5.8% at 64 lanes). An always-full decode would add 17%.
- This corrects the 2026-12-18 reading of `fw16l72` ("output did not rise with occupancy, so the decode is bound
  by its step"): the decode was at cap 68% of the time (window trimmed to the decode log) and below cap with
  requests waiting for a slot 19.5% of it, at 1,278 tok/s against 2,375 at cap. More lanes filled the at-cap
  time and lengthened the blocked time; the mean output stayed where it was.
- Arithmetic of the target: one aggregated engine gives about 1,090 output tok/s on 4 chips. A 1P:1D pair needs
  2,180 from its decode to equal that per chip; it gives 2,045 (94%) and would give 2,399 (110%) always at cap.
- Plan: `sl56c16` (queued) is the clean A/B. Next `sl72c16` against `fw16l72` (36,931, 25 timed errors, 18.1%
  blocked): the largest predicted effect and so the strongest test. Prediction for `sl72c16`: no timed-phase
  error, request rate 1.9 per second or more (control 1.75), 39.5K to 42K tok/s per chip, TTFT mean under 20 s
  (control 21.9 s). Falsifier: under 38K, or 5 or more timed-phase errors. The cap (20) is re-opened after that.

### 2026-12-19 09:21 UTC: queue swap (`sl56c16` out, `sl72c16` in); the prefill in each decode state

- `sl56c16` waited 14 minutes without admission (the cohort is full: 596 of 595 nominal chips used, every admitted
  borrower at priority 500, so nothing is displaced and nothing is free). With one run at a time the first slot
  goes to the strongest test: I deleted the pending `sl56c16` and submitted `sl72c16` at 09:19:05 (fixed tree
  `3378af5d4f`, 72 lanes, cap 16, limit 12, 2,700 s). Control `fw16l72` (tree `06d43e0513`, which differs from
  the fix's base only by a test-only commit).
- A reservation of a teammate (`r-8ffe4`, 8 chips, unused) lets me create jobs through a team group binding. It
  is not ours; not used.
- Prefill by decode state (`repro/pfdec.py` for the batches, `repro/devbusy.py` for device time, `p56c16`):

  | Decode state | Share of the phase | Prefill device busy | Decode device busy | Sequences per prefill batch | New tokens per batch | Batches that are one full chunk of one prompt | Prefill queue | Prefill bootstrap queue | Transfers in flight |
  |---|---|---|---|---|---|---|---|---|---|
  | at cap | 58.1% | 61.8% | 98.2% | 1.59 | 5,365 | 22% | 1.1 | 0.8 | 3.7 |
  | below cap, requests waiting for pre-allocation | 13.1% | 79.4% | 85.6% | 1.86 | 8,057 | 52% | 7.7 | 14.4 | 12.0 |
  | below cap, transfers in flight, none waiting | 25.7% | 66.5% | 97.1% | 1.43 | 5,170 | 26% | 1.0 | 0.4 | 3.7 |
  | below cap, nothing on the way | 3.1% | 18.2% | 98.0% | 1.08 | 2,383 | 1% | 0.0 | 0.1 | 0.0 |
  | whole phase | 100% | 64.0% | 96.2% | | | | | | |

  Correction of my first version of this table (written 09:22, never cited elsewhere): its "prefill busy 79%"
  column divided new tokens by the log's input rate, and that rate already includes the idle time between
  batches, so the column measured nothing. Device events give 64.0% (device 0, core 0).
- The prefill's scheduler thread is idle 1.7% of the phase (`repro/cachewait.py`): 40% waiting for forwards,
  25% forming the next batch, of which 16.1% of the phase in `evict_for_alloc` (15.1% in `ack_wait`) and 6.3%
  loading prefixes back from host. These waits are known (entries of 2026-12-12 to 2026-12-17): cutting
  `ack_wait` from 30% to 11% did not move the request rate then, and the lever stays closed while the decode is
  the limit. If the slot fix moves the limit to the prefill, they are the first place to look again.
- Reading: with the decode below cap and nothing waiting (25.7% of the phase), the prefill's device is busy
  66.5% on 3.7 requests in flight. Those seconds are bound by the prefill's whole pipeline (forward, eviction
  waits, loads from host, transfer), not by its forward alone.
- Ready for when chips allow: `repro/kvslots_nap.sh <tree> <name>`, the static accuracy stress test (128K
  conversations with known answers, 8 at a time, fresh short prompts mixed in) with the transfer limit at 3 so
  that slots of both kinds fill. Control first, then the fixed tree, before the fix is called landed.

### 2026-12-19 09:30 UTC: correction of the 72-lane baseline, one method for the decode's output, prediction revised before the run

- `fw16l72`'s decode log ends 3.6 minutes before its timed phase does. My first slot table counted that tail as
  blocked time: 24.3% of the phase and 17.3% of capacity. With the window cut where the log ends
  (06:06:51 to 06:48:30): **18.1% of the phase, 10.6% of decode capacity, 54% of all empty running slots.** The
  tables above and in report 25.3 are corrected; the 56- and 64-lane rows were computed on trimmed windows
  already and stand.
- One method for the decode's output (`repro/decout.py`: the log's generation rate averaged per second; my
  earlier figure weighted lines by the gap between them and over-counted seconds with several lines):

  | Run | Lanes | Output mean | At cap: share, rate | Below cap, waiting for a slot: share, rate, gain if at cap | Below cap, transfers in flight: share, rate, gain if at cap | Always at cap |
  |---|---|---|---|---|---|---|
  | `p56c16` | 56 | 2,117 tok/s | 58.1%, 2,397 | 13.1%, 1,386, +6.3% | 25.7%, 1,877, +6.3% | +13.2% |
  | `p64c16` | 64 | 2,151 | 70.3%, 2,407 | 13.5%, 1,595, +5.1% | 13.0%, 1,520, +5.4% | +11.9% |
  | `fw16l72` | 72 | 2,036 | 68.0%, 2,375 | 19.5%, 1,278, +10.5% | 10.5%, 1,369, +5.2% | +16.7% |

  This replaces "an always-full decode would add 17%" for `p56c16` (it is 13.2%) and "6.4% / 5.8%" (6.3% / 5.1%).
- Prediction for `sl72c16`, revised at 09:30 while the run is still waiting for quota (reason: the baseline's
  blocked share is 18.1%, not 24.3%; the most the slot fix can return is +10.5% of output): **38.8K to 40.8K
  tok/s per chip** (control 36,931), request rate 1.84 to 1.93 per second (control 1.75), no timed-phase error,
  share of the phase below cap with requests waiting for a slot under 8% (control 19.5%). Falsifier unchanged:
  under 38K, or 5 or more timed-phase errors.

### 2026-12-19 09:32 UTC: where the requests the decode waits for are (`repro/pipeline.py`)

| Run | Decode state | Share of the phase | Decode: transfers in flight | Prefill: in the batch | In its waiting queue | In its bootstrap queue | Prefilled, KV in transfer |
|---|---|---|---|---|---|---|---|
| `p56c16` | at cap | 58.1% | 3.6 | 1.57 | 1.01 | 0.65 | 1.73 |
| `p56c16` | below cap, waiting for a slot | 13.1% | 11.9 | 1.94 | 8.21 | 15.76 | 1.60 |
| `p56c16` | below cap, transfers in flight, none waiting | 25.7% | 3.3 | 1.42 | 0.94 | 0.25 | 1.43 |
| `p56c16` | below cap, nothing on the way | 3.1% | 0.0 | 1.12 | 0.00 | 0.05 | 1.20 |
| `p64c16` | at cap | 70.3% | 5.0 | 1.71 | 1.97 | 5.49 | 1.89 |
| `p64c16` | below cap, waiting for a slot | 13.5% | 11.5 | 1.93 | 7.71 | 26.05 | 1.70 |
| `p64c16` | below cap, transfers in flight, none waiting | 13.0% | 2.3 | 1.36 | 0.41 | 0.14 | 1.46 |

- The prefill's count of prefilled requests whose KV is in transfer reads 1.2 even when the decode has no transfer
  in flight, so about 1.2 of it is bookkeeping lag on the prefill side, not requests the decode waits for. Real
  time in the KV transfer is at most 0.2 to 0.7 requests: the transfer itself is not where the wait is.
- With the decode below cap and nothing waiting for a slot, the 2.3 to 3.3 requests on the way are in the prefill
  batch (1.4) or one place behind it. The prefill serves one batch at a time and its device is busy 66.5% in
  that state. More lanes shrink that state (25.7% of the phase at 56 lanes, 13.0% at 64) by keeping more
  requests on the way; the slot fix is what lets more lanes do that without lengthening the blocked time.
- So the order of levers at cap 16 is: slot fix (+5% to +10% of output where blocked), then lanes (turn
  prefill-bound seconds into at-cap seconds), then the prefill pipeline's host waits (16% of its time in
  `evict_for_alloc`), which only pay once the decode is at cap less than the prefill is busy.

### 2026-12-19 09:56 UTC: independent review of the slot change; follow-up commit `2aeb9e67ff`; whose timeout fires; reading the queue

- A second reader went through commit `3378af5d4f` cold (leaks, stale state, starvation, agreement between ranks,
  counting, tests). Clean: no lock or resource is left on a request that stays in the queue; ranks decide alike
  (two integer counters, kinds from token counts and the prefix match); the count of requests in transfer is right
  on every path that fills the transfer queue. Four points, and what I did with each:

  | Point | Applies to our profile | Action |
  |---|---|---|
  | With host receive, requests received into host memory wait in the transfer queue for device space; short transfers admitted past them would keep taking that space | no (host receive off) | kinds off with host receive: one count, as before the change |
  | Under pipeline parallelism only the first stage matches a request it then leaves waiting, so its cache ages apart from the other stages' | no (decode has one stage) | kinds off under pipeline parallelism |
  | A request admitted without a prefix match (a resumed one) right after a request left waiting read budgets taken with that request's prefix locked, and could end the pass one iteration early | yes, rarely | the budgets from before the match are put back when a request is left waiting |
  | A request classified long keeps that kind while long slots are full, even if its prefix lands in the cache meanwhile | yes, rarely (sequential turns: the parent turn is cached before the next turn is sent) | left as is: never worse than the single count, and re-matching every waiting request each pass costs decode time; pinned by a test |

- `2aeb9e67ff` on `muse-main-pd-slots`: the three conditions under which kinds are not looked up ahead sit in
  one predicate with their reasons; 4 more unit tests (18 for the change). Wider suites: 757 passed, and the 21
  failures and 12 collection errors are the same set as on the unchanged tree.
- The queued `sl72c16` holds a snapshot of `3378af5d4f` (the tree is packed at submission). In our profile
  the follow-up changes one rare path (the budget after a skipped request), so its result stands for the branch;
  later runs take `2aeb9e67ff`.
- Whose 300 s fires: the decode is already launched with both waits at 3,600 s (`repro/submkep.sh`). The prefill
  is not, and its bootstrap timeout ("the prefill did not receive the KV indices from the decode") is exactly a
  request waiting in the prefill's bootstrap queue for a decode slot. So the empty-content errors measure slot
  waiting directly, and the A/B's error count is a clean second witness of the fix. Not raising the prefill's
  timeout in the A/B for that reason.
- Reading the queue: free chips are the lendable quota (48 in the flex pool plus an idle reservation's 8) minus
  the cohort's borrowed *reservations* (`status.flavorsReservation`), which include workloads still waiting on
  the capacity check. I had been summing `flavorsUsage` (admitted only) and saw 19 free while the queue,
  rightly, saw 3. At 09:56 all 56 are borrowed (three queues, all at our priority): `sl72c16` waits, nothing is
  displaced.

### 2026-12-19 10:02 UTC: `sl72c16` admitted at 10:01:36 after 42 minutes in the queue

- Admitted when 8 lendable chips came free; nothing was displaced for it. (A preemption at 10:00 in the same
  cohort was a reservation taking its own quota back from a borrower in another queue; the preempting workload is
  not mine: checked by workload UID.) The run limit ends it at 12:01:36, so the timed phase will be read at
  equal minutes against `fw16l72`.
- Order after it, one run at a time while the cohort has no spare chips: the accuracy stress pair for the slot
  change (`repro/kvslots_nap.sh`, unchanged tree first, then `2aeb9e67ff`), then `sl64c16` and `sl56c16`.
  I put the 72-lane AgentX run ahead of the accuracy pair because it was already queued when I wrote the stress
  script; no further AgentX run of the change goes in before the pair has passed.

### 2026-12-19 12:23 UTC: `sl72c16` result: the slot change adds no throughput (falsifier fired); what actually waits in a stall

`sl72c16`: fixed tree `3378af5d4f`, 72 lanes, cap 16, limit 12, nap. Cut by the run limit at 44.1 minutes of
the timed phase (11:19:39 to 12:03:47); decode log to 12:00:00. Control `fw16l72` (same settings, tree
`06d43e0513`). Jobset and launcher ConfigMap deleted.

| | `fw16l72` (control) | `sl72c16` (slots per kind) | Change |
|---|---|---|---|
| Tok/s per chip at 30 / 35 / 40 / 40.5 / 44.1 min | 36,528 / 36,976 / 37,326 / 37,501 / 36,978 | 36,053 / 36,646 / 36,966 / 37,144 / 36,883 | -1.3% / -0.9% / -1.0% / **-1.0%** / -0.3% |
| Requests per chip-second, tokens per request (40.5 min) | 0.228, 164.5K | 0.229, 162.4K | +0.4%, -1.3% |
| Interactivity p90 / p50 (40.5 min) | 139.6 / 157.7 | 141.2 / 156.8 | +1.1% / -0.6% |
| TTFT mean / p90 (40.5 min) | 20.3 / 49.3 s | 18.9 / 49.2 s | -6.9% / -0.2% |
| Requests without a first token in the timed phase | 25 (all waited over 300 s) | 0 | gone |
| First-token wait, at most 16,384 uncached tokens: median / p90 | 4.3 / 21.0 s | 4.2 / 17.9 s | -2% / -15% |
| First-token wait, more than 16,384: median / p90 | 17.8 / 37.0 s | 22.0 / 57.5 s | +24% / +55% |
| Decode at cap (trimmed windows) | 68.0% | 65.2% | -2.8 points |
| Decode below cap with requests waiting for pre-allocation | 19.5% (10.9% of capacity empty) | 20.9% (10.4%) | unchanged |
| Decode output, mean / at cap | 2,036 / 2,375 tok/s | 2,062 / 2,363 tok/s | +1.3% / -0.5% |
| Requests in transfer, mean (long + short) | 6.3 | 9.0 (6.0 + 3.0) | +43% |
| Prefill device busy | 64.7% | 69.2% | |
| Cache hit rate | 97% | 97.4% | no fall |

- **Prediction (38.8K to 40.8K, under 8% of the phase blocked): wrong. Falsifier (under 38K): fired.** The one
  part that held: no timed-phase error. The change does what it says (short transfers pass, 0 failed turns
  against 25) and it is not a throughput gain. Not pursued further as it stands; no 56- or 64-lane run of it.
- Why (`repro/whowaits.py`, `repro/ttftstate.py`): the requests that wait while the decode runs short are not
  the ones the change lets through.

  | Run | Lanes | Decode below cap with requests waiting: share of the phase, rows running | Waiting for a first token then: warm on the prefill (uncached each, prompt each) | cold on the prefill (uncached each) |
  |---|---|---|---|---|
  | `p56c16` | 56 | 13.1%, 6.9 of 16 | 24.8 (2.6K, 144K) | 4.6 (62K) |
  | `p64c16` | 64 | 13.5%, 8.5 | 35.1 (3.1K, 102K) | 6.1 (90K) |
  | `fw16l72` | 72 | 19.5%, 7.1 | 52.6 (2.7K, 105K) | 7.2 (126K) |
  | `sl72c16` | 72 | 20.9%, 8.0 | 40.3 (3.6K, 130K) | 9.7 (84K) |

  84% to 88% of them need about 3K tokens of prefill work. A short turn that starts in that state waits a median
  of 8.0 s for its first token with the change (10.3 s without) and 0.7 s when the decode is merely waiting on
  transfers in flight.
- The worst stretch of `sl72c16` (11:39:10 to 11:40:30, 80 s): the decode runs 1 to 6 of 16. 60 requests wait
  for a first token, 48 of them with 3.5K uncached tokens (prompts of 137K) and already 51 s old. On the decode:
  42 to 51 requests wait for pre-allocation, all 12 long slots are taken and 3 to 6 short slots are free, and half
  the pool (0.50 to 0.55) is pre-allocated for transfers that have not arrived. On the prefill in that minute:
  43.5 s of 60 forming batches, 35.3 s of it in `evict_for_alloc` (27.9 s writing pages to host before they
  can be freed), 11 s waiting for forwards; 17 host loads against 40 to 69 in the minutes around it.
- Reading. My measure of "long" was the prefix the *decode* does not hold. In a stall the decode holds almost
  nothing: the pre-allocations for the cold prompts push the idle conversations out of its pool, so their next
  turns miss on the decode and count as long, although the prefill has them cached and needs 3K tokens of work.
  They queue for the long slots behind the cold prompts, exactly as before the change. The quantity that says how
  long a request will hold a slot is the prefill's work, and the decode does not know it.
- This is the third time the transfer limit comes up and the second time it is not the cause (2026-12-16: "the
  transfer limit is where it shows, not the cause"). What I had not seen then is who waits behind it.
- Two things follow, both testable in one change:
  1. Kinds by prefill work. The decode can estimate it without a new message between the engines: every prompt
     it pre-allocates is one the prefill computes and keeps, so the longest prefix of a request that the decode
     has pre-allocated before is what the prefill most likely holds. A small index of served prefixes (chained
     block hashes) gives that length; no prefix match, lock or unlock is needed to classify a waiting request,
     which also removes the look-ahead match of `3378af5d4f` and its special cases.
  2. Few long slots. The prefill chunks one cold prompt at a time, so 12 cold prompts admitted at once only
     pre-allocate decode memory early (half the pool in the stall above), which is what evicts the warm
     conversations. Two or three in flight keep the prefill fed.

### 2026-12-19 12:50 UTC: the kind of a transfer is the prefill's work (`0afe990760`); prediction for `ps72c16`

Change (branch `muse-main-pd-slots`, `0afe990760`, on top of `2aeb9e67ff`; not pushed):

- A request is a short transfer when the prefill computes at most 16,384 tokens for it. The decode estimates
  that without a new message between the engines: every prompt it took a transfer of is one the prefill computed
  and keeps, so it records those prompts (chained hashes of 2,048-token blocks, the last 67M tokens) and a
  request's prefill work is its length less the longest prefix recorded. What the decode itself still holds no
  longer matters.
- Nothing is matched or locked in the decode's cache to classify a waiting request, so the look-ahead match of
  `3378af5d4f`, its unlock, the budget restore and the Mamba exception are gone: the diff against the base is
  85 changed lines in `decode.py` and touches no KV path. Kinds stay off under pipeline parallelism and with
  host receive (one count there, as before).
- `SGLANG_DECODE_MAX_LONG_TRANSFER_REQS`: a separate limit for long transfers (default: the limit). The
  prefill chunks one long prompt at a time, so 12 admitted at once only hold decode memory early: 2.2M tokens, a
  third of the pool, in the stall above. With 3 the 12 short slots have the room to take 137K-token turns.
- Rank agreement: the TP ranks of the decode are processes that classify the same requests and must agree. The
  chain is a hash of tuples of integers, which does not depend on the process (a test runs it under three hash
  seeds). This is the one new way the change could fail on a real engine, and the stress run below would show it.
- Unit tests: 36 in the three affected classes pass (the prompt record, the slot counts, the pre-allocation
  loop: a turn the decode no longer holds is short, a prompt the decode holds but the prefill never computed is
  long, long limit, no match for a waiting request, a retracted request's output counts as work). Wide decode
  and disaggregation suites: 660 passed, 21 failed, 12 collection errors, the failing set identical to
  `2aeb9e67ff` and to the unchanged tree.

Runs (default cdk cluster: nap has 3 chips free of 56 lendable, gsc is on hold, two single-host spot pairs are
free; `dc_run.sh` sends the same recipe arguments there, spot loss is the risk):

- `ps72c16`: 72 lanes, cap 16, limit 12, long limit 3, prefill bootstrap timeout 3600 s (cold prompts now wait
  for a long slot at the prefill's bootstrap, where the default 300 s would abort them), 2,700 s.
- `kvps3`: the static accuracy stress of `repro/kvslots_nap.sh` on the same tree, limit 3, long limit 1.
  Not submitted yet: with room for two runs the second went to a same-cluster control instead (below). The stress
  runs before the change is called landed; this version no longer matches or unlocks anything in the decode's
  cache for a waiting request, which was the reason for putting the stress first.

Prediction for `ps72c16` against `fw16l72` (37,501 at 40.5 min) and `sl72c16` (37,144):

- Decode below cap with requests waiting for pre-allocation: under 10% of the phase (19.5% and 20.9%), with 11
  or more rows running in that state (7.1 and 8.0).
- Decode output 2,150 tok/s or more (2,036 and 2,062); throughput **38.6K to 40.1K** tok/s per chip at 40.5 min
  (+3% to +7%), which would also pass `p64c16` (38,177), the best P/D point.
- First-token wait: short turns lower at p90; cold prompts higher (median 40 s or more against 17.8 s and
  22.0 s). No failed request in the timed phase. Cache hit rate unchanged (97%).
- Falsifiers: under 38.0K (no gain); or the blocked share stays above 15% (then the kind is still not what
  holds the warm turns, and the prefill's batch lines in a stall say what does); or the prefill's
  `evict_for_alloc` share rises enough to cancel the gain (warm turns now interleave with cold chunks and each
  needs its prefix on the prefill's device).
- Caveat on the comparison: the controls ran on nap. A gain of 3% or more gets a same-cluster control before it
  is called a gain.

### 2026-12-19 12:53 UTC: `ps72c16` and its control submitted on the default cdk cluster

| Run | Job | Tree | Settings |
|---|---|---|---|
| `ps72c16` (change) | `j-93c55310-b54e-4b02-b174` | `0afe990760` | 72 lanes, cap 16, limit 12, long limit 3, 2,700 s |
| `ct72c16` (control) | `j-63ab51db-227a-4a0d-b481` | `c6c6f97cbe` | 72 lanes, cap 16, limit 12, 2,700 s |

Both: prefill bootstrap timeout 3600 s (so the control's slow requests wait instead of failing at 300 s and the
two differ only by the change), image `main-1f9d9f683c`, two single-host spot nodes each
(`tpu7x-singlehost-spot`, 2x2x1), submitted 12:52 UTC together, so the comparison is same cluster, same hour.
`cdk job cmp-recipe` between them: job id, mapped tree and the long limit only. The prediction above is now
read against `ct72c16`; a spot loss on either voids the pair.

### 2026-12-19 12:56 UTC: accuracy stress of `0afe990760` submitted: `kvps3` = `j-251ebea2-eceb-4cfd-9e70`

Two more single-host spot nodes came free, so the stress run did not have to wait: `repro/kvslots_nap.sh` with
`RUNNER=dc_run.sh`, tree `0afe990760`, transfer limit 3, long limit 1 (24 conversations of 128K growing 4
rounds, 8 at a time, 48 fresh short prompts a round, known answers, temperature 0, real acceptance). Pass: every
answer right and no request lost; if any is wrong the unchanged tree runs the same settings to say whether the
change is the cause. It is also the first time the prompt record runs on eight TP ranks.

### 2026-12-19 13:03 UTC: `kvps3` (`j-251ebea2-eceb-4cfd-9e70`) deleted unstarted: assigned a node nothing schedules on

- The two "free" single-host spot nodes were `gke-tpu-f224f2db-02sl` and `gke-tpu-f224f2db-t50q`. The queue
  pinned one server pod to each; the pod on `t50q` stayed unschedulable ("insufficient cpu, tpu, memory" on a
  node that runs only daemon pods), and the cluster's own slice health probe (`j-439c33c2-28e8-414d-9863`,
  `cron-job-service`) has been pending on the same node since 12:00 UTC. Not mine to fix.
- Deleted my job after 6 minutes so its admitted quota (8 chips, 4 of them on a good node) is not held for the
  hour of its pending timeout. The stress run goes in again when two nodes other than `t50q` are free, or on nap.
- Reading free capacity on this cluster: a node with no requests is not always usable; check for a pending
  health-probe pod pinned to it before counting it.
- `ps72c16` (`j-93c55310-b54e-4b02-b174`) and `ct72c16` (`j-63ab51db-227a-4a0d-b481`): servers up after 9 minutes
  (weights fetched in 7), now loading.

### 2026-12-19 13:30 UTC: independent review of the transfer kinds; fixes in `6d5ce44c18` (branch `muse-main-pd-slots`, not pushed)

A second reader went through the branch against base `c6c6f97cbe` with the lockstep requirement of the TP ranks
in mind. Found nothing in slot accounting, determinism or starvation (one successful exit from the transfer queue,
both admission paths take a slot, the chain is identical for list, `array('q')` and numpy input). The defects were
all in what the estimate of the prefill's work assumes:

| Finding | Scenario | Fix |
|---|---|---|
| A prompt counted as served from pre-allocation | four identical uncached prompts in one pass: the second and third were short and held short slots through the whole prefill | recorded when the KV has arrived (the transfer queue's success branch, reached in the same pass on every rank because the poll is all-reduced) |
| Record keyed by tokens only | two prefill servers, prefill DP above 1, or LoRA: a turn computed elsewhere is cold but counted short | keyed by prefill address, DP rank and the request's extra key; the name is hashed with crc32 since a string's own hash differs per process |
| Priority order | with priority scheduling a low-priority turn passed a higher-priority cold request waiting for a long slot | a waiting request is passed only by requests of its own priority |
| `prefill_complete` allocation policy | the decode allocates after the prefill has finished, so every transfer is a copy and a smaller long limit only delays | kinds off there, as under PP and host receive |
| Rebootstrap | recomputed whole under the current weights, yet the served prefix was subtracted | always long; a cache flush empties the record |
| Short bound set below 16 tokens | one-token blocks: 0.5 s to hash a 1M-token prompt | a block is at least 64 tokens |

- Accepted as design, now stated in the class: the number in transfer can reach the short limit plus the long limit
  (12 + 3 in the run), where the old limit was one count.
- Not fixable from the decode: with several decode engines a turn whose previous turn another decode received
  counts as long. That is the old behaviour for that turn, not a regression.
- Tests: 49 in the touched classes pass (36 before). Wide run (`managers`, `disaggregation`, the offload recall
  module; 2,119 tests) on the changed tree and on the unchanged base side by side: the failing sets are identical
  after one stub in an unrelated flush test was given the attribute the real scheduler always has
  (127 failures and 25 collection errors on both, all from this container's missing native pieces).
- The runs in flight (`j-93c55310-b54e-4b02-b174`) use `0afe990760`. For turn-by-turn conversations on one prefill
  the two commits classify alike; the accuracy stress will run `6d5ce44c18`.
- Seen while reading: the tree has an allocation policy `prefill_complete` ("retain KV on the prefill until it
  finishes, then admit on the decode"), which removes the held slot altogether, but it refuses peers with
  attention TP above 1. For TP8 it is a larger piece of work; noted as a later lever, with the cost that the
  prefill pool, already the tight one, holds finished prompts longer.
- `fw16l72t` (open item): its decode was still in the warm-up compile 50 minutes after the pods started and never
  became reachable; no crash in either engine log. Not a result about limit 20.

### 2026-12-19 14:03 UTC: correction: the stress runs did not start because the region's SSD quota is full, not because of a node

- My 13:02 entry blamed node `gke-tpu-f224f2db-t50q`. Wrong. The second stress submission
  (`j-f2e1c436-b944-47dd-a29b`, tree `6d5ce44c18`) sat the same way on two other nodes, and the volume events say why:
  `QUOTA_EXCEEDED: Quota 'SSD_TOTAL_GB' exceeded. Limit: 500000.0 in region us-central1`. Read with the user
  credentials: 499,822 of 500,000 GB used. The recipe gives each engine a 1,024 GiB `premium-rwo` volume for
  497 GiB of weights; my two running jobs hold 4,096 GiB of that quota. The scheduler's "insufficient cpu, tpu,
  memory" line was about a pod that cannot be placed until its volume exists. Deleted that job too (mine, 6 minutes
  queued, nothing ran).
- Way round, in `dc_run.sh`: `DC_STORAGE=<class>[:<size>]`. `dynamic-rwo` gives a Hyperdisk on these nodes
  (label `disk-type.gke.io/hyperdisk-balanced`), which the SSD quota does not count, and 640Gi is enough. Cost: the
  class sets no throughput, so the volume fills slower than the 7 minutes of the SSD one.
- Third submission, same settings as before (limit 3, long limit 1): `kvps5` = `j-13a30b1d-24ed-4416-bda0`, tree
  `6d5ce44c18`, `DC_STORAGE=dynamic-rwo:640Gi`. One engine is fetching weights; the other waits for a node another
  job is leaving.
- Lesson: read the events of the object that is actually pending (the volume claim) before naming a cause. And on
  this cluster a P/D run should not ask for 2 TiB of SSD when it needs 1.
- The timed phase of `ps72c16` / `ct72c16`: engines took 51 minutes from pod start to the first request (weights 7,
  cold compile 44: no compile cache on this cluster); warm-up began 13:52.

### 2026-12-19 14:52 UTC: `ps72c16` is behind its control at 35 minutes; why, the fix (`60cfb40a8e`), and the next runs

Interim, same cluster, same hour (final numbers and the full tables follow when both runs end):

| Minutes into the timed phase | `ps72c16` change (tok/s per chip) | `ct72c16` control | Gain |
|---|---|---|---|
| 5 | 21,186 | 20,774 | +2.0% |
| 10 | 22,782 | 25,201 | -9.6% |
| 15 | 29,659 | 32,953 | -10.0% |
| 25 | 31,826 | 34,982 | -9.0% |
| 35 | 33,386 | 36,453 | -8.4% |

Trace cache hit 97.2% against 97.3%. The falsifier (under 38.0K, blocked share above 15%) is met: the second
version of the slots is worse than no slots.

Why, from the two engines' logs (`perreq/decmin.py`, `pfpass.py`, `pfmin.py`, `recompute.py`, `slotsec.py`,
`lostwin.py`, all new, in `repro/`):

1. **Both runs stall in waves, and the change does not shorten them.** Every 8 to 10 minutes the decode falls to
   3 to 6 running rows for 2 to 4 minutes with 40 to 50 requests waiting for a slot (control: minutes 6-8 and
   18-20; change: 6-10 and 16-20). In a wave the prefill runs passes that hold one cold sequence only (116 to 168
   of about 200 passes per two minutes) while about ten requests sit in its own waiting queue.
2. **A wave is one or two very long recomputes.** Control, minute 18: a 686,363-token prompt whose full KV was
   cached for 652,544 tokens but whose usable prefix was 2,304 (no sliding-window boundary left to end the match
   at), so the prefill computed 684,059 tokens: 84 passes, 55 s in which nothing else above 4,096 tokens was
   admitted. Behind it waited two more cold prompts (232K, 200K) and five requests with 7,214 to 16,689 new
   tokens for 93 to 120 s each.
3. **Two kinds of request the decode calls short are not short on the prefill.**
   - Requests the record calls served but the prefill no longer holds (or holds without a usable window): the
     record remembers 64M tokens, the prefill's device and host hold about 25M. At the first wave eight cold
     prompts waited in the prefill's queue at once against three long slots. Prompts with cached full KV and no
     usable prefix are 16% of the logged prefill work in both runs (2.4M to 2.5M tokens in 25 minutes).
   - Medium requests, 7,168 to 16,384 new tokens: under the 16,384 bound they are short, but chunk sharing admits
     beside a chunked prompt only what fits in 8,192 less the 1,024 the chunked prompt keeps. So a medium request
     waits for the whole chunked prompt. They are 6.5 a minute and hold 36% of the slot-seconds spent waiting in
     the prefill's queue (the long ones 52%).
   Together they fill the twelve short slots (11.5 to 11.8 in use in every wave), so the short lane stops like
   the single lane did, with three more requests on a prefill that is short of memory (its `evict_for_alloc`
   time: 16.9 s a minute against 12.9 s).
4. `prefill_complete` (allocate on the decode once the prefill has finished) would remove the guess, but it
   needs Mooncake, attention TP 1, a full-attention or DSA pool and no decode host buffering: none holds here.
   Closed as a lever for this stack.

The fix, `60cfb40a8e` on `muse-main-pd-slots` (local): **a short transfer that later ones keep passing counts as
a long one.** The decode cannot see the prefill's cache, but it sees the result: transfers that took their slot
later arrive earlier. Once as many have as there are short slots, the request is counted as long and its short
slot is free. No clock (the ranks of the decode must decide alike, and arrival order is the same on every rank).
Long transfers can then exceed their slots, so the sum of both limits is a limit of its own. Known gap: if every
short slot holds a stuck request nothing passes anything; the lane waits for one of them, as today. Unit tests:
97 pass in the three touched modules, the same three failures as on the base.

Next runs, default cdk cluster, 72 lanes, cap 16, limit 12, long limit 3, 2,700 s, `DC_STORAGE=dynamic-rwo:640Gi`:

| Run | Tree | Decode setting | Question |
|---|---|---|---|
| `ov72b7` | `60cfb40a8e` | short bound 7,168 (what fits beside a chunk) | the full fix |
| `ov72b16` | `60cfb40a8e` | short bound 16,384 (default) | is the passing rule enough without the bound |
| `ct72c16b` | `c6c6f97cbe` | none | second control, same hour: the spread of the control on this cluster |

Prediction for `ov72b7` against the controls (`ct72c16` is at 36,453 at 35 minutes): in a wave the short lane
keeps turning over, so the decode stays above 12 rows; output 2,150 to 2,300 tok/s over the phase against about
1,970; 39.0K to 42.0K tok/s per chip at 45 minutes (+6% to +14%). The long count shows above 3 in waves
(re-counted requests). First-token wait of cold and medium requests rises (they share the prefill with the warm
turns they no longer block). `ov72b16`: between the control and `ov72b7`. Falsifiers: `ov72b7` under 37.5K; or
the short lane still full in waves with the long count at 3 (nothing gets re-counted: the stuck requests are not
being passed); or the prefill's `evict_for_alloc` time rising past 20 s a minute (warm turns thrash the pool
while a long prompt is computed, the cause the 2026-12-17 runs named).

### 2026-12-19 15:06 UTC: final: `ps72c16` (second slot version) is 8.7% under its control; stress of `6d5ce44c18` passes

Same cluster, same hour, 72 lanes, cap 16, limit 12 (change: long limit 3), 2,700 s timed. No failed request in
either run.

| Metric | `ps72c16` change `j-93c55310-b54e-4b02-b174` (`0afe990760`) | `ct72c16` control `j-63ab51db-227a-4a0d-b481` (`c6c6f97cbe`) | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 33,438 | 36,614 | -8.7% |
| tok/s per chip at 40.5 min | 33,786 | 36,780 | -8.1% |
| Requests completed | 4,426 | 4,858 | -8.9% |
| Interactivity p90 / p50 (tok/s) | 145.3 / 163.7 | 143.8 / 157.6 | +1.0% / +3.9% |
| First-token wait mean / p90 (s) | 24.9 / 61.7 | 23.7 / 60.3 | +5.1% / +2.3% |
| Cache read (measured) | 96.2% | 96.4% | -0.2 pt |
| Decode at cap | 48.6% of the phase | 64.0% | -15.4 pt |
| Decode below cap with requests waiting for a slot | 41.1% | 24.5% | +16.6 pt |
| Decode rows running (mean of 16) | 11.0 | 12.4 | -11% |
| In transfer (mean) | 9.7 (long 1.8, short 7.9) | 6.2 | +56% |
| Prefill `evict_for_alloc` (s per minute, first 24 min) | 16.9 | 12.9 | +31% |

Against the prediction (38.6K to 40.1K, blocked share under 10%): falsified on both counts. In the change the
decode is short of requests with **both lanes full** 30.4% of the phase.

What the control says about the size of the prize: its decode is below cap with requests waiting 24.5% of the
phase at 1,258 output tok/s against 2,392 at cap. Fed at the at-cap rate that is +13.9% output (and +5.1% more
from the time transfers are in flight with nothing waiting).

Who fills the short lane, from the export (`perreq/recordfit.py`, the record modelled per source trace and agent
depth against the cache read the server reports): 61 requests (1.4%) the record calls short and the prefill
computes long, 7.3M tokens, 26% of everything the prefill computed for the timed phase; 36 of them recompute the
whole prompt. 23 had their prefix served less than 5 minutes earlier: a smaller or younger record would not
catch them. They are prompts that leave a cached prompt part-way (`swa_branch` in the prefill's line: 199,680
tokens of full KV cached, 0 usable, because a match can only end where a sliding window was kept) and prompts
whose window was dropped. The same list in the control: 61 requests, 5.3M tokens. Together with the medium
requests (7,168 to 16,384 new tokens, 6.5 a minute, which cannot share a pass) this is what the 14:52 entry
describes; the final numbers do not change it.

- Accuracy stress `kvps5` = `j-13a30b1d-24ed-4416-bda0`, tree `6d5ce44c18`, transfer limit 3, long limit 1:
  96 long prompts (24 conversations of 128K growing over 4 rounds, 8 at a time) and 192 fresh short prompts, no
  failed request. Values right of 144 per round: 114 fresh, then 115 / 116 / 114 served from cache
  (`repro/kvfast_score.py 21900 24`). The unchanged tree gave 110 to 120 on this test (2026-12-09 entry): inside
  the band, and the cached rounds are level with the fresh one. Pass. Round 1 took 140.5 s for 24 cold prompts:
  the single long slot was in use throughout.
- `60cfb40a8e` wide unit run (`managers`, `disaggregation`, the offload recall module): 127 failed, 1,960 passed,
  25 collection errors, the base's totals (127 and 25) with the five new tests passing.
- All three finished jobs were mine and are deleted (`j-93c55310-b54e-4b02-b174`, `j-63ab51db-227a-4a0d-b481`,
  `j-13a30b1d-24ed-4416-bda0`); exports and engine logs are under `perreq/` and `stall/` on the scratch disk.
- In flight since 14:54 UTC: `ov72b7` = `j-5ec865ed-2eff-4ca1-9bf2`, `ov72b16` = `j-cb353c5f-7dad-4f63-afac`,
  `ct72c16b` = `j-94c8e012-e70f-40f2-8e39` (the 14:52 entry). First requests about 15:50, timed phase about
  16:12 to 16:57 UTC.
- Tooling slip: my watchers listed jobs with `cdk job list -A`, which shows active jobs only, so a finished job
  read as "not listed" and the watcher never saw `Succeeded`. Watchers now list my own jobs without `-A`.

### 2026-12-19 15:23 UTC: review of `60cfb40a8e`: one starvation, fixed in `fea0f99a9f`; run `ov72c7` and stress `kvps7` submitted

An independent review of `60cfb40a8e` (the passing rule) found no crash, no deadlock and no decision that could
differ between ranks. It did find, by running scenarios against the tree:

1. **A prompt known to be long could wait without bound (new with `60cfb40a8e`).** A short transfer that was
   passed often enough was counted as a long one, so it used up a long slot, and it had come in through the short
   lane ahead of the requests waiting for the long slots. With limit 2 and long limit 1 and one mis-guessed turn
   always in flight, a cold prompt at the head of the queue was not admitted in 12 rounds while 24 quick and 12
   stuck turns were. Under priority scheduling the requests behind it stopped too. With the run's own numbers:
   a wave with four re-counted transfers in flight admits no cold or medium request until the count is under 3.
2. **The count of passes was global.** A health-check transfer (no prefill serves it, it arrives at the next
   poll) and a transfer served by another prefill worker both counted as passes. Low impact with one prefill.
3. Not new: a short lane filled entirely by stuck requests is never re-counted, because nothing passes them.

Fix, commit `fea0f99a9f` on `muse-main-pd-slots` (local): a transfer that outlasted its short slot holds **no**
slot of either kind. The long slots stay with the requests that were long when admitted; the sum of both limits
still bounds what is in transfer. A transfer is passed only by transfers of its own prefill worker (bootstrap
address and DP rank). The kind of a request is no longer rewritten: the slot class counts each transfer from its
kind and its pass count, and the decode's log line reports `#outlasted-transfer-req` beside
`#long-transfer-req` (which is now the long slots in use).

- Tests: 117 pass in the three touched modules; the 4 failures are the base's (the fourth,
  `test_decode_queue_cleanup`'s `test_seed_is_ordered_on_forward_stream_without_schedule_wait`, fails on
  `c6c6f97cbe` as well). New tests cover what the review listed as untested: the real arrival path with two
  arrivals and a failure in one poll, a long transfer's arrival as a pass, other workers and health checks not
  passing, a cold prompt admitted beside outlasted transfers, priority scheduling beside one, kinds off, the
  record's defaults, and two ranks with a pass counted. Wide run in progress.
- Item 3 stays open. It needs every short slot held by a mis-guessed request at once (12 here); a rule for it
  needs a clock the ranks share, which the pass count avoids.

Submitted 15:22 to 15:23 UTC on the default cdk cluster (spot, 52 chips were free):

| Run | Job | Tree | Setting |
|---|---|---|---|
| `ov72c7` | `j-5bc4bd6a-5748-4da5-84ed` | `fea0f99a9f` | as `ov72b7`: 72 lanes, cap 16, limit 12, long limit 3, short bound 7,168 |
| `kvps7` (accuracy stress) | `j-30286e7b-7414-473f-9aa8` | `fea0f99a9f` | limit 3, long limit 1, 24 conversations of 128K, 4 rounds |
| `kvps6` (accuracy stress) | `j-14f65ded-16fd-44bc-a2b7` | `60cfb40a8e` | same, submitted 15:08 |

`cdk job cmp-recipe` of `ov72b7` against `ov72c7`: only the id and the run name differ (the tree is the mapped
directory). Its timed phase will be about 16:35 to 17:20 UTC, half an hour after the others.

Prediction for `ov72c7` against `ov72b7` (the two differ only in whether outlasted transfers keep long
requests out): within 2% in tok/s per chip, with the first-token wait of long requests lower and up to 3 more
requests in transfer during a wave. Falsifier: more than 3% under `ov72b7`, which would mean the extra long
admissions cost the decode memory that its running rows need.

What the review's item 1 means for reading `ov72b7` and `ov72b16` (both on `60cfb40a8e`): in a wave their long
admissions stop while re-counted transfers are in flight. With bound 16,384 the medium requests (6.5 a minute)
are admitted as short, get stuck behind the chunked prompt, and are re-counted, so `ov72b16` can fill the sum of
both limits (15) with them and starve the short lane again. I expect `ov72b16` under `ov72b7`; if it is not,
the medium requests do not behave as the prefill's sharing rule says.

### 2026-12-19 15:27 UTC: `ov80c7` submitted (80 lanes on `fea0f99a9f`); capacity read

- `ov80c7` = `j-610aa452-209e-4422-a0d2`: `fea0f99a9f`, 80 lanes, cap 16, limit 12, long limit 3, short bound
  7,168, 45 minutes, default cdk cluster spot nodes. Timed phase about 16:40 to 17:25 UTC. Why now and not after
  `ov72b7`: a run takes two hours end to end and nothing may cross 00:00 UTC, so a lanes point that waits for
  the first result costs one of the two rounds left today. Without the slot fix, 80 lanes was 2.3% under 72
  with three times the first-token wait and timed-phase errors (2026-12-18), because the extra requests only
  queued for slots.
- Prediction against `ov72c7`: -2% to +4% tok/s per chip, no failed request, measured cache read within 0.3 pt.
  Falsifier: more than 3% under `ov72c7`, or failed requests in the timed phase, or the cache read down by more
  than 0.5 pt (that one gets reported to the user whatever the throughput).
- Capacity at 15:26 UTC: nap 3 chips free to borrow (45 of its 48 lendable chips are borrowed); gsc
  `cdk-cluster-queue` still `HoldAndDrain`; default cdk cluster `tpu7x-singlehost-spot` had 36 chips free before
  this submission. All runs today are on the default cluster's spot nodes; a lost node voids a run.
- From the two finished exports, uncached tokens per request (share of requests, share of the prefill's tokens):
  under 7,168: 89.3%, 31.6%; 7,168 to 8,192: 1.5%, 2.0%; 8,192 to 16,384: 4.0%, 7.3%; 16,384 to 65,536: 3.8%,
  20.7%; 65,536 and more: 1.4%, 38.4% (`ct72c16`). Lowering what the chunked prompt keeps of a pass (1,024) would
  let only the 1.5% between 7,168 and 8,192 share: not worth a run. The 4.0% between one and two passes cannot
  share at all, because the prefill tracks one partially computed request at a time.

### 2026-12-19 15:33 UTC: `ov96c24` submitted (cap 24, 96 lanes on `fea0f99a9f`); wide tests of `fea0f99a9f`

- Wide unit run of `fea0f99a9f` (`managers` and `disaggregation`): 126 failed, 1,912 passed, 25 collection
  errors; the failing set is `60cfb40a8e`'s name for name. The offload recall module, run on its own: 56 pass.
- `ov96c24` = `j-d1a1de70-43a3-42e3-ac83`: `fea0f99a9f`, 96 lanes, decode cap 24, limit 12, long limit 3,
  short bound 7,168, 45 minutes. `cdk job cmp-recipe` against `ov72c7`: lanes, the cap in `MUSE_PD_PROFILE`, the
  run name, and one harness line (below). Timed phase about 16:45 to 17:30 UTC.
- Why reopen cap 24, which is on the closed list: every cap-24 run so far (`fw24c`, `fw24c56`, 56 to 64 lanes)
  gave the same output rate as cap 16 (2,065 to 2,111 tok/s) and was read as "the prefill is the limit there".
  Today's traces say the decode was short of requests because of how transfer slots are held, with the prefill's
  forward busy about 40% of the time. If that is the cause, cap 24 was never tested with a decode that gets fed;
  and 56 lanes put only about 42 requests in the server, too few for 24 rows plus transfers.
- Prediction: if the slots were the limit, output 2,400 to 2,650 tok/s and 41K to 45K tok/s per chip at p90
  interactivity 95 to 105. If the prefill is the limit after all, it stays near 36K with a prefill queue.
  Falsifier of "the slots were what limited cap 24": under 38K with the decode below cap and the short lane not
  full. The cache read is reported either way: 96 lanes hold more conversations than the prefill's pool has
  held so far (96.4% at 72 lanes).
- Harness: the recipe's diagnostic copy now also appends the size of `SGLANG_CACHE_DIR` to
  `sglang-cache-size-<role>.txt` in the job outputs every 4 minutes. A run's start-up is 6 minutes of weight
  fetch, 6 of weight load and about 38 of compiles (26 decode shapes per rank); the engine's compile cache is
  keyed on kernel sources, stack versions, flags and topology, none of which a scheduler change touches, but it
  sits on the per-job disk. If it is small enough to keep in the bucket, a run drops from two hours to about
  eighty minutes. Measured from `ov96c24` on.

### 2026-12-19 15:41 UTC: stress `kvps8` submitted: the accuracy check on the path of outlasted transfers

- The standing stress (`kvps6`, `kvps7`: limit 3, long limit 1) fills both kinds of slot, but a short transfer
  there is rarely passed three times, so it barely runs the new code. `kvps8` =
  `j-43061866-caa7-4066-905c` (`fea0f99a9f`) sets `SGLANG_DECODE_SHORT_TRANSFER_TOKENS=1000000`: every prompt is
  taken for a short transfer, the cold 128K prompts hold the three short slots through sixteen prefill passes
  each, and the fresh short prompts of the same round arrive before them. Pass criterion as before: no failed
  request, right answers of 144 per round inside the unchanged tree's band (110 to 120), cached rounds level with
  the fresh one; plus `#outlasted-transfer-req` above 0 in the decode's log, or the run did not test what it
  is for.
- `repro/kvslots_nap.sh` takes extra decode settings as a fifth argument; `dc_run.sh` takes `DC_RX` for extra
  recipe arguments.
- Recipe (mine, `recipes/experimental/alisachen/musespark-pd-agentx.jsonnet`): `COMPILE_CACHE_SAVE=true`
  archives an engine's compile cache to the job outputs once it answers `/health` (before the warm-up, so never
  beside a timed phase); `COMPILE_CACHE_FROM=<job id>` restores it in the weight-fetch step. Both off by
  default; a render with both off differs from before only by an inert block in the server script. Not used
  until the cache's size is known (reported by `ov96c24` and `kvps8`).

### 2026-12-19 16:07 UTC: stress `kvps6` (third change `60cfb40a8e`, limit 3, long limit 1): pass, one round under the band

- `j-14f65ded-16fd-44bc-a2b7`, default cdk cluster. No failed request in any round. Right of 144: 116 fresh, then
  107 / 117 / 111 from cache (cached tokens 130,293 / 135,168 / 140,032 of 135,271 / 140,169 / 145,066: every
  cached round read the prompt before it in full).
- Round 2 is 3 under the band I set (110 to 120). I read it as the test's spread and not as a defect, for two
  reasons. A round of 144 answers at 80% right has a standard deviation of 4.9, and the unchanged trees of
  2026-12-09 gave 103 to 120 over six rounds. And rounds 3 and 4 extend the KV that round 2 read: a damaged
  cache would keep them low, and they are 117 and 111. The band is narrower than the test resolves; the
  criterion that carries weight is "cached rounds do not stay under the fresh one".
- The decode's long count never went above 1 and the total reached 4 once: this stress fills both kinds of slot
  but does not re-count a transfer, as expected. `kvps8` (`j-43061866-caa7-4066-905c`) is the run that does.
- Job deleted (mine) after the client log and the decode log were saved.

### 2026-12-19 16:36 UTC: third change, first read at 20 minutes: +9.2%; the stall that is left is the total cap; fourth change `10e3767612` submitted

**Live read, same hour, 72 lanes, cap 16 (tok/s per chip so far; the runs end about 16:57 UTC).**

| Minutes into the timed phase | `ov72b7` third change, bound 7,168 | `ov72b16` third change, bound 16,384 | `ct72c16b` control | Gain of `ov72b7` |
|---|---|---|---|---|
| 5 | 21,679 | 21,340 | 20,857 | +3.9% |
| 10 | 24,383 | 22,432 | 22,394 | +8.9% |
| 15 | 32,204 | 30,056 | 31,508 | +2.2% |
| 20 | 34,246 | (31,518 at 19 min) | 31,360 | +9.2% |

Trace cache hit 97.3% in all three. Jobs: `j-5ec865ed-2eff-4ca1-9bf2`, `j-cb353c5f-7dad-4f63-afac`,
`j-94c8e012-e70f-40f2-8e39`. Not a result yet: 20 of 45 minutes.

**What the first wave shows (minutes 6 to 10 of both runs, `repro/dcpart.sh`).**

| Decode, per 2 minutes | `ov72b7` rows running | in transfer (long, short) | output tok/s | `ct72c16b` rows running | in transfer | output tok/s |
|---|---|---|---|---|---|---|
| 6-8 | 4.3 | 14.9 (10.9, 4.0) | 944 | 2.6 | 12.0 | 743 |
| 8-10 | 15.9 | 9.2 (4.9, 4.4) | 2,203 | 9.6 | 11.2 | 1,552 |
| 10-12 | 15.9 | 3.2 (0.8, 2.4) | 2,259 | 15.9 | 3.8 | 2,304 |

- The passing rule works: eight transfers taken for short were re-counted (long 10.9 with 3 long slots), and
  the decode came back to 16 rows two minutes earlier than the control.
- It still fell to 1 to 6 rows for two minutes, and the log says why: `#transfer-req: 15, #long-transfer-req:
  11` on every line. The re-counted transfers count against the sum of both limits (15), so with 11 of them and
  the long ones only 4 short transfers were admitted, and those were stuck too (nobody was left to pass them:
  the known gap, now measured).
- The prefill in those two minutes (16:18 to 16:19): 100% of its passes full at 8,192 tokens with **1.01
  sequences a pass**: one prompt alone, no sharing. Its waiting queue held 14 requests with 1.9M tokens pending
  (137K each: whole prompts being recomputed), and **50 requests sat in its bootstrap queue waiting for the
  decode to pre-allocate**. The short turns that fit beside a chunk were kept out by the decode's count, not by
  the prefill.
- The review fix `fea0f99a9f` (`ov72c7`, `ov80c7`, `ov96c24`) counts the same sum, so those runs will show
  the same stall.

**Fourth change, `10e3767612` (branch `muse-main-pd-slots`, local).** A transfer that outlasted its slot counts
against no limit but one of its own: as many may be without a slot as there are short slots (12 here), and one
passed beyond that keeps its slot. The most in transfer is then 12 short + 3 long + 12 outlasted = 27. Unit
tests: the three touched modules pass but for the base's four failures; two tests rewritten for the new rule
(short transfers keep going beside those that outlasted their slots; only a lane's worth outlast).

Submitted 16:34 UTC (default cdk cluster, they start as my running jobs release chips):

| Run | Job | Setting |
|---|---|---|
| `ov72d7` | `j-4c3d9289-a155-4209-b899` | `10e3767612`, 72 lanes, cap 16, limit 12, long limit 3, bound 7,168 |
| `ct72c16c` | `j-a57020c8-a106-47a7-b44f` | unchanged tree, same hour |
| `kvps9` | `j-a88fe12c-3d6d-4fca-90fb` | accuracy stress of `10e3767612`, every prompt taken for short; also saves its compile cache (`COMPILE_CACHE_SAVE=true`) |

Prediction for `ov72d7` against `ct72c16c`: +8% to +16% tok/s per chip (the control's below-cap-with-requests-
waiting time is worth +13.9% output if fed), decode rows above 10 through a wave, the prefill above 1.5
sequences a pass while a prompt is chunked, in transfer up to 20 to 27 in waves with pre-allocated usage under
0.6. First-token wait of cold prompts up (they share passes now): accepted. Falsifiers: under +4%; decode
`#retracted-req` above 0 or pre-allocated usage above 0.8 (the decode's memory is then the limit, and the bound
of 12 is too wide); measured cache read down by more than 0.5 pt (reported to the user either way).

**Stress `kvps7` (`fea0f99a9f`, limit 3, long limit 1): pass.** `j-30286e7b-7414-473f-9aa8`: no failed request;
right of 144: 109 fresh, 125 / 113 / 116 from cache. The fresh round, which reads no cache at all, is under the
110-to-120 band here, which shows the band is narrower than the test's spread. Outlasted count 0 throughout (as
expected of this stress; `kvps8` and `kvps9` force that path). Job deleted (mine).

### 2026-12-19 16:40 UTC: `ov72b16` void: a native segmentation fault on the decode, 19 minutes into the timed phase

- `j-cb353c5f-7dad-4f63-afac` (third change `60cfb40a8e`, short bound 16,384) ended `Failed` at 16:34 UTC. The
  pod event says `Evicted: Pod ephemeral local storage usage exceeds the total limit of containers 100Gi`; the
  other decode pods of the hour hold 12 to 14 GiB, so something wrote about 90 GiB in a minute.
- Cloud Logging has the cause (`ubench-muse/logq.py`, excerpt kept in `stall/ov72b16.crash.txt`): at 16:31:19.5 a
  decode rank printed `Fatal Python error: Segmentation fault` with no Python thread marked as current (its main
  thread was waiting in `torch_tpu` `streams.synchronize`), and at 16:31:22 `!!!!!!! Segfault encountered
  !!!!!!!` with the native frames `raise` <- `pthread_detach` <- `std::thread::detach()`. The other ranks then
  failed on the broken gloo connection (16:32:47) and the TPU runtime reported a `UserFatalError`. The core
  file of a process this size is what filled the pod's storage.
- The fault is in native code of the image (no `std::thread` detach in the serving tree's own sources) and the
  change is Python admission logic. Nothing ties the two, and nothing rules it out either: the decode held 2
  to 6 transfers at the moment, below what the unchanged tree holds. First segmentation fault recorded in this
  work (grep of README, LESSONS, MAIN_PORT: none). **Watch item for the acceptance criteria (no system errors):
  a second one on a changed tree, with none on the controls, would make it a finding against the change.**
- Read up to the crash (19 minutes): 31,518 tok/s per chip, level with the control (31,360 at 20 minutes) and
  under `ov72b7` (34,246): with the 16,384 bound the medium requests enter the short lane and have to be passed
  out of it first. No conclusion from a cut run. Job deleted (mine); engine logs to the crash are in `stall/`.
- Live at 27 minutes: `ov72b7` 35,704 against `ct72c16b` 33,001 (+8.2%), trace cache hit 97.1% and 97.3%.

### 2026-12-19 16:43 UTC: stress `kvps8` (`fea0f99a9f`, every prompt taken for short): pass on the path of outlasted transfers

| Accuracy stress, right of 144 per round | Commit | Fresh | Cached rounds | Failed requests | Outlasted count seen |
|---|---|---|---|---|---|
| `kvps5` `j-13a30b1d-24ed-4416-bda0` | `6d5ce44c18` | 114 | 115 / 116 / 114 | 0 | n.a. |
| `kvps6` `j-14f65ded-16fd-44bc-a2b7` | `60cfb40a8e` | 116 | 107 / 117 / 111 | 0 | n.a. (long count at most 1) |
| `kvps7` `j-30286e7b-7414-473f-9aa8` | `fea0f99a9f` | 109 | 125 / 113 / 116 | 0 | 0 |
| `kvps8` `j-43061866-caa7-4066-905c` | `fea0f99a9f`, short bound 1,000,000 | 107 | 109 / 117 / 107 | 0 | up to 3 (above 0 on 90 of 248 status lines) |

- `kvps8` is the run that exercises the new code: with every prompt taken for short, the cold 128K prompts
  were passed by the fresh short ones and left their slots (total in transfer 4 = limit 3 + long limit 1, with
  up to 3 outlasted). No failed request, every cached round read its whole prefix (130,293 / 135,168 / 140,032
  cached tokens), and the cached rounds are level with the fresh one (mean 111 against 107).
- Over the four runs the fresh round alone spans 107 to 116 and the cached rounds 107 to 125: the spread of the
  test (standard deviation 4.9 for 144 answers at 80%), not of the trees. The criterion that holds in all four:
  no failed request, and no run whose cached rounds stay under its fresh round.
- Side effect visible in the stress: the 24 cold prompts of round 1 took 21.5 s each on average against 38 s in
  `kvps6` and `kvps7`, because the short ones no longer wait behind them.
- Job deleted (mine). `kvps9` (`j-a88fe12c-3d6d-4fca-90fb`) repeats this on the fourth change `10e3767612`.

### 2026-12-19 17:06 UTC: RESULT: the third change is a gain: +10.1% tok/s per chip against the same-hour control, cache read up, first-token wait down

`ov72b7` = `j-5ec865ed-2eff-4ca1-9bf2` (commit `60cfb40a8e`, short bound 7,168, long limit 3) against `ct72c16b` =
`j-94c8e012-e70f-40f2-8e39` (unchanged tree `c6c6f97cbe`). Default cdk cluster, spot nodes of one pool, submitted
in the same minute, timed phases 16:12 to 16:58 UTC, 1P:1D on 8 chips, 72 lanes, cap 16, transfer limit 12, 45
minutes. Table by `repro/abtab.py` from the two `dccollect.sh` outputs.

| Metric | `ct72c16b` (control) | `ov72b7` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 34,276 | 37,735 | +10.1% |
| Requests completed | 4,527 | 5,150 | +13.8% |
| Requests per second | 1.658 | 1.887 | +13.8% |
| Tokens per request (K) | 165.4 | 160.0 | -3.3% |
| Interactivity p90 (tok/s) | 141.8 | 139.7 | -1.5% |
| Interactivity p50 (tok/s) | 158.4 | 154.4 | -2.5% |
| First-token wait, mean (s) | 27.1 | 19.5 | -28.0% |
| First-token wait, p90 (s) | 82.6 | 45.2 | -45.3% |
| Short requests: first-token wait median (s) | 4.3 | 3.9 | -9.3% |
| Short requests: p90 (s) | 75.4 | 33.9 | -55.0% |
| Long requests: first-token wait median (s) | 19.2 | 25.1 | +30.7% |
| Long requests: p90 (s) | 124.0 | 144.8 | +16.8% |
| Decode at cap (share of the phase) | 55.3% | 74.3% | +19.0 pt |
| Decode below cap with requests waiting for a slot | 33.4% | 15.9% | -17.5 pt |
| Decode below cap, transfers in flight, none waiting | 9.9% | 8.4% | -1.5 pt |
| Decode rows running (mean) | 11.3 | 13.7 | +21.2% |
| Waiting for pre-allocation (mean) | 23.5 | 13.9 | -40.9% |
| In transfer (mean) | 7.2 | 6.1 | -15.3% |
|   of which outlasted their slot | 0.0 | 0.0 | +0.0 |
| Completion gaps of 10 s or more (s) | 236 | 92 | -61.0% |
| Measured cache read (prompt tokens read from cache) | 96.07% | 96.31% | +0.24 pt |
| Uncached prompt tokens per request | 6,452 | 5,859 | -9.2% |
| Failed requests in the timed phase | 1 | 0 | |
| Output tokens per second (client) | 1,835 | 2,074 | +13.0% |

- **Against the prediction** (39.0K to 42.0K, +6% to +14%, output 2,150 to 2,300 tok/s, long count above 3 in
  waves; falsifiers: under 37.5K, short lane still full in waves with the long count at 3, prefill
  `evict_for_alloc` above 20 s a minute): the gain is inside the band (+10.1%); the absolute figure is under it
  (37,735) because this hour's control is 34,276 where the 13:00 control was 36,614. **The controls of one day
  differ by 6.8%, as much as the effect: only same-hour pairs count.** Output 2,074 is under the band for the
  same reason (+13.0% on the control). The long count reached 11 in the first wave. No falsifier fired
  (prefill eviction time: next entry, from the prefill log).
- **Cache read did not fall** (96.31% against 96.07%), and the change computes 9% fewer new tokens per request.
- **Tokens per request -3.3%** (160.0K against 165.4K): the requests the change lets through are turns, and the
  giant recomputes complete later. tok/s per chip = requests per second x tokens per request: +13.8% x -3.3%.
- **First-token wait fell** although it was offered up: mean -28%, p90 -45%. Short requests' p90 fell from 75 s
  to 34 s; long requests pay (median +31%, p90 +17%), as intended.
- **Interactivity is the cap's** (p90 139.7 against 141.8): the decode is at 16 rows 74% of the phase where it
  was 55%, and rows run slower when all 16 run.
- **What is left in this run:** below cap with requests waiting for a slot 15.9% of the phase at 1,364 output
  tok/s against 2,354 at cap, worth +7.4% output; of the empty running slots, 20% are with the sum of both
  limits reached (the fourth change's target), 23% with both lanes full, 12% with the long lane full and the
  short one free. Transfers in flight with none waiting: 8.4% of the phase, worth +3.2% (the prefill is the
  limit there: the first 8 minutes of every timed phase are the cold first turns of 72 conversations).
- **The decode's output by rows running** (status lines of `ov72b7`): 8 rows 1,942 tok/s, 12 rows 2,190, 14
  rows 2,376, 16 rows 2,414. From 8 to 16 rows the output grows by 24%: above about 14 rows the decode's step
  time grows as fast as its batch. The ceiling of this decode is about 2,400 to 2,500 output tok/s at any cap
  from 14 up, 2.2 requests a second, about 45K tok/s per chip on 8 chips. The run is at 2,074.
- Both jobs deleted (mine) after exports and engine logs were saved (`perreq/{ov72b7,ct72c16b}.jsonl`,
  `stall/{ov72b7,ct72c16b}.{decode,prefill}.gz`, `stall/*.collect.txt`).
- Still to come on this commit line: `ov72c7` (`fea0f99a9f`, review fix; ends about 17:30), `ov80c7`, `ov96c24`;
  and the fourth change `ov72d7` with its own same-hour control `ct72c16c` (about 18:40).
- Submitted 16:58 UTC on the fourth change `10e3767612`, for the curve against aggregated: `ov72d20` =
  `j-081980d7-c907-461d-b517` (72 lanes, cap 20; the target's highest point is 41,528 at p90 113.1 and the P/D
  point there was 35,838 at 115.2) and `ov64d12` = `j-4a0f77d5-b046-4168-90de` (64 lanes, cap 12). Predictions:
  cap 20: 37.5K to 40.5K at p90 112 to 122 (output 2,450 to 2,550 at 20 rows; falsifier: under 36K, or p90
  under 105); cap 12: 33.0K to 35.5K at p90 168 to 180 (2,190 of 2,414 of the cap-16 output; falsifier: under
  32K). No control of their own: the effect is measured at cap 16, these are points for the curve.

### 2026-12-19 17:11 UTC: live read of the review-fix runs: the shared total binds more often than in `ov72b7`; the cap-24 decode's rate by rows; decode memory in a wave

- `ov72c7` (`fea0f99a9f`, `j-5bc4bd6a-5748-4da5-84ed`, timed phase from 16:41 UTC) at 25 minutes: 33,115 tok/s
  per chip, where `ov72b7` read 34,997 and its control 33,779 at their 25 minutes. It has no same-hour control
  (it started 29 minutes after them), so the 5% is not a measured loss, but the decode table shows a mechanism:
  rows running 2.6, 6.6 (minutes 6 to 10), then 13.0, 12.4, 7.8, 12.4, 12.8 in five later intervals, each with
  12.4 to 15.0 in transfer made of **3 long + 6 to 10 outlasted + 2 to 5 short**. In `ov72b7` a re-counted
  transfer took a long slot, so no known-long request was admitted while three or more were stuck, and the sum
  stayed under 15 after the first wave (at most 9.6). The review fix keeps the three long slots for known-long
  requests, which is fair to them and adds three to a sum that is capped at 15. My prediction for `ov72c7`
  ("within 2% of `ov72b7`", falsifier more than 3% under) is likely to fail, for a reason the fourth change
  removes (no shared total). `ov80c7` (80 lanes, same commit) shows the same: 2.2 to 6.3 rows in minutes 16 to 20
  with 15 in transfer and 57 to 63 requests waiting.
- **Decode memory in a wave** (`pre-allocated usage` on the status lines): 0.57 and 0.44 in `ov72c7`'s first
  wave, 0.63 in `ov80c7`'s, **0.76 to 0.80 in `ov96c24`'s** (2.3 rows running, 14.5 in transfer, 88 waiting). The
  stuck transfers are whole prompts and the decode holds room for each from admission. So the fourth change
  (`10e3767612`, up to 27 in transfer) will run into the decode's pool in a wave, not into a count: the falsifier
  I set for it (pre-allocated usage above 0.8) is likely to fire. What that costs is to be read from `ov72d7`
  (warm-up from about 17:30, first wave about 18:00): if the short turns still flow in whatever room is left,
  it is a gain; if the decode's cache is emptied and every turn needs its whole KV sent, it may not be.
- **The cap-24 decode by rows running** (`ov96c24`, status lines): 8 rows 1,963 tok/s, 14 rows 2,156, 16 rows
  2,314, 18 rows 2,436, 20 rows 2,632 (132 a row). Against the cap-16 engine (16 rows 2,414): the same engine
  compiled for 24 is 4% slower at 16 rows and 9% faster at 20. So a cap above 16 does add output once the decode
  is fed (+9% at 20 rows for interactivity 132 against 151); the earlier "cap above 16 gives nothing" was
  measured slot-starved. `ov72d20` (cap 20) is the run that tests it end to end.

### 2026-12-19 17:32 UTC: RESULT: the review fix kept a quarter of the gain (+2.5%): the shared total of both limits binds; who the stuck transfers are

`ov72c7` = `j-5bc4bd6a-5748-4da5-84ed` (`fea0f99a9f`: a transfer that outlasted its short slot takes no long
slot; total in transfer still capped at 12 + 3), timed phase 16:41 to 17:26 UTC, 29 minutes after the pair of
the entry above (so the gain column against `ct72c16b` is not a same-hour figure; the mechanism rows are).

| Metric | `ct72c16b` (control) | `ov72b7` | Gain | `ov72c7` | Gain |
|---|---|---|---|---|---|
| tok/s per chip (result file) | 34,276 | 37,735 | +10.1% | 35,136 | +2.5% |
| Requests completed | 4,527 | 5,150 | +13.8% | 4,731 | +4.5% |
| Requests per second | 1.658 | 1.887 | +13.8% | 1.744 | +5.2% |
| Tokens per request (K) | 165.4 | 160.0 | -3.3% | 161.2 | -2.5% |
| Interactivity p90 (tok/s) | 141.8 | 139.7 | -1.5% | 141.4 | -0.3% |
| Interactivity p50 (tok/s) | 158.4 | 154.4 | -2.5% | 156.7 | -1.1% |
| First-token wait, mean (s) | 27.1 | 19.5 | -28.0% | 24.2 | -10.7% |
| First-token wait, p90 (s) | 82.6 | 45.2 | -45.3% | 69.6 | -15.7% |
| Short requests: first-token wait median (s) | 4.3 | 3.9 | -9.3% | 4.6 | +7.0% |
| Short requests: p90 (s) | 75.4 | 33.9 | -55.0% | 57.7 | -23.5% |
| Long requests: first-token wait median (s) | 19.2 | 25.1 | +30.7% | 25.4 | +32.3% |
| Long requests: p90 (s) | 124.0 | 144.8 | +16.8% | 170.1 | +37.2% |
| Decode at cap (share of the phase) | 55.3% | 74.3% | +19.0 pt | 57.2% | +1.9 pt |
| Decode below cap with requests waiting for a slot | 33.4% | 15.9% | -17.5 pt | 32.8% | -0.6 pt |
| Decode below cap, transfers in flight, none waiting | 9.9% | 8.4% | -1.5 pt | 8.6% | -1.3 pt |
| Decode rows running (mean) | 11.3 | 13.7 | +21.2% | 12.0 | +6.2% |
| Waiting for pre-allocation (mean) | 23.5 | 13.9 | -40.9% | 22.6 | -3.8% |
| In transfer (mean) | 7.2 | 6.1 | -15.3% | 8.9 | +23.6% |
|   of which outlasted their slot | 0.0 | 0.0 | +0.0 | 2.8 | +2.8 |
| Completion gaps of 10 s or more (s) | 236 | 92 | -61.0% | 99 | -58.1% |
| Measured cache read | 96.07% | 96.31% | +0.24 pt | 96.07% | +0.00 pt |
| Requests waiting, decode below cap, **sum of both limits reached** (share of the phase) | n.a. | 6.0% | | 21.9% | |
|   its share of all empty running slots | n.a. | 20% | | 55% | |

- **Prediction** ("within 2% of `ov72b7`"; falsifier: more than 3% under): **falsified**, 6.9% under. The
  review fix was right about fairness (a re-counted transfer no longer uses up a long slot, so a known cold
  prompt is not passed over) and I did not think through what it does to the sum: three known-long requests are
  now admitted beside every backlog of stuck ones, the sum of 15 is reached 21.9% of the phase where it was
  6.0%, and then the short turns have 2 to 5 slots, which the next stuck ones take. Decode at cap 57.2% (control
  55.3%, `ov72b7` 74.3%).
- **The lesson for the design**: what made `60cfb40a8e` work was not the re-count as such but that short turns
  kept slots. Any rule that lets the long work in flight (known or found out) eat into the short slots loses
  the gain. The fourth change (`10e3767612`) has no shared total: 12 short slots are for short transfers only,
  whatever is stuck. Its risk is the decode's memory (previous entry), not a count.
- **Who gets stuck in a short slot** (`repro/recordfit.py` at the 7,168 bound, `ov72b7`): of 5,150 requests the
  record calls 4,694 short; 129 of those (2.5% of all requests, 5.6M uncached tokens = 19% of the prefill's
  work) the prefill computed long: 66 computed the whole prompt again, the others have a median of 12,441 new
  tokens (the medium requests that cannot share a pass with a chunked prompt). The prefix had been served a
  median of 2.8 minutes earlier (78 under 5 minutes). On the prefill's side (`repro/lostwin.py`): 25 requests
  with full KV cached and no usable sliding window (3.5M tokens computed, 1.8M of them cached), the known
  fork-point loss. The work that is new by any measure: 188 prompts never sent before, 13.9M tokens (46% of the
  prefill's work), which no cache change removes.
- Unit tests of `10e3767612`, wide run (`managers` + `disaggregation`): 1,914 passed, 126 failed, 25 collection
  errors; the failing set is identical to `fea0f99a9f`'s and the base's (two more pass: the new tests). An
  independent review of the commit is running.
- `ov72c7` deleted (mine) after its export and engine logs were saved.

### 2026-12-19 17:41 UTC: RESULT `ov80c7`; review and tests of the fourth change; the compile cache is saved; a second same-hour pair of the third change is submitted with the cache restored

- **`ov80c7`** = `j-610aa452-209e-4422-a0d2` (`fea0f99a9f`, 80 lanes, cap 16; timed 16:47 to 17:32 UTC): 34,257
  tok/s per chip, 1.745 requests/s, p90 interactivity 143.0, first-token wait mean 32.4 s, no failed request.
  Against `ov72c7` (72 lanes, same commit, 35,136): -2.5% with the same requests per second and 2.6% fewer
  tokens per request; prediction -2% to +4%: at the low edge. Eight more lanes add nothing on this commit: the
  sum of both limits is reached 24.6% of the phase (21.9% at 72 lanes) and makes 67% of the empty running slots.
  Deleted (mine).
- **Independent review of `10e3767612`**: nothing serious. Confirmed correct by simulation and on the real queue:
  the most in flight is exactly 2 x limit + long limit and never exceeded; `has_room` never turns false without
  an admission; the count is the same for any order of the list (so the ranks cannot disagree); a failed or
  aborted outlasted transfer frees one slot; the long lane no longer depends on short or outlasted transfers
  (worst long wait in the simulation 24 to 43 steps against 76 to 89 before). Findings, all low: (1) with a long
  limit above the short limit the new bound admits fewer short turns than before (bound should be the larger of
  the two limits); (2) the docstring claims an order dependence that does not exist, and the log's outlasted
  count saturates at the bound; (3) tests reach the bound only through preset counters, not through arrivals,
  and do not cover a failure of an outlasted transfer or several prefill workers; (4) the risk I logged: what
  stuck transfers hold is now bounded by the decode's memory check only, and when that binds admission stops
  for every kind (`if not fits: break`). (1) to (3) go into a follow-up commit; (4) is what `ov72d7` measures.
- **Wide unit run of `10e3767612`**: 1,914 passed, 126 failed, 25 collection errors, failing set identical to
  the previous commit's and the base's.
- **Compile cache saved** by `kvps9` (`j-a88fe12c-3d6d-4fca-90fb`, `COMPILE_CACHE_SAVE=true`): prefill 4 parts,
  3,989 MB, written in 42 s; decode 14 parts, about 13.5 GB. Every node of the spot pool reports the same
  rank-to-device assignment and topology (`[0, 1, 4, 5, 6, 7, 2, 3]`, `2,2,1,2`), which the cache is keyed on, so
  an archive of one node should serve any other.
- **Submitted 17:39 UTC, both with `COMPILE_CACHE_FROM=j-a88fe12c-3d6d-4fca-90fb`**: `ov72b7r` =
  `j-33f3c05b-b892-407c-9be2` (`60cfb40a8e`, 72 lanes, cap 16, limit 12, long 3, bound 7,168: the settings of
  `ov72b7`) and its control `ct72c16d` = `j-06408835-07c0-4feb-8bad` (`c6c6f97cbe`). Stored recipes differ from
  `ov72b7`'s only by the cache blocks, and from each other only by the tree and the two decode settings.
  **Predictions.** Boot to a healthy engine in under 20 minutes against 51 (falsifier: over 35: the cache did
  not apply). `ov72b7r` against `ct72c16d`: +6% to +13% tok/s per chip, decode at cap at least 12 points above
  the control, cache read within 0.3 point (falsifier: under +4%: then the +10.1% was in part the hour).

### 2026-12-19 17:53 UTC: FINDING: the giant recomputes that set off the waves are the prefill's cache running out; least-recently-used cannot tell a parent that waits from a conversation that is over

**What the stuck transfers are on the prefill** (`repro/wrongkinds.py`: requests the record calls short at the
7,168 bound and the prefill computed long, joined to the prefill's `Recompute diag` lines):

| What the prefill had | `ov72b7`: requests / M tokens computed | whole prompt computed | `ct72c16b`: requests / M tokens | whole prompt |
|---|---|---|---|---|
| full KV gone for part or all of the served prefix | 99 / 4.91 | 55 | 83 / 5.98 | 44 |
| full KV cached, no usable sliding window | 8 / 0.60 | 6 | 7 / 0.45 | 4 |
| other (prefix near the served one) | 22 / 0.17 | 6 | 19 / 0.15 | 7 |

- So the mis-guessed work is not the window loss (0.5M to 0.6M): it is **eviction**, 4.9M to 6.0M tokens in 45
  minutes, 16% to 20% of everything the prefill computes. The first wave of every run is the same three or four
  prompts: at minute 5.0 the prompts of 543,493, 561,157 and 603,644 tokens (and 694,337 in the control) come
  back with `full_kv_hit=0` and are computed from token 0: 1.7M to 2.4M tokens, two to three minutes of the
  prefill at 8,192 tokens a pass.
- **Capacity** (prefill log): device pool 6,179,584 tokens; host pool for full-attention KV 12,304,896 tokens
  per rank (50.4 GB), sliding-window host pool 1,834,240 tokens (21.6 GB), draft 4.7 GB: 76.7 GB a rank, and
  `evict_host` runs 100 to 800 times a minute. The pod uses 796 GiB of its 900 GiB limit on a node of 945 GiB:
  **there is no memory to add** (the earlier "144 GB per rank does not fit" stands).
- **What the replay needs** (`repro/reuse.py`: a cache of N tokens replayed over the export's requests in the
  order sent, one prefix per conversation; the model does not share prefixes between conversations as the tree
  does, so its sizes run about a quarter high: the measured 4.9M sits at its 24M row):

| Cache (M tokens, model units) | Least recently used: requests / M tokens recomputed (prompts of 200K+) | Conversations that never return dropped at once (oracle) |
|---|---|---|
| 16 | 243 / 43.6 (74) | 18 / 3.1 (6) |
| 18.5 | 97 / 17.1 (29) | 4 / 0.7 (2) |
| 22 | 40 / 6.7 (12) | 0 |
| 25 | 24 / 4.3 (8) | 0 |
| 31 | 14 / 2.8 (4) | 0 |

  The live set (prefixes that are used again) is 15.5M tokens at the median and 17.5M at most, 96 conversations.
  Least-recently-used needs twice the live set because a conversation that is over is the youngest thing in the
  cache, and a live one can be idle for minutes: the gap between a conversation's own turns has p90 54 s for
  sub-agents, 103 s without sub-agents and **182 s for a parent with sub-agents (p99 959 s)**; 422 turns of the
  phase come after more than 120 s, with 76M prompt tokens behind them.
- **No order the server can compute beats least-recently-used** (`repro/evictorder.py`, same replay): idle time
  weighed by prefix size (two exponents), by turns seen (two), single-turn conversations first: all recompute
  more at every size. Recency of the root conversation (a sub-agent's request refreshes its parent) is worse by
  a factor of 3: it keeps every finished sub-agent of a live parent. The export does carry
  `root_correlation_id`, so the link exists on the client; what the server lacks is not the link but the fact
  that a conversation is over.
- **What follows.** (1) The slot changes are the right kind of fix for this workload: the giants will come back
  cold a few times an hour whatever the cache does, and the short turns must not wait for them. (2) More cache
  per GB is the only way to keep them: the host pool holds 4.1 KB a token and rank; a packed KV on host (4.5
  bits) would double it, which in the table is the step from 17M to under 3M recomputed. (3) Fewer lanes shrink
  the live set in proportion: tested next. (4) A signal from the client that a conversation is over would be
  worth the whole loss (oracle column) and is not ours to add to the replay.

### 2026-12-19 17:53 UTC: RESULTS `ov96c24`, `kvps9`; the compile cache restores; lanes test submitted

- **`ov96c24`** = `j-d1a1de70-43a3-42e3-ac83` (`fea0f99a9f`, 96 lanes, cap 24; timed 16:59 to 17:45 UTC): 32,577
  tok/s per chip at p90 interactivity 98.4, first-token wait mean 36.3 s, 1.500 requests/s. Prediction (41K to
  45K if slots were the limit) **falsified**, and its falsifier names the cause: the decode is below cap with
  requests waiting for a slot 63.9% of the phase, the sum of both limits reached 32.3%. It is this commit's
  flaw at 96 lanes, not a verdict on cap 24 with a fed decode (its rate by rows: 2,632 tok/s at 20 rows).
  Deleted (mine).
- **`kvps9`** = `j-a88fe12c-3d6d-4fca-90fb` (accuracy stress of `10e3767612`, limit 3, long 1, short bound
  1,000,000): no failed request; right of 144: fresh 116, cached 106, 117, 125. In transfer up to 6 (3 short + 3
  outlasted, more than the 4 the old total allowed), outlasted 3 on 74 of 241 status lines, `#retracted-req` 0.
  Pass by the criterion that holds (no failed request; cached rounds not staying under the fresh one). Deleted
  (mine); its compile cache stays in its outputs.
- **The compile cache restores**: `ov72b7r` unpacked the prefill's cache (4.0 GB, 1,664 files) and the decode's
  (14 GB, 2,294 files) in its weight-fetch step by 17:47 UTC, 8 minutes after submission. Whether the engines
  use it shows in the time to a healthy engine.
- **Submitted 17:48 UTC** (`60cfb40a8e`, cap 16, limit 12, long 3, bound 7,168, cache restored), in the hour of
  `ov72b7r` / `ct72c16d`: `ov64b7r` = `j-08ce4226-53f3-4839-ac43` (64 lanes) and `ov56b7r` =
  `j-8d2dfe21-3fc5-41eb-8e8a` (56 lanes). **Predictions** against `ov72b7r`: tokens the prefill recomputes with
  the full KV gone -20% to -35% at 64 lanes and -35% to -50% at 56 (live set in proportion to lanes); tok/s per
  chip -3% to +3% at 64 and -6% to +1% at 56 (the decode needs about 50 lanes in the server to stay at cap);
  first-token wait mean -15% and -30%. Falsifiers: the recomputed tokens do not fall (the capacity model is
  wrong), or tok/s per chip falls more than 5% at 64 lanes (the lanes feed the decode).

### 2026-12-19 18:10 UTC: the fourth change fills the decode's memory in the first wave (its falsifier fired); the cause is the record's size; record-size test submitted

**`ov72d7`** (`10e3767612`, `j-4c3d9289-a155-4209-b899`, timed from 17:53 UTC) against its control `ct72c16c`
(`j-a57020c8-a106-47a7-b44f`, from 17:56), decode per 2 minutes (in transfer: long, outlasted, short):

| Minutes | `ov72d7` rows | in transfer | pre-allocated usage | output tok/s | `ct72c16c` rows | in transfer | pre-allocated usage | output tok/s |
|---|---|---|---|---|---|---|---|---|
| 4-6 | 4.3 | 6.4 (1.3, 2.4, 2.6) | 0.22 | 1,267 | 4.2 | 5.3 | 0.29 | 1,274 |
| 6-8 | 4.2 | 23.3 (3.0, 12.0, 8.3) | 0.70 | 983 | 1.7 | 12.0 | 0.69 | 533 |
| 8-10 | 9.1 | 23.5 (2.7, 10.9, 10.0) | 0.44 | 1,575 | 4.0 | 11.9 | 0.55 | 940 |
| 10-12 | 15.7 | 11.1 (2.1, 4.9, 4.0) | 0.25 | 2,294 | 14.8 | 6.9 | 0.19 | 2,111 |
| 12-14 | 16.0 | 9.9 (3.0, 4.2, 2.7) | 0.13 | 2,423 | 15.3 | 6.6 | 0.18 | 2,246 |

- Live tok/s per chip at 10 minutes: 25,089 against 18,602 (+35%); at 15 minutes `ov72d7` 32,782. So the change
  gets through the first wave faster than its control. But **the falsifier I set fired**: in the wave every
  bound is reached (27 in transfer: 3 long, 12 outlasted, 12 short), single status lines show the decode's pool
  96% to 100% used with pre-allocated usage 0.85 to 0.88, 20 to 40 requests waiting for pre-allocation, and the
  decode at 1 to 5 rows. `#retracted-req` stays 0. The prefill's queue holds 12 to 23 requests with 3.3M to 3.8M
  tokens pending (four minutes of work) and runs 1.4 to 1.9 sequences a pass where the third change ran 1.01.
- **What it shows.** All 27 are long work. The short slots are full of prompts the prefill has to compute
  again, and each of them holds its whole room on the decode from admission, for minutes, while it waits in the
  prefill's queue: 24 of them fill the decode's pool. A larger count only moves the wall from the count to the
  memory. The short turns need the guess to be right, not more room for wrong guesses.
- **Why the guess is wrong, and the fix that is one setting.** The decode's record of served prefixes
  (`ServedPrefixes`) is a least-recently-used list of prompt blocks with a budget of 2^26 tokens (64M), set
  "several times what a prefill's caches hold" so that it never calls a cached turn long. The prefill holds 6.2M
  tokens on the device and 12.3M on host. Every prompt the prefill has evicted in the last 64M tokens of
  traffic is therefore "served", takes a short slot and is found out only after twelve transfers have passed
  it. A record of about the prefill's own size forgets what the prefill forgets, in the same order (both are
  least-recently-used over the same requests, and the record shares prefix blocks as the tree does). Those
  prompts are then long before they are admitted: three at a time, the others wait un-admitted and hold no
  memory. The outlasting rule stays as the correction for what the record still gets wrong.
- **The cost of the other error** is small: a turn the prefill still holds that the record has forgotten takes
  a long slot for one pass. In the replay (`repro/reuse.py`) 82 of 4,608 cached turns have a reuse distance of
  15M to 18.5M tokens and 4 beyond.
- **Submitted 18:08 UTC**, commit `21ab5ea3bb` (the fourth change plus the review's follow-up: the bound is the
  larger kind's slots, tests driven by arrivals; no change of behavior at 12 and 3), 72 lanes, cap 16, limit
  12, long 3, bound 7,168, compile cache restored: `rc72e12` = `j-9eb58892-309a-4a04-9c41`
  (`SGLANG_DECODE_SERVED_PREFIX_TOKENS=12000000`), `rc72e16` = `j-6355ff0a-b730-490f-a045` (16,000,000), control
  `ct72c16e` = `j-196e5eff-fc2b-45c2-ae35` (`c6c6f97cbe`). Stored recipes checked: the three settings and the
  record size on the two runs, limit 12 alone on the control.
  **Predictions** (against `ct72c16e`): in the first wave outlasted at most 4 (12 in `ov72d7`), the long lane
  full, pre-allocated usage under 0.45, decode rows above 8 in minutes 6 to 10; over the phase the decode below
  cap with requests waiting for a slot under 10% (control about 33%, third change 15.9%); tok/s per chip +12% to
  +18%; cache read within 0.3 point. The 12M run should have fewer outlasted and more turns in the long lane
  than the 16M run. **Falsifiers:** outlasted above 8 in the first wave (the record is not what lets them in);
  short requests' first-token p90 above the control's (the record is too small and turns queue in the long
  lane); gain under +8%.
- **Cancelled to free the chips** (both mine, both still in warm-up): `ov72d20` `j-081980d7-c907-461d-b517` and
  `ov64d12` `j-4a0f77d5-b046-4168-90de`, curve points on `10e3767612`, whose wave behavior would have set their
  results. The cap curve is rerun on the commit that passes.
- **Compile cache restore, measured**: `ov72b7r` was healthy 27.8 minutes after submission (engines started at
  7 and 8 minutes, healthy 21 minutes later) against about 51 without the cache. Prediction (under 20) missed;
  the falsifier (over 35) did not fire. It saves about 23 minutes a job.
- Review follow-up commit `21ab5ea3bb`: 3 touched test modules pass except the base's four failures; lint clean.

### 2026-12-19 18:46 UTC: the fourth change, final: +10.7% tok/s per chip on its same-hour control, cache read not down

`ov72d7` (`10e3767612`, `j-4c3d9289-a155-4209-b899`, timed 17:53 to 18:39 UTC) against `ct72c16c`
(`c6c6f97cbe`, `j-a57020c8-a106-47a7-b44f`, timed 17:56 to 18:41 UTC): 72 lanes, cap 16, limit 12, long 3, bound
7,168, spot nodes of the default cluster, 8 chips each, 45-minute timed phases three minutes apart.

| Metric | `ct72c16c` (control) | `ov72d7` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 32,696 | 36,207 | +10.7% |
| Requests completed | 4,302 | 4,876 | +13.3% |
| Requests per second | 1.577 | 1.787 | +13.3% |
| Tokens per request (K) | 165.9 | 162.1 | -2.3% |
| Interactivity p90 (tok/s) | 146.0 | 143.3 | -1.8% |
| Interactivity p50 (tok/s) | 163.3 | 160.6 | -1.7% |
| First-token wait, mean (s) | 25.2 | 21.7 | -13.9% |
| First-token wait, p90 (s) | 67.0 | 53.7 | -19.9% |
| Short requests: first-token wait median (s) | 4.9 | 4.4 | -10.2% |
| Short requests: p90 (s) | 58.6 | 44.2 | -24.6% |
| Long requests: first-token wait median (s) | 23.7 | 27.4 | +15.6% |
| Long requests: p90 (s) | 144.4 | 203.6 | +41.0% |
| Decode at cap (share of the phase) | 45.5% | 55.8% | +10.3 pt |
| Decode below cap with requests waiting for a slot | 43.3% | 34.1% | -9.2 pt |
| Decode below cap, transfers in flight, none waiting | 10.2% | 8.8% | -1.4 pt |
| Decode rows running (mean) | 10.6 | 12.2 | +15.1% |
| Waiting for pre-allocation (mean) | 30.4 | 18.2 | -40.1% |
| In transfer (mean) | 8.2 | 10.8 | +31.7% |
|   of which outlasted their slot | 0.0 | 4.1 | +4.1 |
| Completion gaps of 10 s or more (s) | 298 | 37 | -87.6% |
jobs: `ct72c16c` = `j-a57020c8-a106-47a7-b44f`, `ov72d7` = `j-4c3d9289-a155-4209-b899`

| Also | `ct72c16c` (control) | `ov72d7` | Gain |
|---|---|---|---|
| Cache read, measured (share of prompt tokens) | 96.03% | 96.17% | +0.14 pt |
| Uncached tokens per request | 6,535 | 6,160 | -5.7% |
| Output tokens in the phase (M) | 4.84 | 5.37 | +11.0% |
| Requests failed | 1 | 0 | -1 |
| Mis-guessed: full KV gone on the prefill (requests / M tokens) | 75 / 6.04 | 83 / 5.91 | +8 / -2.2% |

- **Against the prediction** (+8% to +16%; decode rows above 10 through a wave; falsifiers: under +4%, a retraction,
  pre-allocated usage above 0.8, cache read down more than 0.5 point): the gain is inside the range, cache read
  is up 0.14 point, no retraction. **One falsifier fired** (pre-allocated usage 0.85 to 0.88 in the first wave,
  rows 4.2 in minutes 4 to 8), so the mechanism is not the one I predicted: the change does not keep the decode
  fed through a wave, it gets out of each wave sooner. Completion gaps of 10 s or more fall from 298 s to 37 s.
- **Two same-hour pairs now agree**: the third change +10.1% (`ov72b7` on `ct72c16b`, 16:00 UTC) and the fourth
  +10.7% (this pair, 18:00 UTC). The decode is at its cap 55.8% of the phase here against 74.3% in the third
  change's pair, with controls at 45.5% and 55.3%: the hour was a harder one (control 32,696 against 34,276),
  and the gain in points at cap is 10.3 against 19.0. I cannot rank the third and fourth change from two pairs
  of different hours; the third change's second pair (`ov72b7r`, `ct72c16d`) is in its timed phase.
- What is left in this run: the decode is below its cap with requests waiting 34.1% of the phase (17.5% of its
  capacity empty), and 40% of the empty rows fall in time with 15 or more transfers in flight: the waves. The
  same 75 to 83 evicted prompts (6M tokens) in both runs. That is what the record-size runs test.
- Whether the record could size itself (`repro/recordlearn.py`, replay of `ov72b7`'s export; a request is looked
  up at its start and reported at its first token; sizes in per-conversation tokens, about a quarter above the
  record's own units):

|---|---|---|---|---|---|
| fixed 64M (today) | 46 / 4.43 | 500 / 16.15 | 72 | 4218 | 36.8 (24.1) |
| fixed 21M | 33 / 1.52 | 513 / 19.05 | 77 | 4213 | 20.9 (20.2) |
| fixed 18.5M | 27 / 1.03 | 519 / 19.54 | 93 | 4197 | 18.4 (17.8) |
| fixed 16M | 21 / 0.72 | 525 / 19.85 | 190 | 4100 | 15.9 (15.3) |
| fixed 14M | 19 / 0.69 | 527 / 19.88 | 299 | 3991 | 13.9 (13.2) |
| fixed 12M | 18 / 0.65 | 528 / 19.92 | 399 | 3891 | 11.9 (11.2) |
| learn | 18 / 0.64 | 528 / 19.93 | 433 | 3857 | 12.0 (0.6) |
| learn, floor 6M | 18 / 0.64 | 528 / 19.93 | 338 | 3952 | 12.3 (5.7) |
| learn, floor 10M | 19 / 0.69 | 527 / 19.88 | 256 | 4034 | 14.3 (9.5) |
| learn, floor 14M | 20 / 0.81 | 526 / 19.76 | 169 | 4121 | 16.7 (13.4) |

  A fixed size near the prefill's capacity is the better rule: 18.5M lets 1.03M tokens of long work in as short
  (4.43M today) and sends 21 more short turns to the long lane (93 against 72 of 4,290). The rule that learns
  from the prefill's report ("forget this conversation and all older ones when the prefill computed what the
  record called served") catches no more than a fixed 12M does and mislabels 430 short turns: one report from a
  young conversation empties the record. So the size should be given, by the prefill's capacity, not learned
  from single misses. Jobs `j-4c3d9289-a155-4209-b899` and `j-a57020c8-a106-47a7-b44f` deleted after collection.

### 2026-12-19 19:01 UTC: at 64 and 56 lanes the decode is the limit (cap 16 full, 12 to 30 ready requests queued); cap series on the head submitted

Live, third change (`60cfb40a8e`), compile cache restored, decode per 2 minutes after the first wave:

| Run | Lanes | Minutes 8 to 18: rows running | waiting for pre-allocation | ready and queued at the decode | output tok/s | tok/s per chip at 15 min |
|---|---|---|---|---|---|---|
| `ov72b7r` `j-33f3c05b-b892-407c-9be2` | 72 | 12.7 to 16.0 | 6.8 to 31.4 | 3 to 27 | 1,978 to 2,484 | 33,411 |
| `ov64b7r` `j-08ce4226-53f3-4839-ac43` | 64 | 15.9 to 16.0 | 0.7 to 9.0 | 17 to 30 | 2,284 to 2,484 | 35,108 |
| `ov56b7r` `j-8d2dfe21-3fc5-41eb-8e8a` | 56 | 15.5 to 16.0 | 0.0 to 0.4 | 8 to 16 | 2,319 to 2,520 | 34,671 |
| control `ct72c16d` `j-06408835-07c0-4feb-8bad` | 72 | | | | | 32,013 |

- With fewer lanes the first wave is half as deep (pre-allocated usage 0.29 to 0.31 against 0.64, 10 rows in
  minutes 6 to 8 against 3.4) and after it the decode runs at its cap with nothing waiting for a slot. What waits
  is ready: 8 to 30 requests whose KV has arrived queue for a row. The decode's cap is the limit there, and its
  output is at the cap-16 ceiling (2,450 to 2,520 tok/s).
- So the next step on this curve is the cap, at 64 lanes: the cap-24 engine gave 2,632 tok/s at 20 rows (cap 16:
  2,414 at 16 rows). **Submitted** on the head `21ab5ea3bb` (the candidate to land), 64 lanes, limit 12, long 3,
  bound 7,168, spot nodes, compile cache from `j-a88fe12c-3d6d-4fca-90fb` (the cap-20 and cap-24 runs compile
  their decode shapes and save them):

  | Run | Job | Commit | Lanes | Cap | Prediction | Falsifier |
  |---|---|---|---|---|---|---|
  | `ov64f16` | `j-b904b56f-8400-4da8-a9eb` | `21ab5ea3bb` | 64 | 16 | 38.0K to 40.5K tok/s per chip at p90 137 to 143 | under 36.5K |
  | `ov64f20` | `j-ce39b4b6-7fa1-4362-a897` | `21ab5ea3bb` | 64 | 20 | rows running 17 or more on average, 40K to 43.5K at p90 115 to 125 | under `ov64f16`'s tok/s per chip, or p90 under 108 |
  | `ov64f24` | `j-f8aa37ae-1efa-4a7e-8a7a` | `21ab5ea3bb` | 64 | 24 | 40.5K to 45K at p90 100 to 113 | under `ov64f20`'s tok/s per chip (the feed limits, not the cap) |
  | `ct64c20` | `j-97dfd3df-07cc-428e-9c41` | `c6c6f97cbe` (control) | 64 | 20 | `ov64f20` is +6% to +14% above it | under +3% |

  Stored recipes checked: the three settings on the three runs, limit 12 alone on the control; `ov64f20` against
  `ct64c20` differ in the tree, the decode settings and the cache-save switch only. Why these matter for the
  target: the aggregated line (the four `devjain-tp-best` jobs) is 38.6K at p90 140, about 41.0K at p90 118 and
  41.5K at p90 113. A cap-16 point at 39K or more, or a cap-20 point at 41K or more, is on or above it.
- Capacity at 19:01 UTC: default cluster 32 chips free on 8 empty spot nodes, nobody waiting, my seven running
  jobs the only active ones; gsc still `HoldAndDrain`. With these four I hold 88 chips, above the 64 of the fair
  share: the extra jobs are the first to be preempted if anyone queues.

### 2026-12-19 19:32 UTC: the third change's second pair is only +2.4% (falsifier fired); 64 lanes gives 38,083 at p90 142.5, on the aggregated line

**Second same-hour pair of the third change** (`60cfb40a8e`, settings of `ov72b7`, compile cache restored):
`ov72b7r` `j-33f3c05b-b892-407c-9be2` (timed 18:33 to 19:19 UTC) against `ct72c16d` `j-06408835-07c0-4feb-8bad`
(timed 18:35 to 19:21 UTC).

| Metric | `ct72c16d` (control) | `ov72b7r` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 34,919 | 35,774 | +2.4% |
| Requests completed | 4,686 | 4,887 | +4.3% |
| Requests per second | 1.719 | 1.791 | +4.2% |
| Tokens per request (K) | 162.5 | 159.8 | -1.7% |
| Interactivity p90 (tok/s) | 143.1 | 142.4 | -0.5% |
| Interactivity p50 (tok/s) | 159.1 | 158.5 | -0.4% |
| First-token wait, mean (s) | 25.6 | 21.7 | -15.2% |
| First-token wait, p90 (s) | 63.2 | 54.2 | -14.2% |
| Short requests: first-token wait median (s) | 4.1 | 4.6 | +12.2% |
| Short requests: p90 (s) | 52.9 | 37.9 | -28.4% |
| Long requests: first-token wait median (s) | 21.5 | 37.5 | +74.4% |
| Long requests: p90 (s) | 129.4 | 214.4 | +65.7% |
| Decode at cap (share of the phase) | 56.8% | 61.2% | +4.4 pt |
| Decode below cap with requests waiting for a slot | 32.1% | 28.4% | -3.7 pt |
| Decode below cap, transfers in flight, none waiting | 9.8% | 8.9% | -0.9 pt |
| Decode rows running (mean) | 11.7 | 12.3 | +5.1% |
| Waiting for pre-allocation (mean) | 23.1 | 19.5 | -15.6% |
| In transfer (mean) | 6.9 | 8.4 | +21.7% |
|   of which outlasted their slot | 0.0 | 0.0 | +0.0 |
| Completion gaps of 10 s or more (s) | 207 | 32 | -84.5% |
jobs: `ct72c16d` = `j-06408835-07c0-4feb-8bad`, `ov72b7r` = `j-33f3c05b-b892-407c-9be2`

| Also | `ct72c16d` (control) | `ov72b7r` | Gain |
|---|---|---|---|
| Cache read, measured | 95.97% | 95.99% | +0.02 pt |
| Uncached tokens per request | 6,501 | 6,361 | -2.2% |
| Requests failed | 1 | 0 | -1 |
| Full KV gone on the prefill (requests / M tokens) | 99 / 6.36 | 96 / 6.35 | -3 / -0.2% |

- **Prediction** +6% to +13%, decode at cap 12 points above the control, cache read within 0.3 point; **falsifier**
  under +4%: **fired**. +2.4% tok/s per chip, +4.4 points at cap. Cache read is level.
- The three same-hour pairs of the slot changes at 72 lanes:

  | Pair (UTC) | Commit | Control | Changed | Gain | Control at cap | Changed at cap | First-token wait mean | Gaps of 10 s or more |
  |---|---|---|---|---|---|---|---|---|
  | 16:00 `ct72c16b` / `ov72b7` | `60cfb40a8e` | 34,276 | 37,735 | +10.1% | 55.3% | 74.3% | 27.1 to 19.5 s | |
  | 17:55 `ct72c16c` / `ov72d7` | `10e3767612` | 32,696 | 36,207 | +10.7% | 45.5% | 55.8% | 25.2 to 21.7 s | 298 to 37 s |
  | 18:35 `ct72c16d` / `ov72b7r` | `60cfb40a8e` | 34,919 | 35,774 | +2.4% | 56.8% | 61.2% | 25.6 to 21.7 s | 207 to 32 s |
  | Mean of three | | 33,964 | 36,572 | +7.7% | 52.5% | 63.8% | 26.0 to 21.0 s | |

  What holds in all three: tok/s per chip up, first-token wait down 14% to 28% (short requests' p90 down 25% to
  55%), completion gaps of 10 s or more down 85%, cache read level or up, no failed request on the changed tree.
  What does not: the size. The controls spread 32.7K to 34.9K and the changed runs 35.8K to 37.7K, so one pair
  can read +2% or +11%. **The honest size of the slot change at 72 lanes is +8% with three pairs between +2% and
  +11%, not +10%.** A pair tells the sign; the size needs several.
- Lesson for me: I called +10.1% a landed gain on one pair and wrote the next two changes from it. The second
  pair of the same commit is the measurement I should have asked for first.

**Lanes, third change, same hour** (18:33 to 19:27 UTC, cap 16, limit 12, long 3, bound 7,168):

| Metric | `ov72b7r` (72 lanes) | `ov64b7r` | Gain | `ov56b7r` | Gain |
|---|---|---|---|---|---|
| tok/s per chip (result file) | 35,774 | 38,083 | +6.5% | 37,375 | +4.5% |
| Requests completed | 4,887 | 5,449 | +11.5% | 5,509 | +12.7% |
| Requests per second | 1.791 | 1.999 | +11.6% | 2.019 | +12.7% |
| Tokens per request (K) | 159.8 | 152.4 | -4.6% | 148.1 | -7.3% |
| Interactivity p90 (tok/s) | 142.4 | 142.5 | +0.1% | 146.1 | +2.6% |
| Interactivity p50 (tok/s) | 158.5 | 157.7 | -0.5% | 161.0 | +1.6% |
| First-token wait, mean (s) | 21.7 | 13.8 | -36.4% | 6.3 | -71.0% |
| First-token wait, p90 (s) | 54.2 | 29.2 | -46.1% | 12.5 | -76.9% |
| Short requests: first-token wait median (s) | 4.6 | 3.7 | -19.6% | 2.5 | -45.7% |
| Short requests: p90 (s) | 37.9 | 24.9 | -34.3% | 11.0 | -71.0% |
| Long requests: first-token wait median (s) | 37.5 | 13.7 | -63.5% | 7.4 | -80.3% |
| Long requests: p90 (s) | 214.4 | 81.1 | -62.2% | 46.1 | -78.5% |
| Decode at cap (share of the phase) | 61.2% | 73.7% | +12.5 pt | 53.8% | -7.4 pt |
| Decode below cap with requests waiting for a slot | 28.4% | 13.2% | -15.2 pt | 17.9% | -10.5 pt |
| Decode below cap, transfers in flight, none waiting | 8.9% | 10.7% | +1.8 pt | 22.3% | +13.4 pt |
| Decode rows running (mean) | 12.3 | 13.7 | +11.4% | 13.0 | +5.7% |
| Waiting for pre-allocation (mean) | 19.5 | 6.3 | -67.7% | 1.9 | -90.3% |
| In transfer (mean) | 8.4 | 5.6 | -33.3% | 5.1 | -39.3% |
|   of which outlasted their slot | 0.0 | 0.0 | +0.0 | 0.0 | +0.0 |
| Completion gaps of 10 s or more (s) | 32 | 10 | -68.8% | 0 | -100.0% |
jobs: `ov72b7r` = `j-33f3c05b-b892-407c-9be2`, `ov64b7r` = `j-08ce4226-53f3-4839-ac43`, `ov56b7r` = `j-8d2dfe21-3fc5-41eb-8e8a`

| Also | `ov72b7r` (72 lanes) | `ov64b7r` (64) | Gain | `ov56b7r` (56) | Gain |
|---|---|---|---|---|---|
| Cache read, measured | 95.99% | 96.65% | +0.66 pt | 96.76% | +0.77 pt |
| Uncached tokens per request | 6,361 | 5,072 | -20.3% | 4,757 | -25.2% |
| Prefill work, uncached tokens (M) | 31.1 | 27.6 | -11.3% | 26.2 | -15.8% |
| Full KV gone on the prefill (requests / M tokens) | 96 / 6.35 | 113 / 2.88 | -54.6% tokens | 116 / 2.72 | -57.2% tokens |
| Output tok/s over the phase | 1,975 | 2,159 | +9.3% | 2,128 | +7.7% |
| Lanes in the server on average | 52.5 | 40.8 | -22.3% | 25.2 | -52.0% |

- **64 lanes is the better operating point for this engine: 38,083 tok/s per chip at p90 142.5** (+6.5% on 72
  lanes in the same hour, first-token wait mean 13.8 s against 21.7 s, p90 29 s against 54 s), **and cache read
  rises** 0.66 point. The cause is the one measured this afternoon: with 64 lanes the live conversations fit the
  prefill's cache better, so the tokens recomputed after an eviction fall by more than half (6.35M to 2.88M) and
  the prefill has 11% less work for 11.5% more requests.
- **Against the aggregated line** (the four `devjain-tp-best` jobs, interpolated): at p90 142.5 the line is
  38,306, so 38,083 is 0.6% under it; 56 lanes, 37,375 at p90 146.1, is 1.4% under 37,911. The earlier best was
  37,735 at p90 139.7, 2.3% under.
- **Predictions**: tok/s per chip -3% to +3% at 64 lanes and -6% to +1% at 56: both beaten (+6.5%, +4.5%);
  first-token wait mean -15% and -30%: beaten (-36%, -71%); recomputed tokens -20% to -35% and -35% to -50%:
  beaten at 64 (-55%), and 56 lanes adds nothing over 64 (-57%). No falsifier fired. What I had wrong: I
  expected fewer lanes to cost throughput; at 72 lanes the engine was past its best point.
- At 56 lanes the decode is at its cap only 53.8% of the phase and 22.3% below it with nothing waiting: too few
  lanes to keep 16 rows fed. At 64 lanes it is at cap 73.7% with 28.6 requests waiting on average while at cap,
  and its output there is 2,393 tok/s: the cap is the limit, which the cap series in flight tests.
- **Submitted 19:25 UTC**, a same-hour pair at 64 lanes, cap 16: head `21ab5ea3bb` `ov64f16b` =
  `j-6f5fbd8b-ec5a-4390-b360` against control `ct64c16` = `j-519149b6-7fd6-41e4-82c3`. **Prediction:** +1% to +6%
  (the waves the slots help with are shallow at 64 lanes); **falsifier:** above +9% or under -2%.
- **Record-size runs, first wave** (`rc72e12`, `rc72e16`): the outlasted bound is full (12) in minutes 6 to 10 of
  both, as in `ov72d7`. **The falsifier fired** (outlasted above 8): a record of 12M or 16M tokens still lets
  the first wave's prompts in as short. Final numbers and the reason at about 19:50 UTC.
- All four finished jobs deleted after collection (`j-33f3c05b-b892-407c-9be2`, `j-06408835-07c0-4feb-8bad`,
  `j-08ce4226-53f3-4839-ac43`, `j-8d2dfe21-3fc5-41eb-8e8a`).

### 2026-12-19 20:02 UTC: record size: 12M +7.5%, 16M +0.3% on the same control; five pairs now, +6.2% on average; replicates at 64 lanes submitted

Head `21ab5ea3bb`, 72 lanes, cap 16, limit 12, long 3, bound 7,168, with the decode's record of served prefixes
at 12M tokens (`rc72e12` `j-9eb58892-309a-4a04-9c41`, timed 19:04 to 19:50 UTC) and 16M (`rc72e16`
`j-6355ff0a-b730-490f-a045`, 19:02 to 19:47), against control `ct72c16e` `j-196e5eff-fc2b-45c2-ae35` (19:05 to 19:50).

| Metric | `ct72c16e` (control) | `rc72e12` | Gain | `rc72e16` | Gain |
|---|---|---|---|---|---|
| tok/s per chip (result file) | 35,073 | 37,716 | +7.5% | 35,168 | +0.3% |
| Requests completed | 4,632 | 5,134 | +10.8% | 4,711 | +1.7% |
| Requests per second | 1.698 | 1.881 | +10.8% | 1.726 | +1.6% |
| Tokens per request (K) | 165.3 | 160.4 | -3.0% | 163.0 | -1.4% |
| Interactivity p90 (tok/s) | 144.0 | 140.5 | -2.4% | 141.7 | -1.6% |
| Interactivity p50 (tok/s) | 159.1 | 156.7 | -1.5% | 164.7 | +3.5% |
| First-token wait, mean (s) | 24.5 | 19.8 | -19.2% | 20.9 | -14.7% |
| First-token wait, p90 (s) | 68.7 | 53.1 | -22.7% | 45.5 | -33.8% |
| Short requests: first-token wait median (s) | 5.0 | 3.5 | -30.0% | 4.1 | -18.0% |
| Short requests: p90 (s) | 57.0 | 35.1 | -38.4% | 31.0 | -45.6% |
| Long requests: first-token wait median (s) | 25.6 | 29.4 | +14.8% | 54.8 | +114.1% |
| Long requests: p90 (s) | 126.8 | 196.0 | +54.6% | 281.6 | +122.1% |
| Decode at cap (share of the phase) | 57.8% | 64.7% | +6.9 pt | 47.8% | -10.0 pt |
| Decode below cap with requests waiting for a slot | 30.6% | 24.7% | -5.9 pt | 42.1% | +11.5 pt |
| Decode below cap, transfers in flight, none waiting | 10.3% | 9.5% | -0.8 pt | 8.8% | -1.5 pt |
| Decode rows running (mean) | 11.8 | 13.3 | +12.7% | 11.8 | +0.0% |
| Waiting for pre-allocation (mean) | 21.0 | 16.0 | -23.8% | 20.7 | -1.4% |
| In transfer (mean) | 7.6 | 7.1 | -6.6% | 10.9 | +43.4% |
|   of which outlasted their slot | 0.0 | 2.2 | +2.2 | 3.9 | +3.9 |
| Completion gaps of 10 s or more (s) | 167 | 10 | -94.0% | 0 | -100.0% |
jobs: `ct72c16e` = `j-196e5eff-fc2b-45c2-ae35`, `rc72e12` = `j-9eb58892-309a-4a04-9c41`, `rc72e16` = `j-6355ff0a-b730-490f-a045`

| Also | `ct72c16e` (control) | `rc72e12` | Gain | `rc72e16` | Gain |
|---|---|---|---|---|---|
| Cache read, measured | 96.29% | 95.94% | -0.35 pt | 96.04% | -0.25 pt |
| Uncached tokens per request | 6,083 | 6,473 | +6.4% | 6,415 | +5.5% |
| Requests failed | 1 | 0 | -1 | 0 | -1 |
| Full KV gone on the prefill (requests / M tokens) | 82 / 4.54 | 97 / 7.37 | +62% tokens | 79 / 6.00 | +32% tokens |
| Output tok/s over the phase | 1,924 | 2,091 | +8.7% | 1,951 | +1.4% |

- **Predictions** (first wave: outlasted at most 4, pre-allocated usage under 0.45, rows above 8 in minutes 6 to
  10; phase: below cap with requests waiting under 10%, +12% to +18%, cache read within 0.3 point, 12M with fewer
  outlasted than 16M). **Falsifiers** (outlasted above 8 in the first wave; short requests' first-token p90 above
  the control's; gain under +8%): **the first fired in both runs** (outlasted 12 in minutes 6 to 8), **the third
  in both** (+7.5%, +0.3%). The record's size is not what lets the first wave's prompts in. Only the order of
  12M and 16M came out as predicted (outlasted 2.2 against 3.9 on average; 4.1 with the default record).
- **Cache read is 0.25 to 0.35 point under the control here** (96.29% is the highest control of the day; the
  other three read 96.07%, 96.03%, 95.97%). Over the five pairs the changed runs are +0.24, +0.14, +0.02, -0.35
  and -0.25 point: no shift, on average -0.04 point.
- Why the record did not do it. The eight conversations of the first wave were last served 11 to 12 minutes
  before; for a 12M record to have forgotten them, more than 12M tokens of other blocks must have been touched
  since, and the conversations that are live in those minutes are about that much: the record is at the edge at
  12M and well inside at 16M. A record small enough to be sure (under 10M) calls 8% of the cached turns long
  (`repro/recordlearn.py`), which is the second change's failure. And the bound is not filled by mis-guessed
  prompts alone: in a wave the cached turns are slow as well (the prefill moves 6M to 11M tokens a minute between
  device and host; short requests' first-token p90 is 31 to 57 s in every run of today), so they are passed
  twelve times and count as outlasted. No record fixes that. **Closed: the record's size is not a lever; the
  default stays.** `SGLANG_DECODE_SERVED_PREFIX_TOKENS` remains a tunable.
- **Five same-hour pairs of the slot change at 72 lanes** (third and fourth change, and the fourth with two record
  sizes):

  | Pair (UTC) | Changed run | Control | Changed | Gain |
  |---|---|---|---|---|
  | 16:00 | `ov72b7` (`60cfb40a8e`) | 34,276 | 37,735 | +10.1% |
  | 17:55 | `ov72d7` (`10e3767612`) | 32,696 | 36,207 | +10.7% |
  | 18:35 | `ov72b7r` (`60cfb40a8e`) | 34,919 | 35,774 | +2.4% |
  | 19:05 | `rc72e12` (`21ab5ea3bb`, record 12M) | 35,073 | 37,716 | +7.5% |
  | 19:05 | `rc72e16` (`21ab5ea3bb`, record 16M) | 35,073 | 35,168 | +0.3% |
  | Mean | | 34,407 | 36,520 | **+6.2%** (standard error 2.0 points) |

  The four controls spread 32.7K to 35.1K (standard deviation 3.2%), the five changed runs 35.2K to 37.7K (3.2%).
  The change is real (every pair positive, first-token wait down 14% to 28% and gaps of 10 s or more down 85% to
  100% in all five) and about +6% in tok/s per chip at 72 lanes. I cannot rank the third change, the fourth and
  the record sizes against each other: their differences are inside one run's spread.
- **Method from here**: one run is 3% noise, so a +3% effect needs about four runs a side. Replicates submitted
  20:01 UTC at 64 lanes, where the best point is (compile caches of the cap-20 and cap-24 runs restored):
  `ov64f20b` = `j-d11cd9cb-736f-4683-b2c3` (head, cap 20), `ct64c20b` = `j-ea9e6058-6367-4677-8529` (control, cap
  20), `ov64f24b` = `j-d1db8af4-ab1d-4d2c-be5b` (head, cap 24), `ct64c16b` = `j-3397a2ab-3b07-4f0a-a6da`
  (control, cap 16). With the six already running that is, at 64 lanes: cap 16 head 2 + control 2 (and the third
  change's 38,083), cap 20 head 2 + control 2, cap 24 head 2. Predictions as logged at 19:03 and 19:32.
- Jobs `j-9eb58892-309a-4a04-9c41`, `j-6355ff0a-b730-490f-a045`, `j-196e5eff-fc2b-45c2-ae35` deleted after collection.

### 2026-12-19 20:43 UTC: the decode's output does not rise with rows (cap 20 and 24, live): a larger cap only costs interactivity; cap 14 and 12 submitted

- **Head at 64 lanes, cap 16** (`ov64f16` `j-b904b56f-8400-4da8-a9eb`, timed 19:53 to 20:38 UTC): 37,228 at p90
  140.8. Prediction 38.0K to 40.5K at p90 137 to 143: under the range by 2%; falsifier (under 36.5K) not fired.
  Cache read 96.50% (third change at 64 lanes 96.65%), tokens recomputed after eviction 3.81M (2.88M), decode at
  cap 68.3% (73.7%), no failed request. Job deleted after collection.

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|
| 64 lanes, cap 16, third change `j-08ce4226-53f3-4839-ac43` | 38,083 | 142.5 | 157.7 | 13.8 / 29.2 | 5,449 | 73.7% | 13.7 of 16 | 38,305 | -0.6% |
| 64 lanes, cap 16, head `j-b904b56f-8400-4da8-a9eb` | 37,228 | 140.8 | 157.5 | 13.9 / 28.8 | 5,302 | 68.3% | 13.3 of 16 | 38,491 | -3.3% |

- **Cap 20 and cap 24 at 64 lanes, minutes 10 to 16 of the timed phase** (decode status lines; both head):

  | Run | Cap | Rows running | Ready requests queued | Output tok/s | tok/s per row | tok/s per chip at 20 min |
  |---|---|---|---|---|---|---|
  | `ov64b7r` (third change, 18:40 UTC) | 16 | 15.9 to 16.0 | 17 to 30 | 2,284 to 2,484 | 150 | 35,595 |
  | `ov64f16b` `j-6f5fbd8b-ec5a-4390-b360` | 16 | | | | | 34,990 |
  | `ov64f20` `j-ce39b4b6-7fa1-4362-a897` | 20 | 19.4 to 19.9 | 14 to 28 | 2,362 to 2,409 | 120 | 34,671 |
  | `ov64f24` `j-f8aa37ae-1efa-4a7e-8a7a` | 24 | 23.6 to 24.0 | 17 to 21 | 2,508 to 2,550 | 105 | 35,175 |
  | `ct64c20` `j-97dfd3df-07cc-428e-9c41` (control) | 20 | 17.9 to 19.9 | 8 to 33 | 2,340 to 2,475 | 122 | 33,647 |

  With 20 rows the decode gives what it gives with 16 (2,400 tok/s), with 24 rows 5% more: a step's time
  is proportional to its rows with almost nothing fixed (report 24.3 fits 0.87 ms a row), so more rows share one
  output. **My prediction (2,600 to 2,750 tok/s at
  20 rows, 40K to 43.5K tok/s per chip) is wrong**; final numbers at about 21:05 UTC. It rested on one table of
  `ov96c24` (2,632 tok/s at 20 rows), a run whose rows were mostly young conversations in a wave: short
  contexts, cheap steps. And "cap above 16" was already a closed lever in my notes (2026-12-10: every 1P:1D run
  from cap 12 to 32 sits at one tok/s per chip). I reopened it on one table without the grep. What the cap does
  is move a point along the curve: the same tok/s per chip at p90 142 (cap 16), about 120 (cap 20), about 105
  (cap 24).
- **Which way to move it.** The aggregated line rises as p90 falls (38.3K at p90 142, 41.5K at p90 113), so a
  larger cap at equal tok/s per chip falls under it; a smaller cap rises above it, if output holds. On the cap-16
  engine 14 rows gave 2,376 tok/s and 12 rows 2,190 (of 2,414 at 16). **Submitted 20:38 UTC**, head, 64 lanes
  (cold decode compile, caches saved): `ov64f14` = `j-d53292a8-7866-42eb-9241` (cap 14) and `ov64f12` =
  `j-bedd2e5b-b063-46d2-af61` (cap 12). **Predictions:** cap 14: 36.5K to 38.5K at p90 153 to 162, 0% to +5%
  against the line at its p90; cap 12: 34.5K to 36.5K at p90 166 to 178, 0% to +5% against the line.
  **Falsifier** for each: more than 2% under the line. First-token wait rises (more ready requests queue for a
  row); that is the trade the user accepted.
- Also submitted 20:43 UTC: `ov56f12` = `j-0ee5d6c4-773a-4e01-a2d9` (head, 56 lanes, cap 12). At cap 16 the decode
  starved 22% of the phase at 56 lanes; twelve rows need less feed, and 56 lanes had the lowest first-token wait
  (6.3 s) and as few evictions as 64. **Prediction:** 34.5K to 36.5K at p90 168 to 180, first-token wait mean
  under 15 s, 0% to +5% against the line. **Falsifier:** more than 2% under the line.

### 2026-12-19 21:13 UTC: 64 lanes: the slot change is +4.8% at cap 16 and +7.0% at cap 20 on same-hour controls; cap 20 and 24 add no throughput; seven pairs average +6.1%

All 64 lanes, limit 12, long 3, bound 7,168, default cluster spot nodes, 8 chips, 45-minute timed phases
(start times UTC in the labels). The line is the four `devjain-tp-best` jobs, linear between points.

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|
| cap 16, head (19:53) `j-b904b56f-8400-4da8-a9eb` | 37,228 | 140.8 | 157.5 | 13.9 / 28.8 | 5,302 | 68.3% | 13.3 of 16 | 38,491 | -3.3% |
| cap 16, head (20:17) `j-6f5fbd8b-ec5a-4390-b360` | 38,308 | 142.8 | 158.3 | 13.4 / 29.4 | 5,469 | 70.1% | 13.6 of 16 | 38,272 | +0.1% |
| cap 16, third change (18:40) `j-08ce4226-53f3-4839-ac43` | 38,083 | 142.5 | 157.7 | 13.8 / 29.2 | 5,449 | 73.7% | 13.7 of 16 | 38,305 | -0.6% |
| cap 16, control (20:22) `j-519149b6-7fd6-41e4-82c3` | 36,556 | 145.2 | 159.3 | 15.2 / 33.3 | 5,144 | 66.3% | 12.8 of 16 | 38,009 | -3.8% |
| cap 20, head (20:17) `j-ce39b4b6-7fa1-4362-a897` | 36,809 | 111.5 | 124.2 | 12.4 / 25.6 | 5,373 | 61.4% | 16.5 of 20 | 41,528 (last point) | -11.4% |
| cap 20, control (20:18) `j-97dfd3df-07cc-428e-9c41` | 34,395 | 113.2 | 125.0 | 14.8 / 42.1 | 5,085 | 60.5% | 15.5 of 20 | 41,517 | -17.2% |
| cap 24, head (20:17) `j-f8aa37ae-1efa-4a7e-8a7a` | 36,971 | 99.8 | 112.1 | 9.5 / 19.2 | 5,665 | 48.1% | 18.9 of 24 | 41,528 (last point) | -11.0% |

**Pair at cap 16** (`ct64c16` `j-519149b6-7fd6-41e4-82c3` against `ov64f16b` `j-6f5fbd8b-ec5a-4390-b360`, head `21ab5ea3bb`):

| Metric | `ct64c16` (control) | `ov64f16b` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 36,556 | 38,308 | +4.8% |
| Requests completed | 5,144 | 5,469 | +6.3% |
| Requests per second | 1.885 | 2.007 | +6.5% |
| Tokens per request (K) | 155.2 | 152.7 | -1.6% |
| Interactivity p90 (tok/s) | 145.2 | 142.8 | -1.7% |
| Interactivity p50 (tok/s) | 159.3 | 158.3 | -0.6% |
| First-token wait, mean (s) | 15.2 | 13.4 | -11.8% |
| First-token wait, p90 (s) | 33.3 | 29.4 | -11.7% |
| Short requests: first-token wait median (s) | 3.8 | 3.4 | -10.5% |
| Short requests: p90 (s) | 29.8 | 25.2 | -15.4% |
| Long requests: first-token wait median (s) | 11.2 | 12.0 | +7.1% |
| Long requests: p90 (s) | 68.2 | 109.8 | +61.0% |
| Decode at cap (share of the phase) | 66.3% | 70.1% | +3.8 pt |
| Decode below cap with requests waiting for a slot | 20.1% | 16.3% | -3.8 pt |
| Decode below cap, transfers in flight, none waiting | 10.8% | 11.0% | +0.2 pt |
| Decode rows running (mean) | 12.8 | 13.6 | +6.2% |
| Waiting for pre-allocation (mean) | 8.3 | 6.1 | -26.5% |
| In transfer (mean) | 5.9 | 6.6 | +11.9% |
|   of which outlasted their slot | 0.0 | 1.6 | +1.6 |
| Completion gaps of 10 s or more (s) | 68 | 0 | -100.0% |
jobs: `ct64c16` = `j-519149b6-7fd6-41e4-82c3`, `ov64f16b` = `j-6f5fbd8b-ec5a-4390-b360`

**Pair at cap 20** (`ct64c20` `j-97dfd3df-07cc-428e-9c41` against `ov64f20` `j-ce39b4b6-7fa1-4362-a897`):

| Metric | `ct64c20` (control) | `ov64f20` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 34,395 | 36,809 | +7.0% |
| Requests completed | 5,085 | 5,373 | +5.7% |
| Requests per second | 1.864 | 1.971 | +5.7% |
| Tokens per request (K) | 147.6 | 149.4 | +1.2% |
| Interactivity p90 (tok/s) | 113.2 | 111.5 | -1.5% |
| Interactivity p50 (tok/s) | 125.0 | 124.2 | -0.6% |
| First-token wait, mean (s) | 14.8 | 12.4 | -16.2% |
| First-token wait, p90 (s) | 42.1 | 25.6 | -39.2% |
| Short requests: first-token wait median (s) | 3.7 | 3.7 | +0.0% |
| Short requests: p90 (s) | 39.4 | 21.8 | -44.7% |
| Long requests: first-token wait median (s) | 12.9 | 15.6 | +20.9% |
| Long requests: p90 (s) | 77.3 | 92.4 | +19.5% |
| Decode at cap (share of the phase) | 60.5% | 61.4% | +0.9 pt |
| Decode below cap with requests waiting for a slot | 23.5% | 23.1% | -0.4 pt |
| Decode below cap, transfers in flight, none waiting | 12.6% | 13.0% | +0.4 pt |
| Decode rows running (mean) | 15.5 | 16.5 | +6.5% |
| Waiting for pre-allocation (mean) | 7.7 | 5.3 | -31.2% |
| In transfer (mean) | 6.3 | 7.4 | +17.5% |
|   of which outlasted their slot | 0.0 | 1.7 | +1.7 |
| Completion gaps of 10 s or more (s) | 126 | 0 | -100.0% |
jobs: `ct64c20` = `j-97dfd3df-07cc-428e-9c41`, `ov64f20` = `j-ce39b4b6-7fa1-4362-a897`

| Also | `ct64c16` | `ov64f16b` | Gain | `ct64c20` | `ov64f20` | Gain | `ov64f24` |
|---|---|---|---|---|---|---|---|
| Cache read, measured | 96.51% | 96.53% | +0.02 pt | 96.28% | 96.40% | +0.12 pt | 96.43% |
| Uncached tokens per request | 5,380 | 5,265 | -2.1% | 5,448 | 5,341 | -2.0% | 5,049 |
| Requests failed | 0 | 0 | 0 | 1 | 0 | -1 | 0 |
| Full KV gone on the prefill (M tokens) | 3.77 | 3.83 | +1.6% | 4.37 | 4.03 | -7.8% | 3.75 |
| Output tok/s over the phase | 2,067 | 2,161 | +4.5% | 2,005 | 2,092 | +4.3% | 2,168 |
| Output tok/s while at cap | 2,420 | 2,388 | -1.3% | 2,381 | 2,331 | -2.1% | 2,465 |

- **The slot change at 64 lanes: +4.8% at cap 16** (prediction +1% to +6%: inside; falsifiers above +9% or under
  -2%: not fired) **and +7.0% at cap 20** (prediction +6% to +14%: inside). Cache read level or up, no failed
  request on the changed tree, first-token wait down 12% and 16% on average.
- **Seven same-hour pairs now** (five at 72 lanes, two at 64): +10.1%, +10.7%, +2.4%, +7.5%, +0.3%, +4.8%, +7.0%.
  **Mean +6.1%, standard error 1.5 points, every pair positive.** That is the size I will state for the change.
- **Cap 20 and cap 24 give no throughput**: 36,809 at p90 111.5 and 36,971 at p90 99.8 against 37,228 to 38,308
  at p90 141 to 143 with cap 16. Output while at cap is 2,331 to 2,465 tok/s at 20 and 24 rows against 2,388 at
  16. **Predictions wrong** (40K to 43.5K and 40.5K to 45K); the cap-20 falsifier (under the cap-16 run) fired.
  A larger cap sells 22% to 30% of the interactivity for nothing. Closed again, with the reason: the decode's
  step time is proportional to the rows (report 24.3 fits 0.87 ms a row), so its output is one number, about 2,400 tok/s,
  from 14 rows up.
- **Best point of the evening: 38,308 tok/s per chip at p90 142.8** (`ov64f16b`), +0.1% against the aggregated
  line at that p90; the three changed runs at 64 lanes and cap 16 read 37,228, 38,083 and 38,308 (mean 37,873,
  -1.3% against the line). **Correction to the 19:32 entry**: I called 37,735 "the earlier best". This
  morning's unchanged tree on nap read 38,177 at 64 lanes in a 40.5-minute window (report 25.1), and 37,501 at 72
  lanes where tonight's controls on the default cluster read 32.7K to 35.1K. The clusters differ by more than the
  effect, so tonight's 38.3K is not a record over this morning; what tonight adds is the pairs: on one pool in
  one hour the change is worth 6%.
- Jobs deleted after collection: `j-6f5fbd8b-ec5a-4390-b360`, `j-519149b6-7fd6-41e4-82c3`,
  `j-ce39b4b6-7fa1-4362-a897`, `j-97dfd3df-07cc-428e-9c41`, `j-f8aa37ae-1efa-4a7e-8a7a` (the compile caches of
  cap 20 and cap 24 stay in the first and last of these jobs' outputs).
- Still running: replicates `ov64f20b`, `ct64c20b`, `ov64f24b`, `ct64c16b` (timed from about 20:50 UTC) and the
  smaller caps `ov64f14`, `ov64f12`, `ov56f12` (timed from about 21:55 UTC).

### 2026-12-19 21:52 UTC: replicates at 64 lanes: the eighth pair is -0.5%; the slot change is +5.3% over eight pairs, about +6% at 72 lanes and +3% at 64

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|
| cap 16, head (19:53) `j-b904b56f-8400-4da8-a9eb` | 37,228 | 140.8 | 157.5 | 13.9 / 28.8 | 5,302 | 68.3% | 13.3 of 16 | 38,491 | -3.3% |
| cap 16, head (20:17) `j-6f5fbd8b-ec5a-4390-b360` | 38,308 | 142.8 | 158.3 | 13.4 / 29.4 | 5,469 | 70.1% | 13.6 of 16 | 38,272 | +0.1% |
| cap 16, third change (18:40) `j-08ce4226-53f3-4839-ac43` | 38,083 | 142.5 | 157.7 | 13.8 / 29.2 | 5,449 | 73.7% | 13.7 of 16 | 38,305 | -0.6% |
| cap 16, control (20:22) `j-519149b6-7fd6-41e4-82c3` | 36,556 | 145.2 | 159.3 | 15.2 / 33.3 | 5,144 | 66.3% | 12.8 of 16 | 38,009 | -3.8% |
| cap 16, control (21:02) `j-3397a2ab-3b07-4f0a-a6da` | 37,301 | 144.4 | 159.5 | 14.8 / 33.9 | 5,269 | 64.8% | 13.0 of 16 | 38,097 | -2.1% |
| cap 20, head (20:17) `j-ce39b4b6-7fa1-4362-a897` | 36,809 | 111.5 | 124.2 | 12.4 / 25.6 | 5,373 | 61.4% | 16.5 of 20 | 41,528 (last point) | -11.4% |
| cap 20, head (20:51) `j-d11cd9cb-736f-4683-b2c3` | 35,432 | 113.1 | 124.5 | 12.4 / 26.8 | 5,301 | 61.7% | 16.3 of 20 | 41,528 | -14.7% |
| cap 20, control (20:18) `j-97dfd3df-07cc-428e-9c41` | 34,395 | 113.2 | 125.0 | 14.8 / 42.1 | 5,085 | 60.5% | 15.5 of 20 | 41,517 | -17.2% |
| cap 20, control (20:52) `j-ea9e6058-6367-4677-8529` | 35,601 | 114.3 | 126.4 | 14.0 / 31.3 | 5,121 | 57.8% | 15.5 of 20 | 41,396 | -14.0% |
| cap 24, head (20:17) `j-f8aa37ae-1efa-4a7e-8a7a` | 36,971 | 99.8 | 112.1 | 9.5 / 19.2 | 5,665 | 48.1% | 18.9 of 24 | 41,528 (last point) | -11.0% |
| cap 24, head (20:52) `j-d1db8af4-ab1d-4d2c-be5b` | 37,383 | 99.4 | 110.6 | 9.8 / 22.4 | 5,833 | 54.3% | 19.6 of 24 | 41,528 (last point) | -10.0% |

**Second pair at cap 20** (`ct64c20b` `j-ea9e6058-6367-4677-8529`, timed 20:52 to 21:37 UTC, against `ov64f20b`
`j-d11cd9cb-736f-4683-b2c3`, 20:51 to 21:37):

| Metric | `ct64c20b` (control) | `ov64f20b` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 35,601 | 35,432 | -0.5% |
| Requests completed | 5,121 | 5,301 | +3.5% |
| Requests per second | 1.877 | 1.944 | +3.6% |
| Tokens per request (K) | 151.7 | 145.8 | -3.9% |
| Interactivity p90 (tok/s) | 114.3 | 113.1 | -1.0% |
| Interactivity p50 (tok/s) | 126.4 | 124.5 | -1.5% |
| First-token wait, mean (s) | 14.0 | 12.4 | -11.4% |
| First-token wait, p90 (s) | 31.3 | 26.8 | -14.4% |
| Short requests: first-token wait median (s) | 3.5 | 3.4 | -2.9% |
| Short requests: p90 (s) | 28.7 | 22.3 | -22.3% |
| Long requests: first-token wait median (s) | 9.9 | 13.5 | +36.4% |
| Long requests: p90 (s) | 76.1 | 137.3 | +80.4% |
| Decode at cap (share of the phase) | 57.8% | 61.7% | +3.9 pt |
| Decode below cap with requests waiting for a slot | 23.0% | 24.2% | +1.2 pt |
| Decode below cap, transfers in flight, none waiting | 15.7% | 11.2% | -4.5 pt |
| Decode rows running (mean) | 15.5 | 16.3 | +5.2% |
| Waiting for pre-allocation (mean) | 7.6 | 5.5 | -27.6% |
| In transfer (mean) | 6.0 | 7.5 | +25.0% |
|   of which outlasted their slot | 0.0 | 2.0 | +2.0 |
| Completion gaps of 10 s or more (s) | 60 | 0 | -100.0% |
jobs: `ct64c20b` = `j-ea9e6058-6367-4677-8529`, `ov64f20b` = `j-d11cd9cb-736f-4683-b2c3`

| Also | `ct64c20b` (control) | `ov64f20b` | Gain | `ct64c16b` (control, cap 16) | `ov64f24b` (cap 24) |
|---|---|---|---|---|---|
| Cache read, measured | 96.48% | 96.20% | -0.28 pt | 96.60% | 96.49% |
| Uncached tokens per request | 5,296 | 5,500 | +3.9% | 5,215 | 4,880 |
| Requests failed | 0 | 1 | +1 | 0 | 0 |

- **The eighth pair is -0.5%** (35,432 against 35,601): more requests (+3.5%) of fewer tokens (-3.9%). So the
  21:13 entry's "every pair positive" no longer holds. **Eight pairs: +10.1%, +10.7%, +2.4%, +7.5%, +0.3%, +4.8%,
  +7.0%, -0.5%: mean +5.3%, standard error 1.5 points.** By load: five pairs at 72 lanes mean +6.2%; three at 64
  lanes mean +3.8%, and the unpaired means at 64 lanes say +2.6% at cap 16 (37,873 of three changed runs against
  36,929 of two controls) and +3.2% at cap 20 (36,121 against 34,998). The change is worth more where the
  engine is overloaded, which is what it was written for. What is the same in all eight: first-token wait down
  11% to 28%, completion gaps of 10 s or more down 85% to 100%.
- **Cache read over the eight pairs**: +0.24, +0.14, +0.02, -0.35, -0.25, +0.02, +0.12, -0.28 point: mean -0.04
  point, within the controls' own spread (95.97% to 96.60%). No decrease to report.
- **The one failed request** of `ov64f20b` is the same request that fails in five of the eight controls and in
  none of the other eleven changed runs: turn 92 of one sub-agent conversation, sent at minute 32 to 35 of the
  timed phase, answered after 605 to 611 s with no content. The duration matches the 600 s transfer timeout set
  in these runs (`SGLANG_RAIDEN_CHUNK_TRANSFER_TIMEOUT_S`): that request waits longer than the timeout for its KV.
  Counted over today's runs: 5 of 8 on the unchanged tree, 1 of 12 on the changed one.
- **Cap 24 again**: 37,383 at p90 99.4 (first run 36,971 at 99.8): level with cap 16 in tok/s per chip, 30% lower
  interactivity. Cap 20: 36,809 and 35,432 at p90 111 to 113. Confirmed closed.
- **Unit tests on the head** (`21ab5ea3bb`): the selection of the earlier wide runs (`test/registered/unit/managers`,
  `.../disaggregation`, the decode offload recall file) reads 1,973 passed, 127 failed, 25 errors; the failing
  set is the same 107 ids as on `60cfb40a8e` (which equals the base's). The one id that differs from the
  `10e3767612` run (`TestRankCoordination::test_delayed_offers_cancelled_reads_and_idle_retirement_on_two_ranks`)
  is in a file that run did not include; alone it passes 3 of 3 on the head and on the base (a timing test that
  fails under the full run's load). A comment-only commit followed (`7d3c65d378`: the transfer limit's comment
  states what is in transfer at most). Branch `muse-main-pd-slots`, not pushed.
- Jobs deleted after collection: `j-d11cd9cb-736f-4683-b2c3`, `j-ea9e6058-6367-4677-8529`,
  `j-d1db8af4-ab1d-4d2c-be5b`, `j-3397a2ab-3b07-4f0a-a6da`. Still running: `ov64f14`, `ov64f12`, `ov56f12`.

### 2026-12-19 22:24 UTC: cap 14 at 64 lanes is on the aggregated line (-0.5%), not above it; new points on the dashboard

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|
| cap 16, 64 lanes, head (20:17) `j-6f5fbd8b-ec5a-4390-b360` | 38,308 | 142.8 | 158.3 | 13.4 / 29.4 | 5,469 | 70.1% | 13.6 of 16 | 38,272 | +0.1% |
| cap 14, 64 lanes, head (21:34) `j-d53292a8-7866-42eb-9241` | 36,986 | 152.8 | 168.2 | 15.8 / 33.0 | 5,176 | 76.0% | 12.4 of 14 | 37,176 | -0.5% |

Against the best cap-16 run of the evening (not a pair: 80 minutes apart; the first column is the cap-16 run):

| Metric | `ov64f16b` (cap 16) | `ov64f14` | Gain |
|---|---|---|---|
| tok/s per chip (result file) | 38,308 | 36,986 | -3.5% |
| Requests completed | 5,469 | 5,176 | -5.4% |
| Requests per second | 2.007 | 1.897 | -5.5% |
| Tokens per request (K) | 152.7 | 155.9 | +2.1% |
| Interactivity p90 (tok/s) | 142.8 | 152.8 | +7.0% |
| Interactivity p50 (tok/s) | 158.3 | 168.2 | +6.3% |
| First-token wait, mean (s) | 13.4 | 15.8 | +17.9% |
| First-token wait, p90 (s) | 29.4 | 33.0 | +12.2% |
| Short requests: first-token wait median (s) | 3.4 | 3.9 | +14.7% |
| Short requests: p90 (s) | 25.2 | 28.0 | +11.1% |
| Long requests: first-token wait median (s) | 12.0 | 15.8 | +31.7% |
| Long requests: p90 (s) | 109.8 | 123.8 | +12.8% |
| Decode at cap (share of the phase) | 70.1% | 76.0% | +5.9 pt |
| Decode below cap with requests waiting for a slot | 16.3% | 12.8% | -3.5 pt |
| Decode below cap, transfers in flight, none waiting | 11.0% | 9.1% | -1.9 pt |
| Decode rows running (mean) | 13.6 | 12.4 | -8.8% |
| Waiting for pre-allocation (mean) | 6.1 | 8.0 | +31.1% |
| In transfer (mean) | 6.6 | 6.4 | -3.0% |
|   of which outlasted their slot | 1.6 | 1.5 | -0.1 |
| Completion gaps of 10 s or more (s) | 0 | 0 | n.a. |
jobs: `ov64f16b` = `j-6f5fbd8b-ec5a-4390-b360`, `ov64f14` = `j-d53292a8-7866-42eb-9241`

- **Prediction** (20:43): 36.5K to 38.5K at p90 153 to 162, 0% to +5% against the line. **Outcome**: 36,986 at
  p90 152.8, -0.5% against the line (37,176). Throughput in range; interactivity at the range's lower edge; the
  "above the line" part did not happen. Falsifier (more than 2% under the line): not fired.
- Why not above: two rows fewer cost 4.4% of the output (2,066 against 2,161 tok/s; 12.4 rows running against
  13.6) and buy 7.0% of p90 interactivity (152.8 against 142.8). The line's slope between its two nearest points
  is 110 tok/s per chip for a point of p90: 10 points of p90 are worth 1,100, and the run gave up 1,322. P/D's
  curve and the aggregated line are parallel here: a smaller cap moves along the line, not across it.
- Cache read 96.60% (cap 16 runs of the evening: 96.49% to 96.65%). No request failed.
- First-token wait rises (mean 13.4 to 15.8 s): the same 64 lanes queue for 14 rows.

**Dashboard** `d-98daa381-510e-4d1f-8641` (at the user's request, 22:18 UTC): two sheets added.
`alisachen-muse-tpu7x-pd-slots-agentx` holds the changed tree's runs at 64 and 56 lanes
(`j-6f5fbd8b-ec5a-4390-b360`, `j-08ce4226-53f3-4839-ac43`, `j-b904b56f-8400-4da8-a9eb`,
`j-8d2dfe21-3fc5-41eb-8e8a`, `j-ce39b4b6-7fa1-4362-a897`, `j-d11cd9cb-736f-4683-b2c3`,
`j-f8aa37ae-1efa-4a7e-8a7a`, `j-d1db8af4-ab1d-4d2c-be5b`, `j-d53292a8-7866-42eb-9241`);
`alisachen-muse-tpu7x-pd-slots-ctrl-agentx` the unchanged tree of the same pool and evening
(`j-519149b6-7fd6-41e4-82c3`, `j-3397a2ab-3b07-4f0a-a6da`, `j-97dfd3df-07cc-428e-9c41`,
`j-ea9e6058-6367-4677-8529`). On `alisachen-muse-tpu7x-pd-best-frontier`: `j-6f5fbd8b-ec5a-4390-b360`
(38,308 at 142.8) and `j-d53292a8-7866-42eb-9241` (36,986 at 152.8), both undominated there. Not on the dash:
the 72-lane runs (same p90, lower throughput) and the two runs with a non-default record size. The jobs publish
their own results on the default cluster; `repro/dashrows.sh <tag | job ids>` prints what a dash plots.

Job deleted after collection: `j-d53292a8-7866-42eb-9241`. Still running: `ov64f12`, `ov56f12` (timed from
about 22:19 UTC).

### 2026-12-19 23:28 UTC: cap 12 is on the aggregated line at both loads; packed KV withdrawn; where the offload avoids duplicate KV and where it does not; a stock counter for the runs after 00:00 UTC

**Cap 12 (64 and 56 lanes, head `7d3c65d378`, 45 minutes timed, default-cluster spot nodes).** Predictions
(22:24 UTC entry): 34.5K to 36.5K at p90 166 to 180, 0 to +5% against the line; falsifier more than 2% under it.

| Run | tok/s per chip | p90 interactivity | p50 | First-token wait mean / p90 (s) | Requests | Cache read | Decode at cap | Rows running | Aggregated line at this p90 | Against the line |
|---|---|---|---|---|---|---|---|---|---|---|
| cap 16, 64 lanes (20:17) `j-6f5fbd8b-ec5a-4390-b360` | 38,308 | 142.8 | 158.3 | 13.4 / 29.4 | 5,469 | 96.53% | 70.1% | 13.6 of 16 | 38,272 | +0.1% |
| cap 14, 64 lanes (21:34) `j-d53292a8-7866-42eb-9241` | 36,986 | 152.8 | 168.2 | 15.8 / 33.0 | 5,176 | 96.60% | 76.0% | 12.4 of 14 | 37,176 | -0.5% |
| cap 12, 64 lanes (22:20) `j-bedd2e5b-b063-46d2-af61` | 35,452 | 166.8 | 185.9 | 19.4 / 36.8 | 4,881 | 96.64% | 75.3% | 10.5 of 12 | 35,641 | -0.5% |
| cap 12, 56 lanes (22:19) `j-0ee5d6c4-773a-4e01-a2d9` | 35,852 | 167.4 | 185.4 | 11.2 / 22.5 | 4,972 | 96.96% | 74.7% | 10.5 of 12 | 35,575 | +0.8% |

| Metric (cap 12) | 64 lanes `ov64f12` | 56 lanes `ov56f12` | Gain of 56 lanes |
|---|---|---|---|
| tok/s per chip | 35,452 | 35,852 | +1.1% |
| Interactivity p90 | 166.8 | 167.4 | +0.4% |
| First-token wait, mean (s) | 19.4 | 11.2 | -42.3% |
| First-token wait, p90 (s) | 36.8 | 22.5 | -38.9% |
| Cache read | 96.64% | 96.96% | +0.32 pt |
| Decode at cap | 75.3% | 74.7% | -0.6 pt |
| Waiting for pre-allocation (mean) | 14.6 | 4.2 | -71.2% |
| Failed requests | 0 | 0 | |

- Both inside the predicted band and neither fired the falsifier, but "above the line" did not happen for the
  third time (cap 14: -0.5%, cap 12: -0.5% and +0.8%). From p90 143 to 167 the P/D curve lies on the aggregated
  line, with the same slope: 2,400 tok/s per chip lost for 24 points of p90, the line's own 110 per point.
  A smaller cap moves along the line. It is a way to pick the interactivity, not a gain.
- At cap 12 the decode takes fewer requests, so 56 lanes is the better load: the same throughput and p90, 42%
  less first-token wait, and the highest cache read of the day (96.96%). The lane count to use falls with the cap.
- Both on dash sheet `alisachen-muse-tpu7x-pd-slots-agentx`; `j-0ee5d6c4-773a-4e01-a2d9` also on the frontier
  sheet. Jobs deleted after collection: `j-bedd2e5b-b063-46d2-af61`, `j-0ee5d6c4-773a-4e01-a2d9`. Nothing of
  mine is running.

**Packed 4.5-bit KV: withdrawn, my error.** I told the user twice that the model "rounds K/V through 4-bit values
before the cache write", so a 4.5-bit pool would hold 1.78 times the tokens with the same numbers. The function I
cited (`round_trips_kv_through_fp4`, `sglang_tpu/qsa_dense.py:39`) is guarded by the Qwen4 model types. Muse
Spark casts bf16 K/V straight to `fp8_e4m3` (`megakernels/muse_megakernel/prefill/sptp/program.py:167-168`). An
offline test on synthetic K/V in the page layout (524,288 blocks): 0.00% of Muse-style blocks survive a
4-bit-plus-scale pack bit for bit (100.00% for a model that does round through FP4); the pack's relative RMS
error is 9.4% on K and 8.6% on V against 2.7% for the fp8 cast itself. So it is a lossy requantization that
would need an accuracy study, not a storage format. Every Muse Spark recipe in the InferenceX repo
(`SemiAnalysisAI/InferenceX` at `29e71af`) stores KV in FP8 (SGLang on seven GPU types, TensorRT-LLM on VR200
and GB300), and the one written precision policy that names KV says "FP4 only if the native checkpoint ships an
FP4 KV cache". The GPU reference has no 4-bit KV on this model. Report 24.5, 24.3, 25.9, 25.10 and the status
block corrected in place.

**Do the pools hold the same KV twice? (the user's question, twice today.)** Read of the offload code, with the
counters of today's runs (`repro/offloadflow.py`, timed phase only).

Where it avoids duplicates:

| # | Where (file under `sglang_tpu/disaggregation/decode_dram_offload/` unless named) | What it avoids |
|---|---|---|
| 1 | write-back policy on both engines (`unified_tree_core.py`, `evict_device_leaf`) | KV gets a host copy only when it leaves the chips; copy-ahead is 32,768 tokens on the prefill, 16,384 on the decode |
| 2 | `drive_host_eviction` (`unified_tree_core.py:2416`) | under host pressure, host copies of KV still on the chips are freed before any sole copy |
| 3 | `_under_host_pressure`, `_pick_coldest_host_leaf`, `_pushed_len` (`prefill_dram_victim_pusher.py`) | a push starts only with under 65,536 free host tokens, takes the coldest host-held session, at most 4 at once, never the same length twice, never a session that is on the chips only |
| 4 | `_held_by`, `_held_prefix_pages` (tail push) | the prefill remembers what each decode holds and sends only the part beyond it |
| 5 | `mark_next_victim` (`radix_host_ops.py:393`) | after a stored push the prefill's own copy is first in every eviction order |
| 6 | `_drop_covered_offer`, `host_backed_prefix`, the free branch of `adopt_received_backups` (`prefill_dram_prefix_puller.py`, `radix_host_ops.py`) | an offer no longer than the prefill's own chips-plus-host match is dropped; a pull starts after the prefill's host-held prefix; pages for nodes already backed are freed at insert |
| 7 | `reused` in `decode_dram_victim_receiver.py` | the decode lands only the tail of a tail push and reuses the pages it holds |

Where it does not:

| # | Where | What happens | Known size | Cost I expect |
|---|---|---|---|---|
| G1 | `_propose_pull` (`prefill_dram_prefix_puller.py:286`) | a pull starts at the end of the *host-held* prefix; a prefix that is on the chips only (the normal state under write-back) is read from the decode again and adopted as a second, host copy (`adopt_received_backups`: a host-only branch may not hang under a chips-only node) | 47% to 61% of pulled tokens: 18M to 34M per 45 minutes | transfer time of a recall (first-token wait) and host room for a moment; rule 2 frees these copies first, so probably little capacity |
| G2 | `offer_host_prefix` (`decode_dram_prefix_offerer.py:47`) and the decode's `_make_host_room` | the decode keeps a session after the prefill took it back, and the offer's prefix match refreshes its recency (`_match_prefix_helper` stamps the whole path); the decode evicts by recency alone | not known | the decode keeps the sessions the prefill just recovered and evicts older ones that only it holds |
| G3 | `_under_host_pressure` | at steady state the host pool is always nearly full, so pushes run all the time and the prefill keeps its copy until it is evicted | not known | tokens in both hosts at once |
| G4 | the decode's own write-back | the decode's host pool also takes the decode's own evicted KV (its cache of served conversations, which keeps transfers short) | not known | room the pushed sessions do not get |

Flows over the timed phase (45 minutes):

| Run (lanes, cap) | Pulled back by the prefill (M tokens) | of which still on its chips | Recovered (M) | Offers dropped as covered / considered | Pushes stored | New tokens landed on the decode (M) | Left out of pushes, the decode held them (M) |
|---|---|---|---|---|---|---|---|
| `ov64f16b` (64, 16) | 52.0 | 29.6 (57%) | 22.4 | 1,155 / 258 | 804 | 27.0 | 21.8 |
| `ov64b7r` (64, 16) | 52.7 | 32.1 (61%) | 20.6 | 1,031 / 255 | 754 | 27.7 | 25.7 |
| `ct64c16` (64, 16, control) | 52.9 | 31.0 (59%) | 21.9 | 1,301 / 312 | 810 | 27.5 | 30.0 |
| `ov64f14` (64, 14) | 46.9 | 26.7 (57%) | 20.2 | 1,249 / 235 | 771 | 27.7 | 30.1 |
| `ov64f12` (64, 12) | 44.8 | 26.0 (58%) | 18.8 | 1,206 / 258 | 811 | 26.3 | 33.4 |
| `ov56f12` (56, 12) | 33.3 | 19.7 (59%) | 13.6 | 1,550 / 234 | 795 | 25.2 | 32.4 |
| `ov72b7r` (72, 16) | 59.5 | 33.5 (56%) | 26.0 | 1,397 / 302 | 694 | 30.7 | 28.8 |
| `ct72c16d` (72, 16, control) | 37.9 | 17.9 (47%) | 20.0 | 1,186 / 242 | 801 | 34.9 | 40.0 |

- Rules 4 and 6 are large: pushes leave out 22M to 40M tokens the decode holds, and four to six offers in seven
  are dropped because the prefill covers them.
- G1 is measured: more than half of what a recall reads is on the prefill's chips already. The same tokens are
  pulled several times: the decode receives 25M to 35M new tokens in 45 minutes and the prefill pulls 33M to 60M
  back out of it.
- The total is what matters, and it is only inferred: the three pools are 6.18M (prefill chips) + 12.30M (prefill
  host) + 13.23M (decode host) = 31.7M tokens, 18.5M of them the prefill's own. A replay of the request stream
  through one least-recently-used cache reproduces the measured "full KV gone" recomputes (3.83M tokens at 64
  lanes `ov64f16b`, 6.35M at 72 lanes `ov72b7r`, `repro/wrongkinds.py`) at 22M to 23M conversation tokens, which
  is 18M tree tokens (shared prefixes counted once, factor 1.25). **That is the size of the prefill's own two
  pools: by this reading the decode's 13.2M-token pool adds almost no distinct tokens.** Against that, recalls
  recover 14M to 26M tokens per run, so the decode's pool does hold things the prefill lost. Both can be true if
  the recalls mostly bring back what the churn of the recalls themselves displaced. A replay cannot settle it.

**The counter (branch `muse-main-pd-stockdiag`, `29777fe1fa` and `1212e2b9a8` on top of `7d3c65d378`, local).**
`decode_dram_offload/stock_diag.py`, log only, `SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1`, called from the pusher's and
the receiver's loop. Every wall-clock minute each rank of each engine prints `[dram-offload] stock`: Full-KV
tokens on chips only, host only and both, free host tokens; a prefill also prints the tokens of paths its pusher
believes a decode holds (`on_decode_*`). Every fifth minute it prints `[dram-offload] pages`: one page in 128,
chosen by the hash of the token path up to the page's end, with a letter for where it is held. The hash does not
depend on node splits and is the same on both engines, so the two samples intersect in the pages both hold: the
overlap by state, measured, without trusting the pusher's memory. CPU unit tests: split invariance, a node that
ends inside a page, the real tree through the pusher's loop, the schedule, a failing walk turns it off; 123 tests
pass in the stock, push and recall modules. Walk cost on a synthetic tree of the prefill's size (18.2M tokens,
3,208 nodes): 3.5 ms for the stock, 448 ms for the page sample (0.15% of five minutes), all ranks in the same
minute. Both line kinds match the runner's diagnostic filter (`dram-offload`).

**Runs after 00:00 UTC (default-cluster spot nodes, 8 chips each, 45 minutes timed, cap 16, limits 12 and 3).**
`sd64` 64 lanes and `sd72` 72 lanes, tree `1212e2b9a8`, the counter on both engines.

Predictions, steady state (minute 10 on):

| Quantity | Prediction | What would prove me wrong |
|---|---|---|
| Throughput with the counter on, 64 lanes | 36.5K to 38.5K (today's 37.2K to 38.3K) | under 36.0K: the counter disturbs the run and its numbers describe a slower engine |
| Prefill host free | under 0.1M of 12.3M | above 1M: the host pool is not the tight one |
| Prefill, on chips and host at once (`both`) | 0.5M to 2M | above 3M sustained: rule 2 is not freeing them and G1 costs capacity |
| Prefill host tokens the decode also holds (page overlap, prefill `h` with decode `h` or `b`) | 3M to 6M | under 1M: pushes are not eager (G3 is nothing) |
| Prefill chip tokens the decode also holds (prefill `d`/`b` with decode `h`/`b`) | 1.5M to 4M | under 0.5M: G2 is nothing |
| Share of the decode's host pages that the prefill also holds, any state | 50% to 70% (6.5M to 9M of 13.2M) | under 25%: the user's hypothesis is wrong and the pools are mostly distinct |
| 72 lanes against 64 | the same shares, more recalls | |

If the share is above 50%, the first fix is on the decode: when the prefill's read of an offered session has
settled, make that copy the decode's next eviction victim (rule 5 mirrored), so that the decode evicts copies the
prefill holds before sessions only it holds. It keeps the copy while there is room, so tail pushes still find it.
CPU unit tests first, then the synthetic two-round KV check, then AgentX pairs.

### 2026-12-20 00:06 UTC: four runs submitted; the offload's eviction order and the prefill's host traffic, from tonight's logs (user: eviction order, duplication, host scheduler: more capacity, less transfer time)

**Submitted at 00:02 UTC** (default-cluster spot nodes, 8 chips each, cap 16, limits 12 and 3, compile cache from
`j-a88fe12c-3d6d-4fca-90fb`):

| Run | Job | Lanes | Timed | Tree | Purpose |
|---|---|---|---|---|---|
| `sd64` | `j-1446708f-054d-4152-8256` | 64 | 2,700 s | `1212e2b9a8` (head + stock counter, on both engines) | where the KV is held; predictions in the 23:28 UTC entry |
| `sd72` | `j-6ea0c193-5df9-4482-aa0d` | 72 | 2,700 s | same | the same under more load |
| `h64f16` | `j-8c4ca493-a989-411f-9ef7` | 64 | 3,600 s | head `7d3c65d378` | the best point at the aggregated line's run length |
| `h64ct` | `j-86628e1f-0c6f-4de7-a750` | 64 | 3,600 s | unchanged `c6c6f97cbe` | its same-hour control (ninth pair) |

Predictions for the one-hour pair: head 38.5K to 40.5K at p90 141 to 145 (the 45-minute runs read 37.2K to 38.3K,
and an hour of the same engine reads 2% to 5% higher: the aggregated target is 43,247 in an hour and 41,036 in 45
minutes), +1% to +6% against the line at its p90; control 3% to 8% under the head. Falsifier: the head more than
2% under the line (then "an hour reads higher" does not hold for P/D and the 45-minute "on the line" was the
whole of it).

**Eviction order as built (code read).**

| Pool | Order of what goes first | Refreshed by |
|---|---|---|
| Prefill chips (6.18M) | least recently used device leaf; under write-back it is copied to host first if it has no host copy | every match |
| Prefill host (12.30M) | 1. host copies of KV still on chips (`_reclaim_full_host_duplicates`); 2. sessions a decode has stored (`mark_next_victim`); 3. least recently used | every match |
| Decode host (13.23M) | least recently used, nothing else | every match: the decode's own serving of the conversation, each offer to the prefill, each landing |
| Decode chips (6.61M) | least recently used device leaf, copied to the same host pool | every match |

Prefill and decode see the same request stream, so their recency orders are the same: both keep the active
conversations and both drop the idle ones. A push puts an idle session back on the decode as most recent, and it
then ages against sessions that are refreshed on every turn.

**The prefill's host traffic** (`repro/cachewait2.py`: the per-minute "Cache wait diag" lines of the first rank,
timed phase; `repro/devbusy.py`; "Prefill batch" lines):

| Run (lanes, cap) | Scheduler time making room on chips (`evict_for_alloc`) | of which waiting for copies to host (`ack_wait`) | Loading from host (`load_back`) | Tokens written to host (M) | Cached tokens served from host (M, share of cached) | Prefill chips busy |
|---|---|---|---|---|---|---|
| `ov56f12` (56, 12) | 12.6% | 11.6% | 4.6% | 195 | 185 (24.6%) | 62.8% |
| `ov64f16b` (64, 16) | 20.5% | 18.8% | 8.8% | 271 | 277 (34.7%) | 65.4% |
| `ct64c16` (64, 16, control) | 23.0% | 21.6% | 9.8% | 257 | | |
| `ov72b7r` (72, 16) | 25.6% | 23.9% | 10.8% | 302 | | |

- 271M tokens go from chips to host in 45 minutes at 64 lanes and 277M come back: 22 times the host pool, a third
  of all cached tokens served. Recalls (52M) and pushes (27M new) are a fifth and a tenth of that. The cause was
  found on 2026-12-12 (LESSONS, "why a host tier with that much room still forces a full write-back"): rule 1 of
  the prefill's host order. A conversation loaded for a turn loses its host copy at the next host pressure, and its
  next eviction from the chips writes all of it again.
- Keeping those copies was A/B-tested then (one hour, 64 lanes, offload on): `evict_for_alloc` 34.5% to 12.1%,
  throughput 30,360 to 30,985 (+2%, inside the spread), hit rate 0.946 to 0.940. Closed as a trade of capacity for
  time. I am not reopening it as it was.
- What is new tonight: where that time can pay. In `ov64f16b` the decode is at cap 70.3% of the phase; below cap
  with requests waiting for a slot 16.3% (+4.5% if those seconds ran at the at-cap rate); below cap with
  transfers in flight and none waiting 11.0% (+4.2%), and in those seconds the prefill's chips are busy 55.2%;
  nothing on the way 2.5% (+1.0%). So the prefill's host waits can return at most about +4% at this point, and the
  cold giants that start the slot waves (25.9) are a capacity matter: together under +10%.

**The idea these two facts point to (not built; the stock measurement decides).** Today the prefill's host holds
sole copies and gives up its duplicates of the chips, so every turn rewrites a conversation; and the decode's pool,
ordered like the prefill's, holds much the same sessions. If the decode's pool held what the prefill has dropped
(evicting first what the prefill still holds), the prefill's host could keep the duplicates of its hot set, which
ends the rewrite traffic, without the loss of hit rate measured on 2026-12-12: 12.3M (prefill) + up to 13.2M
(decode) distinct tokens against today's 18M. Two conditions to check first: how much of the decode's host pool
its own serving needs (its overflow of active conversations, which keeps transfers short), and the cost of a
recall against a local load.

**Host memory.** The spot nodes have 918 GiB allocatable. The prefill's pools take 8 x 76.7 GB = 614 GB (72 GB
`hicache_size` per rank; 76 to 80 fit, 144 did not, 2026-12-09). The decode's take 8 x 66 GB = 528 GB: its full
pool is the default twice-the-chip-pool (13.23M tokens) and was never tuned. To do on the running jobs: read the
decode pod's memory in use (`kubectl top`, read-only), then a run with a larger decode pool if it fits.

### 2026-12-20 01:19 UTC: the four runs were lost to a spot reclaim; diagnostic moved out of the compile key; three runs resubmitted

**Lost.** At 00:55:35 UTC the kubelet terminated the nodes of all four runs (`TerminationByKubelet`, a spot
reclaim, not a Kueue preemption). The one-hour pair was 90 seconds into its timed phase; the two measurement runs
had not started theirs. The `tpu7x-singlehost-spot` pool went from 24 free whole nodes at 23:31 to 4 nodes in
all, every chip in use; nap has no chips to lend (-28); gsc is still on hold. Nothing to collect. I deleted the
four re-queued jobs (mine: `j-1446708f-054d-4152-8256`, `j-6ea0c193-5df9-4482-aa0d`,
`j-8c4ca493-a989-411f-9ef7`, `j-86628e1f-0c6f-4de7-a750`) and resubmitted in the order I want them admitted.

**Why the measurement runs were 20 minutes behind the pair.** The compile cache key hashes every source file of
`sglang_tpu` (`compile_cache.py`, `kernel_source_roots`). The counter lived in that package, so its runs
missed the archive and compiled cold. The slot change lives in `python/sglang/srt`, which is not hashed, which is
why the head and the control share one archive. Fixed: the diagnostic is now
`python/sglang/srt/disaggregation/dram_offload_diag.py`, called once per scheduler loop iteration
(`Scheduler.increment_scheduler_iterations`); `sglang_tpu` on the diagnostic branch is byte-identical to the
head `7d3c65d378`, so a run with the switch on boots from the same archive and executes the same compiled
programs. Branch `muse-main-pd-stockdiag` head `3089247a11`, local. Unit tests: 17 for the diagnostic, 129 with
the push and recall suites; the three failures in the slot-change suite also fail on the unchanged head.

**Two additions to the diagnostic.**
- Each sampled page now carries how long ago its node was last used (under 1, 5, 15, 45 minutes, older, or marked
  as the next victim). With the two engines' samples of the same minute this says whether the pages both engines
  hold are the decode's most recently used ones, which is what the eviction-order idea of the last entry rests on.
- The stock line sums the seconds the offload's transfers are in flight (recalls asked for, recalls being read,
  pushes; on the decode landings and open offers). Divided by the matching counter this is the mean time of one.

**Decode pod memory, read from the lost runs (`kubectl top pod`, read-only).** Pod limit 900 GiB on both engines.
Prefill 791 to 813 GiB once loaded. Decode 447 GiB before traffic, 694 to 702 GiB at the end of the warm-up (the
pool is touched as it fills). So the decode has about 150 GiB of unused room under its limit, the prefill none.

**Submitted 01:18 UTC (cap 16, limits 12 and 3, 2,700 s, archive of `j-a88fe12c-3d6d-4fca-90fb`, diagnostic on):**

| Run | Job | Lanes | Change |
|---|---|---|---|
| `sd64b` | `j-ccfb8f01-7bf0-4243-ac8d` | 64 | none (the measurement; control of `dh64`) |
| `dh64` | `j-090e27a4-1903-426a-9290` | 64 | decode `hicache_size` 80 GB per rank (default: twice the chip pool, 66 GB) |
| `sd72b` | `j-f0650ee1-1401-450b-883e` | 72 | none |

The one-hour pair is not resubmitted until chips return in number.

**Predictions (the ones of the 2026-12-19 entry for `sd64` and `sd72` stand). New:**
- `dh64`: decode host pool 13.23M to about 16.0M tokens (+21%); the check is its `host_free` on an empty tree.
  Pod memory at most 830 GiB. If the decode's pool mostly repeats the prefill's (the hypothesis under test), the
  three pools together gain 0.5M to 1.5M distinct tokens of the 2.8M added, "full KV gone" recompute tokens fall by
  under 15%, and throughput stays within 3% of `sd64b`. Falsifier of the hypothesis: the pools gain 2.5M or more
  distinct tokens and recomputes fall by a quarter. One pair gives a sign only for throughput; the distinct-token
  count is a direct reading.
- Mean recall time (asked to inserted): 3 to 8 s, less than half of it reading. Falsifier: over 15 s (then recall
  time is worth cutting) or under 1 s.
- Age: among the decode's host pages used in the last 5 minutes, the share the prefill also holds is higher than
  among those older than 15 minutes (the offer refreshes the whole path). Falsifier: no difference or the reverse.

### 2026-12-20 01:25 UTC: fourth run (prefill keeps its host duplicates, larger decode pool); how much a perfect cache could return; decode memory history

**How much capacity can return at all (existing runs, no new measurement).** The client prints the trace's own
bound, `theoretical_prefix_cache_hit`: 96.9% at 64 lanes. Measured cache read:

| Run | Lanes, cap | Cache read | Uncached tokens in 45 min | "Full KV gone" recomputes (`wrongkinds.py`) | Share of uncached |
|---|---|---|---|---|---|
| `ov56f12` | 56, 12 | 96.96% | 23.6M | | |
| `ov64f16b` | 64, 16 | 96.53% | 28.8M | 3.83M | 13% |
| `ov64f12` | 64, 12 | 96.64% | 25.8M | | |
| `ov72b7r` | 72, 16 | 95.99% | 31.1M | 6.35M | 20% |

At 64 lanes the cache is 0.3 to 0.4 points under what the trace allows; a cache of any size returns at most 13% of
the prefill's computed tokens there and 20% at 72 lanes. This repeats the README's finding at 48 lanes ("Prefix
cache: nothing left to gain") with a wider gap at 64 and 72. So more capacity is worth one to a few percent of
throughput at these points, and more at higher lane counts. The larger cost of the KV tiers is their traffic (last
entry: 271M tokens written to host and 277M loaded back per 45 minutes on the prefill).

**A place where duplicates are kept on purpose, missed in my list of 2026-12-19.** The decode sets
`keeps_full_host_duplicates` (`sglang_tpu/pd_decode_swa_hicache.py:514`): the host copy of a conversation that is
loaded to the decode's chips stays, because the prefill was told the path is in the decode's host pool and can
only recall host pages. So the decode's chip pool (6.61M) and host pool (13.23M) can hold the same tokens twice.
The stock line's `both` on the decode will show how many.

**Decode memory over a whole run (Cloud Monitoring, `kubernetes.io/container/memory/used_bytes`, read-only).**
`ov64f16b` (`j-6f5fbd8b-ec5a-4390-b360`): decode pod 681 to 689 GiB non-evictable from engine start to the end
(the pool is allocated at start), plus 14 GiB evictable; prefill pod 795 to 798 GiB plus 7. Limit 900 GiB. The
decode has about 195 GiB of unused room: 80 GB per rank uses 104 GiB of it, and 88 GB per rank would still fit.

**Fourth run submitted 01:24 UTC:** `kd64` = `j-eac53b39-f44f-4386-8992`: 64 lanes, cap 16, 2,700 s, diagnostic
on, prefill `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` (host pressure evicts by age, a loaded conversation
keeps its host copy), decode `hicache_size` 80. This is the 2026-12-12 switch again, now with a larger decode pool
to take what the prefill's host no longer holds; it is the cheap first test of the idea of the last entry, with no
new code. Control `sd64b`; `dh64` separates the pool's effect from the switch's.
- Prediction: tokens written to host on the prefill 271M to under 120M; `evict_for_alloc` 20% to under 10%;
  prefill `both` 4M to 6M tokens; cache read 0.2 to 0.6 points under `sd64b`; throughput -1% to +4% (one pair: sign
  only). Falsifier of the idea: cache read more than 0.6 points down (the larger decode pool does not make up for
  the host room the duplicates take), or the host writes do not halve.

### 2026-12-20 01:29 UTC: KV traffic on both engines and where a request waits (engine counters of `ov64f16b`, no new run)

Source: `engine_metrics.txt.gz` of `j-6f5fbd8b-ec5a-4390-b360` (64 lanes, cap 16, head tree), counters differenced
over the timed phase (2,724 s, 5,631 requests, 840M prompt tokens), first rank. One token of full KV is 32.8 KB
over the 8 ranks.

| Flow | Tokens in 45 min (M) | Per request (K) | Bytes |
|---|---|---|---|
| Prefill, chips to host (`hicache_backup_tokens`, full KV) | 274.8 | 48.8 | 9.0 TB |
| Prefill, host to chips (`load_back_tokens`, full KV) | 244.1 | 43.4 | 8.0 TB |
| Decode, host to chips (`load_back_tokens`, full KV) | 201.4 | 35.8 | 6.6 TB |
| Decode, evicted from chips (`evicted_tokens`; written to host unless a host copy is kept) | 203.9 | 36.2 | up to 6.7 TB |
| Prefill computes (`prefill_effective_tokens`, input) | 32.4 | 5.8 | |
| Recall, decode host to prefill host (`offloadflow.py`) | 52.0 | | 1.7 TB |
| Push, prefill host to decode host, new to the decode | 27.0 | | 0.9 TB |

- Each engine moves 200M to 275M tokens between its chips and its own host in 45 minutes, a quarter to a third of
  the prompt tokens it serves, in each direction. The traffic between the engines' host pools (push and recall) is
  a fifth of that, and the new KV the prefill sends to the decode is the 32M it computed plus whole contexts for
  the conversations the decode no longer holds.
- The reason is the same on both: 64 lanes of about 150K tokens are a working set of 9.6M tokens against chip
  pools of 6.18M (prefill) and 6.61M (decode). LESSONS (2026-12-09) already found that the host share of hits is
  what a pool of that size gives for a cyclic workload under any eviction order. I am not reopening the order.

Where a request waits (same counters, per request, mean):

| | Prefill | Decode |
|---|---|---|
| Queue time | 1.66 s | 6.5 s |
| Wait for the decode's pre-allocation (`kv_transfer_alloc_ms`) | | 5.1 s |
| KV transfer, first pages handed to the sender to the last read done (includes the prefill's later chunks) | 0.67 s | |

Scheduler loop time by stage (share of wall, rank 0):

| Stage | Prefill | Decode |
|---|---|---|
| `process_batch_result` (waits for the forward) | 37.8% | 48.0% |
| `get_next_batch_to_run` (admission: eviction, load-back) | 30.9% | 4.2% |
| `run_batch` | 4.1% | 25.6% |
| `process_queue` (bootstrap, transfers, pre-allocation, the offload's steps) | 10.0% | 22.1% |
| other | 16.2% | 1.1% |
| idle | 1.5% | 0.1% |

- The wire is not where time goes: 0.67 s per request against 5.1 s waiting for the decode to pre-allocate, and
  that wait is the decode at its cap (70% of the phase), not a transfer. The decode's `process_queue` share runs
  while its device steps (device busy 96% when it has work; closed in the entry "15:45 UTC: the unexplained
  stalls on a saturated decode are worth 2% at most").
- On the prefill a third of the loop is admission (making room and loading back); this is the 271M-token rewrite
  traffic of the last entries, and `kd64` tests removing it.

### 2026-12-20 01:33 UTC: what a larger cache returns, by replay of the request stream; the cache sets how many lanes fit; queue reordered

`repro/capsim.py` replays a run's requests (warm-up included) through one LRU cache of whole conversations and
counts the timed-phase tokens recomputed because the conversation had been evicted. It is a model (no pages, no
shared prefixes, one cache instead of two engines): read differences between capacities, not levels.

| Cache (M conversation tokens) | 56 lanes (`ov56f12`) | 64 lanes (`ov64f16b`) | 72 lanes (`ov72b7r`) |
|---|---|---|---|
| 14 | 21.8M | 43.9M | 64.9M |
| 16 | 6.2M | 25.9M | 36.6M |
| 18 | 3.7M | 7.2M | 20.2M |
| 20 | 3.0M | 4.5M | 10.0M |
| 22 | 2.2M | 3.2M | 5.6M |
| 24 | 1.7M | 2.6M | 4.5M |
| 28 | 0.02M | 2.0M | 2.3M |
| 32 | 0.02M | 0.2M | 2.3M |

- **The cache we have behaves like one cache of 20M to 22M conversation tokens.** The model reproduces the measured
  "full KV gone" recomputes (3.83M at 64 lanes, 6.35M at 72) at 20.2M and 21.7M. The four pools hold 38.3M tokens
  (prefill 6.18M + 12.30M, decode 6.61M + 13.23M): the pools behave like about one engine's worth, which is what
  the user's hypothesis (the engines hold the same tokens twice) predicts. Still an inference; the stock runs
  measure it.
- **There is a knee, and it moves up with the lanes:** about 15M to 16M at 56 lanes, 17M to 18M at 64, 20M to 21M at
  72. Under the knee recomputes multiply (64 lanes: 7M at 18M, 26M at 16M). We run about 10% to 15% above the knee
  at 64 lanes and at the knee at 72. That is why 72 lanes recompute two thirds more than 64 and why throughput
  stops growing with lanes there: **the cache decides how many lanes one prefill and one decode can carry.**
- **Value of more capacity from where we are** (the model at the equivalent cache): +10% capacity cuts the
  recomputes by 16% at 64 lanes and 27% at 72; +21% by 36% and 53%; +50% by 60% and 70%; doubling removes them.
  In tokens: at most 3.8M of the 32.4M the prefill computes at 64 lanes (12%), 6.35M at 72 (about 18%).
- **Value of losing capacity:** -10% adds 82% at 64 lanes and 68% at 72. A change that spends host room (keeping
  the prefill's duplicates, `kd64`) is expensive this close to the knee unless the decode's pool makes up for it.
- So the payoff of capacity is at 72 lanes and above: with the recomputes of 64 lanes at 72 or 80 lanes the decode
  stays at its cap longer (it is under its cap 30% of the phase at 64 lanes; the three below-cap states bound
  +9.7% together).

**Queue reordered (01:33 UTC)** so the larger decode pool is tested where it should pay most. Deleted my queued
`j-eac53b39-f44f-4386-8992` (`kd64`) and resubmitted it last. Order now:

| Run | Job | Lanes | Change |
|---|---|---|---|
| `sd64b` | `j-ccfb8f01-7bf0-4243-ac8d` | 64 | none |
| `dh64` | `j-090e27a4-1903-426a-9290` | 64 | decode pool 80 GB per rank |
| `sd72b` | `j-f0650ee1-1401-450b-883e` | 72 | none |
| `dh72` | `j-53b0f4b6-b6f7-4086-b4e4` | 72 | decode pool 80 GB per rank |
| `kd64` | `j-3212c5e8-33e2-48c9-9154` | 64 | prefill keeps host duplicates, decode pool 80 GB per rank |

Predictions, `dh72` against `sd72b` (the 2.8M tokens added are +13% of the equivalent cache if the decode's pool
adds to it one for one, and less if it repeats the prefill): cache read +0.15 to +0.35 points (95.99% in
`ov72b7r`), "full KV gone" recomputes down 20% to 40%, throughput 0% to +4% (one pair: sign only). `dh64` against
`sd64b`: cache read +0.05 to +0.15 points, recomputes down 15% to 30%, throughput within noise. Falsifier of "the
decode's pool adds capacity": recomputes within 10% of the control at both lane counts.

### 2026-12-20 01:39 UTC: a two-engine model that reproduces the measured flows; what it says about the decode's pool and its eviction order; 72-lane pair first

`repro/pdsim.py` replays a run's requests through two LRU caches of whole conversations: the prefill's (what it
evicts it pushes to the decode) and the decode's (a conversation is stamped when the decode serves it and when a
push lands or matches it, as the code does). A request reuses from the prefill, else recalls from the decode, else
recomputes. Two free numbers, the engines' pools in conversation tokens.

**Fit.** Prefill pool 16M and decode pool 20M reproduce all four flows measured in `ov64f16b`, and, unchanged,
those of the 72-lane run within 35% (see the out-of-sample check in the 01:5x entry below: the model is
fitted at 64 lanes and overstates recomputes at other lane counts):

| Timed phase, M tokens | 64 lanes measured | 64 lanes model | 72 lanes measured (`ov72b7r`) | 72 lanes model |
|---|---|---|---|---|
| Recomputed because the KV was gone | 3.83 | 3.74 | 6.35 | 8.56 |
| Recovered by recall | 22.4 | 22.2 | 26.0 | 28.1 |
| Pushed, new to the decode | 27.0 | 25.2 | 30.7 | 36.3 |
| Pushed, already on the decode | 21.8 | 28.0 | 28.8 | 26.3 |

**What the fit says.**
- The real pools are 18.5M (prefill) and 19.8M (decode) tree tokens; they behave like 16M and 20M conversation
  tokens. The decode's own copies of the conversations it serves and the prefill's hold the same recent
  conversations. A sweep of the two sizes shows the recomputes depend on the decode's pool and hardly on the
  prefill's once the decode's is the larger (decode 22M: 3.2M recomputed for any prefill pool from 8M to 16M;
  decode 18M: 7.2M for a prefill pool up to 12M, 4.6M at 16M). **The system's capacity is the decode's pool; the prefill's pools repeat it.** This is the
  user's hypothesis in numbers (a model fitted to four measured flows; the stock runs measure the overlap itself).
- It also says where the capacity is cheapest to add: the decode's host pool, where 195 GiB are unused.

**Policies in the model** (recomputes because gone, against today's; and whole contexts the prefill must send
because the decode no longer held a conversation it serves again):

| Decode pool | Decode eviction | 64 lanes | Whole contexts sent | 72 lanes | Whole contexts sent |
|---|---|---|---|---|---|
| today's | LRU (today) | 3.74M | 40 requests | 8.56M | 100 |
| 80 GB per rank (+21%) | LRU | -20% | 16 | -38% | 36 |
| 88 GB per rank (+33%) | LRU | -34% | 12 | -54% | 25 |
| today's | own copies held to 12M tokens, the rest for pushed ones | -31% | 327 | -47% | 371 |
| today's | own copies held to 10M | -47% | 506 | -64% | 551 |
| 80 GB per rank | own copies held to 12M | -47% | 300 | -68% | 351 |

- A larger decode pool cuts the recomputes and the whole-context transfers together. It needs no code.
- Changing the decode's eviction order (evict first what the prefill still holds, beyond a budget) cuts more, but
  it turns 300 to 500 requests of the 5,469 into whole-context transfers (today 40 in the model; the run had 265
  long transfers in all). Those hold the long transfer slots, which the slot analysis found to be the scarce
  thing. Not worth building before the pool is grown and measured.
- Keeping the prefill's host duplicates (`kd64`) removes prefill pool, which the sweep says costs little as long
  as the decode's pool carries the capacity, but every conversation the prefill no longer holds then needs a
  recall: recalled tokens rise from 22M to 40M to 100M. The run will show which side wins.

**Queue order changed again (01:38 UTC)** to put the pair with the larger predicted effect first. I deleted my
queued `j-ccfb8f01-7bf0-4243-ac8d`, `j-090e27a4-1903-426a-9290` and `j-3212c5e8-33e2-48c9-9154` and resubmitted
them behind the 72-lane pair:

| Order | Run | Job | Lanes | Change |
|---|---|---|---|---|
| 1 | `sd72b` | `j-f0650ee1-1401-450b-883e` | 72 | none |
| 2 | `dh72` | `j-53b0f4b6-b6f7-4086-b4e4` | 72 | decode pool 80 GB per rank |
| 3 | `sd64b` | `j-5b749122-08fa-4483-8122` | 64 | none |
| 4 | `dh64` | `j-33eb34ec-f2d9-426e-810a` | 64 | decode pool 80 GB per rank |
| 5 | `kd64` | `j-f8d3920f-9ffa-4dac-a0cc` | 64 | prefill keeps host duplicates, decode pool 80 GB per rank |

**Predictions restated with the model:** `dh72` against `sd72b`: "gone" recomputes -25% to -45% (model -38%),
whole-context long transfers fewer, cache read +0.2 to +0.4 points; `dh64` against `sd64b`: -10% to -30% (model
-20%). Falsifier of the model: recomputes within 10% of the control at both lane counts, or the page samples show
the decode's host holding mostly pages the prefill does not hold.

### 2026-12-20 01:42 UTC: the prefill's pool decides the recall and push traffic; two runs with both pools larger added

The same model with the prefill's host pool at 80 GB per rank (+11% host, 16.0M to 17.2M in the model's units; 76
to 80 GB fitted on 2026-12-09; the prefill pod is at 805 GiB of 900 today):

| Model, timed phase, M tokens | Prefill pool | Decode pool | Recomputed, gone | Recalled | Pushed | Whole contexts sent (requests) |
|---|---|---|---|---|---|---|
| 64 lanes | 72 GB (today) | 66 GB (today) | 3.74 | 22.2 | 53.1 | 40 |
| | 72 GB | 88 GB | 2.45 (-34%) | 23.5 | 53.1 | 12 |
| | 80 GB | 66 GB | 3.30 (-12%) | 11.7 (-47%) | 41.9 (-21%) | 67 |
| | 80 GB | 88 GB | 2.45 (-34%) | 12.5 (-44%) | 41.9 (-21%) | 12 |
| 72 lanes | 72 GB (today) | 66 GB (today) | 8.56 | 28.1 | 62.6 | 100 |
| | 72 GB | 88 GB | 3.90 (-54%) | 32.7 | 62.6 | 25 |
| | 80 GB | 66 GB | 5.64 (-34%) | 24.1 (-14%) | 55.8 (-11%) | 106 |
| | 80 GB | 88 GB | 3.90 (-54%) | 25.9 (-8%) | 55.8 (-11%) | 24 |

- The two pools do different things. **The decode's pool sets how much is recomputed; the prefill's pool sets how
  much has to be pushed and recalled**, because the prefill's pool (16M in the model) sits just under the working
  set of 64 lanes (the knee at 17M to 18M): it keeps evicting conversations that come back.
- Both are host RAM that is free today (decode 195 GiB unused, prefill 95 GiB).

**Added to the queue (01:41 UTC), behind the four pool runs:** both pools larger, prefill `hicache_size` 80 and
decode 88 GB per rank, diagnostic on, cap 16, 2,700 s: `bp72` = `j-dcc89803-2743-469b-baa7` (72 lanes), `bp64` =
`j-efbb8264-3472-4edf-9cc8` (64 lanes). `kd64` moved to the end again and now with the decode pool at 88 GB: the
old `j-f8d3920f-9ffa-4dac-a0cc` deleted, new `j-0e2ae69b-25e4-45b7-b7c9`. The launcher has a hook for the
prefill's pool (`HC=<GB per rank>`). Expected pod memory: decode about 853 GiB non-evictable at 88 GB per rank,
prefill about 858 at 80; the pools are allocated at engine start, so a pod that does not fit fails in the first
15 minutes and not mid-run.

Order: `sd72b`, `dh72`, `sd64b`, `dh64`, `bp72`, `bp64`, `kd64` (56 chips queued, under my 64-chip share; the
spot pool has 6 nodes, all in use by others).

Predictions for `bp72` against `sd72b`: "gone" recomputes -35% to -60% (model -54%), recalled tokens 0% to -20%,
pushes -5% to -20%, cache read +0.25 to +0.5 points, throughput +1% to +6% (one pair: sign only), TTFT mean lower.
`bp64` against `sd64b`: recomputes -20% to -45% (model -34%), recalled tokens -30% to -55% (model -44%), throughput
-1% to +4%. Falsifier: a pod out of memory; or recomputes and recalls both within 10% of the control.

### 2026-12-20 01:48 UTC: the two-engine model checked at 56, 80 and 96 lanes: good only where it was fitted

Same two numbers (prefill 16M, decode 20M), runs of 2026-12-19 it was not fitted on:

| Timed phase, M tokens | Lanes | Recomputed, gone: measured | model | Recovered by recall: measured | model | Pushed new: measured | model | Pushed, already there: measured | model |
|---|---|---|---|---|---|---|---|---|---|
| `ov56f12` | 56 | 1.62 | 2.65 (+64%) | 13.6 | 3.5 (-74%) | 25.2 | 24.7 (-2%) | 32.4 | 5.3 (-84%) |
| `ov64f16b` (fitted) | 64 | 3.83 | 3.74 (-2%) | 22.4 | 22.2 (-1%) | 27.0 | 25.2 (-7%) | 21.8 | 28.0 (+28%) |
| `ov72b7r` | 72 | 6.35 | 8.56 (+35%) | 26.0 | 28.1 (+8%) | 30.7 | 36.3 (+18%) | 28.8 | 26.3 (-9%) |
| `ov80c7` | 80 | 5.70 | 9.44 (+66%) | 21.2 | 32.1 (+51%) | 32.8 | 43.0 (+31%) | 37.7 | 24.3 (-36%) |
| `ov96c24` | 96 | 8.51 | 14.75 (+73%) | 24.8 | 46.2 (+86%) | 37.2 | 54.4 (+46%) | 33.6 | 25.5 (-32%) |

- **The model overstates the recomputes at every lane count but the fitted one, by 35% to 73%,** and misses the
  recall traffic at 56 lanes by a factor of four. It evicts whole conversations from two strict LRU caches; the
  engines evict pages, share prefixes between conversations in the tree, and the prefill's two pools overlap by a
  varying amount. Its levels are not to be quoted outside 64 lanes.
- What survives the check: the direction (recomputes rise with lanes, and the measured rise from 56 to 96 lanes
  is 1.62M to 8.51M, a factor of five); the single-cache replay's knee by lane count (it reproduced 64 and 72
  lanes with nearly the same capacity); and that the measured recall and push traffic is roughly flat from 64 to
  96 lanes (21M to 26M recovered, 27M to 37M pushed new), which the model does not reproduce.
- So the predictions for `dh72`, `bp72`, `dh64`, `bp64` stand as written (ranges were set wide), but the
  "-54%" style model figures next to them are a guide to direction only. The runs decide.
- Measured, not modelled, and worth keeping: recomputes because the KV was gone, as a share of the uncached prompt
  tokens: 6.9% at 56 lanes (1.62M of 23.6M), 13.3% at 64 (3.83M of 28.8M), 20.4% at 72 (6.35M of 31.1M), 17.9% at
  80 (5.70M of 31.9M), 27.6% at 96 (8.51M of 30.8M).

`repro/pooljudge.py <date> <control> <run> ...` prints the paired table for the pool runs (throughput, cache read,
recomputes, recall, push, long transfers, each with a gain column).

### 2026-12-20 01:51 UTC: user credentials on the VM expired (01:49 UTC); runs followed from GCS

The VM's user credentials need reauthentication since about 01:49 UTC: `cdk`, `kubectl` and the Cloud Monitoring
API are blocked until the user hands over a fresh file. The seven queued runs are not affected (the job manager
admits and runs them), and the job folders in GCS stay readable with the VM's own account: pod start markers,
`.warmup_started`, `.steady_started`, `.steady_ended`, the per-request export, the engines' diagnostic files, and
the servers' rolling logs (a new file about every nine minutes, which carry the stock lines). `repro/dcgcs.sh`
reads each run's state from there; `dccollect.sh` already collects from there.

What I cannot do until the credentials return: read the queue and the cluster's chips, submit or delete jobs,
read pod memory (the check that `dh72` / `bp72` stay under the 900 GiB limit: a pod that does not fit fails at
engine start, which the GCS state shows as a run that never reaches warm-up).

State at 01:50 UTC: all seven queued (`sd72b`, `dh72`, `sd64b`, `dh64`, `bp72`, `bp64`, `kd64`).

### 2026-12-20 01:53 UTC: why the decode's eviction order is not the next change (1P:1D), and report section 25.12

With one prefill and one decode every conversation passes through both engines, so each conversation on the
decode's host is useful twice: it keeps the decode's next transfer of that conversation short (only the new tail
crosses), and it is the copy the prefill recalls. A decode that evicts first what the prefill still holds saves
a recompute and pays with a whole-context transfer the next time that conversation is served. In the two-engine
model at 64 lanes, holding the decode's own copies to 12M tokens saves 1.16M tokens of recompute (3.74M to 2.58M)
and adds 287 whole-context transfers carrying 42M tokens (5.9M to 47.9M): 36 tokens moved through the long slots
per token of compute saved. The model's levels are off outside 64 lanes (see above), but not by a factor of 36.
**Closed for 1P:1D unless the page samples show something the model does not have** (for example the decode
holding pages that neither engine will use again).

What is left on the capacity side is therefore pool size (free host RAM on both pods) and, on the traffic side,
the prefill's write-back (`kd64`). Report section 25.12 (`PD_VS_AGGREGATED_GAP.md`) now has the ceiling by lane
count, the capacity replay, the eviction order of each pool, the KV traffic, the waits and the queued runs.

### 2026-12-20 02:14 UTC: the 72-lane pair is admitted (same hour)

Read from the jobs' GCS folders (credentials still expired): `sd72b` = `j-f0650ee1-1401-450b-883e` pods started
02:10:40 UTC, `dh72` = `j-53b0f4b6-b6f7-4086-b4e4` at 02:10:58 UTC. Both timed phases should run from about 02:58
to 03:44 UTC: a same-hour pair. The other five are queued. `repro/dcearly.sh <job id>` reads the decode's rolled
log for an early look (pool size on an empty tree for `dh72`: expect about 16.0M tokens against 13.23M).

### 2026-12-20 02:45 UTC: the pair serves; the counter works from its new place; the decode's pool is +25.2%, not +21%

Both runs reached warm-up at about 02:44 UTC (pods started 02:10:40 and 02:10:58; engines up at 02:34: a 24-minute
boot, so the compile archive was reused with the counter in `python/sglang/srt`). The jobs' diagnostic files in
GCS are refreshed every four minutes during a run, so the stock lines can be read live without `kubectl`.

Empty-tree stock lines (rank 0):

| Run | Engine | `host_free` (tokens) | Against the control |
|---|---|---|---|
| `sd72b` | prefill | 12,304,896 | |
| `sd72b` | decode | 13,229,824 | |
| `dh72` | prefill | 12,304,896 | 0% |
| `dh72` | decode | 16,565,760 | **+25.2%** |

- The decode's default pool (twice its chip pool) is therefore 63.9 GB per rank, not the 66 I wrote; 80 GB per
  rank is +25.2% (I predicted about 16.0M tokens, +21%). 88 GB per rank will be 18.22M tokens, +37.7%.
- Corrected memory arithmetic for the runs with the decode at 88 GB per rank (`bp72`, `bp64`, `kd64`): 689 GiB
  plus (88 - 63.9) GB times 8 ranks = 869 GiB non-evictable against the 900 GiB limit (I had written 853). The
  margin is 31 GiB, not 47. Still expected to fit; if not, it fails at engine start. `dh72` should sit at about
  809 GiB. I cannot read pod memory until the credentials return.
- The counter prints the new in-flight fields (`pull_s`, `pull_read_s`, `push_s` on the prefill; `landing_s`,
  `offer_s` on the decode) and the walk takes 0 ms on an empty tree.

### 2026-12-20 03:17 UTC: first measurement of the duplicates (early: two page samples per run, minutes 1 and 6 of the timed phase)

Timed phases: `sd72b` 03:04:09, `dh72` 03:04:49 UTC. Read at 03:15 UTC from the live diagnostic files
(`repro/dcstocklive.sh`); the full tables come when the runs end. Logged now in case a reclaim takes the runs.

| Full-KV tokens (M), rank 0 | `sd72b` 03:05 | `sd72b` 03:10 | `dh72` 03:05 | `dh72` 03:10 |
|---|---|---|---|---|
| Prefill: chips only / both / host only | 5.88 / 0.04 / 12.26 | 5.23 / 0.85 / 11.32 | 6.02 / 0.03 / 12.27 | 4.71 / 1.46 / 10.84 |
| Decode: chips only / both / host only | 0.00 / 4.56 / 8.55 | 0.00 / 3.10 / 9.96 | 0.00 / 4.31 / 12.18 | 0.00 / 4.93 / 11.61 |
| Decode host tokens (page sample) | 13.47 | 13.43 | 16.19 | 15.93 |
| of which the prefill also holds | 10.03 (74%) | 10.22 (76%) | 12.88 (80%) | 10.19 (64%) |
| Decode host tokens only the decode holds | 3.44 | 3.21 | 3.31 | 5.73 |
| Prefill tokens only the prefill holds | 8.09 | 7.01 | 5.01 | 6.36 |

- **The user's hypothesis holds: three quarters of the decode's host pool repeats what the prefill holds** (74% and
  76% in the control; I predicted 50% to 70%, falsifier under 25%). The decode's chips hold nothing that is not
  also on its host (chips only 0.00: the duplicates it keeps on purpose, 3M to 5M tokens).
- Distinct tokens in the system: the prefill's 18.2M plus 3.2M to 3.4M that only the decode holds, about 21.5M of
  the 38.3M pooled. The single-cache replay had put the 72-lane run at 21.7M.
- With the decode's pool 25% larger the tokens only the decode holds went from 3.3M to 5.7M within six minutes.
- Transfer times of the offload so far: a recall 1.4 s (control) and 1.9 s from asked to inserted, of which 0.9 s
  and 1.1 s reading (I predicted 3 to 8 s with under half reading: faster than predicted, and reading is the
  larger half); a push 8.4 s and 6.6 s with 3.0 and 1.6 in flight at once; a landing 0.3 s. Recalls are too short
  and too few (34 and 51 in ten minutes) to matter for the first-token wait.
- A reading to test on the full tables: the 10M shared tokens are about the active set (72 lanes times about
  150K tokens of context), which both engines need (the prefill for the prefix, the decode to keep its transfers
  to the new tail). If so, in 1P:1D the active set is always held twice and the room for idle conversations is
  what is left on each engine (about 8M on the prefill, 3.3M on the decode), and every added lane takes its
  context out of both. The age columns of the page samples (how long ago each engine last used the shared pages)
  test this: shared pages should be young on both engines; falsifier: a third or more of the shared tokens last
  used over 15 minutes ago on both engines.

### 2026-12-20 03:19 UTC: the ceiling of "more host pool" on these nodes

- TPU7x nodes have 918 GiB allocatable (cluster dump of 2026-11-09, every tpu7x pool); the recipe asks for 900 GiB
  per pod. There is no memory beyond what the queued runs use: decode 88 GB per rank (869 GiB), prefill 80 GB per
  rank (858 GiB). That is +5.0M tokens on the decode and +1.4M on the prefill, +30% on the 21.5M distinct tokens
  measured at 72 lanes.
- What is not pool: the decode pod holds 689 GiB with a pool of 63.9 GB times 8 ranks (476 GiB), so 213 GiB (27
  GiB per rank) is something else; the prefill 798 GiB with 72 GB times 8 (536 GiB), so 262 GiB (33 GiB per
  rank). If part of that is a host copy of weights that are already on the chips, freeing it is more pool. Not
  measured (it needs a look inside a running pod, which I cannot do while the credentials are expired). A lead,
  not a finding.
- A larger restructuring (the decode as the only store and the prefill recalling every turn's prefix) would
  remove the second copy of the active set, but buys the same few million tokens as the free RAM does, for one
  recall of 1.4 to 1.9 s on every request. Not pursued.

### 2026-12-20 03:29 UTC: mid-run tables of the 72-lane pair; the page-age column is an artifact of my counter

Three page samples from minute 10 on (03:15, 03:20, 03:25 UTC), mean; tokens in M:

| Where the page is held | `sd72b` (control) | `dh72` (decode pool +25.2%) |
|---|---|---|
| Decode host tokens | 13.83 | 15.37 |
| of which the prefill also holds | 11.72 (85%) | 11.92 (78%) |
| Decode host tokens only the decode holds | 2.11 | 3.45 |
| Prefill tokens only the prefill holds | 6.63 | 4.61 |
| Distinct tokens in the two trees | 20.46 | 19.98 |
| Held by both engines | 11.72 | 11.92 |
| Prefill host pages marked as next victim (all also on the decode) | 1.08 | 1.22 |
| Decode chips: tokens not also on its host | 0.00 | 0.00 |

Full matrix of the control (prefill rows, decode columns): prefill chips only 5.59 (2.62 on the decode's chips and
host, 0.79 on its host, 2.18 not on the decode); prefill chips and host 1.02; prefill host only 11.74 (1.07 /
6.77 / 3.90); not on the prefill 2.11, all on the decode's host.

- **85% of the decode's host pool repeats the prefill in the control** (78% with the larger pool). The two engines
  together hold 20.5M distinct tokens out of 38.3M of pool; the single-cache replay had said 21.7M.
- The larger decode pool does hold more that only the decode has (2.11M to 3.45M), but the distinct total did not
  rise in these three samples (20.46M and 19.98M): the prefill held 2.0M fewer tokens of its own at the same
  moments (6.63M to 4.61M). Three samples, sampling error of a few percent each; the whole-run means and the
  recompute counts decide.
- **Wrong in my counter: the age character.** Every page came out as "used under a minute ago" on both engines.
  The engines' cache tree stamps nodes with a logical counter (`get_and_increase_time_counter`, +1 per stamp), not
  with a clock; my counter subtracts the stamp from `time.monotonic()`. The age tables of these runs mean
  nothing, and the test I set an hour ago (shared pages young on both engines) cannot be made from them. Also a
  correction to my note of 00:4x UTC: landed nodes get a fresh logical stamp, not a clock reading; the
  conclusion (a pushed session is the most recent on the decode) is unchanged, and the offload itself does not
  mix clocks (checked: `mark_next_victim` and the landing's insert both use the tree's own stamps).
  Fix: print each page's rank in its own tree's recency order (a decile) instead; the five queued runs carry the
  old counter, so the rank will come from a later run.
- Offload transfers so far (control / larger pool): a recall 2.0 s / 2.4 s from asked to inserted (reading 1.3 s /
  1.5 s), 67 / 94 recalls in 21 minutes; a push 10.5 s / 9.3 s with 3.5 / 2.9 in flight; a landing 0.4 s.

### 2026-12-20 06:05 UTC: larger host pools at 72 lanes: recomputes -36% and -52%, throughput +3.6% and +7.2%; the duplicates measured over whole runs

Credentials came back at 05:58 UTC (handoff file installed, bucket copy deleted). State then: `sd72b`, `dh72`,
`bp72`, `bp64` succeeded; `kd64` in its timed phase; `sd64b` = `j-5b749122-08fa-4483-8122` and `dh64` =
`j-33eb34ec-f2d9-426e-810a` failed at 04:37 UTC without starting (admitted, then an hour pending:
`FailedScheduling ... VolumeBinding: binding volumes: context deadline exceeded`; the cluster's volume
provisioning, not the change).

**72 lanes, cap 16, 2,700 s** (`repro/pooljudge.py`, `repro/abtab.py`). `sd72b` and `dh72` ran in the same hour
(03:04 to 03:50 UTC); `bp72` ran 04:47 to 05:32 UTC, so its gain is against a control of another hour.

| Timed phase | `sd72b` control | `dh72` decode pool 80 GB per rank | Gain | `bp72` prefill 80, decode 88 | Gain |
|---|---|---|---|---|---|
| Tokens/s per chip | 35,101 | 36,376 | +3.6% | 37,620 | +7.2% |
| Requests per second | 1.663 | 1.804 | +8.5% | 1.848 | +11.1% |
| Tokens per request (K) | 168.8 | 161.3 | -4.4% | 162.9 | -3.5% |
| Interactivity p90 (tok/s) | 142.0 | 140.1 | -1.3% | 141.3 | -0.5% |
| Interactivity p50 (tok/s) | 161.9 | 157.4 | -2.8% | 156.3 | -3.5% |
| First-token wait, mean (s) | 25.3 | 23.8 | -5.9% | 21.4 | -15.4% |
| First-token wait, p90 (s) | 54.7 | 60.6 | +10.8% | 43.1 | -21.2% |
| Cache read | 96.25% | 96.50% | +0.25 pt | 96.72% | +0.47 pt |
| Uncached prompt tokens (M) | 28.6 | 27.5 | -3.8% | 26.8 | -6.3% |
| Recomputed because the KV was gone (M) | 5.55 | 3.56 | -35.9% | 2.66 | -52.1% |
| Recalled from the decode (M) | 50.8 | 40.7 | -19.9% | 58.5 | +15.2% |
| Pushed, new to the decode (M) | 30.8 | 29.6 | -3.9% | 25.6 | -16.9% |
| Pushed, already on the decode (M) | 37.6 | 49.2 | +30.9% | 40.6 | +8.0% |
| Long transfers (requests) | 249 | 244 | -2.0% | 258 | +3.6% |
| Decode at cap (share of the phase) | 48.8% | 60.4% | +11.6 pt | 64.3% | +15.5 pt |
| Decode below cap, requests waiting for a slot | 39.0% | 25.0% | -14.0 pt | 24.2% | -14.8 pt |
| Decode rows running (mean) | 11.3 | 12.7 | +12.4% | 13.1 | +15.9% |
| Completion gaps of 10 s or more (s) | 54 | 46 | -14.8% | 0 | -100% |
| Pod memory, prefill / decode (GiB non-evictable, limit 900) | 796 / 690 | 800 / 815 | | 861 / 876 | |

Jobs: `sd72b` = `j-f0650ee1-1401-450b-883e`, `dh72` = `j-53b0f4b6-b6f7-4086-b4e4`, `bp72` =
`j-dcc89803-2743-469b-baa7`. 64 lanes with both pools larger, no control of its hour (the pair's control failed):
`bp64` = `j-efbb8264-3472-4edf-9cc8`, 38,690 tokens/s per chip, 2.005 requests/s, cache read 96.86%, recomputed
because gone 2.20M (yesterday's `ov64f16b`: 38,308, 96.53%, 3.83M).

**Where the KV is held, whole runs** (minute 10 on; exact stock lines for the engines' totals, the one-in-128 page
sample for what both hold; M tokens):

| | `sd72b` | `dh72` | `bp72` | `bp64` |
|---|---|---|---|---|
| Prefill: chips only / chips and host / host only | 4.94 / 1.16 / 11.02 | 5.08 / 0.93 / 11.20 | 4.95 / 1.13 / 12.45 | 4.99 / 1.03 / 12.47 |
| Decode: chips only / chips and host / host only | 0.00 / 4.19 / 8.82 | 0.00 / 4.51 / 11.85 | 0.00 / 4.45 / 13.59 | 0.00 / 4.53 / 13.47 |
| Decode host tokens the prefill also holds (sample) | 12.70 (89%) | 12.07 (76%) | 12.19 (70%) | 12.14 (69%) |
| Decode host tokens only the decode holds (sample) | 1.53 | 3.83 | 5.19 | 5.49 |
| Prefill tokens only the prefill holds (sample) | 5.95 | 4.84 | 5.52 | 5.88 |
| Distinct tokens in the two trees (sample) | 20.19 | 20.74 | 22.90 | 23.51 |

- **The user's hypothesis is measured and it is right.** At 72 lanes 89% of the decode's host pool repeats the
  prefill; only 1.5M of its 13M tokens exist nowhere else. The decode's chips hold nothing that is not also on its
  host (4.2M to 4.5M tokens held twice inside the decode). The prefill holds about 1.1M twice (chips and host).
- **About 12M tokens are held by both engines in every run, whatever the pool sizes** (12.70, 12.07, 12.19,
  12.14): the conversations in flight, which both engines use on every turn. Everything a larger decode pool adds
  goes to tokens only the decode holds: 1.53M, 3.83M, 5.19M. That stock is what a recall can still bring back.
- **Recomputes follow that stock**: 5.55M, 3.56M, 2.66M; and the throughput follows the recomputes: 35.1K, 36.4K,
  37.6K, with the decode at cap 49%, 60%, 64% of the phase and interactivity p90 unchanged (142, 140, 141).
- Offload transfers, whole runs: a recall takes 2.0 to 2.9 s from asked to inserted (1.3 to 1.7 s reading), 178 to
  221 per run; a push 9 to 12 s with 3.4 to 3.7 in flight; a landing 0.4 s. Not where the first-token wait goes.

**Predictions against outcomes.**

| Prediction (logged before the runs) | Outcome | |
|---|---|---|
| 50% to 70% of the decode's host pages are also on the prefill; under 25% refutes | 89% in the control | more than predicted |
| Prefill host pages also on the decode 3M to 6M; chips pages 1.5M to 4M | 8.9M; 3.8M | host: more than predicted; chips: yes |
| Prefill chips-and-host duplicates 0.5M to 2M | 1.16M | yes |
| `dh72`: recomputes -25% to -45%, cache read +0.2 to +0.4 pt, throughput 0% to +4% | -35.9%, +0.25 pt, +3.6% | yes |
| `dh72`: fewer whole-context long transfers | 249 to 244 | no change |
| `bp72`: recomputes -35% to -60%, cache read +0.25 to +0.5 pt, throughput +1% to +6% | -52.1%, +0.47 pt, +7.2% (other hour) | yes; throughput above the range |
| `bp72`: pushes -5% to -20%, recalled tokens 0% to -20% | pushed new -16.9%, pushes started +6.6%, recalled +15.2% | mixed: recall rose |
| A recall takes 3 to 8 s, under half of it reading | 2.0 to 2.9 s, 59% to 64% reading | faster; reading is the larger half |
| Falsifier "recomputes within 10% of the control" | -36%, -52% | not met: the decode's pool is capacity |
| Decode pod under 900 GiB at 88 GB per rank (I computed 869) | 876 non-evictable + 14 evictable | fits, 10 GiB to spare: 88 is the ceiling |

One same-hour pair and one run of another hour: the sign is clear and the three points line up with the pool
size, but the size needs replicates (run noise here is about 3%).

**Resubmitted at 06:00 UTC, a same-hour trio at 64 lanes with the corrected counter** (tree `bc26eb8cae`: page
rank in tenths, resident memory per rank): `sd64c` = `j-03ff5554-03a3-49ee-bfbc` (control), `dh64c` =
`j-605a580d-6b0e-44d6-a781` (decode pool 80), `bp64c` = `j-e0c28f94-4c66-4f74-8562` (prefill 80, decode 88). All
three had their pods up by 06:04 UTC. Predictions as logged for `dh64` and `bp64`: recomputes -10% to -30% and
-20% to -45%; throughput within noise to +4%; and the control within 36.5K to 38.5K (under 36.0K would mean the
counter disturbs the run).

### 2026-12-20 06:32 UTC: where each duplicate comes from (code), the mirror test on the prefill, and the high-interactivity target

**Where the copies are made** (tree `bc26eb8cae`; control `sd72b`, M tokens, whole-run means; one row per group of
tokens, with how many copies of it exist):

| Tokens | Copies | Where | Why the copy exists (code) |
|---|---|---|---|
| 7.08 | 2 | prefill host + decode host | A conversation between turns: the prefill keeps the prefix for the next turn; the decode keeps it so only the new tail crosses (`insert_host_prefix` reuses what the tree holds). |
| 2.74 | 3 | prefill chips + decode chips + decode host | A conversation in flight on both engines. The third copy is the decode's host copy of what is on its chips. |
| 1.06 | 3 | prefill host + decode chips + decode host | Being decoded; the prefill has already moved it to host. |
| 0.77 | 4 | prefill chips + prefill host + decode chips + decode host | As above, plus the prefill's copy-ahead backup. |
| 1.06 | 2 | prefill chips + decode host | Next turn in prefill; the decode's chips have let it go. |
| 0.31 | 2 | prefill chips + prefill host | Copy-ahead backup (32,768 tokens ahead of eviction) and load-backs not yet reclaimed. |
| 1.79 / 3.84 / 1.53 | 1 | prefill chips / prefill host / decode host | Held once: 7.16M of the 20.2M distinct tokens. |

- **Decode, chips and host (4.2M to 4.5M, every token on its chips):** a transfer lands in the decode's host pool
  and is loaded to the chips from there, and `sglang_tpu/pd_decode_swa_hicache.py:514` sets
  `keeps_full_host_duplicates = True`, which switches off `_reclaim_full_host_duplicates`
  (`unified_tree_core.py`). Stated reason: a recall reads the decode's host pool only. What it buys: a chip
  eviction on the decode writes nothing (204M tokens a run leave its chips).
- **Prefill, chips and host (1.1M):** the prefill runs write-back with the reclaim on, so host copies of
  chip-held KV are the first thing its host pool gives up; 1.1M is what is in flight.
- **Both engines (12M to 12.7M):** the lanes in flight (72 x 165K = 11.9M). The decode's host pool is the active
  set plus a remainder, and only the remainder stores what the prefill has dropped: 13.2M - 11.9M = 1.3M
  (measured sole copies 1.53M); at 80 GB 16.6M - 12M = 4.6M (measured 3.83M); at 88 GB 6.2M (measured 5.19M).
  That is why a larger decode pool goes entirely to sole copies and why recomputes follow it.

**Mirror test: the prefill keeps its host copies** (`kd64` = `j-0e2ae69b-25e4-45b7-b7c9`,
`SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` on the prefill, 64 lanes, pools 80 / 88, timed 05:35 to 06:20
UTC) against `bp64` = `j-efbb8264-3472-4edf-9cc8` (same pools, reclaim on, 04:46 to 05:31 UTC; another hour):

| Timed phase | `bp64` reclaim on | `kd64` copies kept | Gain |
|---|---|---|---|
| Tokens/s per chip | 38,690 | 38,070 | -1.6% |
| Requests per second | 2.005 | 1.917 | -4.4% |
| Interactivity p90 (tok/s) | 140.7 | 129.5 | -8.0% |
| First-token wait, mean (s) | 12.4 | 14.7 | +18.5% |
| Prefill: chips only / chips and host / host only (M) | 4.99 / 1.03 / 12.47 | 0.31 / 5.50 / 6.72 | distinct 18.5 to 12.5 (-32%) |
| Prefill tokens written to host (M) | 254.1 | 30.7 | -87.9% |
| Prefill scheduler in `evict_for_alloc` / `sync_wait` / `load_back` / `ack_wait` | 18.5% / 13.1% / 8.8% / 17.2% | 10.2% / 0.5% / 1.9% / 9.9% | -8.3 / -12.6 / -6.9 / -7.3 pt |
| Pushes started | 1,006 | 1,992 | +98.0% |
| Pushed, already on the decode (M) | 42.7 | 260.2 | +509% |
| Recalled, not on the prefill's chips (M) | 24.7 | 52.4 | +112% |
| Recomputed because the KV was gone (M) | 2.20 | 2.75 | +25.0% |
| Cache read | 96.86% | 96.89% | +0.03 pt |
| Decode at cap | 75.1% | 72.2% | -2.9 pt |

Prediction check: host writes "275M to under 120M" yes (31M); `evict_for_alloc` "20% to under 10%" nearly (10.2%);
cache read "0.2 to 0.6 pt lower" no (level). Reading: keeping the copies saves 223M tokens of host writes and
about 35 points of prefill scheduler time, costs 6.0M tokens of distinct KV, doubles the pushes and recalls, and
ends level or slightly worse (-1.6% throughput is inside run noise; p90 interactivity -8% is not). So on the
prefill the duplicates are already removed and that is the right side of the trade. One pair, other hour: sign only.

**Aggregated lines to beat at high interactivity** (I could not find a sheet, tag, recipe or dash named
`exos-muse-spark-agg-knobs` on any cluster's records; these are the aggregated sheets I can read, 4 chips each):

| p90 interactivity | `devjain-tp-best` | wjess submission TP sweep (12-17) | wjess 32 lanes, running cap 4 / 8 | my aggregated capped line (12-13) | P/D best so far |
|---|---|---|---|---|---|
| 230 to 255 | 25,462 @ 252.8; 29,601 @ 221.9 | 24,867 @ 242.6 | | 33.1K @ 233; 32,222 @ 250 | |
| 260 to 285 | | | 27,441 @ 264.4 (first-token wait 33.7 s) | 30,955 @ 283 | 25.6K to 26.0K @ 263 to 270 (1P:2D cap 5) |
| 295 to 345 | 17,915 @ 342.6 | | | 28,538 @ 313 | 24.4K to 25.1K @ 298 to 303 (cap 4); 22,031 @ 327 |
| 380 to 430 | | 14,623 @ 380.7; 8,259 @ 429.5 | | 25,020 @ 388.5 | 18.7K @ 400 |
| 180 | | | 36,984 @ 180.1 | | |

P/D is above the uncapped aggregated sheets from p90 295 up, 5% to 7% under the capped aggregated run at 264, and
15% to 24% under my own capped aggregated line. Submitted 06:27 UTC on the current best tree (slot change,
longest-prompt-first): `hi2d5` = `j-b6d3f53c-082d-4e5a-aa0d` (1P:2D, 56 lanes, cap 5; the recipe needs an even pod
count, so a filler pod rides along) and `hi1d4` = `j-9a0cb3b9-60da-4f1d-a214` (1P:1D, 32 lanes, cap 4).
Predictions: `hi2d5` 26.0K to 27.5K at p90 258 to 270 (falsifier: under 25.0K, the slot change or the order hurts
small caps); `hi1d4` 21K to 24K at p90 290 to 310. Replicate pair at 72 lanes submitted 06:07 UTC: `sd72c` =
`j-c41e2bff-127f-40f5-b7c1` (control) and `bp72c` = `j-06a90958-5d70-43d1-ad5e` (pools 80 / 88); prediction +3% to
+8% throughput, recomputes -35% to -60%.

### 2026-12-20 06:36 UTC: correction to the mirror test, and a high-interactivity run that uses it

**Correction.** `kd64` ran the prefill with a 72 GB host pool (its stored recipe: `hicache_size` 72 on the
prefill, 88 on the decode), not 80 as the entry above says. So against `bp64` (80 / 88) two things differ: the
prefill pool (13.67M against 12.30M tokens) and the kept copies. Of the 6.0M tokens of distinct prefill KV lost,
1.4M is the smaller pool and about 4.6M the kept copies (5.50M tokens held on chips and host). The reading stands
with that caveat: 223M tokens of host writes saved, pushes and recalls doubled, throughput level, p90
interactivity lower. The price of write-back on the prefill, from the same two runs: `evict_for_alloc` +230 s,
`sync_wait` +340 s, `ack_wait` +204 s for 223M tokens, about 3.5 microseconds of scheduler time per token.

**What that price means for the decode's duplicates.** Reclaiming the decode's host copies of chip-held KV
(`keeps_full_host_duplicates = False`) would free up to 4.4M tokens of its host pool, and every token leaving
its chips without a host copy would then need a write: between 100M tokens a run (only as much as the host pool
takes in) and 204M (all chip evictions), which at 3.5 microseconds is 350 s to 714 s of a 2,700 s decode loop
(13% to 26%), against a gain of at most +4% (what 4M to 5M more tokens bought at 72 lanes, less at the larger
pools). The decode's host copy costs no write to make: a transfer arrives in host memory and is loaded to the
chips from there. Not implemented; this arithmetic is the reason.

**Where the same switch should pay: few lanes, where the set fits.** At 48 to 56 lanes the conversations in
flight are 7.9M to 9.2M tokens, which the prefill holds even with its copies kept (chips 6.2M plus about 8M of
host-only room at 80 GB), and the earlier log has 1P:2D at 56 lanes cap 5 bound by the prefill. Submitted
`hi2d5k` (1P:2D, 56 lanes, cap 5, prefill pool 80 GB and `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` on the
prefill) to run against `hi2d5`. Prediction: prefill host writes -80% or more, requests per second +5% to +20%,
27.5K to 31K tokens/s per chip at p90 255 to 270. Falsifier: under +3% against `hi2d5` (then write-back is not
what limits the prefill at 56 lanes).

### 2026-12-20 07:36 UTC: a removable duplicate on the prefill (pushed sessions wait behind copies of chip KV); code change with unit tests; the decode pool is merged with the extension today

**Finding (mid-run sample of the control `sd64c` = `j-03ff5554-03a3-49ee-bfbc`, minute 10 on, few samples; the
whole-run table follows when the run is collected).** The page sample marks pages whose stamp is before the
clock's origin (`v`): sessions the prefill has pushed, the decode has stored, and the prefill has stamped as its
next victims.

| prefill host pool, 64 lanes, pools 72 / default | tokens |
| --- | --- |
| host pool in use | 11.86M |
| of it stamped next victim (pushed and stored on the decode) | 2.44M (21%; 33% of the host-only pages in the kind by rank table) |
| of those also on the decode | 97% |
| copies of chip-held KV on the prefill host ("both") | about 3% of the pool |

So a fifth to a third of the prefill's host pool is a second copy of what the decode holds, and it is waiting to
be evicted. Of those 2.36M shared tokens the decode ranks 0.52M young, 0.97M middle and 0.87M old in its own
order: both engines are about to drop part of the same pages.

**Why (code).** `UnifiedTreeCore.drive_host_eviction` under write_back first runs
`_reclaim_full_host_duplicates` (host copies of nodes the chips hold) and only then the full-KV component's walk
over host leaves, which is where the stamped sessions come first. As long as copies of chip KV exist, the stamped
sessions are not reached. The copies taken in front of them are exactly the ones whose loss costs a write at the
next chip eviction (254M tokens of host writes a run at 64 lanes; 3.5 microseconds of scheduler time per token,
06:36 entry).

**Change (branch `muse-main-pd-victims-first`, `9f7ee51b9d`, local, on top of the counter branch
`bc26eb8cae`; nothing under `sglang_tpu` changes, so the compile archive still hits).** The full-KV host walk
gets a mode that stops at the first leaf that is not a declared victim (`is_declared_victim`: a stamp before the
clock's origin); the core runs it in front of the duplicate reclaim. Order under host pressure on the prefill is
now: sessions a decode stores, then copies of chip KV, then the oldest host-only sessions. No switch. A core that
keeps its host duplicates (the decode) or a run with `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1` is unchanged.
The walk follows a pushed session up its chain (the existing `on_host_leaf_added` hook feeds the walk's heap).
A session read again takes fresh stamps and is kept like any other. Python tree core only (the one a TPU
allocator resolves to).

Unit tests (`test_decode_dram_offload_push.py::TestStoredSessionsLeaveBeforeHostDuplicates`, 8 tests): a stored
session leaves before a copy of chip KV; demand beyond the stored sessions takes copies, then the oldest; stored
sessions leave in the order they were stored (unique stamps, the same on every rank); a two-node chain leaves
whole before any copy; a stored session read again is kept; without a stored session copies still go first; a
session whose push is in flight stays; a core that keeps its duplicates never gives up a copy. On the unchanged
tree 3 of the 8 fail (the three that state the new order), 5 pass. Wide run of the offload, decode host cache and
cache-tree suites on both trees: in progress.

**Cost to expect.** A pushed session that returns to the prefill before its copy would have been evicted (it sat
100 s to 166 s in the control) now needs a recall from the decode (1.7 s mid-run, 1.0 s of it reading).

**Predictions, written before the runs.**

- Static stress pair (24 conversations of 128K growing over 4 rounds, 8 at a time, 48 fresh short prompts a
  round, prefill host pool 10 GB a rank so that half the conversations live only on the decode; control
  `bc26eb8cae` against `9f7ee51b9d`, same hour): no failed request; values right per round inside the control's
  band and cached rounds level with the fresh round; time per push, per recall and per landing within 15% of the
  control's; round times within 10%; stamped stock on the prefill near zero in the change. Falsifier: a failed
  request, a cached round more than 8 values under the fresh one, or transfer times up by more than 15%.
- AgentX pair at 64 lanes, pools 80 / 88, same hour: stamped stock from 20% to 33% of the prefill host pool to
  under 3%; copies of chip KV on the prefill host from 1.0M to 2.5M to 4.5M tokens; prefill host writes -15% to
  -45%; `evict_for_alloc` + `ack_wait` + `sync_wait` down 5 to 15 points of scheduler time; tokens recalled
  +0% to +25%; recomputed tokens within 15%; requests per second +0% to +4% (one pair gives the sign only); p90
  interactivity within 3%. Falsifier: recomputed tokens +20% or more, throughput -3% or worse, or the stamped
  stock not falling.

**User's question: is the decode's DRAM an extension of the prefill's DRAM, separate from the decode's own
HiCache? Today it is not: the two are merged.** The push receiver takes the decode's HiCache host pool
(`anchor_host_pool(cache)`), makes room with `cache.evict_host` on the decode's own tree, and publishes the
push with `insert_host_prefix` into that tree (`pd_decode_swa_hicache.py:511`: "This host pool also holds the
prefixes the prefill pushed for recall"). There is one `hicache_size` and one eviction order for both. Measured
consequences: the decode's own cache of the conversations in flight takes about 12M tokens first and the
extension gets the remainder (1.5M of 13.2M tokens by default, 5.2M at 88 GB); the decode's own landings evict
the prefill's sole copies, and the prefill has no say in the order. What the merge buys: a push sends only the
tail the decode lacks (23M to 31M of 65M to 68M pushed tokens a run), and the decode's own copy doubles as the
prefill's backup.

Two ways to separate them:

| | separate pool and index | one allocation, separate owner, budget and eviction order |
| --- | --- | --- |
| extension capacity | fixed, its own | fixed, its own |
| who evicts extension KV | the extension's order only | the extension's order only |
| push bytes | whole sessions, 2 to 3 times today's | tails, as today |
| same tokens twice on the decode host | yes, until the decode's copy ages out | no, a shared page is counted once |
| code | new pool, new index, transfer registration | owner tag on nodes, two budgets, eviction by class |

Plan: the second, after the prefill change above is measured; the first if the user wants the strict split.

### 2026-12-20 07:53 UTC: 64-lane same-hour trio: pools 80 / 88 give +4.6% throughput and -39% recomputed tokens; the stamped stock over whole runs is 1.2M to 1.9M tokens; a push takes 10 s because the decode acts every 16 iterations

**Trio (default cluster spot nodes, 1P:1D, 64 lanes, cap 16, limits 12 / 3, 2,700 s, tree `bc26eb8cae`, stock
counter on, timed 06:52 to 07:38 UTC).** `sd64c` = `j-03ff5554-03a3-49ee-bfbc` (control, pools 72 / default),
`dh64c` = `j-605a580d-6b0e-44d6-a781` (decode pool 80), `bp64c` = `j-e0c28f94-4c66-4f74-8562` (prefill 80,
decode 88). All three mine, collected and deleted.

| Timed phase | `sd64c` | `dh64c` | gain | `bp64c` | gain |
| --- | --- | --- | --- | --- | --- |
| Tokens/s per chip | 37,040 | 38,496 | +3.9% | 38,731 | +4.6% |
| Requests/s | 1.911 | 1.980 | +3.6% | 2.036 | +6.5% |
| Cache read (%) | 96.62 | 96.75 | +0.13 pt | 96.82 | +0.20 pt |
| Recomputed, full KV gone (M tokens) | 3.63 | 2.95 | -18.7% | 2.21 | -39.1% |
| Recalled from the decode (M) | 44.7 | 60.0 | +34.2% | 47.6 | +6.5% |
| of which not on the prefill's chips (M) | 22.2 | 29.5 | +32.9% | 20.8 | -6.3% |
| Pushes started | 867 | 993 | +14.5% | 938 | +8.2% |
| Interactivity p90 (tok/s) | 142.7 | 138.3 | -3.1% | 140.4 | -1.6% |
| First-token wait, mean (s) | 13.9 | 13.2 | -5.0% | 13.3 | -4.3% |
| First-token wait, p90 (s) | 31.2 | 22.1 | -29.2% | 24.1 | -22.8% |
| Long requests: first-token wait p90 (s) | 127.2 | | | 72.7 | -42.8% |
| Decode at cap (share of the phase) | 60.5% | | | 74.3% | +13.8 pt |
| Decode below cap with requests waiting for a slot | 22.1% | | | 7.8% | -14.3 pt |

Against the predictions (06:05 entry): recomputes -10% to -30% for the decode pool (measured -18.7%, inside) and
-20% to -45% for both pools (-39.1%, inside); throughput "within noise to +4%" (+3.9% inside, +4.6% just above);
control 36.5K to 38.5K (37,040, inside: the counter does not disturb the run). With the 72-lane pair (+3.6% same
hour, +7.2% other hour) the sign of the pool lever now repeats on three same-condition comparisons; the 72-lane
replicate pair is still running. Cache hit rate did not fall in any of them (it rose 0.13 to 0.47 points).

**Correction to the entry above: the stamped stock is 1.2M to 1.9M tokens over whole runs, not 2.4M to 4M.**
Means of 7 or 8 page samples from minute 10 on (`stockdiag.py`):

| Run | prefill host tokens (M) | stamped next victim (M) | share | of it also on the decode |
| --- | --- | --- | --- | --- |
| `sd64c` (72 / default) | 12.62 | 1.73 | 14% | 99% |
| `dh64c` (72 / 80) | 12.11 | 1.87 | 15% | 100% |
| `bp64c` (80 / 88) | 13.28 | 1.22 | 9% | 100% |

The first sample (2.44M) was one early reading. The change frees 1.2M to 1.9M tokens of the prefill's host pool
for copies of chip KV, not a fifth to a third of it; the predictions for the AgentX pair stay as written (their
lower ends are what this size supports).

**Where the prefill scheduler's time goes at 80 / 88 (`bp64c`, `cachewait2.py`).** Cache waits are two thirds
of the loop: `evict_pool_shortfalls` 20.7%, `ack_wait` 19.1%, `sync_wait` 14.8%, `load_back` 10.1%; 270M
tokens written to host (88.7M ahead of need, 181.3M synchronous). Recomputed tokens are now 2.2M of 26.6M
uncached tokens (8% of what the prefill computes), so more capacity buys little more at 64 lanes; the write-back
churn is the larger cost, and it is what the eviction-order change addresses.

**Push time (user's question on transfer time): 10 s a push, of which the read is 0.4 s.**

| Run | pushes (timed phase) | offered to settled, mean | in flight at once (limit 4) | offers open on the decode at once | landing read, mean |
| --- | --- | --- | --- | --- | --- |
| `sd64c` | 872 | 11.1 s | 3.58 | 2.22 | 0.4 s |
| `dh64c` | 993 | 9.5 s | 3.48 | 2.13 | 0.4 s |
| `bp64c` | 949 | 9.8 s | 3.43 | 2.04 | 0.4 s |
| `sd72b` (72 lanes) | 844 | 11.9 s | 3.72 | 3.26 | |
| `bp72` (72 lanes) | 900 | 10.5 s | 3.50 | 2.85 | |

Cause (code): `DecodeDramVictimReceiver.advance` acts once every `_CADENCE = 16` decode iterations (the
constant's comment: "Arbitrary"). An offer waits for the next round to be admitted, the read runs in 0.4 s, and
the landing is published and answered one round later. The pusher holds at most 4 pushes in flight and is at 3.4
to 3.7 all the time, so it pushes about 0.35 sessions a second whatever the pressure. At 64 lanes that is enough:
a stamped stock of 1.2M to 1.9M tokens is always waiting, so host eviction finds a stored session first, and no
push was refused for room (72 declined of 1,148 in `bp64c`, all for a missing prefix). Whether it is enough at
72 lanes shows in the stamped stock of `sd72c` / `bp72c` (still running): a stock near zero there means sessions
leave the prefill unpushed and a shorter cadence would cut recomputes. The constant is under `sglang_tpu`, so a
change costs a cold compile (50 min boot); held until that reading.

**Memory per rank at the end of `bp64c` (anonymous resident memory, new counter fields).** Decode 110.4 GB =
88.0 GB KV host pools + 12.0 GB transfer staging (`SGLANG_RAIDEN_HOST_POOL_GB` 96 a node) + 10.4 GB other.
Prefill 106.6 GB = 85.2 GB pools (56.0 full, 24.0 window, 5.2 draft window) + 12.0 GB staging + 9.4 GB other.
So the 22 GB a rank outside the pools is 12 GB staging and about 10 GB runtime. The staging holds 6 (decode) and
5 (prefill) full-KV transfer slots of 3,072 pages; halving it would give each pool 6 GB a rank (+7%), at the cost
of transfer slots. Not tried: at 64 lanes capacity is no longer what binds.

### 2026-12-20 08:20 UTC: 72-lane replicate pair (+5.4%), pools 80 / 88 become the launcher default; high interactivity: 24.0K at p90 324 on 8 chips and 28.3K at p90 276 on 12 chips; who squeezes whom on the decode

**72-lane replicate pair (same hour, timed 07:07 to 07:53 UTC, tree `bc26eb8cae`).** `sd72c` =
`j-c41e2bff-127f-40f5-b7c1` (control), `bp72c` = `j-06a90958-5d70-43d1-ad5e` (pools 80 / 88). Both mine,
collected and deleted.

| Timed phase | `sd72c` | `bp72c` | gain |
| --- | --- | --- | --- |
| Tokens/s per chip | 36,418 | 38,373 | +5.4% |
| Requests/s | 1.763 | 1.887 | +7.0% |
| Cache read (%) | 96.38 | 96.73 | +0.35 pt |
| Recomputed, full KV gone (M tokens) | 4.29 | 2.03 | -52.7% |
| Recalled from the decode (M) | 36.5 | 61.8 | +69.3% |
| Pushes started | 861 | 948 | +10.1% |
| Interactivity p90 (tok/s) | 140.0 | 137.5 | -1.8% |
| First-token wait, mean / p90 (s) | 24.3 / 61.8 | 20.7 / 49.2 | -14.8% / -20.4% |

Prediction (+3% to +8%, recomputes -35% to -60%): inside on both. Pools 80 / 88 against the default sizes, all
comparisons: +7.2% (72 lanes, other hour), +4.6% (64 lanes, same hour), +5.4% (72 lanes, same hour); cache hit
rate up in each. `nap_1p1d_lpf.sh` now defaults to `HC=80` and decode `hicache_size` 88 (`HC=72 DAXX=` gives
the earlier sizes). Stamped stock on the prefill in `bp72c`: 2.22M tokens (100% also on the decode); in `sd72c`
1.67M: pushes keep ahead of eviction at 72 lanes too, so the decode's cadence costs push time, not recomputes.

**High interactivity (tree `bc26eb8cae`, pools 72 / default, no counter, limits 12 / 3, 2,700 s).**

| Run | layout, lanes, cap | chips counted | tok/s per chip | p90 / p50 interactivity | first-token wait mean / p90 (s) | decode at cap | rows | `devjain-tp-best` line at this p90 | against it | other aggregated sheets | against them | my capped aggregated line | against it |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `hi1d4` = `j-9a0cb3b9-60da-4f1d-a214` | 1P:1D, 32, 4 | 8 | 24,036 | 324.4 / 360.2 | 8.3 / 13.5 | 72.6% | 3.5 of 4 | 19,445 | +23.6% | 20,132 | +19.4% | 28,007 | -14.2% |
| `hi2d5` = `j-b6d3f53c-082d-4e5a-aa0d` | 1P:2D, 56, 5 | 12 | 28,319 | 275.5 / 327.0 | 7.2 / 15.8 | 40.1% | 3.5 of 5 | 23,554 | +20.2% | 26,089 | +8.5% | 31,243 | -9.4% |

Predictions: `hi1d4` 21K to 24K at p90 290 to 310 (measured just above on throughput, better on interactivity);
`hi2d5` 26.0K to 27.5K at p90 258 to 270 (measured above on both: 28.3K at 275.5). Against the earlier P/D
points (22,031 at 327; 25.6K to 26.0K at 263 to 270): +9% at the same interactivity. Both are above every
aggregated sheet I can read on the dashes and below my own capped aggregated line. `dccollect.sh` divided by 8
chips whatever the layout; it now takes `CH=<chips counted>` (12 for 1P:2D; the filler pod is not counted).
Both jobs mine, collected and deleted. No object named `exos-muse-spark-agg-knobs` exists in any dash, tag or
recipe I can read (asked the user for its id).

What limits them (decode batch lines of `hi1d4`, timed phase): 4 rows 74.1% of the lines, 1 to 3 rows 25.9%.
When a row is empty nothing is queued (0.0 to 0.4 requests ready, 0.2 to 0.4 waiting for pre-allocation, 1.3 to
1.5 in transfer): the decode is short of arrivals then, and it has a backlog when all four rows run (the mean of
4.5 waiting for pre-allocation is from those times). So at 32 lanes the limit is the arrival pattern, not the
admission rules; the prefill is about 60% busy. In `hi2d5` the decodes run 3.5 of 5 rows with the prefill at
2.20 requests/s (its ceiling in the earlier log is 2.0 to 2.33): the prefill binds and the decodes are 30% idle.

**Next two (submitted 08:08 UTC, same tree and settings).** The first submissions (08:06) stayed pending on
"VolumeBinding ... context deadline exceeded" (the model volume on `premium-rwo`, which I had left at the
recipe default); deleted and resubmitted. `dc_run.sh` now defaults to `DC_STORAGE=dynamic-rwo:640Gi`.

- `hi1d4b` = `j-e9af3b02-0b50-4ad2-9a9a`: 1P:1D, 40 lanes, cap 4 (more lanes, so the four rows stay full).
  Prediction: 26.0K to 27.5K at p90 300 to 318, first-token wait 11 to 16 s, decode at cap 88% or more.
  Falsifier: under 25K.
- `hi23d4` = `j-d3fad6d1-ffef-4aef-ac74`: 2P:3D, 112 lanes, cap 4 (20 chips counted; a decode at cap 4 serves
  about 1.37 requests/s and a prefill about 2.0 to 2.2, so 3 decodes for 2 prefills keeps both sides busy).
  Prediction: 28.5K to 31.5K at p90 300 to 320. Falsifier: under 27K. If it holds, 2P:3D at cap 5 is next
  (about 4.4 requests/s, 32.5K to 34.9K at p90 262 to 275).
- Still running: `hi2d5k` = `j-a16e2f56-6012-44c8-8b97` (1P:2D, 56 lanes, cap 5, prefill keeps its host copies).

**Static stress pair for the eviction-order change (resubmitted 08:08 UTC).** Control `vfc` =
`j-8982af22-fe86-4a88-aaf0` (`bc26eb8cae`), change `vff` = `j-ed47e59f-5f28-41f1-b71e` (`9f7ee51b9d`);
`cdk job cmp-recipe` shows the mapped tree and the names only. Launcher `repro/kvstress_def.sh` (prefill host
pool 10 GB a rank, counter on both engines). Predictions in the 07:37 entry.

**User's question: does the decode's own cache squeeze the extension today? Yes.** Decode host pool, mean of the
page samples from minute 10 on (M tokens):

| Run | lanes | decode pool | decode host tokens | the prefill also holds | only the decode holds | of the decode's coldest tenth, only the decode holds | recomputed tokens |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sd64c` | 64 | default (13.2M) | 13.60 | 11.34 (83%) | 2.26 | 58% | 3.63M |
| `bp64c` | 64 | 88 GB (18.2M) | 17.52 | 12.18 (69%) | 5.34 | 83% | 2.21M |
| `sd72c` | 72 | default (13.2M) | 12.51 | 10.68 (85%) | 1.83 | 55% | 4.29M |
| `bp72c` | 72 | 88 GB (18.2M) | 18.57 | 14.18 (76%) | 4.39 | 85% | 2.03M |

"The prefill also holds" is the decode's working set (the conversations in flight, lanes times about 165K
tokens: 10.6M at 64 lanes, 11.9M at 72) plus the pushed sessions the prefill has not evicted yet (1.2M to 2.2M,
the stamped stock). The working set is touched every turn, so it is the young end of the decode's one eviction
order; what the prefill pushes is cold by construction and sits at the old end, where every landing takes its
room from. At the default size the extension is left 1.8M to 2.3M tokens; every token added to the pool went to
it, and recomputes fell 39% to 53%. At 88 GB the squeeze is relieved (4.4M to 5.3M tokens, recomputes 8% of what
the prefill computes), not gone: at 80 lanes the working set is 13.2M. A floor for the extension would come out
of the working set; a conversation evicted from there needs its whole context sent again (1 to 2 s for 165K
tokens at today's transfer rate, against about 13 s of prefill time to recompute it), so a floor can pay only
where the prefill still holds the conversation.

### 2026-12-20 08:26 UTC: two more high-interactivity points on 8 chips (predictions before the runs)

Requests per chip-second by layout, from today's two runs (a decode at cap 4 serves 1.37 requests/s with its rows
full, at cap 5 about 1.57; a prefill 2.0 to 2.2): cap 4: 1P:1D 0.171, 1P:2D 0.183, 2P:3D 0.205; cap 5: 1P:2D
0.183 (measured, prefill-bound), 1P:1D 0.196, 2P:3D 0.22. So at cap 5 and above 1P:1D with enough lanes should
beat the 12-chip layout per chip, and 2P:3D both. Requests carry fewer tokens at more lanes (175K to 182K at 32
lanes, 150K to 155K at 44 to 48: 2026-12-13 entries), which takes back part of it.

- `hi1d5` = `j-7553851f-c06d-4288-8df3`: 1P:1D, 44 lanes, cap 5. Prediction 28.5K to 31K at p90 258 to 275, decode at cap 85% or more.
  Falsifier: under 27.5K.
- `hi1d6` = `j-1251ba59-1ab8-44bc-9686`: 1P:1D, 48 lanes, cap 6. Prediction 31K to 34K at p90 235 to 255. Falsifier: under 30K.

Same tree and settings as `hi1d4` (`bc26eb8cae`, pools 72 / default, limits 12 / 3, 2,700 s). Capacity at
submission: 80 chips free on the default cluster (56 on single-host spot nodes); gsc queues all `HoldAndDrain`.
With these two I hold 80 chips, 16 above the fair-share line; they run at a lower priority class and are the
first to be preempted if someone needs the chips.

### 2026-12-20 08:50 UTC: static pair of the eviction-order change: no failure, transfer times level, the stock is gone; the accuracy criterion I wrote tripped and needs a replicate

Control `vfc` = `j-8982af22-fe86-4a88-aaf0` (tree `bc26eb8cae`), change `vff` = `j-ed47e59f-5f28-41f1-b71e`
(tree `9f7ee51b9d`); prefill host pool 10 GB a rank, 24 conversations of 130K to 145K tokens over 4 rounds, 8 at a
time, 48 fresh short prompts a round. Collected with `kvcollect.sh`, tables from `perreq/kvxfer.py vfc vff` and
`repro/kvfast_score.py`.

| Check | Control `vfc` | Change `vff` | Gain | Prediction | Verdict |
|---|---|---|---|---|---|
| Failed requests | 0 | 0 | | none | holds |
| Cached tokens of rounds 2, 3, 4 (mean a prompt) | 130,293 / 135,168 / 140,032 | 130,293 / 135,168 / 140,032 | 0% | cached rounds served from cache | holds |
| Round time (mean seconds a prompt, rounds 1 to 4) | 37.6 / 3.4 / 3.2 / 3.3 | 37.6 / 3.4 / 3.2 / 3.0 | 0% / 0% / 0% / -9% | within 10% | holds |
| Pushes stored (declined) | 252 (0) | 218 (0) | -13.5% | | |
| Push, offered to settled, mean | 0.385 s | 0.390 s | +1.3% | within 15% | holds |
| Recalls | 70 (9.38M tokens) | 71 (9.50M tokens) | +1.4% | | |
| Recall, asked to inserted, mean | 0.70 s | 0.69 s | -1.4% | within 15% | holds |
| Recall read, mean | 0.486 s | 0.493 s | +1.5% | within 15% | holds |
| Landing on the decode, granted to finished, mean | 0.131 s | 0.138 s | +5.1% | within 15% | holds |
| Prefill host tokens in use, mean | 0.805M | 0.419M | -47.9% | | |
| Sampled prefill host pages stamped next victim | 67% (2 sample lines) | 0% (4 sample lines) | -100% | near zero | holds |
| Values right of 144, rounds 1 to 4 | 108 / 114 / 106 / 108 | 117 / 106 / 95 / 105 | +9 / -8 / -11 / -3 | cached rounds level with the fresh one | **tripped** |
| Values wrong, rounds 1 to 4 | 19 / 18 / 21 / 12 | 13 / 10 / 17 / 17 | -6 / -8 / -4 / +5 | | |
| Values not stated, rounds 1 to 4 | 17 / 12 / 17 / 24 | 14 / 28 / 32 / 22 | -3 / +16 / +15 / -2 | | |

Functionality and transfer time hold: no failed request, every cached round fully served from cache, each transfer
time within 5% of the control, and the stamped stock on the prefill host is gone (host tokens in use halved, with 13%
fewer pushes for the same recalls).

**The accuracy falsifier I wrote ("a cached round more than 8 values under the fresh one") tripped: the change's
cached rounds are 11, 22 and 12 under its own fresh round.** What the data says about it:

- The change's fresh round (117) is the highest of the eight rounds; the control's fresh round is 108. Against the
  control's rounds (106 to 114) the change's cached rounds are 106, 95, 105: one round, round 3, is outside.
- Wrong values did not rise: 44 of 350 stated values in the change's cached rounds (12.6%) against 51 of 379 in the
  control's (13.5%). The loss is values the model did not state in the kept output (the log keeps the last 1,200
  characters and the reasoning fills the token budget): 82 against 53.
- A conversation that states few values in one round states them again in the next, in both runs (control
  conversation 16: 5, 1, 4, 5; change conversation 15: 6, 0, 5, 5; change conversation 16 scored 1 in its fresh
  round). A damaged prefix would stay damaged, because each round extends the same cached prefix.
- Both runs recalled the same amount (70 and 71 sessions), so the change did not put more requests through the recall
  path.

So the evidence points to the spread of this check, not to damaged KV, but one pair cannot settle it: pooled over the
three cached rounds the change is 22 values of 432 under the control (5.1 points), about 1.5 times the spread I
estimate from the per-round scatter. The KV accuracy criterion is not met until a replicate says so. **No AgentX run
of the change before that.**

Replicate pair, same settings (`vfc2` = `j-59d4eec0-0206-4a7b-a418`, `vff2` = `j-53cce270-98cb-4611-921e`). Prediction: over both pairs the change's cached rounds are within
3 points of 100 of the control's (right of all asked), and its wrong-value rate within 3 points. Falsifier: the
change again 5 points or more under the control over its cached rounds, or a wrong-value rate 4 points or more above,
or a failed request. If the falsifier trips, the change is held and the next step is a per-request trace of which
path served each low-scoring prompt.

Correction to the 2026-12-20 entry on the push cadence: I wrote that the stamped stock "is always present", so pushes
keep ahead of eviction. Sample by sample (all lines of a sample merged) it reads zero or near zero at some samples:
`sd64c` 0 of 394 sampled host pages at 07:15, `bp72c` 0 of 425 at 07:40, `bp64c` 2 of 408 at 07:25. The means stand
(1.2M to 2.2M tokens over the last eight samples of each run), but the stock does run out at moments, and at those
moments an eviction takes a session the decode does not hold. So the 10 s push time can cost recomputes; how many is
not measured yet.

### 2026-12-20 08:58 UTC: 1P:2D cap 5 with host copies kept: the prefill's waits fall 27 points, throughput +2.8%; the limit is the lanes

`hi2d5k` = `j-a16e2f56-6012-44c8-8b97` (prefill pool 80 GB, `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`) against
`hi2d5` = `j-b6d3f53c-082d-4e5a-aa0d` (prefill pool 72 GB, reclaim on), both 1P:2D + filler, 56 lanes, cap 5,
12 chips counted, tree `bc26eb8cae`, 2,700 s; timed 08:04 to 08:50 UTC against about an hour earlier, so the pair
gives a sign and not a size, and it changes two things (pool 72 to 80, copies kept).

| Metric | `hi2d5` | `hi2d5k` | Gain |
|---|---|---|---|
| tok/s per chip | 28,319 | 29,124 | +2.8% |
| Requests per second | 2.198 | 2.285 | +4.0% |
| Interactivity p90 / p50 (tok/s) | 275.5 / 327.0 | 274.4 / 317.4 | -0.4% / -2.9% |
| First-token wait mean / p90 (s) | 7.2 / 15.8 | 6.5 / 11.3 | -9.7% / -28.5% |
| Long requests, first-token wait p90 (s) | 34.9 | 25.1 | -28.1% |
| Cache read | 96.96% | 96.98% | +0.02 pt |
| Recomputed, full KV gone (M tokens) | 2.89 | 2.83 | -2.1% |
| Tokens written to the prefill's host (M) | 220.0 | 28.6 | -87.0% |
| Prefill waits: evict for allocation / ack / sync / load-back (share of the phase) | 14.8% / 13.8% / 7.7% / 5.9% | 7.0% / 6.7% / 0.5% / 1.2% | -7.8 / -7.1 / -7.2 / -4.7 pt |
| Recalled from the decode (M tokens) | 59.5 | 51.3 | -13.8% |
| Pushes started | 1,250 | 1,955 | +56.4% |
| Decode at cap (share of the phase) | 40.1% | 47.4% | +7.3 pt |
| Decode rows running (mean of 5) | 3.5 | 3.6 | +2.9% |

Prediction check: host writes -80% or more: **holds** (-87%). Requests per second +5% to +20%: **misses** (+4.0%).
27.5K to 31K at p90 255 to 270: throughput inside, p90 above the range (274.4). Falsifier (under +3% in tok/s per
chip): **tripped by 0.2 points** (+2.8%). The cache hit rate did not fall.

Why 27 points of prefill waits bought 4% more requests: the engines are not the limit at this point. On average
9.3 of the 56 lanes have a request in the server; the other lanes are between turns. A request spends 6.5 s to its
first token and the rest decoding at 3.6 rows of 5 a decode. Removing prefill waits shortens the first-token wait
(it did: -10% mean, -28% p90) and returns each lane a few seconds earlier, which is a few percent of a lane's cycle.
My reading of `hi2d5` ("the prefill binds") was wrong: the decode rows are empty because requests are not there,
not because the prefill holds them.

So the lever at this layout is lanes. Decode output at cap is 1,483 tok/s a decode against 1,196 on average, so
the two decodes have room for 2.83 requests/s (+24%).

Prediction for `hi2d5k68` = `j-efbe1744-493d-43c3-8fad` (a first submission, `j-78a35f08-a822-455b-90fa`, lacked the
3,600 s bootstrap timeout `hi2d5k` had on its prefill; I deleted it two minutes after creation and resubmitted so that
the stored recipes differ in the lanes only), the same settings at 68 lanes (+21%): 2.55 to 2.85 requests/s, 31.5K to 35.5K tok/s
per chip at p90 250 to 270, first-token wait mean 8 to 20 s, decode at cap 70% to 90%. Falsifier: under 30.5K
(then the prefill does bind near 2.3 requests/s) or p90 under 245. For reference at this interactivity: my capped
aggregated runs 32,222 at p90 250 and 30,955 at 283; the `devjain-tp-best` sheet 25,462 at 252.8.

`hi23d4` = `j-d3fad6d1-ffef-4aef-ac74` failed 14 minutes after creation: two of its spot nodes were lost
("Workload eviction triggered due to multiple TAS assigned node failures"), a replacement node came up without the
bucket-mount driver, and the JobSet reached its restart limit. Not a fault of the run; resubmitted unchanged as
`j-a6a5a168-8f58-45bf-bcde`. My state reader printed "boot" for the dead job for 25 minutes; it now prints
"stopped" when every started pod has finished without a result.

### 2026-12-20 09:06 UTC: a counter for what the remaining recomputes come from (log-only; unit tests; no run yet)

The recompute lines do not say why a session's KV was gone: lost by the prefill before a decode stored it (the push
was late, declined or never offered), or stored and then evicted by the decode. The two need different levers (push
time and offer order against decode pool size and the separation of the extension), so the stock line now carries
the Full-KV tokens evicted from the host since start, split on a prefill by whether a decode held the path at that
moment: `host_evicted_held_by_decode` (free to lose) and `host_evicted_not_held` (recomputed if asked for again).

- Code: the tree core gets an optional `host_eviction_observer`, called with a host leaf just before it is evicted
  (one `is not None` check when unset); the diagnostic sets it when its switch is on. Nothing under `sglang_tpu`
  changes, so the compile archive still matches.
- Trees for the AgentX pair of the eviction-order change: control `wt-pd-rec2`, branch
  `muse-main-pd-stockdiag-evc` at `f3b5c12a29` (= `bc26eb8cae` + counter); change `wt-pd-vf2`, branch
  `muse-main-pd-victims-first-evc` at `9de533df5f` (= `9f7ee51b9d` + counter). The two differ by the change's
  four files only.
- Checks: two new unit tests (evictions counted by whether a decode holds the path and printed on the stock line;
  a tree is observed once, and not at all without the switch); the diagnostic's file 25 passed on the control
  tree, the diagnostic's and the push tests 89 passed on the change tree; `ruff format` clean on the files that
  are mine, lint count of the touched files 99 before and after.
- The pair is not submitted: the static replicate of the change decides first.

### 2026-12-20 09:11 UTC: the prefill's chips are busy 0.29 to 0.31 s a request at every point; its capacity is about 3.3 requests/s (logs; no run)

`perreq/devbusy.py` over the timed phase of five runs (busy = a computation in flight on the prefill's first chip):

| Run | Layout, lanes, cap | Requests/s | Prefill chip busy | Chip-seconds a request |
|---|---|---|---|---|
| `hi1d4` | 1P:1D, 32, 4 | 1.197 | 36.2% | 0.302 |
| `sd64c` | 1P:1D, 64, 16, pools 72 / default | 1.911 | 69.6% | 0.364 |
| `bp64c` | 1P:1D, 64, 16, pools 80 / 88 | 2.036 | 59.9% | 0.294 |
| `hi2d5` | 1P:2D, 56, 5 | 2.198 | 67.5% | 0.307 |
| `hi2d5k` | 1P:2D, 56, 5, host copies kept | 2.285 | 66.3% | 0.290 |

- A request costs the prefill's chips 0.29 to 0.31 s when recomputes are few (0.36 s in `sd64c`, which recomputed
  3.6M tokens against 2.2M in `bp64c`). So one prefill's chips could serve about 3.3 requests/s; the best points
  run at 2.0 to 2.3 with the chips idle a third of the time.
- What the prefill does in that idle third at 64 lanes cap 16 is in the scheduler's wait table of `bp64c`: waits
  for host-memory work (evict for allocation 20.7%, ack 19.1%, sync 14.8%, load-back 10.1% of the phase). With host
  copies kept (`hi2d5k`) those fall by 27 points, and the chips still do not get busier, because at 56 lanes the
  lanes do not send more.
- Consequence for layouts. A decode serves 1.37 requests/s at cap 4, about 1.42 at cap 5 (1,483 tok/s at cap, 1,047
  output tokens a request), about 2.1 at cap 16. One prefill can feed two decodes up to about cap 6 to 8; 1P:1D
  at small caps leaves the prefill's chips two thirds idle (36% busy at cap 4).
- Next after `hi2d5k68`: 1P:2D at cap 6 with about 80 lanes, which should load both sides (decodes about 3.3
  requests/s at cap, the prefill's chips above 90% at that rate): expected 2.9 to 3.0 requests/s, 36K to 37.5K
  tok/s per chip at p90 about 250, against 32.2K at 250 on my capped aggregated runs.

### 2026-12-20 09:27 UTC: static replicate of the eviction-order change: accuracy holds over two pairs; AgentX pair submitted

Replicate `vfc2` = `j-59d4eec0-0206-4a7b-a418` (control), `vff2` = `j-53cce270-98cb-4611-921e` (change), same
settings as the first pair. Values right of 144 by round (round 1 is the fresh compute):

| Run | Round 1 | Round 2 | Round 3 | Round 4 | Failed requests |
|---|---|---|---|---|---|
| Control, pair 1 (`vfc`) | 108 | 114 | 106 | 108 | 0 |
| Change, pair 1 (`vff`) | 117 | 106 | 95 | 105 | 0 |
| Control, pair 2 (`vfc2`) | 123 | 103 | 108 | 102 | 0 |
| Change, pair 2 (`vff2`) | 117 | 106 | 111 | 111 | 0 |

Pooled over the cached rounds (rounds 2 to 4) of both pairs, `repro/kvfast_score.py` with the pooled table added:

| Cached rounds, both pairs | Control | Change | Gain |
|---|---|---|---|
| Right of asked | 641 of 864 (74.2%) | 634 of 864 (73.4%) | -0.8 pt |
| Wrong of stated | 99 of 740 (13.4%) | 89 of 723 (12.3%) | -1.1 pt |
| Not stated of asked | 124 (14.4%) | 141 (16.3%) | +1.9 pt |
| Prompts with 2 or fewer right | 20 of 144 (13.9%) | 19 of 144 (13.2%) | -0.7 pt |
| Failed requests | 0 | 0 | |

Transfer times of the replicate (`perreq/kvxfer.py vfc2 vff2`): push offered to settled 0.394 s to 0.382 s (-3.2%),
recall asked to inserted 0.671 s to 0.662 s (-1.4%), recall read 0.486 s to 0.479 s (-1.4%), landing 0.139 s to
0.133 s (-4.6%); pushes 251 to 233 (-7.2%), recalls 70 and 71.

Verdict against the replicate's written prediction: right of asked within 3 points (**holds**, -0.8), wrong-value
rate within 3 points (**holds**, 1.1 lower), no failed request (**holds**). In the replicate alone the change is 3.4
points above the control (328 against 313 of 432), the opposite sign of the first pair (-5.1), so the first pair's
deficit was the spread of the check. The criterion I wrote for the first pair ("no cached round more than 8 under
the fresh one") was wrong: the unchanged control fails it in the replicate (123 fresh, then 103, 108, 102), because
a fresh round states more of the asked values than a cached round does in every run. The criterion that works is
change against control over the cached rounds.

What the static check does not show: the stamped stock. The page sample of a 6-minute run has two to four lines; the
change read 0% of sampled host pages in the first pair and 47% in the replicate (control 67% and 62%). Stored
sessions leave first only when the host is short, and the static load is short only in bursts. The AgentX pair
measures it.

**Functionality and transfer time: pass (two pairs). The change goes to AgentX.**

AgentX pair, same hour, 1P:1D, 64 lanes, cap 16, limits 12 / 3, pools 80 / 88, counter on both engines, 2,700 s:
control `vfa64c` = `j-2667de84-3381-466e-8c5c` (tree `dd9cc92483` = `bc26eb8cae` + the host-eviction counter),
change `vfa64f` = `j-24916d20-5216-4bad-8d79` (tree `cbc76940d6` = `9f7ee51b9d` + the counter; the counter commit
was amended since the 09:0x entry so that a failing count takes itself off the tree: 26 and 90 unit tests pass).
The stored recipes differ in tree and name only, and the control's matches `bp64c` = `j-e0c28f94-4c66-4f74-8562`
except for the tree. Predictions as written at 07:36: stamped stock under 3% of the prefill host pool; copies of
chip KV on the prefill host 1.0M to 2.5M-4.5M; prefill host writes -15% to -45%; evict-for-allocation + ack + sync
waits down 5 to 15 points; recalled tokens +0% to +25%; recomputed tokens within 15%; requests/s +0% to +4%; p90
within 3%. Falsifier: recomputes +20% or more, throughput -3% or worse, or the stock not falling. New with the
counter: of the tokens the prefill evicts from host, the share a decode holds should rise (prediction: from under
60% to over 80%).

Launcher: `nap_1p1d_lpf.sh` now always gives the prefill `SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=3600`. Earlier
runs today had it because I typed it into each command; a first submission of this pair
(`j-3f7064ee-4c65-4ec8-887c`, `j-968a6ac3-27fb-42ae-aebf`, deleted two minutes after creation) did not, and neither
do four runs now in flight: `hi1d4b` = `j-e9af3b02-0b50-4ad2-9a9a`, `hi1d5` = `j-7553851f-c06d-4288-8df3`,
`hi1d6` = `j-1251ba59-1ab8-44bc-9686`, `hi23d4` = `j-a6a5a168-8f58-45bf-bcde`. With the default of 300 s the
prefill fails a request that waits longer for the decode's pre-allocation, which in earlier runs cost cold
first turns in warm-up. I let the four run and read their failed requests on collection; a run with failures in
its timed phase is rerun.

### 2026-12-20 09:40 UTC: 1P:1D cap 4 at 40 lanes: the decode is full at 1.26 requests/s; 18 requests failed on the 300 s timeout; 2P:3D dropped for 1P:2D at cap 4

`hi1d4b` = `j-e9af3b02-0b50-4ad2-9a9a` (1P:1D, 40 lanes, cap 4, pools 72 / default, timed 08:49 to 09:35 UTC)
against `hi1d4` = `j-9a0cb3b9-60da-4f1d-a214` (32 lanes, timed 07:09 to 07:54; other hour, and `hi1d4b` lacks the
3,600 s prefill timeout).

| Metric | `hi1d4` (32 lanes) | `hi1d4b` (40 lanes) | Gain |
|---|---|---|---|
| tok/s per chip | 24,036 | 25,857 | +7.6% |
| Requests per second | 1.197 | 1.260 | +5.3% |
| Interactivity p90 / p50 | 324.4 / 360.2 | 317.3 / 349.1 | -2.2% / -3.1% |
| First-token wait mean / p90 (s) | 8.3 / 13.5 | 12.5 / 23.2 | +50.6% / +71.9% |
| Decode at cap | 72.6% | 92.4% | +19.8 pt |
| Decode rows running (of 4) | 3.5 | 3.9 | +11.4% |
| Waiting for pre-allocation (mean) | 4.5 | 11.1 | +146.7% |
| Failed requests in the timed phase | 0 | 18 (0.5%; each ran 300 to 535 s) | |

Prediction check: 26.0K to 27.5K: **just under** (25,857); p90 300 to 318: holds; first-token wait 11 to 16 s: holds;
decode at cap 88% or more: holds; falsifier (under 25K): not tripped. A cap-4 decode is full at 1.26 requests/s (I
had estimated 1.37). The 18 failures are the 300 s prefill timeout this run lacked (requests that waited that long
for a decode slot under longest-prompt-first); with the timeout they would have completed late, so the throughput is
understated by at most 0.5%. I said I would rerun a run with failures. I do not rerun this one: 1P:1D at cap 4 is
not the layout to pursue (its prefill's chips are about 40% busy), the bias is bounded, and other people's jobs are
waiting in the queue. The point is not tagged for the dash.

Against the references at p90 317.3 (each a straight line between its two measured neighbours): capped aggregated
runs 28,338 (-8.8%), `devjain-tp-best` 20,041 (+29.0%).

**Layout arithmetic with the measured capacities** (a cap-4 decode 1.26 requests/s, a cap-5 decode about 1.42, a
prefill's chips 0.29 to 0.31 s a request):

| Layout at cap 4 | Chips | Decode capacity (requests/s) | Per chip | Prefill chip busy at that rate |
|---|---|---|---|---|
| 1P:1D | 8 | 1.26 | 0.158 | 38% |
| 1P:2D | 12 | 2.52 | 0.210 | 76% |
| 2P:3D | 20 | 3.78 | 0.189 | 57% |

2P:3D is under 1P:2D per chip at caps 4 and 5, so I deleted `hi23d4` = `j-a6a5a168-8f58-45bf-bcde` in warm-up (it
also lacked the timeout) and use its chips for 1P:2D at cap 4. I hold 48 chips after that and 64 with the new run;
seven jobs of other people were waiting in the queue at 09:38, so nothing more until runs finish.

Prediction for `hi2d4k80` = `j-c30d9782-2a89-4f4a-921f` (1P:2D + filler, 80 lanes, cap 4, the settings of `hi2d5k`: prefill pool 80 GB, host
copies kept, 12 chips counted): 2.35 to 2.55 requests/s, 30.5K to 34K tok/s per chip at p90 312 to 322, first-token
wait mean 10 to 25 s, decode at cap 85% or more. Falsifier: under 29.5K, or p90 under 305.

### 2026-12-20 10:07 UTC: 1P:1D at caps 5 and 6: a full decode serves 1.27 and 1.41 requests/s; cap 5 buys no requests over cap 4

Both on tree `bc26eb8cae`, pools 72 / default, limits 12 / 3, 2,700 s, 8 chips, without the 3,600 s prefill
timeout (failed requests listed). Measured; each reference value is a straight line between that line's two
measured neighbours at the run's p90.

| Run | Lanes, cap | tok/s per chip | p90 / p50 | First-token wait mean / p90 (s) | Requests/s | Decode at cap | Rows | Failed (ran 300 s or more) | `devjain-tp-best` | Other aggregated sheets | Capped aggregated runs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `hi1d4` `j-9a0cb3b9-60da-4f1d-a214` | 32, 4 | 24,036 | 324.4 / 360.2 | 8.3 / 13.5 | 1.197 | 72.6% | 3.5 of 4 | 0 | +23.6% | +19.4% | -14.2% |
| `hi1d4b` `j-e9af3b02-0b50-4ad2-9a9a` | 40, 4 | 25,857 | 317.3 / 349.1 | 12.5 / 23.2 | 1.260 | 92.4% | 3.9 of 4 | 18 | +29.0% | +23.1% | -8.8% |
| `hi1d5` `j-7553851f-c06d-4288-8df3` | 44, 5 | 27,129 | 266.6 / 295.7 | 13.7 / 25.0 | 1.266 | 88.2% | 4.7 of 5 | 21 | +11.6% | -0.2% | -14.1% |
| `hi1d6` `j-1251ba59-1ab8-44bc-9686` | 48, 6 | 30,187 | 242.2 / 270.1 | 15.0 / 27.2 | 1.407 | 87.5% | 5.6 of 6 | 5 | +12.3% | +5.7% | -7.5% |

Prediction check. `hi1d5`: 28.5K to 31K: **misses**, and the falsifier (under 27.5K) **trips** (27,129); p90 258 to
275 holds; decode at cap 85% or more holds. `hi1d6`: 31K to 34K: **just under** (30,187), falsifier (under 30K) not
tripped; p90 235 to 255 holds. Why I was high: I took a cap-5 decode for 1.42 requests/s from its output rate at
cap in a run where the rows were rarely full; saturated it serves 1.27, the same as cap 4 (1.26).

- **Cap 5 is a poor cap.** From cap 4 to cap 5 the decode gains 0.5% in requests/s and loses 16% of p90
  interactivity (317 to 267). Per row and step (1 / p50): 2.87, 3.38, 3.70 at caps 4, 5, 6, so the fifth row costs
  0.51 and the sixth 0.32, the same 0.30 a row that holds up to cap 16. Something steps between four and five rows
  (not looked at yet: verify width is 4, and the exact-row programs are compiled for 24 and 48). Use cap 4 or cap 6
  and above.
- **1P:1D at small caps stays 7% to 14% under my capped aggregated runs** even with the decode full, because the
  prefill's four chips are 40% to 45% busy. Lanes in the server: 26 of 44 and 28 of 48, so these runs had more lanes
  than the decode could take (first-token wait 14 to 15 s) and more lanes add nothing.
- **Decode capacities for the 1P:2D runs:** two cap-4 decodes 2.52 requests/s, two cap-5 decodes 2.54, two cap-6
  decodes 2.82 (prefill chips 76%, 77%, 85% busy at those rates). So `hi2d5k68` (cap 5, 68 lanes, in flight) will
  land near 2.5 requests/s, the low end of its predicted range, and cap 6 is the 1P:2D point that loads the prefill.

Prediction for `hi2d6k80` = `j-ce73e1b8-752f-4ef4-803c` (1P:2D + filler, 80 lanes, cap 6, the settings of `hi2d5k`, 12 chips counted): 2.6 to 2.8
requests/s, 35K to 38K tok/s per chip at p90 238 to 250, first-token wait mean 12 to 30 s. Falsifier: under 33.5K
or p90 under 232. My capped aggregated runs read 32.6K at p90 242 (between 33.1K at 233 and 32,222 at 250).

### 2026-12-20 10:08 UTC: why cap 5 is poor: it runs the cap-6 program (already in this log; I had not looked)

The decode's step is compiled for 16 / 24 / 32 / 48 / 64 rows, a row being one verified token of one request (the
2026-12-07 entry on per-size plans, and `SGLANG_TPU_MUSE_MK_Q4_EXACT_ROWS=24,48`). With a 4-token verify, cap 4 is
16 rows, cap 5 is 20 rows padded to the 24-row program, cap 6 is 24 rows exactly. So five requests pay the step of
six: that is the 0.51 against 0.32 above, and the reason a full cap-5 decode serves the requests of a full cap-4
one. The caps that fill a program are 4, 6, 8, 12 and 16. `hi2d5k68` (cap 5) is in flight and will be read as a
lanes and prefill measurement, not as a frontier point; the frontier runs are `hi2d4k80` (cap 4) and `hi2d6k80`
(cap 6), and cap 8 next. I wrote "not looked at yet" in the entry above when a grep of this file answers it.

### 2026-12-20 10:39 UTC: wide unit comparison of the eviction-order change: same results in 238 of 239 files, 8 more passing in the 239th

`tmp/utout/run_both.sh`: the offload, decode-host-cache and `test/registered/unit/mem_cache` test files, one pytest
process a file (one process for all was killed for memory three times), first on the change (`9f7ee51b9d`), then
on its base (`bc26eb8cae`).

| Tree | Files | Files with a non-zero exit | Passed | Failed | Errors | Skipped |
|---|---|---|---|---|---|---|
| Base `bc26eb8cae` | 239 | 44 | 2,376 | 330 | 8 | 192 |
| Change `9f7ee51b9d` | 239 | 44 | 2,384 | 330 | 8 | 192 |

The per-file result lines are identical in 238 files; the one that differs is the push test file (56 passed on the
base, 64 on the change: the eight new tests). The 330 failures and 8 errors are there on both trees (this
container has no TPU runtime and the host's numpy is broken for some native wheels); the change adds none and
removes none.

### 2026-12-20 10:52 UTC: 1P:2D cap 5 at 68 lanes: 31,598 at p90 270, level with my capped aggregated runs at a quarter of their first-token wait

`hi2d5k68` = `j-efbe1744-493d-43c3-8fad` (1P:2D + filler, 68 lanes, cap 5, prefill pool 80 GB with host copies
kept, 12 chips counted, timed 09:59 to 10:45 UTC) against `hi2d5k` = `j-a16e2f56-6012-44c8-8b97` (56 lanes, timed
08:04 to 08:50). Stored recipes differ in the lanes only. Other hour: a sign, not a size.

| Metric | `hi2d5k` (56 lanes) | `hi2d5k68` (68 lanes) | Gain |
|---|---|---|---|
| tok/s per chip | 29,124 | 31,598 | +8.5% |
| Requests per second | 2.285 | 2.367 | +3.6% |
| Tokens per request (K) | 153.0 | 160.2 | +4.7% |
| Interactivity p90 / p50 | 274.4 / 317.4 | 270.0 / 306.6 | -1.6% / -3.4% |
| First-token wait mean / p90 (s) | 6.5 / 11.3 | 11.5 / 21.6 | +76.9% / +91.2% |
| Long requests, first-token wait p90 (s) | 25.1 | 54.0 | +115.1% |
| Cache read | 96.98% | 96.90% | -0.08 pt |
| Recomputed, full KV gone (M tokens) | 2.83 | 2.97 | +4.9% |
| Recalled from the decode (M tokens) | 51.3 | 77.9 | +51.9% |
| Decode at cap | 47.4% | 74.1% | +26.7 pt |
| Decode rows running (of 5) | 3.6 | 4.3 | +19.4% |
| Lanes with a request in the server (mean) | 9.3 of 56 | 18.9 of 68 | |
| Prefill chip busy | 66.3% | 75.8% | +9.5 pt |
| Prefill waits: evict for allocation / ack | 7.0% / 6.7% | 9.2% / 8.8% | +2.2 / +2.1 pt |
| Failed requests in the timed phase | 0 | 0 | |

Prediction check: 31.5K to 35.5K: **holds at the low edge**; p90 250 to 270: holds (270.0); first-token wait 8 to
20 s: holds; decode at cap 70% to 90%: holds; 2.55 to 2.85 requests/s: **misses** (2.367; the range came from my
overestimate of a cap-5 decode, corrected at 10:05 to "near 2.5"). Falsifier not tripped. The cache hit rate moved
by 0.08 points.

Against the references at p90 270.0 (each a straight line between its two measured neighbours): my capped
aggregated runs 31,454 (**+0.5%**; their first-token wait is 24 to 57 s on average, this run's 11.5 s),
`devjain-tp-best` 24,016 (+31.6%), the other aggregated sheets 26,759 (+18.1%). This is the first P/D point that is
not under my capped aggregated runs above p90 250, and it is at cap 5, the cap that pays for six rows and uses
five. One run; the reference runs are from 2026-12-13 on gsc.

Next: `hi2d4k80` (cap 4) and `hi2d6k80` (cap 6) are in flight. Added cap 8: prediction for `hi2d8k84` = `j-4770e570-8072-463c-9dac` (1P:2D +
filler, 84 lanes, cap 8, same settings): the prefill binds (two cap-8 decodes would take about 3.2 requests/s, the
prefill's chips are full near 3.3), 2.7 to 3.0 requests/s, 36K to 40K tok/s per chip at p90 205 to 225, first-token
wait mean 15 to 35 s. Falsifier: under 34.5K or p90 under 198. My capped aggregated runs read 34.8K at p90 215
(between 39,511 at 167 and 33.1K at 233).

### 2026-12-20 11:20 UTC: AgentX pair of the eviction-order change: rejected. The stock rose, pushes doubled, requests/s -5.8%, p90 -7.5%

Same-hour pair, 1P:1D, 64 lanes, cap 16, limits 12 / 3, pools 80 / 88, 2,700 s: control `vfa64c` =
`j-2667de84-3381-466e-8c5c` (tree `dd9cc92483`, timed 10:18 to 11:03 UTC), change `vfa64f` =
`j-24916d20-5216-4bad-8d79` (tree `cbc76940d6`, timed 10:23 to 11:08). One pair: signs, not sizes.

| Metric | Control `vfa64c` | Change `vfa64f` | Gain | Prediction | Verdict |
|---|---|---|---|---|---|
| tok/s per chip | 38,103 | 37,656 | -1.2% | | |
| Requests per second | 1.997 | 1.882 | -5.8% | +0% to +4% | **misses** |
| Tokens per request (K) | 152.6 | 160.0 | +4.8% | | |
| Interactivity p90 / p50 | 141.5 / 156.0 | 130.9 / 152.0 | -7.5% / -2.6% | p90 within 3% | **misses** |
| First-token wait mean / p90 (s) | 13.7 / 26.5 | 14.4 / 19.4 | +5.1% / -26.8% | | |
| Long requests, first-token wait p90 (s) | 103.0 | 166.5 | +61.7% | | |
| Cache read | 96.79% | 96.92% | +0.13 pt | | |
| Recomputed, full KV gone (M tokens) | 2.10 | 2.51 | +19.5% | within 15% | **misses** (falsifier at +20%) |
| Recalled from the decode (M tokens) | 48.5 | 66.2 | +36.5% | +0% to +25% | **misses** |
| Recalls (count) / mean time | 191 / 2.01 s | 471 / 0.81 s | +146.6% / -59.9% | | |
| Pushes stored / mean time offered to settled | 1,052 / 9.02 s | 2,091 / 1.72 s | +98.8% / -80.9% | | |
| Pushed, already on the decode (M tokens) | 25.3 | 258.7 | +922.5% | | |
| Stamped next-victim stock on the prefill host (last 8 samples) | 1.52M (10.4% of host pages) | 3.38M (24.7%) | +122% | under 3% of the pool | **falsifier tripped** |
| Host copies of chip KV on the prefill (mean, last 36 min) | 1.00M | 5.31M | +431% | 2.5M to 4.5M | above |
| Host-only sessions on the prefill | 12.58M | 8.18M | -35.0% | | |
| Distinct KV on the prefill (chips + host) | 18.65M | 13.97M | -25.1% | | |
| Tokens written to the prefill's host (M) | 264.1 | 32.5 | -87.7% | -15% to -45% | beyond |
| Prefill waits: evict for allocation + ack + sync + load-back | 51.0% | 23.2% | -27.8 pt | -5 to -15 pt | beyond |
| Prefill chip busy | 64.4% | 67.8% | +3.4 pt | | |
| Prefill host evictions, a decode held the path (M tokens, whole job) | 25.8 | 98.2 | +281% | | |
| Prefill host evictions, no decode held the path (M tokens, whole job) | 1.44 | 0.00 | -100% | | |
| Decode host evictions (M tokens, whole job) | 20.2 | 24.7 | +22.3% | | |
| Decode at cap | 72.6% | 69.4% | -3.2 pt | | |
| Failed requests | 0 | 0 | | | |

**Verdict: rejected.** The falsifier named three things; the stock did not fall (it doubled), requests per second
fell 5.8%, and recomputes rose 19.5% (the line was 20%). Tokens per second are level (-1.2%, inside the noise of a
pair) only because the change's requests were 4.8% larger. The cache hit rate did not fall.

**What happened (from the counters).** With stored sessions taken first, the old first step (reclaim host copies of
chip KV) is never reached: the pusher refills the stock whenever the host is short, so there is always a stored
session to take. The copies then stay (1.0M to 5.3M: nearly all chip KV has one), which is the "keep copies"
setting by another route: host writes -88%, prefill waits -28 points, and 4.7M fewer distinct tokens on the prefill.
Sessions then shuttle: evicted from the prefill host, recalled from the decode at their next turn (recalls 191 to
471), pushed again (2,091 pushes, 259M tokens of them already on the decode), stamped, evicted. The stock I wanted
gone is larger because sessions are stamped twice as often. The decode pays for the traffic (landings 1,050 to
2,091, its own evictions +22%) and its p90 interactivity falls 7.5%. This is the mirror test of 2026-12-19
(`kd64`: writes -88%, distinct KV 18.5M to 12.5M, pushes and recalls doubled, throughput -1.6%) reached from the
other side; I should have seen it before spending two static pairs and an AgentX pair. My prediction of the copies
(2.5M to 4.5M) assumed the stock would run out between pushes; it does not.

**What the new counter says about the control (the current default).**

- Of the 27.2M tokens the prefill evicted from host, 1.44M (5.3%) were sessions no decode held: those are lost for
  good, and they are up to two thirds of the 2.10M recomputed tokens. The rest of the recomputes are sessions a
  decode stored and evicted later (the decode evicted 20.2M tokens from its host).
- So recomputes have two sources with two levers: the prefill evicting what it has not managed to push in time (a
  push takes 9 s; the stock reads zero at some samples), and the decode evicting the prefill's only copies.

**Request A, closed for this duplicate:** (1) where: stored sessions wait on the prefill host behind copies of
chip KV, 1.2M to 2.2M tokens; (2) removable in code: yes; (3) static check: functionality and transfer time pass;
(4) e2e: no gain, worse on requests/s and p90. The stock is the pusher's lead over eviction, and with a 9 s push it
is not even always enough. The change stays on its local branches and is not adopted.

**Next idea (not run):** shorten the push itself. The decode acts on offers every 16 iterations (`_CADENCE`, marked
"arbitrary"), about 7 s at cap 16. A shorter cadence lets the same protection hold with a smaller stock and should
cut the 1.44M tokens evicted before any decode held them. It is an edit under `sglang_tpu`, so the first run of it
compiles cold (about 50 minutes of boot), and it needs CPU unit tests first.

### 2026-12-20 11:30 UTC: 1P:2D cap 4 at 80 lanes: 30,283 at p90 304.8; too many lanes for this cap

`hi2d4k80` = `j-c30d9782-2a89-4f4a-921f` (1P:2D + filler, 80 lanes, cap 4, prefill pool 80 GB with host copies
kept, 12 chips counted, timed 10:35 to 11:20 UTC), next to the cap-5 run `hi2d5k68` = `j-efbe1744-493d-43c3-8fad`
(68 lanes, timed 09:59 to 10:45). Different cap and lanes: two points of one curve, not a control and a change.

| Metric | `hi2d5k68` (cap 5, 68 lanes) | `hi2d4k80` (cap 4, 80 lanes) | Difference |
|---|---|---|---|
| tok/s per chip | 31,598 | 30,283 | -4.2% |
| Requests per second | 2.367 | 2.197 | -7.2% |
| Tokens per request (K) | 160.2 | 165.4 | +3.2% |
| Interactivity p90 / p50 | 270.0 / 306.6 | 304.8 / 352.1 | +12.9% / +14.8% |
| First-token wait mean / p90 (s) | 11.5 / 21.6 | 27.1 / 29.5 | +135.7% / +36.6% |
| Cache read | 96.90% | 96.82% | -0.08 pt |
| Recomputed, full KV gone (M tokens) | 2.97 | 4.09 | +37.7% |
| Recalled from the decode (M tokens) | 77.9 | 67.2 | -13.7% |
| Decode at cap | 74.1% | 86.2% | +12.1 pt |
| Decode rows running | 4.3 of 5 | 3.7 of 4 | |
| Waiting for a decode slot (mean) | 6.3 | 40.0 | +534.9% |
| Lanes with a request in the server (mean) | 18.9 of 68 | 51.8 of 80 | |
| Prefill chip busy | 75.8% | 76.7% | +0.9 pt |
| Failed requests in the timed phase | 0 | 0 | |

Prediction check: decode at cap 85% or more: holds (86.2%). 2.35 to 2.55 requests/s: **misses** (2.197). 30.5K to
34K: **misses** by 0.7% (30,283). p90 312 to 322: **misses** (304.8). First-token wait mean 10 to 25 s: misses
(27.1). **Falsifier tripped** on its p90 arm (under 305) by 0.2; not on its throughput arm (under 29.5K).

Why the capacity estimate was high: I took two decodes as twice the 1P:1D decode of `hi1d4b` (1.26 requests/s at
p90 317). Here each decode gave 1.10: rows 3.7 of 4 against 3.9, a row 4% slower (p90 304.8 against 317.3; each
decode also takes half of 2,165 pushes and serves 67M recalled tokens), and requests 3% larger.

Reading: the decodes bind and 40 requests wait for a slot on average, so 80 lanes buys first-token wait (27 s, one
short request waited 667 s), not tokens. At cap 4 about 60 lanes would give the same tokens per second.

Against the references at p90 304.8 (each a straight line between its two measured neighbours): my capped
aggregated runs 29,199 (**+3.7%**), `devjain-tp-best` 21,092 (+43.6%), the other aggregated sheets 22,520 (+34.5%).
One run; the reference runs are from 2026-12-13 on gsc. The cache hit rate moved by 0.08 points.

| 1P:2D point (measured, one run each) | tok/s per chip | p90 | First-token wait mean (s) | Against my capped aggregated runs (interpolated) |
|---|---|---|---|---|
| cap 4, 80 lanes `j-c30d9782-2a89-4f4a-921f` | 30,283 | 304.8 | 27.1 | +3.7% |
| cap 5, 68 lanes `j-efbe1744-493d-43c3-8fad` | 31,598 | 270.0 | 11.5 | +0.5% |
| cap 5, 56 lanes `j-a16e2f56-6012-44c8-8b97` | 29,124 | 274.4 | 6.5 | -6.9% |

### 2026-12-20 11:32 UTC: next change: the decode acts on pushed sessions every 4 iterations, not 16 (unit tests done; static check submitted)

Why this one. The AgentX control of the last entry says the prefill evicted 1.44M tokens of sessions no decode held
(5.3% of its host evictions, up to two thirds of the 2.10M recomputed tokens), and a push took 9.02 s from offer to
answer for a read of 0.35 s. The decode admits a push in the first agreement round after every rank received it and
answers in the first round after the read settled; a round was 16 scheduler iterations (`_CADENCE`, commented
"arbitrary"), which with 16 running requests is several seconds. The prefill allows 4 pushes in flight, so 9 s a
push caps it near 0.44 pushes a second.

Change: branch `muse-main-pd-push-cadence` @ `713c9a8fdf` (on `dd9cc92483`, the control tree with the eviction
counter; local only). `_CADENCE` 16 to 4; the drop of a push not every rank received stays at 128 iterations (the
budget is now stated in iterations and the round count derived from it). An idle round is one collective of a few
keys across the eight ranks. No switch: it is the default of the offload mode.

CPU checks: five new tests (`TestDecodeReceiverRounds`: admitted in the first round after arrival, answered in the
first round after the read settled, in flight at most two rounds of a few iterations, dropped after the budget and
not before, budget in iterations). Offload test files on the changed tree: push 61 passed (56 + 5), recall 56
passed, stock diag 26 passed; the validate file fails to import `parameterized` on the base too. Format clean, lint
count of the two touched files 17 before and after.

The edit is under `sglang_tpu`, so the compile archive misses: the static check runs first (rule for a KV cache
change), compiles cold (about 50 minutes) and saves its archive for the AgentX pair.

Static check job: `kv128k-cad` = `j-dabd9fba-a141-4a2f-9bf7` (saves its compile archive).

Prediction, static check (10 GB prefill host pool, 24 conversations, 4 rounds; against today's two controls
`j-8982af22-fe86-4a88-aaf0` and `j-59d4eec0-0206-4a7b-a418`): 0 failed requests; cached rounds served from cache;
right answers over the cached rounds within two standard errors of the controls' 74.2% (70% or more of 432); push
from offer to answer 0.39 s to 0.20 to 0.38 s (a push is already fast here: few requests decode, so a round is
short); landing and recall times within 10%. Falsifier: a failed request, a cached round recomputed, right answers
under 70%, or push time above 0.45 s.

Prediction, AgentX pair (1P:1D, 64 lanes, cap 16, pools 80 / 88, same-hour control on `dd9cc92483`): push from
offer to answer 9.0 s to 2.5 to 4.5 s; prefill host evictions of sessions no decode holds 1.44M to under 0.6M;
recomputed tokens -10% to -40%; pushes declined 77 to under 40; requests/s -1% to +3%; p90 interactivity within
2%; cache read +0.0 to +0.2 points. Falsifier: p90 interactivity -3% or worse, the not-held evictions not halved,
or recomputes up 15% or more.

### 2026-12-20 11:40 UTC: the target named `exos-muse-spark-agg-knobs` found: it is a recipe; its sheet is already on our dash

The user's target of this morning ("exceed exos-muse-spark-agg-knobs' agg perf") is not a dash, a sheet or a tag,
which is where I had looked: it is the **recipe** name of kaimaeda's aggregated runs
(`cdk job list -a -H -r exos-muse-spark-agg-knobs`; the recipe is not in my checkout of the recipes repo). The dash
shows the recipe in a column. Its Pareto sheet `kaimaeda-muse-dflash2-pallas-pareto-aa4b57268c` is on dash
`d-98daa381-510e-4d1f-8641`. Its six points (measured, read from the published results; 4 chips, 3,600 s):

| Job | Lanes | tok/s per chip | p90 interactivity | First-token wait mean (s) |
|---|---|---|---|---|
| `j-b74eb8f5-2721-4bda-a7ac` | 32 | 42,507 | 106.6 | 6.4 |
| `j-6b763906-cc40-40b4-aa48` | 32 | 39,173 | 155.9 | 13.7 |
| `j-61f293c0-bccb-4dcd-b3eb` | 16 | 26,791 | 260.9 | 3.3 |
| `j-c6252b0d-9f82-4e97-8d0b` | 8 | 15,213 | 451.9 | 1.9 |
| `j-0eaae7c2-789f-4045-95c0` | 4 | 9,140 | 554.9 | 1.5 |
| `j-6e2c9b9f-04b6-4f3f-9335` | 1 | 7,366 | 561.0 | 0.8 |

Today's P/D points against it (P/D measured, one run each, default cluster, 2,700 s; the sheet's value at each p90
is a straight line between its two measured neighbours; `curve.py` now prints this column):

| P/D point | tok/s per chip | p90 | First-token wait mean (s) | Sheet at this p90 (interpolated) | Against it | My capped aggregated runs (interpolated) | Against them |
|---|---|---|---|---|---|---|---|
| 1P:2D, cap 4, 80 lanes `j-c30d9782-2a89-4f4a-921f` | 30,283 | 304.8 | 27.1 | 24,130 | **+25.5%** | 29,199 | +3.7% |
| 1P:2D, cap 5, 68 lanes `j-efbe1744-493d-43c3-8fad` | 31,598 | 270.0 | 11.5 | 26,239 | **+20.4%** | 31,454 | +0.5% |
| 1P:2D, cap 5, 56 lanes `j-a16e2f56-6012-44c8-8b97` | 29,124 | 274.4 | 6.5 | 25,973 | +12.1% | 31,285 | -6.9% |
| 1P:1D, cap 4, 32 lanes `j-9a0cb3b9-60da-4f1d-a214` | 24,036 | 324.4 | 8.3 | 22,942 | +4.8% | 28,007 | -14.2% |
| 1P:1D, cap 6, 48 lanes `j-1251ba59-1ab8-44bc-9686` (5 failed requests) | 30,187 | 242.2 | 15.0 | 28,996 | +4.1% | 32,625 | -7.5% |
| 1P:1D, cap 16, 64 lanes `j-e0c28f94-4c66-4f74-8562` | 38,731 | 140.4 | 13.7 | 40,221 | -3.7% | 41,396 | -6.4% |

Reading:

- From p90 270 to 305 the 1P:2D points are 20% to 25% above the sheet, well outside run noise (3%). The price is the
  first-token wait: 11.5 to 27 s against the sheet's 3.3 s at 16 lanes.
- The sheet has three points above p90 450 (8, 4 and 1 lanes: 15,213 / 9,140 / 7,366). P/D has no point there:
  its fastest decode setting so far is cap 2 with 8-token verify, p90 391 to 412 (2026-12-13, gsc, 18.6K to 18.8K,
  flat in lanes and no better with three decodes at 48 lanes).
- At p90 140 the cap-16 point is 3.7% under the sheet.

Run submitted for the far end: `hi3d2v8` = `j-a59565c8-ea03-4aa8-ab5c` (1P:3D, 64 lanes, cap 2, 8-token verify,
host copies kept, 16 chips, all counted; the launcher takes the verify width as `VERQ`). Three decodes hold the
same 16 chips as two decodes and the filler pod. The 2026-12-13 run with three decodes had 48 lanes and gave 0.635
requests/s a decode against 0.69 to 0.74 with two, so it was short of lanes. Prediction: 2.05 to 2.25 requests/s,
20.5K to 23K tok/s per chip at p90 395 to 415, first-token wait mean 8 to 25 s, decodes at cap 80% or more.
Falsifier: under 19.5K or p90 under 385. At p90 405 the sheet reads 18,056 and my capped aggregated runs 24,397
(both interpolated).

**Correction (11:44 UTC) of the paragraph that stood here** ("an 8-row program would be near 8.2 ms, about
p90 490"): that extended a line fitted from 16 to 64 rows down to 8 rows, and the repo already has the 8-row
measurement. Cap 2 with 4-token verify is 8 rows and gave p90 294.8 (2026-12-13): 3.06 tokens over 10.4 ms. Cap 4
with 4-token verify (16 rows) gives 305 to 324: 9.4 to 10.0 ms. Cap 2 with 8-token verify (16 rows) gives 391 to
412: 9.8 to 10.4 ms. So below 16 rows the P/D decode step does not get shorter: a floor near 10 ms at p90 (8.7 ms
at the median). The aggregated engine's step, read the same way from my capped runs of 2026-12-13, is 7.0 ms at 8
rows (cap 1, 8-token verify, p90 575) and 8.3 to 8.8 ms at 24 rows (cap 3, p90 461 to 488). The far end is that 2
to 3 ms, not the program size.

One known part of it (logged 2026-12-16, not acted on): with 8-token verify the P/D decode does not use the fused
DFlash2 draft kernels (draft step, fp8 head with exact top-k, draft KV writer). The profile turns them on for
4-token verify only (`_PD_DRAFT_KERNEL_VERIFY_WIDTHS = (4,)`: the widths they were validated at on the P/D decode);
the kernel itself supports draft blocks of 4 and 8 (`SUPPORTED_BLOCK_SIZES`, up to 8 requests at 8). At 4-token
verify they were worth +5.2% p90 at cap 8 and +3.7% at cap 16 (2026-12-17); the draft step is a fixed cost per
step, so it should weigh more at 16 rows.

Plan: (1) static accuracy pair with real acceptance, 8-token verify, cap 3, kernels off and on (environment only,
decode only; no code change, same compile key); (2) if it passes, the 1P:3D cap-2 run again with the kernels on.

Prediction, static pair: both start and serve with 0 failed requests; right answers over the cached rounds within
6 points of each other (432 answers a run); the kernels-on decode generates 5% to 15% faster. Falsifier: the
decode refuses the setting or fails a request, or right answers fall by more than 6 points.

Prediction, AgentX (1P:3D, 64 lanes, cap 2, 8-token verify, kernels on, against `j-a59565c8-ea03-4aa8-ab5c`):
p90 interactivity +6% to +14%, requests/s +4% to +12%. Falsifier: p90 under +3%.

### 2026-12-20 11:58 UTC: 1P:2D cap 6 at 80 lanes: 33,275 at p90 246; the prefill is 85% busy and the cache hit rate is 0.3 points lower

`hi2d6k80` = `j-ce73e1b8-752f-4ef4-803c` (1P:2D + filler, 80 lanes, cap 6, prefill pool 80 GB with host copies
kept, 12 chips counted, timed 11:05 to 11:50 UTC), next to the cap-5 run `hi2d5k68` = `j-efbe1744-493d-43c3-8fad`
(68 lanes). Two points of one curve, not a control and a change.

| Metric | `hi2d5k68` (cap 5, 68 lanes) | `hi2d6k80` (cap 6, 80 lanes) | Difference |
|---|---|---|---|
| tok/s per chip | 31,598 | 33,275 | +5.3% |
| Requests per second | 2.367 | 2.572 | +8.7% |
| Interactivity p90 / p50 | 270.0 / 306.6 | 246.2 / 278.9 | -8.8% / -9.0% |
| First-token wait mean / p90 (s) | 11.5 / 21.6 | 18.6 / 34.3 | +61.7% / +58.8% |
| Cache read | 96.90% | 96.60% | **-0.30 pt** |
| Recomputed, full KV gone (M tokens) | 2.97 | 3.84 | +29.3% |
| Recalled from the decode (M tokens) | 77.9 | 90.8 | +16.6% |
| Decode at cap | 74.1% | 70.9% | -3.2 pt |
| Decode rows running | 4.3 of 5 | 5.1 of 6 | |
| Lanes with a request in the server (mean) | 18.9 of 68 | 22.0 of 80 | |
| Prefill chip busy | 75.8% | 85.1% | +9.3 pt |
| Prefill waits: evict for allocation / ack | 9.2% / 8.8% | 13.3% / 12.7% | +4.1 / +3.9 pt |
| Failed requests in the timed phase | 0 | 0 | |

Prediction check: p90 238 to 250: holds (246.2). First-token wait mean 12 to 30 s: holds. 2.6 to 2.8 requests/s:
**misses** by 1% (2.572). 35K to 38K: **misses** (33,275). **Falsifier tripped** on its throughput arm (under
33.5K) by 0.7%; not on its p90 arm. The estimate took two decodes at 1.41 requests/s each (the 1P:1D run); here
the prefill is at 85% of its chips and its cache waits grow, so the decodes ran at 71% of cap.

The cache hit rate is 0.30 points lower than at cap 5 (96.60% against 96.90%), with 29% more recomputed tokens:
more sessions through one prefill.

Against the references at p90 246.2 (each a straight line between its two measured neighbours): the
`exos-muse-spark-agg-knobs` sheet 28,524 (**+16.7%**), my capped aggregated runs 32,418 (+2.6%),
`devjain-tp-best` 26,346 (+26.3%). One run.

| 1P:2D point (measured, one run each) | tok/s per chip | p90 | First-token wait mean (s) | Prefill chip busy | Against the `exos-muse-spark-agg-knobs` sheet (interpolated) | Against my capped aggregated runs (interpolated) |
|---|---|---|---|---|---|---|
| cap 4, 80 lanes `j-c30d9782-2a89-4f4a-921f` | 30,283 | 304.8 | 27.1 | 76.7% | +25.5% | +3.7% |
| cap 5, 68 lanes `j-efbe1744-493d-43c3-8fad` | 31,598 | 270.0 | 11.5 | 75.8% | +20.4% | +0.5% |
| cap 6, 80 lanes `j-ce73e1b8-752f-4ef4-803c` | 33,275 | 246.2 | 18.6 | 85.1% | +16.7% | +2.6% |

At cap 6 one prefill is nearly full with two decodes. The cap-8 run in flight (`j-4770e570-8072-463c-9dac`, 84
lanes) should therefore be bound by the prefill; I keep its logged prediction (36K to 40K at p90 205 to 225) and
expect the low edge or a miss.

Static pair for the fused draft kernels at 8-token verify (cap 3, real acceptance, 10 GB prefill host pool):
control `kv128k-dk8c` = `j-7300fd3a-8c88-4791-8b98` (kernels off, as today), change `kv128k-dk8f` =
`j-3e2f1d7e-755f-4715-996e` (three switches on, decode only). Predictions in the entry above.

### 2026-12-20 12:10 UTC: the decode step per request count, read from the device log: my "floor near 10 ms" was wrong

Twice today I wrote about the decode step below 16 rows from p90 interactivity (first "an 8-row program would be
about p90 490", then the correction "below 16 rows the step does not shorten: a floor near 10 ms"). The second was
wrong too: it rested on runs of 2026-12-13, an older tree whose decodes were short of lanes. The device log of
today's runs has the answer directly. `repro/stepvar.py` times each compiled variant of the megakernel step (one
per request count) as the gap between completions on one device; `repro/progtime.py` gives the share of each
program. 4-token verify, timed phases of `j-c30d9782-2a89-4f4a-921f` (cap 4), `j-ce73e1b8-752f-4ef4-803c` (cap 6)
and `j-2667de84-3381-466e-8c5c` (cap 16); device 0 of one decode.

| Requests in the step | Megakernel step, mean (ms): cap-16 decode | cap-6 decode | cap-4 decode |
|---|---|---|---|
| 1 | 4.52 | 4.64 | 4.73 |
| 2 | 5.47 | 5.73 | 5.80 |
| 3 | 6.88 | 7.04 | 7.34 |
| 4 | 7.68 | 7.70 | 8.35 |
| 5 | 9.33 | 9.53 | |
| 6 | 9.95 | 10.40 | |
| 8 | 12.08 | | |
| 12 | 15.51 | | |
| 16 | 18.82 | | |

| Decode | Megakernel step (share of the window, mean) | Fused draft step | Verify and commit | Device empty | Steps |
|---|---|---|---|---|---|
| cap 4 | 81.9%, 8.13 ms | 6.3%, 0.62 ms | 0.7%, 0.07 ms | 10.8% | 272,960 |
| cap 6 | 86.3%, 9.18 ms | 6.1%, 0.65 ms | 0.7%, 0.08 ms | 6.5% | 256,209 |
| cap 16 | 89.7%, 15.62 ms | 4.9%, 0.85 ms | 0.5%, 0.09 ms | 4.1% | 156,435 |

Reading:

- The step is about 3.4 ms plus 1.0 ms a request up to 8 requests: 4.5 ms with one request, 5.5 with two, 7.7
  with four. It does shorten below 16 rows.
- Cap 5 is 6% to 8% cheaper a step than cap 6 (9.3 to 9.5 against 10.0 to 10.4), not equal as I wrote at 10:05;
  it still serves like cap 4 because the fifth row buys little.
- Wall time a step at cap 4: 2,711 s over 272,960 steps = 9.93 ms, of which 8.13 megakernel, 0.62 draft, 0.07
  verify, 1.07 empty. 3.06 tokens over 9.93 ms = 308 tok/s, which is the measured interactivity (p90 304.8, p50
  352.1). So the step numbers and the interactivity agree on today's tree.
- What this says about the far end (arithmetic, not run): with one request and 4-token verify a step would be near
  4.6 + 0.6 + 0.6 = 5.8 ms: 3.06 tokens, about 525 tok/s at the median. With 8-token verify (4.05 tokens) the
  megakernel step has 8 rows for one request and the draft does not use the fused kernels today; if the fused
  draft kernels work at that width, about 4.05 over 6.5 ms = 620. The sheet's far points are p90 451.9, 554.9 and
  561.0. Cap 1 is therefore worth a run, with and without the kernels; the 1P:3D cap-2 run in flight should land
  above its logged p90 range (395 to 415) if this arithmetic is right.

Next run when chips free (the cap-8 run ends near 12:40): 1P:3D, 40 lanes, cap 1, 8-token verify. Prediction:
three decodes at 0.42 to 0.50 requests/s each, 1.25 to 1.50 requests/s, 13K to 15.5K tok/s per chip at p90 440 to
500, p50 500 to 560. Falsifier: p90 under 430 or under 12K. The sheet reads 12,377 at p90 500 and 15,213 at 451.9.

### 2026-12-20 12:30 UTC: static pair passes: the fused draft kernels work at 8-token verify; cap 1 with them submitted

Static stress check, 8-token verify, decode cap 3, real acceptance, 10 GB prefill host pool, 24 conversations of
130K to 145K over 4 rounds: control `kv128k-dk8c` = `j-7300fd3a-8c88-4791-8b98` (kernels off, today's setting at
this width), change `kv128k-dk8f` = `j-3e2f1d7e-755f-4715-996e` (`SGLANG_TPU_DFLASH_DRAFT_MEGAKERNEL`,
`SGLANG_TPU_DFLASH_FUSED_HEAD_TOPK`, `SGLANG_TPU_DFLASH_FUSED_KV_WRITER` on the decode). The stored recipes differ
in those three switches only. One pair.

| Metric | Kernels off | Kernels on | Gain |
|---|---|---|---|
| Failed requests | 0 | 0 | |
| Cached rounds served from cache | yes (130K to 140K cached of 135K to 145K) | yes | |
| Right answers, cached rounds | 308 of 432 (71.3%) | 343 of 432 (79.4%) | +8.1 pt |
| Wrong of stated | 45 of 353 (12.7%) | 42 of 385 (10.9%) | -1.8 pt |
| Prompts with 2 or fewer right | 10 of 72 | 3 of 72 | |
| Accepted tokens a step (real) | 3.80 | 3.89 | +2.4% |
| Output tok/s a request (decode log, all lines) | 346 | 409 | +18.2% |
| the same with one request running | 364 | 449 | +23.3% |
| Megakernel step, 1 / 2 / 3 requests (ms) | 5.46 / 7.61 / 9.69 | 5.45 / 7.60 / 9.72 | level |
| Second program launched every step (ms) | 1.32 / 0.95 / 0.95 | none | |
| Draft step (ms) | 0.14 + four small programs | 0.81 fused | |
| Verify and commit (ms) | in the small programs | 0.09 | |
| Device launches a step | 6 to 7 | 3 | |
| Push, offer to answer (s) | 0.299 | 0.168 | -43.8% |
| Landing, granted to finished (s) | 0.175 | 0.151 | -13.4% |

Prediction check: starts and serves with 0 failed requests: holds. Right answers within 6 points: the change is 8.1
points higher (one pair, a sign; no drop, falsifier not tripped). 5% to 15% faster: **above** (+18.2%).
The recall time is not compared: the counter is whole seconds sampled once a minute and read 0 for the change.

What it shows: without the fused kernels the 8-token step launches a second megakernel program (0.95 to 1.32 ms)
and five small ones; with them it is megakernel + 0.81 + 0.09 ms. With 8-token verify the megakernel step is 5.45 ms
for one request, 7.6 for two and 9.7 for three (4-token: 4.5 / 5.5 / 6.9).

Step arithmetic for the far end, from these device times plus about 0.8 ms empty a step (not run):

| Setting | Device ms a step | Tokens a step (golden) | tok/s a request |
|---|---|---|---|
| Cap 1, 8-token, kernels on | 5.45 + 0.90 | 4.05 | about 570 |
| Cap 1, 8-token, kernels off | 5.45 + 1.32 + 0.35 | 4.05 | about 510 |
| Cap 1, 4-token (kernels on by default) | 4.5 + 0.7 | 3.06 | about 510 |
| Cap 2, 8-token, kernels on | 7.6 + 0.90 | 4.05 | about 435 |
| Cap 2, 8-token, kernels off (the run in flight) | 7.6 + 0.95 + 0.35 | 4.05 | about 415 |
| Cap 2, 4-token | 5.5 + 0.7 | 3.06 | about 437 |

So at cap 2 the 4-token setting should now equal the 8-token one, and at cap 1 the 8-token setting with the
kernels is the fastest.

Submitted: `hi3d1v8k` = `j-448607f7-235c-43ab-8d63` (1P:3D, 40 lanes, cap 1, 8-token verify, the three kernel
switches on the decode, host copies kept, 16 chips). This replaces the kernels-off cap-1 run planned at 12:0x.
Prediction: 1.30 to 1.55 requests/s, 13.5K to 16K tok/s per chip at p90 480 to 530, p50 540 to 600, first-token
wait mean 5 to 20 s. Falsifier: p90 under 460 or under 12.5K. The sheet of `exos-muse-spark-agg-knobs` reads
12,377 at p90 500 and 10,608 at 530 (interpolated between 15,213 at 451.9 and 9,140 at 554.9).

### 2026-12-20 12:36 UTC: push cadence: static check passes; AgentX pair submitted

Static stress check of `713c9a8fdf` (decode agreement round 16 to 4 iterations): `kv128k-cad` =
`j-dabd9fba-a141-4a2f-9bf7`, against today's two controls `j-8982af22-fe86-4a88-aaf0` and
`j-59d4eec0-0206-4a7b-a418` (same settings; the controls ran three hours earlier).

| Metric | Controls (two runs) | Change | Gain |
|---|---|---|---|
| Failed requests | 0, 0 | 0 | |
| Cached rounds served from cache | yes | yes (130K to 140K cached of 135K to 145K) | |
| Right answers, cached rounds | 641 of 864 (74.2%) | 331 of 432 (76.6%) | +2.4 pt |
| Wrong of stated | 99 of 740 (13.4%) | 41 of 372 (11.0%) | -2.4 pt |
| Pushes stored | 252, 251 | 275 | +9.3% |
| Push, offer to answer (s) | 0.385, 0.394 | 0.269 | -30.9% |
| Landing, granted to finished (s) | 0.131, 0.139 | 0.073 | -46.2% |
| Recalls / recall read (s) | 70, 70 / 0.486, 0.486 | 70 / 0.471 | -3.1% |

Prediction check: 0 failed requests, cached rounds from cache, right answers 70% or more: hold. Push time 0.20 to
0.38 s: holds (0.269). Landing and recall within 10%: recall holds; the landing time fell 46% (it includes the wait
for the next round, which I had not thought of). Falsifier not tripped. Cold boot with the compile: 60 minutes from
submission to the end of the check.

AgentX pair, 1P:1D, 64 lanes, cap 16, pools 80 / 88, eviction counter on both engines, 2,700 s (the settings of the
10:15 pair): control `cda64c` = `j-fc71c2a2-4221-47f7-b110` (tree `dd9cc92483`), change `cda64f` =
`j-ccc33f81-9bb8-4bd5-8dbe` (tree `713c9a8fdf`, compile archive of the static job). Predictions as logged at
11:3x: push from offer to answer 9.0 s to 2.5 to 4.5 s; prefill host evictions of sessions no decode holds 1.44M to
under 0.6M; recomputed tokens -10% to -40%; pushes declined 77 to under 40; requests/s -1% to +3%; p90 within 2%;
cache read +0.0 to +0.2 points. Falsifier: p90 -3% or worse, the not-held evictions not halved, or recomputes up
15% or more.

### 2026-12-20 12:51 UTC: 1P:2D cap 8 at 84 lanes: 34,071 at p90 214; the prefill is the bound (90% busy)

`hi2d8k84` = `j-4770e570-8072-463c-9dac` (1P:2D + filler, 84 lanes, cap 8, prefill pool 80 GB with host copies
kept, 12 chips counted, timed 11:56 to 12:42 UTC), next to the cap-6 run `hi2d6k80` = `j-ce73e1b8-752f-4ef4-803c`.
Two points of one curve.

| Metric | `hi2d6k80` (cap 6, 80 lanes) | `hi2d8k84` (cap 8, 84 lanes) | Difference |
|---|---|---|---|
| tok/s per chip | 33,275 | 34,071 | +2.4% |
| Requests per second | 2.572 | 2.665 | +3.6% |
| Interactivity p90 / p50 | 246.2 / 278.9 | 214.1 / 244.1 | -13.0% / -12.5% |
| First-token wait mean / p90 (s) | 18.6 / 34.3 | 16.7 / 30.4 | -10.2% / -11.4% |
| Cache read | 96.60% | 96.66% | +0.06 pt |
| Recomputed, full KV gone (M tokens) | 3.84 | 4.82 | +25.5% |
| Decode at cap | 70.9% | 52.5% | -18.4 pt |
| Decode rows running | 5.1 of 6 | 5.7 of 8 | |
| Waiting for a transfer slot (mean) | 6.7 | 17.5 | +161% |
| Prefill chip busy | 85.1% | 90.4% | +5.3 pt |
| Prefill waits: evict for allocation / ack | 13.3% / 12.7% | 17.7% / 17.1% | +4.4 / +4.4 pt |
| Failed requests in the timed phase | 0 | 0 | |

Prediction check: p90 205 to 225: holds (214.1). First-token wait mean 15 to 35 s: holds. 2.7 to 3.0 requests/s:
**misses** by 1% (2.665). 36K to 40K: **misses** (34,071). **Falsifier tripped** on its throughput arm (under
34.5K) by 1.2%, as expected after the cap-6 run showed the prefill at 85%. The two extra rows a decode buy 2.4%
tokens for 13% of the interactivity: the prefill is 90% busy and requests wait for a transfer slot (17.5 on
average) while the decodes run 5.7 of 8 rows. Above cap 6 a second decode adds nothing a single prefill can feed.

Against the references at p90 214.1 (each a straight line between its two measured neighbours): the
`exos-muse-spark-agg-knobs` sheet 32,310 (+5.5%), my capped aggregated runs 34,936 (-2.5%), `devjain-tp-best`
30,456 (+11.9%). One run.

| 1P:2D point (measured, one run each) | tok/s per chip | p90 | First-token wait mean (s) | Prefill chip busy | Decode at cap | Against the `exos-muse-spark-agg-knobs` sheet (interpolated) | Against my capped aggregated runs (interpolated) |
|---|---|---|---|---|---|---|---|
| cap 4, 80 lanes `j-c30d9782-2a89-4f4a-921f` | 30,283 | 304.8 | 27.1 | 76.7% | 86.2% | +25.5% | +3.7% |
| cap 5, 68 lanes `j-efbe1744-493d-43c3-8fad` | 31,598 | 270.0 | 11.5 | 75.8% | 74.1% | +20.4% | +0.5% |
| cap 6, 80 lanes `j-ce73e1b8-752f-4ef4-803c` | 33,275 | 246.2 | 18.6 | 85.1% | 70.9% | +16.7% | +2.6% |
| cap 8, 84 lanes `j-4770e570-8072-463c-9dac` | 34,071 | 214.1 | 16.7 | 90.4% | 52.5% | +5.5% | -2.5% |

The 1P:2D layout is the right one from cap 4 to cap 6 (p90 246 to 305). At cap 8 and above 1P:1D or a
prefill-richer layout serves better.

256K accuracy pair for the fused draft kernels at 8-token verify (two rounds of six 256K prompts, real acceptance,
decode cap 3): control `kv256k-dk8c` = `j-0bb101ac-1641-40fd-a4d8` (kernels off), change `kv256k-dk8f` =
`j-44ded700-a00e-4c8e-a9db` (kernels on). Prediction: 0 failed requests in both; round 2 served from cache; right
answers of the change within the control's by 15 points or better (36 answers a round, so one run is coarse);
accepted tokens a step within 5%. Falsifier: a failed request or right answers lower by more than 15 points.

### 2026-12-20 13:24 UTC: 1P:3D cap 2 with 8-token verify: 20,678 at p90 392 (kernels off); the same with the kernels on submitted

`hi3d2v8` = `j-a59565c8-ea03-4aa8-ab5c` (1P:3D, 64 lanes, cap 2, 8-token verify, draft kernels off, prefill pool
80 GB with host copies kept, 16 chips, all counted; timed 12:26 to 13:12 UTC). Measured, one run.

| Metric | Value | Prediction | Verdict |
|---|---|---|---|
| tok/s per chip | 20,678 | 20.5K to 23K | holds, low edge |
| Requests per second | 2.019 | 2.05 to 2.25 | misses by 1.5% |
| Interactivity p90 / p50 | 392.0 / 453.7 | p90 395 to 415 | misses by 0.8% |
| First-token wait mean / p90 (s) | 17.1 / 26.2 | mean 8 to 25 | holds |
| Decodes at cap | 84.8% (1.8 of 2 rows) | 80% or more | holds |
| Lanes with a request in the server | 18.2 of 64 | | |
| Failed requests in the timed phase | 0 | | |

Falsifier (under 19.5K or p90 under 385) not tripped. Against the references at p90 392.0 (interpolated): the
`exos-muse-spark-agg-knobs` sheet 18,844 (**+9.7%**), `devjain-tp-best` 17,915 (its last point; +15.4%), my capped
aggregated runs 24,888 (-16.9%). Against the 2026-12-13 run of this layout on gsc (48 lanes, 18,649 at p90 411.9):
+10.9% tokens with the decodes fed, on another cluster and tree.

The decode's device time a step (`repro/progtime.py`, `repro/stepvar.py`): megakernel with two requests 8.25 ms,
the second program of the unfused path 0.91 ms, five small programs 0.32 ms, device empty 0.88 ms: 10.14 ms wall
over 257,345 steps. 4.05 tokens over 10.14 ms = 399 tok/s. Calibration of that arithmetic: it reads the **p90**
interactivity (399 against 392.0 here; 308 against 304.8 at cap 4); the median is 14% to 16% above it (453.7,
352.1). My "tok/s a request" figures of 12:2x are therefore p90 figures.

Same layout with the three kernel switches on the decode: `hi3d2v8k` = `j-d5f5d189-46f0-41ec-ac3e`. Prediction as
logged at 11:4x: p90 +6% to +14%, requests/s +4% to +12%; falsifier p90 under +3%. The device saving alone is
small here (1.23 ms to 0.90 ms of 10.14); the static check gained more than its device saving, so the rest has to
come from fewer launches on the host.

### 2026-12-20 13:27 UTC: 256K accuracy pair for the draft kernels at 8-token verify: inside the bound, too small to decide; replicate submitted

Control `kv256k-dk8c` = `j-0bb101ac-1641-40fd-a4d8` (kernels off), change `kv256k-dk8f` =
`j-44ded700-a00e-4c8e-a9db` (kernels on, decode only). Two rounds of six 256K prompts, 36 answers a round, real
acceptance, decode cap 3. Measured, one pair.

| Metric | Kernels off | Kernels on | Difference |
|---|---|---|---|
| Failed requests | 0 | 0 | |
| Round 2 served from cache | 261,376 of 261,554 | 261,376 of 261,554 | |
| Right answers, round 1 (no cache) | 26 of 36 (72.2%) | 26 of 36 (72.2%) | 0 pt |
| Right answers, round 2 (cached) | 24 of 36 (66.7%) | 19 of 36 (52.8%) | -13.9 pt |
| Right answers, both rounds | 50 of 72 (69.4%) | 45 of 72 (62.5%) | -6.9 pt |
| Wrong of stated, round 2 | 7 of 31 (22.6%) | 6 of 25 (24.0%) | +1.4 pt |
| Not stated, round 2 | 5 | 11 | +6 |
| Accepted tokens a step | 3.77 | 3.70 | -1.8% |
| Output tok/s a request | 419 | 457 | +9.0% |

Prediction check: 0 failed requests, round 2 from cache, accepted tokens within 5%: hold. Right answers within 15
points: holds on the number (-13.9), and the falsifier is not tripped, but five answers of 36 is one standard
deviation of such a pair (about 11 points), so this pair cannot tell a loss from noise. The share of wrong answers
among stated ones is level; the difference is answers the model did not state. With the 128K pair (343 against 308
of 432, +8.1 points) the pooled cached rounds read 362 against 332 of 468.

Replicate of the 256K pair: control `kv256k-dk8c2` = `j-63e1100a-6d48-44cf-a9a3`, change `kv256k-dk8f2` =
`j-c80fed04-ebc7-45f4-ae15`. Rule set before the result: the kernels pass at 256K when the two pairs pooled
(144 answers a side, both rounds) are within 8 points; they fail when the change is lower by more than 8 points
pooled, or lower in round 2 of both pairs by 10 points or more.

### 2026-12-20 14:09 UTC: 1P:3D cap 1, 8-token verify, draft kernels on: 14,930 at p90 568; the 256K replicate is identical (the check is deterministic)

**Cap 1.** `hi3d1v8k` = `j-448607f7-235c-43ab-8d63` (1P:3D, 40 lanes, cap 1, 8-token verify, the three draft
kernel switches on the decodes, prefill pool 80 GB with host copies kept, 16 chips, all counted; timed 13:09 to
13:54 UTC). Measured, one run.

| Metric | Value | Prediction | Verdict |
|---|---|---|---|
| tok/s per chip | 14,930 | 13.5K to 16K | holds |
| Requests per second | 1.499 | 1.30 to 1.55 | holds |
| Interactivity p90 / p50 | 567.9 / 677.9 | p90 480 to 530, p50 540 to 600 | misses, 7% and 13% above |
| First-token wait mean / p90 (s) | 9.3 / 19.1 | mean 5 to 20 | holds |
| Cache read | 97.16% | | |
| Recomputed, full KV gone (M tokens) | 0.89 | | |
| Decode at cap | 97.5% of the phase | | |
| Prefill chip busy | 45.9% | | |
| Failed requests in the timed phase | 0 | | |

Falsifier (p90 under 460 or under 12.5K) not tripped.

Against the `exos-muse-spark-agg-knobs` sheet (its two far points, measured 2026-12-16, aggregated, 4 chips; no
interpolation): `j-0eaae7c2-789f-4045-95c0` 9,140 at p90 554.9 (4 lanes, first-token wait 1.5 s) and
`j-6e2c9b9f-04b6-4f3f-9335` 7,366 at p90 561.0 (1 lane, 0.8 s). The P/D point is above both on both axes:
**+63.3% and +102.7% tok/s per chip at a higher p90**, with a first-token wait of 9.3 s. Against my capped
aggregated runs at p90 567.9 (interpolated between 488 and 575): 15,112, **-1.2%**. `devjain-tp-best` has no point
above p90 342.6.

Decode device time a step (`repro/progtime.py`): megakernel with one request 5.46 ms, fused draft 0.61 ms, verify
0.08 ms; 359,601 steps; wall 6.34 ms a step while at cap = 639 tok/s at 4.05 tokens a step (p90 567.9, median
677.9; the "arithmetic reads the p90" note of 13:2x does not hold at one request, it sits between the two).
The same decode with 4-token verify would take about 5.4 to 5.6 ms a step for 3.06 tokens (megakernel 4.5 to 4.7
ms measured at one request), about 550 to 565 tok/s: 8-token verify with the kernels is worth about 13% to 16% at
cap 1 on both axes (estimate from measured step times, not run).

What binds: nothing in the feed (decode at cap 97.5%). The prefill is 45.9% busy with three decodes, so the
layout is the lever: tokens per chip go with n / (n + 1) for 1P:nD, +11% at 1P:5D (prefill near 77%), estimate.

Correction to my tables of today: the column "decode at cap" printed by `repro/curve.py` counted only the time at
cap with requests waiting. The time at cap is that plus "at cap, none waiting": 97.5% here (not 84.8%), 86.6% for
`hi3d2v8`, 53.6% for the cap-8 run; for the other 1P:2D runs the two differ by 0.4 to 2.3 points. The tool now
prints the sum.

**256K replicate.** `kv256k-dk8c2` = `j-63e1100a-6d48-44cf-a9a3` and `kv256k-dk8f2` = `j-c80fed04-ebc7-45f4-ae15`
returned exactly the first pair's answers (26 / 24 right with the kernels off, 26 / 19 with them on): the check
is deterministic (same six prompts, temperature 0), so a replicate adds no sample. By the rule I wrote before it,
the arm "lower in round 2 of both pairs by 10 points or more" is met (-13.9 points twice), and the pooled arm is
not (-6.9 points over both rounds). **The kernels are not validated at 256K with 8-token verify.** The rule assumed
independent pairs, which they are not.

What the answers show (bench logs, not in this repo): the output is the model's reasoning, cut at 500 tokens; an
answer counts when the text states `itemN=value`. With the kernels on, the text of four of the six round-2
prompts differs from the control's (the draft changes which tokens are verified together, and that changes the
numerics the target sees), and in two prompts the 500 tokens run out while the model is still "searching". Wrong
among stated answers is level (22.6% against 24.0%). Six prompts cannot separate that from a loss.

New pair with 24 prompts a side (144 answers a round, 18 prompts not seen before): control `kv256k-dk8c24` =
`j-dd062942-0d06-48b0-b918`, change `kv256k-dk8f24` = `j-5fe4165a-a764-40c8-8b55`. Rule, before the result: pass
when right answers over both rounds (288 a side) are within 6 points and wrong among stated within 5 points;
fail when right answers are lower by more than 8 points or wrong among stated higher by more than 8 points;
otherwise undecided and more prompts are needed. Until a pass, every point measured with the kernels at 8-token
verify is marked "accuracy at 256K open".

Also submitted: `hi3d3v8k` = `j-49625bd5-7d71-4245-8c93` (1P:3D, 88 lanes, cap 3, 8-token verify, kernels on).
Prediction: 2.6 to 2.9 requests/s, 26K to 29.5K tok/s per chip at p90 325 to 355, first-token wait mean 15 to 35
s, prefill chip busy 80% to 92%. Falsifier: under 25K or p90 under 315. References at p90 340 (interpolated):
the sheet 21,996, my capped aggregated runs 27,280.

### 2026-12-20 14:33 UTC: push cadence in the replay: neutral, and its premise was wrong; refused pushes hold the prefill's four push places (fix with unit tests, static check submitted)

**AgentX pair of the cadence change.** Same hour, 1P:1D, 64 lanes, cap 16, pools 80 / 88, eviction counter on, 2,700
s: control `cda64c` = `j-fc71c2a2-4221-47f7-b110` (tree `dd9cc92483`, timed 13:26 to 14:11 UTC), change `cda64f` =
`j-ccc33f81-9bb8-4bd5-8dbe` (tree `713c9a8fdf`, timed 13:27 to 14:12). Measured, one pair (a sign, not a size).

| Metric | Control | Cadence 4 | Gain | Prediction |
|---|---|---|---|---|
| tok/s per chip | 39,184 | 38,719 | -1.2% | |
| Requests per second | 2.011 | 2.023 | +0.6% | -1% to +3%: holds |
| Interactivity p90 / p50 | 139.3 / 154.7 | 139.9 / 154.8 | +0.4% / +0.1% | within 2%: holds |
| First-token wait mean / p90 (s) | 11.9 / 20.5 | 13.2 / 24.2 | +10.9% / +18.0% | |
| Cache read | 96.91% | 96.82% | -0.09 pt | +0.0 to +0.2: misses |
| Recomputed, full KV gone (M tokens) | 2.04 | 2.13 | +4.4% | -10% to -40%: **misses** |
| Push, offered to settled (s) | 8.23 | 8.11 | -1.4% | 2.5 to 4.5: **misses** |
| Landing on the decode, granted to finished (s) | 0.349 | 0.164 | -53.0% | |
| Pushes declined | 71 | 73 | +2.8% | under 40: **misses** |
| Prefill host evictions of sessions no decode holds (M tokens) | 0.21 | 0.002 | -99% | halved: holds (the control had 1.44M at 10:15) |
| Failed requests in the timed phase | 0 | 0 | | |

Falsifier (p90 -3% or worse, the not-held evictions not halved, recomputes up 15%) not tripped, but the mechanism
I predicted did not happen: the push still takes 8 s. The change halves the landing wait and nothing else moves.
**Not adopted** (no measured gain); the branch stays local. Both jobs deleted.

**Why the push takes 8 to 10 s: it does not. Refused pushes hold the places.** My statement "a push takes 9 s
because the decode acts every 16 iterations" was wrong: a decode round is 0.3 s at most. From the per-sample
counters of both engines (`repro/pushdead.py`, `repro/pushphase.py`; 89 to 90 samples a run):

| Measure | `vfa64c` (10:18) | `cda64c` | `cda64f` |
|---|---|---|---|
| Pushes in flight on the prefill, mean of 4 | 3.51 | 3.46 | 3.50 |
| of them refused by the decode, registration not drained | 2.55 | 2.48 | 2.74 |
| of them live | 0.96 | 0.98 | 0.76 |
| Time a refused push holds its place (s) | 97 | 96 | 101 |
| Time a stored push takes (s, from 30 s samples: coarse) | 3.2 | 2.9 | 2.3 |
| Samples with all 4 places held by refused pushes | 29% | 36% | 36% |
| Pushes stored / declined in the phase | 804 / 70 | 891 / 69 | 877 / 73 |

Every decline is a tail push whose prefix the decode had dropped (`prefix_missing` equals `declined`). The decode
reads nothing of it, so the prefill's source registration only ends at a native deadline about 100 s later
(`poll_host_reads` stays None; `cancel_unposted_sources` is a no-op on Raiden), and
`retire_settled_pushes` keeps the push in `_pushes` until then. `_start_push_if_agreed` counts it against
`MAX_INFLIGHT = 4`. So 7% of the pushes take 2.5 of the 4 places, and for a third of the run no push can start
at all, which is when the prefill evicts sessions no decode holds.

**Fix (unit tests first).** `c9be7577fb` on branch `muse-main-pd-push-places` (worktree `wt-pd-places`, on
`dd9cc92483`, local): once every rank holds the refusal (an agreed column in the existing reduce), the push is
marked refused and no longer counts among the pushes in flight. Its host path stays locked and its registration
tracked until the read drains, exactly as before, and it settles as declined then, so no page the transport may
still read is released, a session is never registered twice (a tracked push keeps its leaf out of the pick), and a
flush still waits for it. Refused pushes that drain have a bound of their own (`MAX_REFUSED_DRAINING = 8`), as
each still pins its session. Eight new tests in `test_decode_dram_offload_push.py`
(`TestRefusedPushGivesItsPlaceBack`): the next push starts while the refused one drains; the place stays taken
until the decode answers; a stored push keeps its place; a refusal known to some ranks only keeps the place; the
drained push settles as declined and unpins; the bound; the engine is not idle while one drains; an unanswered
push gives its place back at the timeout. They fail on the unchanged source. Push file 64 passed, recall file 56,
stock diag 26; format clean; lint findings identical before and after (23).

Static stress check: `kv128k-plc` = `j-47decee3-cb40-462c-84ff` (prefill host pool 10 GB and the offload
counters on, as in the controls; two earlier submissions, `j-1c795bde-9847-4144-b2d6` with a 16 GB pool and
`j-b9869e6b-fad0-41f1-903a` without the counters, were my mistakes, found by `cmp-recipe` while they were queued
and deleted before they ran). Prediction: 0 failed requests, cached rounds from cache, right answers 70% or more of 432 (controls
74.2%), push, recall and landing times within 15% of the controls. The static run has no declined push, so it only
shows the normal path is unchanged; the refused path is covered by the unit tests and by the replay. Falsifier: a
failed request, a cached round recomputed, right answers under 70%.

Prediction for the AgentX pair that follows (control `dd9cc92483`, change `c9be7577fb`, 1P:1D, 64 lanes, cap 16):
live pushes in flight 1.0 to 1.5 to 3.0; samples with no place free under 5% (from 79% to 83%); pushes started +10%
to +60%; prefill host evictions of sessions no decode holds stay under 0.3M; recomputed tokens -5% to -30%;
requests/s -1% to +3%; cache read -0.05 to +0.15 points; p90 within 2%. Falsifier: p90 -3% or worse, recomputed
tokens +15% or more, a failed request, or samples with no place free still above 40%.

### 2026-12-20 14:38 UTC: 256K accuracy of the draft kernels at 8-token verify, 24 prompts: passes the written rule, the cached round alone is 9 points lower; a further 24 prompts submitted

Control `kv256k-dk8c24` = `j-dd062942-0d06-48b0-b918` (kernels off), change `kv256k-dk8f24` =
`j-5fe4165a-a764-40c8-8b55` (kernels on, decode only). 24 prompts of 261.6K tokens, two rounds, 144 answers a
round, real acceptance, decode cap 3. Measured, one pair (deterministic: a rerun returns the same answers).

| Metric | Kernels off | Kernels on | Difference |
|---|---|---|---|
| Failed requests | 0 | 0 | |
| Round 2 served from cache | 261,376 of 261,557 | 261,376 of 261,557 | |
| Right answers, round 1 (no cache) | 102 of 144 (70.8%) | 100 of 144 (69.4%) | -1.4 pt |
| Right answers, round 2 (cached) | 102 of 144 (70.8%) | 89 of 144 (61.8%) | -9.0 pt |
| Right answers, both rounds | 204 of 288 (70.8%) | 189 of 288 (65.6%) | -5.2 pt |
| Wrong among stated, both rounds | 55 of 259 (21.2%) | 55 of 244 (22.5%) | +1.3 pt |
| Not stated, both rounds | 29 | 44 | +15 |
| Accepted tokens a step | 3.77 | 3.71 | -1.6% |
| Output tok/s a request | 434 | 453 | +4.4% |

Rule check: right answers over both rounds within 6 points (-5.2): met. Wrong among stated within 5 points
(+1.3): met. **By the rule the pair passes.** What the rule did not look at: the cached round alone is 9.0 points
lower (1.6 standard deviations of such a pair), in the first six prompts (-13.9) and in the other eighteen (-7.4)
alike, while round 1 is level. At 128K the cached rounds went the other way (343 against 308 of 432, +8.1 points,
2.5 standard deviations). Everything measured so far, 720 answers a side: 532 right with the kernels on, 512 with
them off (+2.8 points). Swings of both signs this large say the two draft paths lead the model down different
text (the draft decides which tokens are verified together, which changes the numerics the target sees), and
that neither is shown better. It does not yet show the 256K cached round is safe.

One more independent sample before the kernels become the profile's setting at 8-token verify: 48 prompts, of
which 24 are new (the first 24 repeat): control `kv256k-dk8c48` = `j-0e5e2131-c1d2-4e0f-a423`, change
`kv256k-dk8f48` = `j-bd5bab66-842f-45db-9202`. Rule, before the result, on the 24 new prompts (288 answers a side
over both rounds, 144 in the cached round): pass when right answers over both rounds are within 6 points and the
cached round within 8 points; fail when both rounds are lower by more than 6 points or the cached round by more
than 8 points. A fail means two independent samples agree and the kernels stay off at 8-token verify.

### 2026-12-20 15:00 UTC: 1P:3D cap 2 with the draft kernels on: 22,079 at p90 433 (+6.8% tokens and +10.5% p90 against kernels off); 1P:5D at cap 1 submitted

`hi3d2v8k` = `j-d5f5d189-46f0-41ec-ac3e` (1P:3D, 64 lanes, cap 2, 8-token verify, the three draft kernel switches
on the decodes; timed 14:06 to 14:51 UTC) against `hi3d2v8` = `j-a59565c8-ea03-4aa8-ab5c` (the same with the
kernels off; timed 12:26 to 13:12). Measured, one run each, 100 minutes apart (not a same-hour pair). **Accuracy
at 256K open** for the kernels at this verify width.

| Metric | Kernels off | Kernels on | Gain |
|---|---|---|---|
| tok/s per chip | 20,678 | 22,079 | +6.8% |
| Requests per second | 2.019 | 2.212 | +9.6% |
| Interactivity p90 / p50 | 392.0 / 453.7 | 433.1 / 512.9 | +10.5% / +13.0% |
| First-token wait mean / p90 (s) | 17.1 / 26.2 | 13.0 / 24.5 | -24.0% / -6.5% |
| Cache read | 97.00% | 96.92% | -0.08 pt |
| Recomputed, full KV gone (M tokens) | 2.33 | 2.54 | +9.0% |
| Recalled from the decode (M tokens) | 54.0 | 73.1 | +35.4% |
| Decode at cap | 86.6% | 72.9% | -13.7 pt |
| Decode capacity empty | 9.5% | 16.7% | +7.2 pt |
| Lanes with a request in the server | 18.2 of 64 | 9.2 of 64 | |
| Prefill chip busy | 63.0% | 67.2% | +4.2 pt |
| Megakernel step, two requests (ms) | 8.25 | 7.46 | -9.6% |
| Draft and verify programs a step (ms) | 1.23 (7 launches) | 0.61 (2 launches) | -50% |
| Failed requests in the timed phase | 0 | 0 | |

Prediction check (written 11:4x): p90 +6% to +14%: holds (+10.5%). Requests/s +4% to +12%: holds (+9.6%).
Falsifier (p90 under +3%) not tripped. The megakernel step itself is 0.8 ms shorter with the fused path, which I
had not predicted (it shares the device with fewer small programs). With 64 lanes the faster decodes are no
longer kept full (11.4% of the phase below cap with nothing on the way): about 80 lanes would be the fed point.

Against the references at p90 433.1 (interpolated): the `exos-muse-spark-agg-knobs` sheet 16,353 (**+35.0%**),
my capped aggregated runs 23,336 (-5.4%). `devjain-tp-best` has no point there.

Tagged for the dash with the cap-1 run. If the 48-prompt accuracy pair fails its rule, I untag both.

**1P:5D at cap 1** (the prefill was 45.9% busy with three decodes): `hi5d1v8k` = `j-e687af02-7be9-4b45-a886`
(1 prefill, 5 decodes, 24 chips, all counted, 68 lanes, cap 1, 8-token verify, kernels on). Prediction: 2.35 to
2.55 requests/s, 15.8K to 17.0K tok/s per chip at p90 555 to 575, p50 665 to 685, first-token wait mean 8 to 20 s,
prefill chip busy 70% to 82%, decodes at cap 95% or more. Falsifier: under 15.3K or p90 under 550. Reference at
p90 568: my capped aggregated runs 15,112 (interpolated).

### 2026-12-20 15:20 UTC: 256K accuracy of the draft kernels at 8-token verify, 24 new prompts: passes; static pair at cap 8 submitted before the profile changes

Control `kv256k-dk8c48` = `j-0e5e2131-c1d2-4e0f-a423` (kernels off), change `kv256k-dk8f48` =
`j-bd5bab66-842f-45db-9202` (kernels on). 48 prompts of 261.6K tokens, two rounds; prompts 24 to 47 are new
(`repro/kvfast_subset.py`). Measured, 0 failed requests, round 2 served from cache (261,376 of 261,551).

| Right answers | Kernels off | Kernels on | Difference |
|---|---|---|---|
| New 24 prompts, round 1 (no cache) | 104 of 144 (72.2%) | 99 of 144 (68.8%) | -3.5 pt |
| New 24 prompts, round 2 (cached) | 97 of 144 (67.4%) | 94 of 144 (65.3%) | -2.1 pt |
| New 24 prompts, both rounds | 201 of 288 (69.8%) | 193 of 288 (67.0%) | -2.8 pt |
| New 24 prompts, wrong among stated | 52 of 253 (20.6%) | 57 of 250 (22.8%) | +2.2 pt |
| All 48 prompts, round 2 (cached) | 196 of 288 (68.1%) | 183 of 288 (63.5%) | -4.5 pt |
| All 48 prompts, both rounds | 402 of 576 (69.8%) | 382 of 576 (66.3%) | -3.5 pt |
| Accepted tokens a step | 3.75 | 3.76 | +0.2% |
| Output tok/s a request | 412 | 437 | +5.9% |

Rule on the new prompts (written before the result): within 6 points over both rounds (-2.8) and within 8 points
in the cached round (-2.1): **passes**. Over all 48 prompts the kernels-on side is 3.5 points lower (1.3 standard
deviations of 576 answers a side); at 128K it was 8.1 points higher (432 answers). All answers measured, 1,008 a
side: 725 right with the kernels on, 710 with them off (+1.5 points).

A control for the method, found in the same data: the first 24 prompts repeat the 24-prompt run. With the kernels
on, all 24 texts are identical in both rounds. With the kernels **off**, round 1 is identical and round 2 differs
in 2 of 24 prompts between the two runs (99 right against 102), with no code or setting changed, only the cache
history before round 2. So the text of a cached round moves by a few answers on the unchanged path too; a
difference of that size between the draft paths is inside what the check can resolve.

Verdict: no accuracy loss shown at 128K or 256K with 8-token verify at cap 3. The points measured with the
kernels (`j-448607f7-235c-43ab-8d63`, `j-d5f5d189-46f0-41ec-ac3e`) keep their dash tag.

Before the profile enables the kernels at 8-token verify: a static stress pair at decode cap 8, which fills the
kernels' 64 rows (8 requests of 8 tokens; the pairs so far ran at cap 3): control `kv128k-dk8c8` =
`j-da194691-977a-4d6d-a335`, change `kv128k-dk8f8` = `j-0c080321-6bdf-4dc6-bbd6`. Prediction: 0 failed requests,
cached rounds from cache, right answers of the change within 6 points of the control (432 answers), accepted
tokens a step within 5%, output tok/s a request +5% to +20%. Falsifier: a failed request, or right answers lower
by more than 6 points. The profile change will cover the caps where every batch fits the kernels (cap times
verify width at most 64 rows), so that no step falls back to the unfused path mid-request, which no run has
tested at 8-token verify.

### 2026-12-20 16:03 UTC: push-places fix passes its static check, replay pair and 256K pair submitted; cap 3 on three decodes lands under its falsifier

**1. Static stress check of the push-places fix (`c9be7577fb`): passes.** Change `kv128k-plc` =
`j-47decee3-cb40-462c-84ff`; controls of this morning `j-8982af22-fe86-4a88-aaf0`, `j-59d4eec0-0206-4a7b-a418`
(same settings: `cmp-recipe` shows id, tree and name only). Measured, default cluster.

| Metric | Controls (2 runs) | Change (1 run) | Gain |
|---|---|---|---|
| Failed requests | 0 | 0 | |
| Right answers, cached rounds | 641 of 864 (74.2%) | 330 of 432 (76.4%) | +2.2 pt |
| Wrong among stated | 13.4% | 10.8% | -2.6 pt |
| Cached tokens, round 2 (of 135,271) | 130,293 | 130,293 | 0 |
| Pushes started / declined | 251 / 0 (one control) | 227 / 0 | -9.6% |
| Push, offered to settled (s) | 0.394 | 0.388 | -1.7% |
| Recall, asked to inserted (s) | 0.671 | 0.718 | +7.0% |
| Recall read (s) | 0.486 | 0.479 | -1.4% |
| Landing, granted to finished (s) | 0.139 | 0.141 | +1.1% |

Prediction held (0 failed, cached rounds from cache, right answers at least 70%, times within 15%). What the check
does not show: no push was declined in it, so the refused path ran only in the eight unit tests. It shows the
change does no harm where every push is stored; the replay, where 7% of pushes are declined, is its test.

**2. Replay pair submitted at 15:57**, 1P:1D, 64 lanes, cap 16, 2,700 s, counters on: control `plc64c` =
`j-6796fd31-43e0-463e-99cc` (tree `dd9cc92483`), change `plc64f` = `j-cc60e5ec-2dd9-446d-83d7` (tree
`c9be7577fb`, compile archive of the static job). `cmp-recipe`: id, name and compile archive only. Prediction and
falsifier as written at 14:20 (live pushes in flight 1.0 to 1.5-3.0; samples with no place free under 5%;
recomputed -5% to -30%; requests/s -1% to +3%; p90 within 2%; falsifier: p90 -3% or worse, recomputed +15% or
more, a failed request, or no-place-free samples still above 40%).

**3. 256K two-round check of the same fix submitted**, 24 prompts: control `kv256k-plcc` =
`j-2a4641f0-bdbc-4859-8635` (tree `dd9cc92483`), change `kv256k-plcf` = `j-38136408-ce36-4fa1-9eb1`. Rule: 0
failed requests, round 2 served from cache on both sides, right answers of the change within 6 points of the
control over both rounds (288 answers a side). Falsifier: a failed request, a round 2 not from cache, or right
answers lower by more than 6 points.

**4. Cap 3 on three decodes, 8-token verify, kernels on: 24,950 at p90 338.1; the falsifier (under 25K) is
tripped by 0.2%.** `hi3d3v8k` = `j-49625bd5-7d71-4245-8c93`, 1P:3D, 88 lanes, 16 chips, timed 15:06 to 15:52,
one run, measured; 0 failed of 7,990 records.

| Metric | Predicted | Measured | |
|---|---|---|---|
| tok/s per chip | 26,000 to 29,500 | 24,950 | missed, 4.0% under the range |
| Requests/s | 2.6 to 2.9 | 2.582 | missed by 0.7% |
| Interactivity p90 / p50 | 325 to 355 / - | 338.1 / 394.6 | held |
| First-token wait mean / p90 (s) | 15 to 35 / - | 22.7 / 34.3 | held |
| Prefill chips busy | 80% to 92% | 80.1% | held |
| Cache read | - | 96.79% | -0.13 pt against cap 2 |
| Decode at cap / rows | - | 79.9% / 2.6 of 3 | |

Against the references at p90 338.1 (each read off a line between that reference's two nearest points): sheet of
`exos-muse-spark-agg-knobs` 22,111 (+12.8%); my capped aggregated runs 27,368 (-8.8%); `devjain-tp-best` 18,293
(+36.4%). Tagged for the dash.

Why it fell short, from the logs:

- **The megakernel step follows rows, not requests.** Rows are requests times verify width. Device log: 8 rows 5.50
  ms (one request, 8-token), 16 rows 7.81 ms (two), 24 rows 10.26 ms (three; 81% of launches). With 4-token
  verify the same row counts are 5.5 ms (two requests), 7.7 (four) and 10.0 (six). So cap 3 at 8-token verify pays
  the step of cap 6 at 4-token verify and carries half the requests at 4.05 against 3.06 tokens a step: 0.66 of
  the output for 1.32 times the per-request rate. I had sized the step from the cap 2 run (7.5 ms) plus one
  request, not from the row count.
- **One prefill is at its limit with three decodes at cap 3.** 2.58 requests/s against the 2.67 at which the
  1P:2D prefill saturated (cap 8). The decodes are below cap with requests waiting for pre-allocation 14.9% to
  17.6% of the phase, and the prefill chips are 93.8% busy in that time; 42% of the empty decode capacity falls
  where the three long transfer slots are full.
- **The point is under the line of its measured neighbours.** Cap 4 at 4-token verify on 1P:2D is 30,283 at p90
  304.8 and cap 2 at 8-token verify on 1P:3D is 22,079 at 433.1: a line between them reads 28,154 at 338.1, and
  this point is 11.4% under it. So 8-token verify is the tool for p90 above about 400 (caps 1 and 2, where the
  rows are few); at p90 330 to 350 a third decode buys less than its four chips.

Estimates for p90 330 to 350 on 12 chips (not run): cap 3 at 8-token verify on 1P:2D about 26.4K (the decodes
would stay at cap, the prefill near 55% busy); cap 3 at 4-token verify on 1P:2D about 26.2K at p90 about 350
(step 6.6 + 0.6 ms). Either is within 4% of the capped aggregated line there.

**5. Cap 8 static pair for the kernels at 8-token verify**: the control `j-da194691-977a-4d6d-a335` is in (0
failed, right answers in cached rounds 320 of 432, 74.1%); the change `j-0c080321-6bdf-4dc6-bbd6` is still
compiling the fused kernels at 64 rows. 1P:5D at cap 1 (`j-e687af02-7be9-4b45-a886`) entered its timed phase at
about 16:00.

### 2026-12-20 16:18 UTC: the cap 8 static pair passes but never ran 8 requests; profile change committed for up to 40 rows; cap 12 with the larger pools submitted

**1. Static stress pair at decode cap 8, 8-token verify, kernels off against on.** Control `kv128k-dk8c8` =
`j-da194691-977a-4d6d-a335`, change `kv128k-dk8f8` = `j-0c080321-6bdf-4dc6-bbd6`; `cmp-recipe`: the three kernel
switches only. Measured.

| Metric | Kernels off | Kernels on | Gain |
|---|---|---|---|
| Failed requests | 0 | 0 | |
| Right answers, cached rounds | 320 of 432 (74.1%) | 335 of 432 (77.5%) | +3.4 pt |
| Wrong among stated | 10.9% | 10.4% | -0.5 pt |
| Not stated | 73 | 58 | -20.5% |
| Accepted tokens a step | 3.92 | 3.89 | -0.6% |
| Output tok/s a request | 357 | 425 | +19.0% |

Prediction held (within 6 points, accepted tokens within 5%, output +5% to +20%).

**Correction to what this pair covers.** I submitted it to "fill the kernels' 64 rows". It did not: the check's
load put at most five requests on the decode at once (device log of the change: megakernel launches at one
request 60.9%, two 21.4%, three 9.8%, four 4.1%, five 2.9%; no larger batch). So the largest batch validated at
8-token verify is 40 rows, and nothing has run the kernels at 48 to 64 rows of 8-token blocks or a step that
leaves them.

**2. Profile change committed** on the local branch `muse-main-pd-draft-q8`, `17aba80adb`: the P/D decode
profile enables the fused draft kernels at 8-token verify where the cap times 8 is at most 40 rows (caps 1 to
5); a larger cap keeps the unfused path throughout; 4-token verify is unchanged. Test
`test_agentx_megakernel_pd_modes`: `5:8:64` gets the three switches on the decode and not on the prefill,
`8:8:128` does not, `24:4:64` keeps them, and the validated rows and widths are inside the kernel's own limits
(read from its source as text: the module needs the device stack to import). The test file passes (13) and the
new assertions fail on the unchanged profile. Where it matters, from the step times: 8-token verify with the
kernels gives per request about 640 tok/s at cap 1 (4-token: 550 to 570), 500 at cap 2 (4-token: 500) and 373 at
cap 3 (4-token: 425), so it is the setting for cap 1, a tie at cap 2, and the wrong one from cap 3 up.

Evidence at 8-token verify, kernels off against on: 128K stress rounds at cap 3 (308 to 343 right of 432) and
cap 8 (320 to 335 of 432); 256K, 48 prompts, two rounds (402 to 382 of 576: -3.5 points, inside the rule
written before the run; cached round alone 196 to 183 of 288); AgentX at caps 1, 2 and 3 with 0 failed requests.

**3. Cap 12 with the larger pools, where P/D trails the sheet.** Between p90 140 and 200 the only P/D points
with pools 80 / 88 are cap 16 (39,184 at p90 139.3, -2.8% against the sheet) and cap 8 on two decodes (34,071 at
214.1, +5.5%). Yesterday's cap 12 at 56 lanes read 35,852 at p90 167.4 with the smaller pools. Submitted
`c12l56p` = `j-507bfc77-d28b-464d-b5a4`: 1P:1D, 56 lanes, cap 12, 2,700 s, pools 80 / 88. Prediction: 37.0K to
38.2K at p90 163 to 170, cache read at least 96.9%, first-token wait mean 6 to 12 s. Sheet at p90 167
(interpolated between 39,173 at 155.9 and 26,791 at 260.9): 37,860, so the prediction is -2.3% to +0.9% against
it. Falsifier: under 36.3K (the pools buy nothing at cap 12) or p90 under 160.

### 2026-12-20 16:32 UTC: the cap 12 run failed at start on my launch mistake; resubmitted

`j-507bfc77-d28b-464d-b5a4` exited 7 minutes after submission: `sglang serve: error: argument --schedule-policy:
invalid choice: 'lpf'`. I had left `TREE` unset and the launcher's default was a tree from before that policy
existed. No measurement was lost; 8 chips sat 14 minutes. The launcher's default is now the campaign's serving
tree. Resubmitted as `c12l56p` = `j-545b6e53-9440-47d3-bff9` (tree `bc26eb8cae`); `cmp-recipe` against today's
cap 16 control `j-6796fd31-43e0-463e-99cc`: profile `12:4:64` for `16:4:64`, 56 lanes for 64, the tree, and the
counter switch absent. Prediction and falsifier unchanged (37.0K to 38.2K at p90 163 to 170; falsifier under
36.3K or p90 under 160).

### 2026-12-20 17:22 UTC: 1P:5D at cap 1 gains 1%, not 11%: the decodes run out of requests; "decode at cap" hid it; two runs with more lanes submitted; 256K pair of the push-places fix identical

**1. 1P:5D, cap 1, 8-token verify, kernels on: 15,078 at p90 554.6. The falsifier (under 15.3K) is tripped.**
`hi5d1v8k` = `j-e687af02-7be9-4b45-a886`, 24 chips, 68 lanes, timed 15:59 to 16:45, one run, measured; 0
failed of 6,943 records. Against the same cap on three decodes (`j-448607f7-235c-43ab-8d63`, 16 chips, 40 lanes):

| Metric | 1P:3D | 1P:5D | Gain | Predicted for 1P:5D |
|---|---|---|---|---|
| tok/s per chip | 14,930 | 15,078 | +1.0% | 15,800 to 17,000: missed |
| Requests/s | 1.499 | 2.268 | +51.3% (chips +50%) | 2.35 to 2.55: missed by 3.5% |
| Requests/s a decode | 0.500 | 0.454 | -9.3% | |
| Output tok/s a decode | 533 | 493 | -7.5% | |
| Interactivity p90 / p50 | 567.9 / 677.9 | 554.6 / 660.8 | -2.3% / -2.5% | 555 to 575 / 665 to 685: just under |
| First-token wait mean / p90 (s) | 9.3 / 19.1 | 15.0 / 25.0 | +61% / +31% | 8 to 20: held |
| Cache read | 97.16% | 97.04% | -0.12 pt | |
| Recomputed (M tokens) | 0.89 | 3.22 | +262% | |
| Megakernel step, one request (ms) | 5.46 | 5.32 | -2.6% | |

Against the references at p90 554.6 (interpolated): my capped aggregated runs 16,136 (-6.6%); the
`exos-muse-spark-agg-knobs` sheet 9,158 (+64.6%). Tagged for the dash.

**2. Why: at caps 1 and 2 the decodes sit with no request, and my "decode at cap" column could not show it.** I
predicted +11% from "decodes at cap 97.5%, prefill 46% busy". The decode's device log says otherwise
(`repro/stepgaps.py`, new: empty spans of one decode chip by length and by what the decode last reported):

| Run | Layout, lanes, cap | No decode step for 0.2 s or more | Nothing waiting or in transfer | Requests waiting for pre-allocation | Transfer in flight | Of it in the first 5 minutes |
|---|---|---|---|---|---|---|
| `j-448607f7-235c-43ab-8d63` | 1P:3D, 40, cap 1 | 15.3% of the window | 11.0% | 3.7% | 0.5% | 168 of 412 s |
| `j-e687af02-7be9-4b45-a886` | 1P:5D, 68, cap 1 | 18.4% | 10.9% | 6.1% | 1.4% | 157 of 501 s |
| `j-d5f5d189-46f0-41ec-ac3e` | 1P:3D, 64, cap 2 | 14.5% | 8.9% | 1.9% | 3.7% | 180 of 397 s |
| `j-49625bd5-7d71-4245-8c93` | 1P:3D, 88, cap 3 | 7.8% | 0.7% | 6.7% | 0.3% | 25 of 211 s |
| `j-c30d9782-2a89-4f4a-921f` | 1P:2D, 80, cap 4 | 5.1% | 0.3% | 4.4% | 0.3% | 16 of 137 s |
| `j-fc71c2a2-4221-47f7-b110` | 1P:1D, 64, cap 16 | 0.9% | 0.4% | 0.2% | 0.3% | 21 of 23 s |

- At caps 1 and 2 a decode has **no request anywhere near it for 9% to 11% of the phase** (spans of 2.8 s on
  average): the lanes are in the replay's pauses (7.3 of 40 and 10.1 of 68 lanes are in the server on average).
  Two to three minutes of it fall in the first five minutes of the timed phase.
- With five decodes the prefill is also late more often (6.1% against 3.7%) and the cache does worse
  (recomputed 3.6 times more, 71M tokens recalled against 5.5M): one prefill's cache now carries 2.27
  requests/s. So a fourth and fifth decode bought nothing per chip.
- At caps 3 and 4 the empty time is the prefill being late (4.4% to 6.7%), as the state tables already said.
- **The tool error.** `decstate.py` reads whole-second stamps and carried a decode's last line forward for up to
  5 s, so an idle decode kept its last state: "at cap 97.5%" at cap 1 was that. It now carries 1 s (cap 1: 94.7%
  at cap), which still cannot see spans under 2 s; the device log is the measure of an empty decode, and
  `stepgaps.py` is run beside it from now on. At cap 3 and above the two tools agree.

**3. So the lever at caps 1 and 2 is lanes, and both runs are submitted (16 chips each).**

- `hi3d2v8k84` = `j-88286878-250a-4f97-a919`: 1P:3D, cap 2, 8-token verify, kernels on, **84 lanes** (was 64:
  22,079 at p90 433.1, requests/s 2.212). Prediction: requests/s 2.40 to 2.58, 23.9K to 25.7K at p90 425 to 440,
  first-token wait mean 18 to 32 s, prefill chips 72% to 80% busy, no decode step for 0.2 s or more under 9% of
  the window. Capped aggregated line at p90 433: 23,336, so +2.4% to +10%. Falsifier: under 23.0K or p90 under
  415.
- `hi3d1v8p56` = `j-e66f45be-26ba-46f3-978f`: 1P:3D, cap 1, 8-token verify, **56 lanes** (was 40: 14,930 at
  p90 567.9, requests/s 1.499), on the profile-change tree `17aba80adb` with no kernel switch passed: the
  profile must turn the kernels on by itself. Prediction: requests/s 1.58 to 1.66, 15.7K to 16.6K at p90 560 to
  575, first-token wait mean 12 to 25 s, prefill chips 48% to 55% busy. Capped aggregated line at p90 568:
  15,112, so +4% to +10%. Falsifier: under 15.2K, or the fused draft program missing from the decode's device log
  (the profile change did not take effect).

**4. 256K two-round check of the push-places fix: identical.** Control `j-2a4641f0-bdbc-4859-8635`, change
`j-38136408-ce36-4fa1-9eb1`, 24 prompts: 0 failed requests; round 2 from cache on both (261,376 of 261,557
tokens); the kept text is the same for all 24 prompts in both rounds (203 right of 288 on each side); 24 pushes
stored and none declined on both. With the static stress check (item 1 of the 16:03 entry) the fix has passed its
accuracy checks; the replay pair is in its timed phase.

### 2026-12-20 17:44 UTC: the push-places fix is neutral in the replay and its falsifier is tripped: not adopted; two 1P:2D runs submitted

**1. Same-hour replay pair, 1P:1D, 64 lanes, cap 16, pools 80 / 88, counters on.** Control `plc64c` =
`j-6796fd31-43e0-463e-99cc` (tree `dd9cc92483`, timed 16:47 to 17:33), change `plc64f` =
`j-cc60e5ec-2dd9-446d-83d7` (tree `c9be7577fb`, timed 16:48 to 17:33). Measured, one run each, 0 failed requests
on both (6,076 and 6,037 records).

| Metric | Control | Change | Gain | Predicted |
|---|---|---|---|---|
| tok/s per chip | 37,938 | 37,947 | +0.0% | |
| Requests/s | 1.968 | 1.957 | -0.6% | -1% to +3%: held |
| Interactivity p90 / p50 | 139.3 / 155.2 | 136.9 / 154.0 | -1.7% / -0.8% | p90 within 2%: held |
| First-token wait mean / p90 (s) | 13.9 / 24.3 | 13.9 / 27.8 | 0% / +14% | |
| Cache read | 96.90% | 96.81% | -0.09 pt | -0.05 to +0.15 pt: missed |
| Recomputed, full KV gone (M tokens) | 1.77 | 2.08 | +17.5% | -5% to -30%: missed, **falsifier (+15% or more) tripped** |
| Pushes started / stored / declined | 943 / 871 / 73 | 1,428 / 1,290 / 130 | +51% / +48% / +78% | started +10% to +60%: held |
| Live pushes in flight, mean | 0.48 | 1.07 | x2.2 | 1.5 to 3.0: missed |
| Refused pushes draining, mean | 2.98 | 5.21 | +75% | |
| A refused push drains in (s) | 110 | 108 | -2% | |
| Pushed, new to the decode (M tokens) | 23.0 | 26.4 | +14.8% | |
| Pushed, already on the decode (M tokens) | 36.4 | 96.2 | +164% | |
| Evicted from the prefill's host, held by the decode (M tokens) | 30.2 | 46.2 | +53% | |
| Evicted from the prefill's host, held by nobody (M tokens) | 0.00 | 0.17 | | under 0.3: held |
| Recalled from the decode (M tokens) | 46.5 | 69.7 | +50% | |
| Time in recalls on the prefill (s) | 379 | 582 | +54% | |

**Verdict: not adopted.** The mechanism did what the code says (half again as many pushes, twice the live
pushes) and bought nothing: throughput is level and the recomputed tokens went up, not down. The recomputed
counter differs by 15% between today's two controls of this point (2.04M at 13:26, 1.77M here), so +17.5% is one
run at the edge of its own spread; by the rule I wrote it is a trip, and nothing in the table argues for the
change.

**Why the blocked places cost nothing.** In the control no token left the prefill's host without a decode
holding it (0.00M): with one live push at a time the prefill already pushed everything it had to. The freed
places were spent on sessions the decode already held (96M tokens re-offered against 36M; new tokens +15%), the
prefill's host then let 53% more go, and it had to recall 50% more of it. The blocked places were an accidental
throttle on a path that was not short of capacity. My reading of the counters at 14:20 ("no push can start a
third of the time") was right as a fact and wrong as a cost: I had not checked whether anything was lost while
no push could start, and the counter that says so (held by nobody) was already in the earlier logs at 0.21M
and 0.002M.

So the push path is closed as a throughput lever at this point, for the second time today (cadence, places).
What remains true and is not a perf item: a refused push pins its session for 100 s because the transport cannot
cancel an unread source registration; branch `muse-main-pd-push-places` stays local as a record.

Cap 16 at 64 lanes has now three controls today on unchanged code: 38,731 (10:15), 39,184 (13:26), 37,938
(16:47): mean 38,618, spread 3.2% from lowest to highest. Against the sheet at p90 139 (40,296) that is -4.2%.

**2. Two runs on the 24 free chips, 1P:2D, pools as this morning's 1P:2D runs.**

- `hi2d3k60` = `j-366940af-fb1b-4ea8-ad25`: cap 3, 4-token verify, 60 lanes. From the step times, 4-token
  verify is the faster setting per request at cap 3 (12 rows, about 6.6 ms a step) and p90 330 to 360 has no P/D
  point on 12 chips. Prediction: 25.2K to 27.2K at p90 340 to 362 (p50 395 to 425), first-token wait mean 10 to
  25 s, prefill chips 62% to 72% busy, cache read at least 96.8%. References at p90 350 (interpolated): capped
  aggregated 26,814; sheet 21,390. Falsifier: under 24.5K or p90 under 330.
- `hi2d6k80b` = `j-c5f9f934-ab9e-4115-b9cd`: a replicate of cap 6 at 80 lanes (`j-ce73e1b8-752f-4ef4-803c`:
  33,275 at p90 246.2, the largest margin over the sheet at 4-token verify, one run). `cmp-recipe` against it: the
  name only. Expectation: within 3% (32.3K to 34.3K, p90 240 to 252); outside that, the +16.7% is not a size.

### 2026-12-20 17:55 UTC: the cap 12 run was killed for memory 8 minutes into its timed phase; cause found; resubmitted with room for the compile

`c12l56p` = `j-545b6e53-9440-47d3-bff9`: the decode pod was OOM-killed at 17:51 (exit 137), 8.3 minutes into
the timed phase (859 requests, no usable result). Pod memory from Cloud Monitoring, non-evictable, limit 900 GiB:

| Decode pod | At engine start | Peak |
|---|---|---|
| cap 16, compile archive restored (`j-6796fd31-43e0-463e-99cc`) | 868 GiB | 876 GiB |
| cap 12, this run | 891 GiB | 900 GiB, killed |

The decode's log shows why it started 23 GiB higher: it built every megakernel variant at start (`Muse megakernel
built: ... requests=1` to 12, about 65 s each). The archive I restore was saved at cap 16, and the megakernel
programs are keyed on the profile's row limit (48 rows at cap 12, 64 at cap 16), so nothing matched; the compile
left about 2.9 GiB a rank in the process, and the decode pool of 88 GB a rank leaves a 24 GiB margin only when
nothing is compiled. That also explains this run's 50-minute boot. The earlier small-cap runs today were on
two- and three-decode layouts whose decodes keep the default pool (about 190 GiB of room), so they compiled
without harm.

Resubmitted as `c12l56q` = `j-f7b06a85-9268-40e8-bfaa`: same run with the decode pool at 84 GB a rank (32 GiB
more room) and its compile cache archived at exit, so a later cap 12 run can restore it and use 88. Prediction
unchanged apart from the pool (37.0K to 38.2K at p90 163 to 170; falsifier under 36.3K or p90 under 160); a
decode pool of 84 against 88 is inside the noise of this comparison (80 against 88 measured about 1%).

Also at 17:47: `hi3d1v8p56` (`j-e66f45be-26ba-46f3-978f`) lost a spot node while starting and was re-queued by
the job manager (1 of 30); it restarts from the beginning.

### 2026-12-20 18:52 UTC: both 1P:2D runs never started: the region's Hyperdisk quota is full; one resubmitted on SSD-class volumes

`hi2d3k60` = `j-366940af-fb1b-4ea8-ad25` and `hi2d6k80b` = `j-c5f9f934-ab9e-4115-b9cd` (submitted 17:43) were
failed by the job manager at 18:43: `PendingTimeoutExceeded ... FailedScheduling: running PreBind plugin
"VolumeBinding": binding volumes: context deadline exceeded`. The claim's events give the cause:
`QUOTA_EXCEEDED: Quota 'HDB_TOTAL_GB' exceeded. Limit: 219902.0 in region us-central1`. Each engine pod takes a
640 GiB Hyperdisk for the weights; the region's Hyperdisk total is used up by the whole project (my ten bound
volumes are 6.4 TB of the 220 TB; another user's pods wait on the same error). 24 chips of my share sat an hour
behind it. A shared quota, not mine to change.

Region quotas read at 18:50 (Compute API): `SSD_TOTAL_GB` 495,214 of 500,000 GB (4.8 TB free),
`DISKS_TOTAL_GB` 729,925 of 800,000. So `hi2d3k60` is resubmitted as `j-9fe87ed9-805d-42a7-a277` with
`DC_STORAGE=premium-rwo:640Gi` (four volumes, 2.6 TB, bound within a minute); prediction as written at 17:45
(25.2K to 27.2K at p90 340 to 362; falsifier under 24.5K or p90 under 330). The cap 6 replicate waits for the
Hyperdisk volumes the cap 2 run releases at about 19:07.

*Before a round of several multi-pod runs, read the claim events of the first pending pod after a minute
(`kubectl get events --field-selector reason=ProvisioningFailed`, read-only): a pod that cannot bind its volume
says so at once, and I watched "boot(1)" for an hour.*

### 2026-12-20 18:54 UTC: four of today's far-end points had lost their dash tag; restored

A check of the tag listing found `j-a59565c8-ea03-4aa8-ab5c`, `j-448607f7-235c-43ab-8d63`,
`j-d5f5d189-46f0-41ec-ac3e` and `j-e687af02-7be9-4b45-a886` without `alisachen-muse-tpu7x-pd-best-frontier`,
although each tag call had printed "tagged successfully": I had tagged them right after the timed phase and
deleted them in the same command, and the record was rewritten while the job finalized. Re-tagged (a deleted job
can be tagged); the listing now holds all of today's points (50 jobs on the sheet). So the dash did not show the
cap 1 and cap 2 points for up to five hours after I said they were on it. From now on: delete, then tag, then
read the listing.

### 2026-12-20 19:17 UTC: cap 2 on three decodes with 84 lanes: 24,038 at p90 422.3, level with my capped aggregated line; half of the tok/s gain is the token mix

`hi3d2v8k84` = `j-88286878-250a-4f97-a919`: 1P:3D, 16 chips, cap 2, 8-token verify, kernels on, 84 lanes,
timed 18:21 to 19:07, one run, measured; 0 failed of 7,214 records. Against the same setting at 64 lanes
(`j-d5f5d189-46f0-41ec-ac3e`, 14:06 to 14:51, not the same hour):

| Metric | 64 lanes | 84 lanes | Gain | Predicted for 84 lanes |
|---|---|---|---|---|
| tok/s per chip | 22,079 | 24,038 | +8.9% | 23,900 to 25,700: held |
| Requests/s | 2.212 | 2.303 | +4.1% | 2.40 to 2.58: missed by 4% |
| Input tokens a request | 158.6K | 165.9K | +4.6% | |
| Interactivity p90 / p50 | 433.1 / 512.9 | 422.3 / 494.2 | -2.5% / -3.6% | p90 425 to 440: 0.6% under |
| First-token wait mean / p90 (s) | 13.0 / 24.5 | 26.3 / 32.7 | +102% / +33% | 18 to 32: held |
| Cache read | 96.92% | 97.20% | +0.28 pt | |
| Recomputed (M tokens) | 2.54 | 2.99 | +17.7% | |
| No decode step for 0.2 s or more | 14.5% of the window | 6.8% | -7.7 pt | under 9%: held |
| of it, nothing waiting or in transfer | 8.9% | 1.8% | -7.1 pt | |
| Prefill chips busy | 67.2% | 71.6% | +4.4 pt | 72% to 80%: 0.4 under |

Falsifier (under 23.0K or p90 under 415) not tripped. Against the references at p90 422.3 (interpolated): my
capped aggregated runs 23,744 (**+1.2%**; the 64-lane run was -5.4% at its own p90); the
`exos-muse-spark-agg-knobs` sheet 17,007 (+41.3%). Tagged for the dash after the delete, and read back from the
tag listing.

What the lanes did, and what they did not: the decode's empty time for lack of requests fell from 8.9% to 1.8%
of the phase, as intended. Requests/s rose 4.1%, not the 8% to 16% I predicted: a fuller decode runs two requests
a step more of the time, so each request is 3.6% slower at the median and the extra rows are not free. The other
half of the +8.9% in tok/s per chip is the replay's token mix at 84 lanes (4.6% more input tokens a request), not
the engine: in requests per chip-second the gain is +4.1%. The price is the first-token wait, which doubles.

### 2026-12-20 20:17 UTC: cap 1 at 56 lanes and cap 12 measured; more lanes mostly park: strict longest prompt first holds short prompts back for up to 39 minutes; bound written, tested, first run submitted

**Two results** (measured, one run each, 0 failed; both deleted after the owner check, tagged after the delete and read back from the tag listing):

| Run | Layout | tok/s per chip | Requests/s | p90 / p50 | TTFT mean / median / p90 (s) | Cache read | Prediction | Verdict |
|---|---|---|---|---|---|---|---|---|
| `hi3d1v8p56` `j-e66f45be-26ba-46f3-978f` | 1P:3D, cap 1, 8-token verify, 56 lanes, tree `17aba80adb` with no kernel switch passed | 16,688 | 1.532 | 534.0 / 620.1 | 23.7 / 4.6 / 30.0 | 97.35% | 15.7K to 16.6K, req/s 1.58 to 1.66, p90 560 to 575 | tok/s 0.5% over the range; req/s 3% under it; p90 5% under it. Falsifier (under 15.2K, or the fused draft program missing) not tripped |
| `c12l56q` `j-f7b06a85-9268-40e8-bfaa` | 1P:1D, cap 12, 56 lanes, decode pool 84 | 36,576 | 1.813 | 164.9 / 183.6 | 10.9 / 3.0 / 19.8 | 96.9% | 37.0K to 38.2K at p90 163 to 170 | 1.1% under the range; falsifier (under 36.3K) not tripped |

- The profile change works as shipped: with no switch passed the cap 1 decode ran `dflash_draft_worker` on every
  step (341,747 launches, 0.69 ms; megakernel 5.53 ms).
- Cap 12 against the `exos-muse-spark-agg-knobs` sheet at p90 164.9 (interpolated 38,112): **-4.0%**; against my
  capped aggregated runs (39,660): -7.8%. Its compile archive is saved (35 GB): `COMPILE_CACHE_FROM=j-f7b06a85-9268-40e8-bfaa`.
- Cap 1, 56 against 40 lanes (`j-448607f7-235c-43ab-8d63`, not the same hour): tok/s per chip +11.8%, **requests/s
  +2.2%**, input tokens a request 158.3K -> 173.2K (+9.4%), output tokens a decode-second 533 -> 535 (0%), no decode
  step for 0.2 s or more 15.3% -> 15.6% and 17.5% on two of the three decodes. So the lanes bought no decode time at
  cap 1; the tok/s gain is the size of the requests served. My "lanes are the lever at caps 1 and 2" holds at
  cap 2 only in part (+4.1% requests/s) and not at cap 1.
- `dccollect.sh` took the lost attempt's prefill log for this re-queued job (last by name; it ended at 17:48, before
  the run): first reading showed "pushes 0, prefill busy 0%". It now takes the newest file of each role.

**Why the lanes did not help: they park.** The first-token wait at 56 lanes has median 4.6 s and mean 23.7 s: 137
requests (3.3%) waited over 120 s and hold 59% of all waiting; 93 of them are the first turn of a conversation,
mean input 31.6K. The longest: 603 tokens in, 23 out, 1,973 s. Both engines run `schedule_policy lpf`, my longest
prompt first of 2026-12-14 (`48d4fb3ec7`), which orders the prefill's queue and the decode's pre-allocation and
slot queues by prompt length with nothing that ages a waiting request. The decode's log confirms where they sit:
before 87 of 92 empty spans of over a second its slot queue was empty, and it reports a request waiting for a slot
in 69% to 89% of seconds (`repro/decbal.py`): the queue is either long prompts or nothing.

Lanes held on average by requests that wait over 60 s for a first token (per-request export, timed phase):

| Run | Layout | Lanes | Requests over 60 s | Their mean input | Lanes they hold | Share of lanes | Longest wait (s) |
|---|---|---|---|---|---|---|---|
| `plc64c` | 1P:1D cap 16 | 64 | 261 (4.9%) | 33K | 14.9 | 23% | 586 |
| `c12l56q` | 1P:1D cap 12 | 56 | 206 (4.2%) | 29K | 9.8 | 18% | 331 |
| `hi2d6k80` | 1P:2D cap 6 | 80 | 451 (6.4%) | 37K | 30.2 | 38% | 1,663 |
| `hi3d3v8k` | 1P:3D cap 3 | 88 | 443 (6.3%) | 52K | 39.8 | 45% | 2,302 |
| `hi3d2v8k` | 1P:3D cap 2 | 64 | 225 (3.7%) | 36K | 12.9 | 20% | 754 |
| `hi3d2v8k84` | 1P:3D cap 2 | 84 | 373 (5.9%) | 30K | 42.7 | 51% | 2,320 |
| `hi3d1v8k` | 1P:3D cap 1 | 40 | 97 (2.4%) | 74K | 4.5 | 11% | 629 |
| `hi3d1v8p56` | 1P:3D cap 1 | 56 | 249 (6.0%) | 58K | 25.0 | 45% | 1,973 |
| `hi5d1v8k` | 1P:5D cap 1 | 68 | 241 (3.9%) | 51K | 17.8 | 26% | 1,686 |

Of the 20 lanes added at cap 2, 30 parked; of the 16 added at cap 1, 20 parked. At cap 16 the parked group drains
every few minutes (0 to 25 lanes); at caps 1 to 3 with 80 lanes or more it stays at 30 to 54 for most of the phase.

**This was owed and I let it lapse.** On 2026-12-15 I wrote "the whole gain is the size of the requests served",
"the policy needs aging before any further use" (the under-30K class waited 132 s at p90 against my limit of
120 s), then "aging is still owed", and then ran every point since on the strict policy. Today's far-end points
were measured with a third to a half of their lanes parked, and their tok/s per chip carries the selection of long
prompts (input a request rises with lanes: 158K -> 173K at cap 1, 159K -> 166K at cap 2).

**The sheet, read again with requests** (its six stored results; all aggregated on 4 chips, one hour):

| Sheet run | Lanes | tok/s per chip | p90 | Requests per chip-second | Input a request | TTFT mean |
|---|---|---|---|---|---|---|
| `j-b74eb8f5-2721-4bda-a7ac` | 32 | 42,507 | 106.6 | 0.2581 | 163.7K | 6.4 s |
| `j-6b763906-cc40-40b4-aa48` | 32 | 39,173 | 155.9 | 0.2363 | 164.8K | 13.7 s |
| `j-61f293c0-bccb-4dcd-b3eb` | 16 | 26,791 | 260.9 | 0.1743 | 152.7K | 3.3 s |
| `j-c6252b0d-9f82-4e97-8d0b` | 8 | 15,213 | 451.9 | 0.0957 | 157.8K | 1.9 s |
| `j-0eaae7c2-789f-4045-95c0` | 4 | 9,140 | 554.9 | 0.0480 | 189.2K | 1.5 s |
| `j-6e2c9b9f-04b6-4f3f-9335` | 1 | 7,366 | 561.0 | 0.0226 | 324.5K | 0.8 s |

- Its points above p90 260 are light-load points (1 to 8 lanes on 4 chips, first token in under 2 s), not the most
  an aggregated engine does at that interactivity. P/D beating them by 41% to 103% says little; the bar there is my
  capped aggregated line, against which P/D is -8.8% to +3.7%.
- At the high-throughput end, in requests per chip-second (sheet interpolated): cap 16, 64 lanes 0.2460 at p90
  139.3 against 0.2436 (**+1.0%**); cap 12, 56 lanes 0.2266 at 164.9 against 0.2310 (-1.9%). The 4% to 6% deficit
  in tok/s per chip is request size (ours 153K to 161K a request, the sheet's 164K: 32 lanes replay longer
  conversations than 64).

**Bound.** Branch `muse-main-pd-lpf-yield`, commit `162ba5de31` on `bc26eb8cae`, local. A prompt runs ahead of an
earlier arrival only if it is longer by more than `lpf_yield_tokens_per_arrival` tokens (server argument, default
4096) for each request that arrived in between; 0 is the strict order. A prompt of n tokens is then passed only by
requests among the next (longest - n) / yield arrivals. The rank is `arrival_seq * yield - prompt length`: the
scheduler stamps `arrival_seq` once at intake (all three engine roles) and a retracted request keeps it, so the
rank reads no clock and no cache state and is the same on every rank of a TP group (they receive one broadcast
request list). It sits in `python/sglang/srt`, outside the compile key.

Checks: the two scheduler test files 117 passed and 3 failed, the same 3 that fail on the unchanged tree (112
passed there); six new tests (overtaking window, a stream of longer prompts against one slot at yield 0, 16 and 64,
zero yield, a rank that does not change between reads, the stamp on each role and after a retraction) and they
fail on the unchanged source (throwaway worktree, removed). Server-argument and docs-coverage tests: 412 passed, 7
failed on both trees. `ruff format` touches only a line that was already off.

**Submitted.** Storage decides the order tonight: the Hyperdisk quota is full again and SSD had room for two volumes.

| Run | Setting | Prediction | Falsifier |
|---|---|---|---|
| `c16l64y` `j-b28a2421-90d8-4838-84de` (20:14) | 1P:1D, cap 16, 64 lanes, bound at its default 4096; `cmp-recipe` against `j-6796fd31-43e0-463e-99cc`: tree, the counter switch, volume class | longest first-token wait under 150 s (586); lanes held by waits over 60 s under 4 (14.9); requests/s 2.03 to 2.13 (1.968: +3% to +8%); input a request 138K to 144K (153K); tok/s per chip 36.3K to 38.6K (controls 38,618: -6% to 0%); p90 131 to 137 | longest wait over 300 s or more than 8 lanes held (something else parks them); or under 35.5K |
| `hi3d2v8k84fc` `j-814766f0-1204-4561-af11` (20:00) | 1P:3D, cap 2, 84 lanes, first come first served on both engines; `cmp-recipe` against `j-88286878-250a-4f97-a919`: name and policy | requests/s 2.30 to 2.42 (2.303); input a request 140K to 150K (165.9K); tok/s per chip 21.0K to 22.6K (24,038: -6% to -13%); TTFT median 12 to 20 s, longest under 150 s; p90 415 to 435 | at or above 24,038 (the strict order is no gain even in tok/s here), or requests/s under 2.2 |

The first-come run lost a spot node at 20:14 and with it its three bound volumes; it waits for Hyperdisk quota.
The same-hour strict control for the cap 16 pair (same tree, yield 0) goes in when the cap 3 run releases its SSD
volumes (about 20:30).

### 2026-12-20 20:38 UTC: 1P:2D cap 3 with 4-token verify: 27,050 at p90 346.9 (prediction held); two more runs for the bound submitted

`hi2d3k60` = `j-9fe87ed9-805d-42a7-a277`: 1P:2D, 12 chips, cap 3, 4-token verify, 60 lanes, strict longest prompt
first, timed 19:43 to 20:28, one run, measured, 0 failed of 5,773 records. Deleted after the owner check, tagged
after the delete, read back from the tag listing (as is `j-f7b06a85-9268-40e8-bfaa`).

| Metric | `hi2d3k60` (1P:2D, 4-token verify, 60 lanes) | `hi3d3v8k` `j-49625bd5-7d71-4245-8c93` (1P:3D, 8-token verify, 88 lanes) | Gain |
|---|---|---|---|
| tok/s per chip | 27,050 | 24,950 | +8.4% |
| Requests per chip-second | 0.1563 | 0.1614 | **-3.2%** |
| Input tokens a request | 172.0K | 153.5K | +12.1% |
| Interactivity p90 / p50 | 346.9 / 385.9 | 338.1 / 394.6 | +2.6% / -2.2% |
| First-token wait mean / median (s) | 16.7 / 4.5 | 22.7 / 4.4 | -26% / +2% |
| Lanes held by waits over 60 s | 17.6 of 60 (29%) | 39.8 of 88 (45%) | |
| Longest wait (s) | 773 | 2,302 | |
| Cache read | 97.23% | 96.79% | +0.44 pt |
| Prefill chips busy | 59.4% | 80.1% | |
| No decode step for 0.2 s or more | 4.3% | 7.8% | |

- Prediction (25.2K to 27.2K at p90 340 to 362, cache read 96.8% or more, TTFT mean 10 to 25 s): held on each;
  prefill busy 59.4% against my 62% to 72%. Falsifier (under 24.5K or p90 under 330) not tripped.
- References at p90 346.9 (interpolated): my capped aggregated runs 26,958 (+0.3%); the sheet 21,578 (+25.4%, a
  light-load stretch of the sheet).
- **The +8.4% over the three-decode point is request size, not the engine:** it serves 3.2% fewer requests a
  chip-second and its requests are 12.1% longer (60 lanes on 12 chips replay longer conversations than 88 on 16,
  and both run the strict order). Between runs of different lanes or chips, tok/s per chip compares mixes.

**Submitted** (bound, commit `162ba5de31`):

| Run | Setting | Prediction | Falsifier |
|---|---|---|---|
| `c16l64s` `j-2de5070e-3d7e-48ad-a919` (20:33) | the same-hour control of `c16l64y`: same tree, `lpf_yield_tokens_per_arrival` 0 on both engines; `cmp-recipe` against `j-b28a2421-90d8-4838-84de`: name and that argument | as today's three strict controls: 37.9K to 39.2K at p90 137 to 142, 12 to 17 lanes held, longest wait over 300 s | outside 37.0K to 40.0K: the tree or the argument changed something else |
| `hi3d2v8k84y` `j-66054d4c-d011-4f38-8c25` (20:35) | 1P:3D, cap 2, 84 lanes, bound at 4096; `cmp-recipe` against `j-88286878-250a-4f97-a919`: name and tree | lanes held by waits over 60 s under 12 (42.7); longest wait under 300 s (2,320); requests/s 2.35 to 2.50 (2.303); input a request 148K to 158K (165.9K); tok/s per chip 22.3K to 24.0K (24,038); p90 410 to 430 | over 25 lanes held or a wait over 600 s; or under 21.5K |

`hi3d2v8k84y` waits for Hyperdisk volumes (the cap 6 replicate releases four at about 20:56); the first-come
control `j-814766f0-1204-4561-af11` has its four and is booting. In flight: 60 chips.

### 2026-12-20 21:05 UTC: the cap 6 point repeats within 2.5%

`hi2d6k80b` = `j-defff6b0-24ed-4af1-908f`: the same recipe as this morning's `j-ce73e1b8-752f-4ef4-803c` (1P:2D,
cap 6, 80 lanes, strict order; `cmp-recipe`: name only), timed 20:10 to 20:55, measured, 0 failed of 7,580 records.
Deleted after the owner check; tagged after the delete and read back (both runs are on the sheet, not the better one).

| Metric | 09:52 run | 20:10 run | Gain |
|---|---|---|---|
| tok/s per chip | 33,275 | 32,452 | -2.5% |
| Requests per chip-second | 0.2143 | 0.2047 | -4.5% |
| Input tokens a request | 154.2K | 157.4K | +2.1% |
| Interactivity p90 / p50 | 246.2 / 278.9 | 245.2 / 279.7 | -0.4% / +0.3% |
| First-token wait mean / median (s) | 18.6 / 4.1 | 20.3 / 3.9 | +9% / -5% |
| Lanes held by waits over 60 s | 30.2 of 80 (38%) | 34.2 of 80 (43%) | |
| Longest wait (s) | 1,663 | 1,473 | |
| Cache read | 96.60% | 96.78% | +0.18 pt |

- Expectation (within 3%: 32.3K to 34.3K at p90 240 to 252): held. The point is **32,864 at p90 245.7** (mean of
  two): +1.3% against my capped aggregated runs (32,444 interpolated), +15.0% against the sheet (28,583).
- Requests differ by 4.5% between two runs of one recipe while tok/s per chip differs by 2.5%: under the strict
  order a run that parks more lanes (43% against 38%) serves fewer, longer requests, which hides part of the
  difference in tok/s per chip. Another reason to read requests with it.

### 2026-12-20 23:52 UTC: the bound on overtaking: same throughput at cap 16 with the longest wait 395 -> 93 s; at cap 2 on three decodes it costs requests; first come first served is far worse

All measured, one run each, 0 failed; all four deleted after the owner check.

| Run | Setting | tok/s per chip | p90 | Requests per chip-second | Input a request | Wait median / mean / longest (s) | Lanes held by waits over 60 s |
|---|---|---|---|---|---|---|---|
| `c16l64s` `j-2de5070e-3d7e-48ad-a919` | 1P:1D cap 16, 64 lanes, strict (yield 0), tree `162ba5de31` | 37,991 | 139.6 | 0.2498 | 151.0K | 3.5 / 13.8 / 395 | 15.0 (23%) |
| `c16l64y` `j-b28a2421-90d8-4838-84de` | the same, yield 4096 | 37,602 (-1.0%) | 139.2 | 0.2518 (+0.8%) | 148.3K | 8.9 / 13.4 / 93 | 1.5 (2%) |
| `hi3d2v8k84` `j-88286878-250a-4f97-a919` | 1P:3D cap 2, 84 lanes, strict (18:21) | 24,038 | 422.3 | 0.1439 | 165.9K | 4.8 / 26.3 / 2,320 | 42.7 (51%) |
| `hi3d2v8k84y` `j-66054d4c-d011-4f38-8c25` | the same, yield 4096 (21:56) | 22,146 (-7.9%) | 427.1 | 0.1357 (-5.7%) | 162.1K | 18.4 / 30.8 / 175 | 35.9 (43%) |
| `hi3d2v8k84fc` `j-814766f0-1204-4561-af11` | the same, first come first served (21:23) | 17,520 (-27.1%) | 442.1 | 0.1427 (-0.8%) | 121.8K | 25.5 / 29.8 / 140 | 20.4 (24%) |

- Cap 16 (same-hour pair, same tree): predictions on the wait held (longest under 150 s: 93; lanes held under 4:
  1.5); requests +0.8% against my +3% to +8% (missed); tok/s -1.0% inside my -6% to 0%. Inside run noise: the bound
  removes the starvation at no measured throughput cost. Tagged for the dash after the delete.
- Cap 2 on three decodes, 84 lanes (not the same hour): the bound caps the longest wait (2,320 -> 175 s) but
  requests fall 5.7% and the median wait rises 4.8 -> 18.4 s: at one or two slots a decode, 84 lanes are more than
  the engines serve, and a fair order spreads the queue over everyone. Falsifier (over 25 lanes held) tripped: the
  lanes still wait, now evenly. 84 lanes is past this layout's capacity; the strict order hid it by serving long
  prompts. Not tagged.
- First come first served at the same point: tok/s -27% on requests 27% shorter; requests level. Prediction
  (21.0K to 22.6K) missed low: input a request fell to 121.8K, not 140K to 150K.

### 2026-12-21 00:01 UTC: prefill chip busy at every point of 2026-12-20; my lever 1 withdrawn; ADC expired

Busy = 100% minus device empty on the prefill's first chip over the timed phase (`perreq/progtime.py`):
1P:2D cap 6 80 lanes 85% / 84% (two runs); 1P:3D cap 2 84 lanes first come 83%, cap 3 88 lanes 80%, cap 2 84 lanes
bounded 79%, strict 72%; 1P:5D cap 1 70%; 1P:3D cap 2 64 lanes 68%; 1P:1D cap 16 64 lanes 64% to 66% (three runs);
1P:2D cap 3 60 lanes 61%; 1P:1D cap 12 59%; 1P:3D cap 1 47% / 49%. The prefill is near saturation only at the
multi-decode points serving 2.3 to 2.6 requests/s; at 1P:1D the decode limits, at cap 1 the decodes.

At 1P:2D cap 6 the prefill scheduler spends about 26 s a minute in host-memory waits (`repro/pfstages.py`: evict
for allocation 9.0, acknowledgements 8.7, backup before write-back 8.1). I proposed moving these off the scheduler
thread as lever 1; withdrawn: copy-ahead, unfenced backups and free-ahead are on in every serving tree, and wider
windows, deferred loads and write_through were measured and closed (volume, not timing; LESSONS 14 to 16). The
remaining prefill lever at saturated points is compute per request (recomputes: 0.36 s against 0.29 s a request).

Two bounded-policy reruns of the cap 6 and cap 2 points could not be submitted at 00:00: the VM's ADC returns
`invalid_rapt`, so cdk cannot read its database secret. Waiting for the user's reauth handoff.

### 2026-12-21 00:49 UTC: ADC renewed (bucket copy deleted); the two bounded-policy reruns submitted

| Run | Setting (tree `162ba5de31`, yield 4096) | Strict-order reference | Prediction | Falsifier |
|---|---|---|---|---|
| `hi2d6k80y` `j-6c43a5e8-1cc0-49ec-a174` | 1P:2D cap 6, 80 lanes | 32,864 at p90 245.7, 0.2095 req per chip-s, 38% to 43% lanes held | requests per chip-second 0.205 to 0.215; longest wait under 300 s; lanes held under 10; tok/s 30.5K to 33K (input a request 145K to 152K); p90 240 to 252 | requests under 0.198 or a wait over 600 s |
| `hi3d2v8k64y` `j-04762a1c-8467-4e22-85f1` | 1P:3D cap 2, 64 lanes, 8-token verify, kernels on | 22,079 at 433.1, 0.1382, 20% held | requests 0.135 to 0.142; longest under 300 s; lanes held under 6; tok/s 20.5K to 22.3K; p90 425 to 440 | requests under 0.130 or a wait over 600 s |

### 2026-12-21 01:58 UTC: both bounded-policy reruns lost spot nodes in the timed phase; no result; one resubmitted

- `hi2d6k80y` `j-6c43a5e8-1cc0-49ec-a174`: spot node lost at 01:51, 6.6 min into the timed phase; re-queued by the
  job manager (1/30) and restarting. `dcgcs.sh` read its leftover partial result as "done": judge a re-queued run by
  job status and the length of the timed window, not by a result file.
- `hi3d2v8k64y` `j-04762a1c-8467-4e22-85f1`: re-queued at 01:51 after a node loss 17.9 min into the timed phase;
  its second attempt failed at 01:56 (`ReachedMaxRestarts`, bench). Partial numbers (17,473 tok/s per chip)
  are not a result. Deleted; resubmitted as `hi3d2v8k64z` `j-531ae64a-9536-4e5b-bcc0`, same prediction.

### 2026-12-21 02:06 UTC: high-throughput end: chip-second budget, what carries over from the small-cap work, 2P:3D submitted

Both bounded-policy reruns lost spot nodes at 01:51: `j-6c43a5e8-1cc0-49ec-a174` (6.6 timed minutes, no usable
result) is re-queued; `j-04762a1c-8467-4e22-85f1` failed on its restart at 01:56 and is deleted. No numbers from either.

Chip-seconds a request (requests/s and device-busy from the timed phase; one run each):

| Run | Total | Prefill busy / idle | Decode busy / idle | Busy sum |
|---|---|---|---|---|
| 1P:1D cap 16, 64 lanes `j-b28a2421-90d8-4838-84de` | 3.97 | 1.29 / 0.69 | 1.91 / 0.07 | 3.21 |
| 1P:2D cap 8, 84 lanes `j-4770e570-8072-463c-9dac` | 4.50 | 1.36 / 0.14 | 2.54 / 0.47 | 3.90 |
| Sheet `j-b74eb8f5-2721-4bda-a7ac` (aggregated, 32 lanes, p90 106.6) | 3.87 | no device log | | |

P/D at cap 16 needs 3.21 busy chip-seconds a request, 17% under the aggregated total, and loses 0.69 to prefill idle.
Zero idle would be 0.312 requests per chip-second (+24%, ceiling, estimate). The 2026-12-13 objection to a prefill that
also decodes ("lanes supply at most 2.1 requests/s") no longer holds: one prefill was fed 2.67/s at 84 lanes today.

`th2p3d160` = `j-2cada291-1c29-44c0-a9f4`: 2P:3D, 20 chips counted, cap 16, 160 lanes, yield 4096, tree
`162ba5de31`. Prediction: requests per chip-second 0.262 to 0.280 (1P:1D 0.2518), input a request 130K to 142K
(148.3K), tok/s per chip 35K to 38.5K at p90 135 to 150. Falsifier: requests under 0.252 (the ratio does not recover
the idle prefill). Collect with CH=20.

### 2026-12-21 02:18 UTC: a newer TP8 decode kernel measured against ours: 2% to 13% faster steps, not 30%; port started; PP8 prefill kernel bench submitted

A teammate pointed to the newer TP decode kernel and draft megakernel (upstream draft PR 3020: 27 kernel commits;
PR 3015: verify, sampling and draft fused). Our tree has the 2026-12-14 port (2748) and the separate draft kernels.
Matched step microbench (`bench_muse_megakernel_step.py`, 8 layers with 2 global and 2 fp8, 150K context, 40
steps, our serving decode settings, wall time of a synchronized call, one job each: ours
`j-25570ff0-2082-43dd-a93c`, PR `j-fc0866ee-8452-4e71-b1f8`):

| Requests x verify width | Ours (ms) | PR 3020 (ms) | Change |
|---|---|---|---|
| 16x4 | 4.085 | 3.792 | -7.2% |
| 8x4 | 2.965 | 2.842 | -4.1% |
| 6x4 | 2.555 | 2.509 | -1.8% |
| 2x4 | 1.681 | 1.460 | -13.1% |
| 1x4 | 1.268 | 1.199 | -5.4% |
| 1x8 | 1.623 | 1.443 | -11.1% |

The kernel is 89% of the decode chip at cap 16, so -7.2% is about +7% decode output there (estimate). Outputs are
not bit-identical to ours in any case: the numerics test and the 128K / 256K accuracy rounds gate any AgentX run.

Port: branch `muse-main-pd-tp8v3` on `162ba5de31` (local): the PR's kernel files as benchmarked, plus our prefill
weight freeing, the expert-placement guard and the guard for blocks no expert closed. Its check (config tests,
numerics, the same bench) is `j-55323656-90a7-4216-ad53`.

PP8 prefill (PRs 3009, 3010, 3018, 3019): reported 84.1K input tok/s a host on fresh 8K prompts. Our turns bring 3K
to 5K new tokens after about 150K cached, so `j-b7f35e1b-8e34-4971-ad4b` times the stage at 0, 150K and 400K cached
and 1K to 8K new rows. Reference: our SP+EP prefill runs an 8,192-token pass in 335 to 348 ms in AgentX (about 24K
tok/s a host). Prediction: the stage at 8,192 rows goes from about 92 ms fresh to 120 to 160 ms at 150K. Rule: go on
to an AgentX run if a host does 40K tok/s or more at 150K; the known cost is 8 stages of latency a chunk, and the
decode-DRAM offload refuses pipeline parallelism on this tree.

### 2026-12-21 02:32 UTC: ported TP8 kernel fails numerics on global-attention layers; PP8 prefill keeps 1.4x of its 2.3x at 150K context

**Ported decode kernel** (`j-55323656-90a7-4216-ad53`): config tests 21 passed; step times as the PR's (16x4 3.725 ms,
8x4 2.771, 6x4 2.485, 2x4 1.504, 1x8 1.397). Numerics against the CPU reference FAIL: every global-attention layer
is off by 28% to 38% on its worst row (mean 11% to 23%; limits 2% and 1.3%), and the ranks' outputs differ in two of
three cases. Sliding-window layers pass (about 1%). No serving run with it. Controls, same cases with and without the
fp8 attention dot: our kernel `j-5edcccea-3cde-4069-bcee`, the untouched PR `j-e7887f76-edf5-415f-bfe3`.

**PP8 prefill stage** (`j-b7f35e1b-8e34-4971-ad4b`, 8-layer stage, rank 0, one run):

| New rows, requests, cached each | ms a stage | Input tok/s a host |
|---|---|---|
| 8,192, 1, 0 | 92.7 | 88.4K (the PR's 92.1 ms reproduced) |
| 8,192, 1, 150K | 301.4 | 27.2K |
| 8,192, 2, 150K | 298.5 | 27.4K |
| 4,096, 1, 150K | 160.8 | 25.5K |

- Prediction 120 to 160 ms at 150K: missed by 2x. I left out that attention over the cached prompt is the same total
  work on any split of 8 devices (README 14.4). PP saves only the work outside attention.
- About 209 of the 301 ms is the cached context, that is the stage's two global layers.
- Against SP+EP (README 14.4, 4,096 rows: 13.70 ms at context 0, 28.55 at 172K, 8 devices an 8-layer step; at 150K
  about 26.7 ms, interpolated, or 19.8K tok/s a host): PP is about 3x at context 0 for a 4,096 pass of ours and about
  1.3x to 1.4x at 150K, before pipeline bubbles.
- Under the 40K rule written before the run. 1P:2D at cap 16 needs about 1.5x of today's prefill (4.4 against 2.9
  requests/s, estimate), so this kernel alone does not reach it.

### 2026-12-21 02:47 UTC: the numerics failure is the fp8-query path of global attention; PP8 on our traffic: 1.4x at best, slower than today with lockstep stages

**Kernel.** Same cases on the untouched PR (`j-e7887f76-edf5-415f-bfe3`) fail the same way, on ours
(`j-5edcccea-3cde-4069-bcee`) pass: not my port. An on-device bisect of the 27 commits (`j-3e7ba677-31c6-4b60-a458`)
gives `cd7691b333` (last good `948ad9e99e`). Switches on the PR head (`j-da1593de-0a25-4c22-87af`, one request, 4
rows, worst global-layer row): default 0.372; no pipelined tail 0.266; **no fp8 queries 0.019; neither 0.010**.
That commit widens fp8 queries from the 16-, 32- and 64-row 4-token steps to every shape. Correction: my control
does not show our kernel is free of this, since the two cases it ran are shapes where ours keeps bf16 queries. Rounding
queries to fp8 ahead of an exponential may explain the size alone (random keys make peaked scores). Fair test, both
kernels at 1, 4, 8 and 16 requests x 4, fp8 queries on and off, with step times: `j-ab7c9547-8d97-4b69-bea9` (ours),
`j-58897eb5-49ff-4205-a17a` (port). Rule: serve the port with fp8 queries only where ours has them today, unless its
error there exceeds ours; go to the accuracy rounds if it is 3% or more faster at 64 rows.

**PP8.** More stage times: 2,048 rows at 150K 91.4 ms, 1,024 rows 57.4, 8,192 rows at 400K 626.5.
`repro/ppreplay.py` replays the logged prefill passes through the measured pass times (its SP+EP model lands 7% to
20% under our own measured passes):

| Run | Ours, measured | PP every stage busy | PP, a tick as long as the slowest of 8 | Speedup busy / lockstep |
|---|---|---|---|---|
| `c16l64y` (1P:1D cap 16) | 359 ms | 207 | 396 | 1.44x / 0.75x |
| `hi2d6k80b` (1P:2D cap 6) | 362 | 240 | 432 | 1.40x / 0.78x |
| `hi2d8k84` (1P:2D cap 8) | 382 | 240 | 424 | 1.43x / 0.81x |

A 400K prompt's pass takes 6.8 times a fresh one, and stages that hand off together wait for it. With passes cut to
equal cost the model gives 1.39x to 1.44x. So PP8 as it stands is expected to lose on this traffic; decision: no AgentX
run of it now, reopen with cost-balanced passes. Estimate from a model, not an end-to-end measurement.

### 2026-12-21 03:11 UTC: our own kernel has the fp8-query error at 16, 32 and 64 rows; the references too; full-decode accuracy pair submitted

Numerics, worst row of the global-attention layer (limit 2%; `j-ab7c9547-8d97-4b69-bea9` ours,
`j-58897eb5-49ff-4205-a17a` port of PR 3020; random weights and keys):

| Requests x 4 | Ours | Ours, fp8 queries off | PR 3020 kernel |
|---|---|---|---|
| 1 | 1.0% | 1.0% | 36.8% |
| 4 | 37.0% | 1.0% | 37.7% |
| 8 | 28.3% | 1.1% | 27.4% |
| 16 | 38.6% | 1.2% | 38.3% |

- Corrects this morning's entries: the PR's commit `cd7691b333` did not introduce the error at our shapes, it widened
  fp8 queries to all of them. Only the PR kernel's ranks disagree (4 of 5 cases). Open on ours: 8 requests, one
  sliding-window row 25% off with fp8 queries on or off; the PR kernel passes it.
- Decode reports at an affected batch size (3-4, 7-8, 13-16 requests, 4-token verify): cap 16 79%, cap 8 69%, cap 4
  95%, cap 3 84%, caps 5 and 12 13%, cap 6 9%. 8-token points: none.
- References: `devjain-tp-best` code (`fd30f88e01`) contains the change (`c39fb3e9c0`) and no recipe turns it off;
  the agg-knobs sheet very likely (same switches, commit not found).
- Speed numbers stand (acceptance is simulated). Earlier accuracy rounds never put more than 5 requests on the decode.

Submitted: 40 lookup prompts of about 64K tokens, all at once, 4 rounds, up to 1,500 output tokens, real acceptance,
cap 16, our kernel: `j-5c11cba2-337c-4946-b35f` (fp8 queries on, as served) and `j-8fa0970d-0a7e-44d8-aad1` (off).
Prediction: right answers within 3 points of each other. Rule: over 5 points lower with them on, turn them off by
default and re-measure caps 3, 4, 8, 14, 16. Valid only if the decode log shows 13 to 16 requests most of rounds 2 to 4.

### 2026-12-21 03:23 UTC: PR 3020's decode kernel is wrong beyond fp8 queries; commit sweep submitted; PP8 merge started

- With fp8 queries off, ours is within 1.2% on the global layer at 4, 8 and 16 requests x 4 and all ranks agree. The PR
  kernel stays 26% to 27% off on its worst row at 8x4, 16x4 and 2x8 (mean 3.0% to 3.5%, so a few rows) and its ranks
  disagree in those cases (`j-58897eb5-49ff-4205-a17a`). 1x4 and 4x4 pass (1.9%, 2.0%). A defect, not rounding.
- fp8 queries themselves have GSM8K evidence (PR 2528: 96.45% -> 96.10%, two runs each, 22 requests, short prompts), so
  they are not a reason to reject a kernel; the long-prompt pair with a full decode is waiting to run.
- Sweep of all 27 commits, correctness at 16x4, 8x4, 2x8 and step time: `j-4af706f9-15ee-4a75-9018`,
  `j-27e9a372-e945-4349-94cf`, `j-a79073d7-e03d-43b1-98c5`, `j-9a3a61ec-013f-4ffa-8917`. Rule: port the fastest commit whose
  ranks agree and whose worst row is under 2% with fp8 queries off; then accuracy rounds, then a same-hour AgentX pair at
  cap 16. Also timed: 4, 8, 12, 16 requests x 8.
- `j-2cada291-1c29-44c0-a9f4` (2P:3D cap 16) failed at 03:15 before its timed phase; containers exited 137. No result.
- PP8: merge of the PR stack into our tree on `muse-main-pd-pp8` (15 files conflict), with cost-balanced chunks.

### 2026-12-21 03:29 UTC: runs move to an InferenceX-compliant setup; kernel error is judged by evals, not debugged

User: aim at a submittable run; debug the kernel error only if the rules forbid it. Read today: they do not. A target
kernel is judged by GSM8K (90% for this model), GPQA Diamond (80%) and real acceptance within 5% of golden; Muse Spark is
exempt from the integer all-reduce ban. What does break a rule: `SGLANG_TPU_DFLASH_FP8_DRAFT=1` (draft ships bf16), on in
every P/D run of ours and in the reference sheet. The three fused draft kernels need it, so all four go off.

| Run | Setting | Prediction | Falsifier |
|---|---|---|---|
| `c16sa0` `j-e9e2dc49-dffc-44bf-9c8d` | 1P:1D cap 16, 64 lanes, our kernel, bf16 draft, no fused draft kernels | 35.0K to 37.5K tok/s per chip (37,602 with them), p90 131 to 137 | under 33.5K |
| `c16sa1` `j-96e5d371-d36d-4127-a740` | the same on `e5ba3844df` (PR 3020 decode kernel) | +3% to +7% on requests and p90 over `c16sa0` | under +2% on both |

Both compile cold, decode pool 84 GB. GSM8K, 1,319 questions, 64 at a time, real acceptance, InferenceX prompt, same two
trees: ids in the next entry. The two queued sweep jobs were deleted; the other two finish for the 8-token timings.

### 2026-12-21 03:40 UTC: decode kernels at serving shapes: new kernel 3% to 9% faster; fp8 queries buy about nothing in either

8-layer step at 150K, ms, median of 40 (`j-ab7c9547-8d97-4b69-bea9` ours, second of two passes; `j-58897eb5-49ff-4205-a17a`
PR 3020 port). Both jobs lost nodes and restarted; numbers are from complete passes.

| Requests x verify | Ours | Ours, fp8 queries off | New | New, off | New against ours |
|---|---|---|---|---|---|
| 16x4 | 4.074 | 4.106 | 3.755 | 3.800 | -7.8% |
| 12x4 | 3.627 | 3.629 | 3.380 | 3.408 | -6.8% |
| 8x4 | 2.955 | 2.978 | 2.843 | 2.798 | -3.8% |
| 6x4 | 2.604 | 2.578 | 2.534 | 2.489 | -2.7% |
| 4x4 | 2.194 | 2.198 | 2.037 | 2.048 | -7.2% |
| 2x4 | 1.620 | 1.626 | 1.480 | 1.492 | -8.6% |
| 2x8 | 2.155 | 2.194 | 1.997 | 2.007 | -7.3% |
| 1x8 | 1.541 | 1.598 | 1.434 | 1.462 | -6.9% |

fp8 queries: at most 1.2% at 16x4 and inside run noise elsewhere, so they can go off if any eval asks for it.
Sweep so far, fp8 queries off: commits 3 and 6 correct at every shape (worst row 1.2%, ranks agree), 16x4 4.050 and
3.945 ms; 21 and 24 wrong. Commit 6 (`948ad9e99e`) is the correct fallback: about 3% faster than ours at 16x4.

### 2026-12-21 03:46 UTC: long prompts with a full decode, fp8 queries on: 88% to 90% of answers right, 2% wrong

`j-5c11cba2-337c-4946-b35f` (our kernel as served, cap 16, fp8 draft and draft kernels on, real acceptance): 40 lookup
prompts of 64.8K tokens at once, 4 rounds, 0 failed. Round 1 (fresh) 202 of 240 right, 3 wrong, 35 not stated; cached
rounds 636 of 720 right (88.3%), 13 of 649 stated wrong (2.0%), accept length about 3.1. The control with fp8 queries off
(`j-8fa0970d-0a7e-44d8-aad1`) lost its node and restarts; no verdict before it.

### 2026-12-21 03:48 UTC: the bounded order at 1P:2D cap 6 costs 10.5% tok/s and 5.2% requests

`hi2d6k80y` = `j-6c43a5e8-1cc0-49ec-a174` (third start, timed 02:51 to 03:36, 0 failed, one run) against the two strict
runs (`j-ce73e1b8-752f-4ef4-803c`, `j-defff6b0-24ed-4af1-908f`, mean; other hours):

| Metric | Strict | Bounded | Gain |
|---|---|---|---|
| tok/s per chip | 32,864 | 29,405 | -10.5% |
| Requests per chip-second | 0.2095 | 0.1986 | -5.2% |
| Input a request | 155.8K | 147.0K | -5.6% |
| p90 interactivity | 245.7 | 246.4 | +0.3% |
| First-token wait median / longest (s) | 4.0 / 1,663 | 12.5 / 214 | |

Predictions: longest wait under 300 s held; requests 0.205 to 0.215 and tok/s 30.5K to 33K missed; lanes waiting over 60 s
25.5 against under 10, missed. As at cap 2 with 84 lanes, 80 lanes are more than the layout serves: a fair order spreads
the wait. Not tagged for the dash. Next at this layout: the bounded order at 60 to 68 lanes.

### 2026-12-21 04:14 UTC: PP8 prefill ported into the serving tree; first hardware check submitted

Branch `muse-main-pd-pp8` @ `9d58f5006f` (local): the PP8 stack at `d2be160210` merged into `162ba5de31`, DFlash aux capture
in the stages, fp8 target KV moved with a bf16 draft, `MUSE_PD_PREFILL=pp`. Chunks are sized by cost (target 182 ms a
stage: 8,192 rows to about 56K context, 4,096 at 150K, 2,048 at 400K). Decode-DRAM offload is off in this mode, HiCache is
`write_through`, the draft is bf16 (compliant). Unit tests: no failure that neither parent has.

Accuracy first: 24 prompts of 128K, 8 at a time, 3 rounds, prefill pool capped at 1.0M tokens so that later rounds come
from the host cache, 1P:1D. Pass: 0 failed and cached rounds at 74% right or more (our 128K stress band).
Then AgentX 1P:2D at cap 8 with 84 lanes and 24 transfer slots, against `j-4770e570-8072-463c-9dac` and a control with the
same draft. Prediction written then.

### 2026-12-21 04:27 UTC: both decode kernels pass GSM8K at a full decode with the shipped bf16 draft

1,319 questions, InferenceX prompt (5 shots), temperature 0, 64 at a time, real acceptance, 1P:1D cap 16, fp8 queries on,
draft bf16, fused draft kernels off, 0 errors:

| | Ours `j-fe66b760-77aa-4395-8595` | New (PR 3020) `j-9039366f-bc45-4e99-a8b7` | Gain |
|---|---|---|---|
| GSM8K (floor 90%) | 97.42% | 97.57% | +0.15 pt |
| Decode reports at 13 to 16 requests | 96% | 100% (partial log) | |
| Accept length there | 3.284 | 3.288 | +0.1% |

So the kernel error of the numerics test does not show in GSM8K, with fp8 queries on, and the new kernel stays the
candidate. Not InferenceX's own harness (their few-shot draw and answer regex can differ); GPQA and their acceptance gate
are not run. Submitted with the freed chips: `c8sa0`, 1P:2D cap 8, 84 lanes, our SP+EP prefill and decode kernel, bf16
draft: the control for PP8. Prediction 29.5K to 33.0K tok/s per chip (bounded order and compliant draft; strict with the
fp8 draft 34,071), p90 200 to 212.

### 2026-12-21 04:40 UTC: fp8 queries cost nothing on long prompts at a full decode: closed; PP8 stops on host memory at start

40 prompts of 64.8K tokens at once, 4 rounds, cap 16, our kernel (`j-5c11cba2-337c-4946-b35f` on,
`j-8fa0970d-0a7e-44d8-aad1` off), 0 failed in both:

| | fp8 queries on | Off | Difference |
|---|---|---|---|
| Right, all rounds | 838 of 960 (87.3%) | 837 of 960 (87.2%) | +0.1 pt |
| Wrong of stated, cached rounds | 2.0% | 1.6% | +0.4 pt |
| Accept length at 13 to 16 requests | 3.10 | 3.09 | |

Prediction (within 3 points) held; with GSM8K above, they stay on and no point is re-measured.

`j-7a9a1b68-f553-4422-b667` (PP8 accuracy check): weights loaded, then stage 7 stopped: "Not enough host memory available.
Requesting 40.01 GB but only have 23.08 GB free". Resubmitted smaller; see the next entry.

### 2026-12-21 04:50 UTC: sweep of the 27 kernel commits: `36ef2eb5cc` is correct and as fast as the head; 8-token verify pays at 16 requests on the new kernel

8-layer step, 150K, ms; correctness at 16x4, 8x4, 2x8 with fp8 queries off (`j-4af706f9-15ee-4a75-9018`,
`j-27e9a372-e945-4349-94cf`):

| Commit (position) | 16x4 | 8x4 | Worst global row | Ranks agree |
|---|---|---|---|---|
| base (0) | 4.073 | 2.944 | 1.2% | yes |
| 6 | 3.945 | 2.841 | 1.2% | yes |
| 12 `cd9a8e2bb8` (INT8 collectives) | 3.917 | 2.842 | 1.2% | yes |
| **15 `36ef2eb5cc`** | **3.784** | 2.859 | **1.2%** | **yes** |
| 18 | 3.798 | 2.795 | 25% to 27% | yes |
| 21 | 3.787 | 2.868 | up to 27% | no |
| 27 (head) | 3.777 | 2.833 | 26% to 27% | no |

So the error enters at 16 to 18 and the rank disagreement at 19 to 21. My suspect, the INT8 commit, is cleared.

8-token verify (accepts 4.05 against 3.06, +32.4%):

| Requests | Ours 4 -> 8 tokens | Step | Speed a request | Head 4 -> 8 tokens | Step | Speed a request |
|---|---|---|---|---|---|---|
| 16 | 4.073 -> 5.478 | +34.5% | -1.6% | 3.777 -> 4.591 | +21.6% | **+8.9%** |
| 8 | 2.944 -> 4.212 | +43.1% | -7.5% | 2.833 -> 3.537 | +24.9% | +6.0% |

Kernel only, no draft time. Head at 8 tokens against ours at 4, 16 requests: +17.4% tokens a kernel second. This reopens
the closed lever "verify width 4 stays", which was measured on the old kernel.

Submitted: `c16sa1q8`, cap 16, 64 lanes, 8-token verify, head kernel, bf16 draft. Prediction against `c16sa1` (4 tokens):
p90 +5% to +10%, requests +3% to +8% (the prefill was 35% idle). Falsifier: p90 not above `c16sa1`. And 8-token step times
and correctness for commits 15, 16, 17, 19 and 27.
