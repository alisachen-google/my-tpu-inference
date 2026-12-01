# Working log: Muse Spark P/D tuning

A dated record of each idea, the test run for it and its outcome, including the ideas that turned out wrong.
Settled conclusions are in [README.md](README.md). Times are UTC. Outcome is one of: held, wrong, open, dropped.

## 2026-11-24

| # | Idea | Test | Outcome |
|---|---|---|---|
| 1 | A cap on the decode's running requests raises interactivity at constant throughput, because total decode output is flat from 8 running requests on | `MUSE_DECODE_MAX_RUNNING` in `agentic.py` (sets `max_running_requests`, keeps the compile buckets); caps 16 and 12 at concurrency 32 and 48 | **Held.** Interactivity +12% to +56%, throughput 0% to -2.4%, TTFT 12% to 38% worse |
| 2 | The megakernel prefill program in P/D speeds up the prefill | Switch `MUSE_PD_PREFILL_TP8` on the submission branch; four probes (see below) | **Wrong** as a throughput lever: it runs, at 10,000 to 11,400 new tokens per s, no faster than PP8 |
| 3 | Colleague: write_back and KVFreeFence serialize H2D reloads | Log counts | **Not supported**: no fence on the prefill; 38.7 ms of fence over 77 minutes on the decode |

Notes on 1: the first five jobs lacked `OWNER_LAUNCHER=true` and served the nightly configuration; they were deleted
and resubmitted. The pre-submit check had compared the environment and not the start script.

Probes of 2, each fixing the failure of the one before:

| Probe | Reached | Failure | Fix |
|---|---|---|---|
| `j-d4a90bbb-4bc8-43b2-91f5` | prefill program built | hidden-row draft path needs a PP prefill | ship the draft KV |
| `j-0288781c-5975-45b9-9407` | warm-up passed | image tpu-sync wheel too old for `num_staging_layers` | wheel `0.0.1.dev20261112081648` |
| `j-032a3580-61c9-402a-8cb4` | transfers reach the decode | Raiden slot sized for 8,192 tokens, every receive rejected | `SGLANG_RAIDEN_MAX_MODEL_LEN=1048576`, host pool 96 GB |
| `j-261db35b-f3ff-4bc7-bf8c` | full 600 s run | none | 9,089 tok/s per chip, prefill-bound |

## 2026-12-01

| # | Idea | Test | Outcome |
|---|---|---|---|
| 4 | Run on the gsc cluster (default cluster had spot nodes only) | See [the cdk-gsc skill](../../skills/cdk-gsc/SKILL.md) | **Held** after five fixes: `CDK_CLUSTER`, own kubeconfig, one `2x2x2` slice, no `ephemeral-storage`, `dynamic-rwo`; plus result replay and live log collection |
| 5 | The knee of the cap is below 12 | Cap 8 at concurrency 32 and 48; cap 6 for 600 s | **Held.** Cap 8: -4.1% and -6.9% throughput, +89% and +112% interactivity. Cap 6: -22% throughput. Knee at 8 to 12 |
| 6 | The 3.2 ms a running request adds to a step is its KV read | xprof with named megakernel regions at 6 running requests | **Wrong.** Attention is 5.2 ms of a 23.2 ms step; MoE experts are 13.0 ms |
| 7 | A narrower verify block would cut rows and expert cost | Read `agentic.py` | **Dropped.** Acceptance 4.05 is the reference for 8-token verify; changing one alone changes the benchmark |
| 8 | At concurrency 48 the prefill recomputes context it had cached | `miss.py` on the batch lines of two runs | **Held.** 203 recomputes of 32K tokens or more against at most 75 new sessions; 75% more tokens than at concurrency 32 |
| 8a | Cause: the KV cache is too small | Pool sizes in the start-up log | **Wrong.** Full KV: 3.39M tokens on device, 8.06M on host; working set about 7.2M |
| 8b | Cause: the host pool of sliding-window KV turns over, so a matched prefix loses its last window | `j-be59f085-239e-4acf-98f2` (per-request diagnostics) and `j-136ea185-c86d-4bf9-92d3` (plus evict-superseded-first and a 60% window share) | **Open** |
| 9 | With the hit rate restored the prefill reaches 2.6 requests per s | Batch counts per run | **Partly wrong.** Batch counts are equal at concurrency 32 and 48, so small batches carry a fixed cost; the ceiling is between 1.3 and 2.6 |
| 10 | One prefill with two decodes | Capacity arithmetic | **Open.** Up to +33% per chip if 9 lands near 2.6, nothing if it stays at 1.3 |
| 11 | Let the prefill decode when idle | Busy fractions of both engines | **Dropped.** Ideal gain 20% to 30%, still under aggregated; a PP8 prefill cannot hold a second weight layout |

### Entry 12: what the newer megakernel branch gives us, and the distance to the roofline

Read `sglang_tpu/muse_megakernel_v2/README.md` on the submission branch (the stack the aggregated runs use).

- Usable in P/D as it is: the v2 decode megakernel (the P/D decode role is the same engine). Being measured in
  `j-369a7961-accd-4d65-bbdb`.
- Already the fastest prefill for throughput: PP8. The document's own table has the TP8 megakernel prefill 2 to 3
  times slower than PP8 at every context, which settles idea 2 without the probes.
- Not wired for serving: the SP + EP prefill and the EP decode.
- Decode roofline, from the document's model (weights and KV read per step at 3.5 TB/s) applied to our load: 13.3 ms
  at 6 running requests and 20.1 ms at 23, against 25.5 ms and 79.0 ms measured on the older tree. We are at 52% of
  the roofline at 6 requests and 25% at 23. Expert weight traffic saturates near 128 rows, so the roofline is nearly
  flat in the batch while our step grows linearly.
- At the roofline the four decode chips would deliver about 2,860 tok/s at 12 requests and 4,670 at 23; VR200
  measures about 4,100 at about 32. The hardware ceiling is in the same range; the distance is in the implementation
  at large batch.
- Aggregated against its ceiling: about 0.9 of an estimated 1.0 requests per s on 4 chips. P/D: about 1.0 of an
  estimated 1.9 to 2.2 on 8 chips. Rough, and to be redone with the measured v2 step table.

Outcome: **open** until the v2 step table is in.

### Mistakes worth keeping

- Four probes went into a TP8 megakernel prefill that the branch's own README shows to be slower than PP8.
- The KV-read explanation of the decode step was stated as likely before any trace existed.
- "The hit-rate fix doubles prefill capacity" counted tokens only.
- On gsc the decode log of `j-b2238408-1558-4fc6-9927` was lost: the tail-only archive was noticed after the run.
