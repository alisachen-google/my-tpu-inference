# vllm-torchtpu review notes

Review notes for the pull requests in the [BirdsOfAFthr review queue](https://github.com/vllm-project/vllm-torchtpu/pulls/review-requested/BirdsOfAFthr)
on `vllm-project/vllm-torchtpu`. All eleven belong to zhubin086's Qwen3.8 Flash / Qwen4Exp stack
([RFC #1955](https://github.com/vllm-project/vllm-torchtpu/issues/1955)).
Snapshot taken 2026-10-21 (heads as listed in each note). Each note has a recommendation,
findings ordered by severity with ready-to-paste comment text, questions, nits, and a list of threads other
reviewers already covered so nothing is repeated.

## Muse Spark P/D optimization and production review (2027-01-02)

[Two fastest PP8 runs per 50-token/s P90 interval](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PR_DECISIONS_JAN02_ZH.md) · [12 measured stacks](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_CURVE_STACKS_JAN02.csv) · [Decisions on 226 drafts](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PR_DECISIONS_JAN02.csv)

[SP+EP results and historical PR impact](benchmarks/2026-12-01-musespark-pd-perf-analysis/SPEP_PR_DECISIONS_JAN02_ZH.md) · [15 SP+EP code stacks](benchmarks/2026-12-01-musespark-pd-perf-analysis/SPEP_CURVE_STACKS_JAN02.csv)

[Report in Chinese](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_OPTIMIZATION_JAN02_ZH.md) · [PR evidence and main compatibility](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PRODUCTION_JAN02_ZH.md) · [Kernel, KV and engine measurements](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KERNEL_ENGINE_JAN02_ZH.md)

[PP8 pipeline bubbles, KV and stage balance](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_BUBBLES_JAN02_ZH.md) · [West8 SP+EP comparison](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_WEST92_JAN02_ZH.md) · [routing pilot](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_SPILL_JAN02_ZH.md) · [real-model accuracy](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_ACCURACY_JAN02_ZH.md)

[Jan 2 priorities, external designs and test status](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PRIORITIES_JAN02_ZH.md) · [Four simultaneous hours and the routing analysis](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_CC76_JAN02_ZH.md)

The report traces PP8 and SP+EP changes from the original bottlenecks to 82 hour-long AgentX runs.
It includes gains at individual operating points, conflicting windows, correctness holds and code still needed on upstream main.
[Measured fronts](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_FRONT_JAN02.csv) and [the cost chart](benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_CURVE_JAN02.svg) use separate cluster frontiers.

## Start here: Muse Spark P/D with a PP prefill (handoff, 2026-12-25)

[handoff/muse-pp-prefill-2026-12-25.md](handoff/muse-pp-prefill-2026-12-25.md) is the current handoff for the ongoing P/D optimization,
written for an agent with no background: access, code map, how to launch and read a run, where PP stands against SP+EP, what was
already tried, what to do next, and the owner's rules.

Setting up a machine to launch jobs: [handoff/cdk-install.md](handoff/cdk-install.md) installs CDK, the team's job tool, with one script.

## Muse Spark optimization (added 2026-12-03)

[musespark-optimization/](musespark-optimization/README.md) is the directory for work on Muse Spark serving speed
on TPU7x. [PLAN.md](musespark-optimization/PLAN.md) is the current plan (version 2.3). It holds the client's
published results of 19 P/D runs and scores the forecasts of an earlier version: more lanes do not raise the curve
(52 lanes is under 48 on both axes, because tokens per request fall as lanes are added). From the complete prefill
traces of 7 runs and the server logs it shows where the 10.4 s to the first token go at the best point: about
3.6 s before a request's first batch is launched, 2.7 s in the prefill pipeline, 1.3 s for the KV transfer. It
lists what can be done, easiest first: two switches of the serving tree that were never run in this pairing (a
buffered hand-off between pipeline stages, a KV transfer that overlaps the prefill), settings worth about +1%,
and the items that need code.
[DECODE.md](musespark-optimization/DECODE.md) (2026-12-06, second version) is the decode side, measured per
program from the pods' own logs in Cloud Logging: at 16 running requests the programs of a step take 24.0 ms (the
megakernel's program 20.7 ms), the mean step at the cap is 26.6 to 27.8 ms because the device idles or waits
around batch changes, and p90 interactivity is the accept length over that mean. It asks for two one-variable
runs and a host profile.
[accuracy-gate.md](musespark-optimization/accuracy-gate.md) describes how to check a change that
alters numerics (not run yet). The skill with the rules and everything already tried is
[skills/musespark-perf/](skills/musespark-perf/SKILL.md).

## SGLang torchtpu PR reviews (added 2026-11-20)

Reviewed in order against the exact heads below. Each note explains the change,
records actionable findings and verified non-issues, and separates local probes
from author-reported tests and hardware validation. Recommendations were saved
here; no upstream review or comment was posted.

| PR | Reviewed head | Recommendation | Notes |
| --- | --- | --- | --- |
| [#2234 Recheck SWA space after FULL eviction](https://github.com/sgl-project/sglang-torchtpu/pull/2234) | `7555b3dc355f` | Approve | [Review](reviews/sglang-torchtpu/PR-2234.md): avoids collateral SWA over-eviction; no actionable defect; six simulated two-rank boundary cases pass. |
| [#2235 Preserve host-page metadata](https://github.com/sgl-project/sglang-torchtpu/pull/2235) | `49561a1503a7` | Request changes | [Review](reviews/sglang-torchtpu/PR-2235.md): Decode export errors skip READY/refusal and delay fallback; two variants reproduced; stale-row concern qualified against current cache policy. |
| [#2258 Isolate PD Decode health probes](https://github.com/sgl-project/sglang-torchtpu/pull/2258) | `f3ffa42b5cd1` | Request changes | [Review](reviews/sglang-torchtpu/PR-2258.md): Rust gRPC bypasses reserved client IDs; new keyword breaks CUDA checksum fixture; earlier findings rechecked against fixes. |

All three had successful base CI and skipped TPU build/unit/e2e jobs at review
time. Local probes use standard Python with simulated boundaries; no full
SGLang, Rust, TPU/GPU serving or performance test was run in this review.

## SGLang torchtpu PR review (added 2026-11-04)

| PR | Reviewed head | Recommendation | Notes |
| --- | --- | --- | --- |
| [#1789 Decode DRAM as a prefill KV tier](https://github.com/sgl-project/sglang-torchtpu/pull/1789) | `c910830c0e59` | Request changes | [Review](reviews/sglang-torchtpu/PR-1789.md): five findings on source lifetime, draft sidecars, flag overrides, terminal cleanup and host reclaim; refactoring and coverage suggestions; 673 CPU tests plus 358 subtests passed. |

## Design review website and simplification branch (added 2026-10-26)

[handoff/pd-victim-design-doc-and-simplification-2026-10-26.md](handoff/pd-victim-design-doc-and-simplification-2026-10-26.md)
records the published commentable design document, durable review data,
pending automatic-AI setup, and the separate behavior-preserving code cleanup.
Additional website persistence checks live under `tests/design_doc/`.
The same note records the later shared Prefill/Decode host-stack consolidation
and its unit-only validation, with the previous benchmark revision preserved.
Its 2026-10-27 update records direct Decode-DRAM → Prefill-DRAM recall and
the 517-test CPU validation; the new host-recall probes stay in this repo.

## Victim prefix cache: spill-first milestones (added 2026-10-26)

[handoff/pd-victim-spill-first-milestones-2026-10-26.md](handoff/pd-victim-spill-first-milestones-2026-10-26.md)
records the spill → SWA preservation → recall commit sequence, independent
intermediate lifecycle and unchanged final tree. Its extra lifecycle regression
stays in this research repository.

## Victim prefix cache: design and reliability review (added 2026-10-26)

[handoff/pd-victim-prefix-cache-review-2026-10-26.md](handoff/pd-victim-prefix-cache-review-2026-10-26.md)
explains the FULL/SWA host spill design and code changes, records reproduced
cleanup and rank-consistency bugs and their fixes, and distinguishes the native
socket deadline limitation from safe buffer ownership. Additional regression
probes live in [tests/pd_victim_review/](tests/pd_victim_review/), outside the
SGLang feature commit. The note also links the saved design website.

## Benchmark: spill-over KV cache, fork `pd-victim-prefix-cache` vs its base (added 2026-10-26, in progress)

[benchmarks/2026-10-26-victim-fork-goal/](benchmarks/2026-10-26-victim-fork-goal/README.md) is the before/after
benchmark of our feature (fork branch `pd-victim-prefix-cache` on tpu-sync `759530c7`) against upstream main
`49ddede7` on gpt-oss-120b 1P1D: prefill cache hit rate, TTFT, end-to-end latency and throughput on the recall and
static prefix-reuse workloads (128k/256k prefix + 8k/16k new + 1k output), with the device and host caches wiped
and verified before every point. The "before" side is complete; the "after" column is being filled in.

## Benchmark: victim prefix cache, commit 6c60fd77 (added 2026-10-26)

[benchmarks/2026-10-26-victim-6c60/](benchmarks/2026-10-26-victim-6c60/README.md) holds a before/after benchmark of
the P/D victim prefix cache on gpt-oss-120b 1P1D: parent 49ddede7 against 6c60fd77 with tpu-sync 759530c7. The
workloads are static 128k/256k-prefix prompts with 8k/16k new tokens and 1k output. Also included: an H2H
microbenchmark of tpu-sync (loopback and cross-host), a concurrency audit of the D2D and H2H paths, host-memory
measurements, the crash found in the "after" config, plus raw results, harness and recipes. The "before" side is
complete; the "after" sweep is pending.

## Handoff: decode DRAM as a prefill KV tier (added 2026-10-25)

[handoff/decode-dram-kv-tier.md](handoff/decode-dram-kv-tier.md) records our understanding of
vllm-torchtpu's offload and evict sweep, tpu-sync/Raiden's managers and transfer paths, the
relevant parts of sglang-torchtpu, and the victim-cache branch solution: how it works, how it
measured, the code on the fork and in tpu-sync, and the next steps. Written so another agent can continue the work.

## RFC #1955 (added 2026-10-23)

[reviews/vllm-torchtpu/RFC-1955.md](reviews/vllm-torchtpu/RFC-1955.md) reviews the RFC itself: six findings (mixed-batch dispatch promised in the thread but gone from the stack; GDN conv history silently moved from FP32 to BF16; the dependency table no longer matches the PRs; boundary leaks; uneven validation; PD contracts to verify), a status table for the nine questions already asked on the thread, and a ready-to-paste follow-up comment. [reviews/vllm-torchtpu/PR-1971.md](reviews/vllm-torchtpu/PR-1971.md) checks the P/D PR against the RFC's contracts and proposes causes for the open cross-host mismatch.

**Restack notice.** Between 2026-10-21 and 2026-10-23 the author rewrote most heads: #1964 was replaced by #2291, #1969 was closed, #2123 (fused decode) appeared, and #1968 grew to 67 files. The per-PR notes below were written against the heads recorded in each note; the "Stack state" table at the end of the RFC note says, per PR, which findings still apply and which need a re-check.

## Stack and status (snapshot 2026-10-21)

Ordered bottom-up by dependency.

| PR | Title | Base | Size | CI (head) | Existing reviews | Recommendation | Notes |
|---|---|---|---|---|---|---|---|
| [#1963](https://github.com/vllm-project/vllm-torchtpu/pull/1963) | [Core][Kernel] Support explicit pooled GDN convolution-state dtype | `main` | 7 files, +410/-33 | Buildkite failing: integration-qwen35-pcp4tp1-tp4dcp2-disagg-correct, unit-tests-multichip-pr | BirdsOfAFthr (3 comments) | **REQUEST CHANGES** (0 blocker / 1 major / 2 minor) | [notes](reviews/vllm-torchtpu/PR-1963.md) |
| [#2005](https://github.com/vllm-project/vllm-torchtpu/pull/2005) | [Kernel] Separate GDN input preparation from execution | `zhubin/qwen4-05-gdn-state` | 13 files, +834/-47 (true delta: 3 commits on top of #1963 (c4a375fcd, ac838cec0, 74d7a94a5)) | green | no reviews yet | **APPROVE WITH NITS** (0 blocker / 1 major / 2 minor) | [notes](reviews/vllm-torchtpu/PR-2005.md) |
| [#2017](https://github.com/vllm-project/vllm-torchtpu/pull/2017) | [Kernel] Compose StreamIndex readers, schedules and top-k backends | `main` | 4 files, +602/-26 | green | anthonsu approved | **APPROVE WITH NITS** (0 blocker / 2 major / 3 minor) | [notes](reviews/vllm-torchtpu/PR-2017.md) |
| [#2018](https://github.com/vllm-project/vllm-torchtpu/pull/2018) | [Kernel][Qwen4Exp] Add standalone block-sparse QSA prefill | `main` | 20 files, +4446/-0 | green | anthonsu approved | **APPROVE WITH NITS** (0 blocker / 1 major / 5 minor) | [notes](reviews/vllm-torchtpu/PR-2018.md) |
| [#1962](https://github.com/vllm-project/vllm-torchtpu/pull/1962) | [Model][Qwen4Exp] Preserve HyperConnection precision on TPU | `zhubin/qwen4-03-hc-kernels` | 2 files, +757/-0 | 8 Buildkite jobs pending | BirdsOfAFthr (5 comments), anthonsu (2 comments) | **APPROVE WITH NITS** (0 blocker / 1 major / 3 minor) | [notes](reviews/vllm-torchtpu/PR-1962.md) |
| [#1964](https://github.com/vllm-project/vllm-torchtpu/pull/1964) | [Kernel][Qwen4Exp] Compose QSA indexing and native pooled attention | `zhubin/qwen4-qsa-base` | 13 files, +3353/-0 | Buildkite failing: integration-compilation-cache-e2e | anthonsu (3 comments) | **REQUEST CHANGES** (0 blocker / 2 major / 2 minor) | [notes](reviews/vllm-torchtpu/PR-1964.md) |
| [#1965](https://github.com/vllm-project/vllm-torchtpu/pull/1965) | [Model][Qwen4Exp] Load sparse QSA weights and bind native metadata | `zhubin/qwen4-qsa-base-889dbef8` | 5 files, +1195/-0 | GH gates: Check for Ready Label | no reviews yet | **REQUEST CHANGES** (0 blocker / 2 major / 4 minor) | [notes](reviews/vllm-torchtpu/PR-1965.md) |
| [#1966](https://github.com/vllm-project/vllm-torchtpu/pull/1966) | [Kernel][Qwen4Exp] Add PLE lookup and request-owned convolution | `zhubin/qwen4-qsa-base-889dbef8` | 3 files, +646/-0 | GH gates: Check for Ready Label | no reviews yet | **REQUEST CHANGES** (0 blocker / 2 major / 4 minor) | [notes](reviews/vllm-torchtpu/PR-1966.md) |
| [#1967](https://github.com/vllm-project/vllm-torchtpu/pull/1967) | [Model][Qwen4Exp] Add resident and shared-host PLE embeddings | `zhubin/qwen4-08-ple-kernels` | 12 files, +2165/-16 | GH gates: Check for Ready Label | no reviews yet | **REQUEST CHANGES** (0 blocker / 2 major / 4 minor) | [notes](reviews/vllm-torchtpu/PR-1967.md) |
| [#1968](https://github.com/vllm-project/vllm-torchtpu/pull/1968) | [Model][Qwen4Exp] Integrate complete QSA PLE execution and native caches | `zhubin/qwen4-model-base-input-20261016` | 36 files, +5891/-737 | Buildkite failing: integration-compilation-cache-e2e | no reviews yet | **REQUEST CHANGES** (0 blocker / 3 major / 5 minor) | [notes](reviews/vllm-torchtpu/PR-1968.md) |
| [#1969](https://github.com/vllm-project/vllm-torchtpu/pull/1969) | [Kernel][Qwen4Exp] Score logical index-key width and split mixed requests | `zhubin/qwen4-10-model-cache` | 44 files, +5689/-770 (true delta: 2 commits on top of #1968 (f8068ce3e, 1d88dcd11)) | Buildkite failing: unit-tests-cpu-pr, unit-tests-multichip-pr; GH gates: Check for Ready Label | no reviews yet | **NEEDS DISCUSSION** (0 blocker / 2 major / 3 minor) | [notes](reviews/vllm-torchtpu/PR-1969.md) |

## Suggested review order

1. **Near approval, unblock first:** #2017, #2018, #1962, #2005 (approve with nits). #1963 needs one fix (conv dtype resolver) and is the base of #2005.
2. **Kernel layer needing changes:** #1964 (pooled path untested, three anthonsu threads still open in the head). #1965 and #1966 are built on a snapshot of it and inherit its outcome.
3. **Model layer:** #1967 (shared-host table lifecycle), then #1968 (integration: hot-path token upload, 73 single-layer cache groups, pool reservation), then #1969 (needs discussion on the owner-cache `lax.cond` copy).

## Cross-cutting themes

These recur across several PRs and are worth raising once on the RFC (#1955) rather than per PR.

- **Production pooled paths lack tests.** The pooled QSA step, main-cache and compressed-key writers (#1964), the PLE resident lookup/decode (#1966), custom StreamIndex components on decode passes (#2017) and the shared-host table reader (#1967) are not executed by any test in their PRs. Most kernel tests are TPU-only (`tpu_test`); there is almost no CPU/interpret coverage.
- **PR descriptions claim more than the diff contains.** #1965 (metadata builder and geometry-rejection tests), #1966 (resident lookup coverage), #1969 (commit 1 "FP8 caller passes the logical query" only holds for the pure-decode bucket), #2005 (benchmark run on an integrated #1968 revision, not this head). Ask for bodies to be trimmed to what is in the diff.
- **Pool byte accounting has more than one source of truth.** #1963 declares the explicit conv dtype in `get_state_dtype` but the block-slot derivation and the Raiden manifest still resolve conv to BF16 through `pooled_gdn_state_dtypes`; #1968's planner reserves main-KV-sized pages for compressed keys, and vLLM's uniform-page grouping turns its 73 pooled specs into 73 single-layer KV cache groups (one block table staged and one metadata build per group per step), which the PR does not mention. These should be fixed in #1963 before #1968 bakes in the same helper.
- **Prefill/decode routing is inferred from padded shapes.** #1964 decides prefill vs decode from `len(query)` vs slot count in both directions, #1969 derives the decode count from the decode-first ordering invariant, and #2018's un-chunked general TC fallback is the path TP=2 lands on. A single explicit routing signal from the runner would remove the heuristics.
- **Hot-path cost not yet measured end to end.** #1968 uploads the full `[max_num_reqs, max_model_len]` token table every step; #1969 threads the owner cache through a `lax.cond` whose RPA arm aliases it in place (the author's own note about "emitted cache-owner copies"). Both need an HBM/latency number from a real serving run, not standalone kernel timings.
- **Open threads from anthonsu on #1964** (topk_backend threading, unconditional `select_decode_blocks` in `qsa_step`, padded slot-count misclassification) are still unaddressed in the current head even though later PRs claim #2017 resolved the first.

## Layout

- `AGENTS.md` – context for agents: what this repo is, where things are, the owner's rules.
- `README.md` – this index.
- `handoff/<topic>.md` – handoff notes for ongoing work, written for another engineer or agent.
- `reviews/vllm-torchtpu/PR-<n>.md` – one note per PR: recommendation, findings by severity with ready-to-paste comment text, questions, nits, threads already covered by other reviewers, test coverage assessment.

## How these were produced

Each PR head was checked out in a worktree and diffed against its true base (for #1969 and #2005 the base branch on GitHub is a stale copy of the parent PR, so only the top commits were reviewed). Existing review threads were read first so nothing is repeated; where an author said a comment was fixed, the head was checked for the fix. Line numbers refer to the PR head listed in each note. No TPU tests were run.

[skills/cdk-gsc/](skills/cdk-gsc/SKILL.md) is a skill for running cdk jobs on the gsc shared-capacity cluster
(`bodaborg-tpu7x-gsc`): how to connect from the CDK VM, the three changes a JobSet needs there, bookings and queues
(2026-12-01). It is linked into `~/.claude/skills/cdk-gsc` on that VM.

[skills/musespark-perf/](skills/musespark-perf/SKILL.md) is a skill for performance work on the Muse Spark P/D
pairing on TPU7x (2026-12-03): where the prefill tick goes, every lever already measured with its run id and why it
failed ([detours](skills/musespark-perf/references/detours.md)), the rules that came out of the wrong predictions,
how to run kernel probes on Anvil with the recipes of five rounds
([anvil](skills/musespark-perf/references/anvil.md)), and a drafted fp8 dense patch that is not yet run in serving.
Link it into `~/.claude/skills/musespark-perf` to use it on the CDK VM.

[benchmarks/2026-12-01-musespark-pd-perf-analysis/](benchmarks/2026-12-01-musespark-pd-perf-analysis/README.md) is the
performance analysis of the Muse Spark P/D pairing on TPU7x: the decode running cap (interactivity 62.6 to 118.6
at 4% of throughput), an xprof of the decode step (MoE experts are 56% of it), the prefill recomputing cached context
at concurrency 48, and what each stage has to reach for aggregated and VR200 parity (working draft, 2026-12-01).
