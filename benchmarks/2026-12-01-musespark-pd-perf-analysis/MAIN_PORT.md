# Combined branch: `main` plus the Muse Spark submission-line work

Base: `main` at `252f89ec5d` (2026-12-09). Working branch (local): `muse-main-combined` in
`/mnt/disks/scratch/alisachen/sglang-main-tip`. Inventory by code reading on 2026-12-09 (an Explore agent; "read"
means read in code, not run). Path rewrite for megakernel commits: `sglang_tpu/muse_megakernel_v2/` ->
`sglang_tpu/megakernels/muse_megakernel/` (and the dotted import form).

## Missing on main, in the order to port

| # | Item | Commits | How | Risk | State |
|---|---|---|---|---|---|
| 1 | Decode: send every y block when no expert closes it (hang fix) | `b67dbeb894` | path rewrite, applies clean | low | applied (`d8d07c0be7`), not validated |
| 2 | Megakernels without Pallas bounds checks (TP via #2420, EP #2626) | part of `227f8db574`, `bfddba472a` | two-line edit in `decode/tp/kernel.py` | low | todo |
| 3 | Faster decode TP attention for 4-token verify | `227f8db574` (#2420) | hand-merge `kernel.py` KV refill with main's unified SWA KV (#2314), `ops.py`, `config.py`, `scratch.py`, `envs.py` | high | todo |
| 4 | q4 plan: paired expert arms, depth-5 ring, fp8 QK, pipelined attention tail; then exact-rows switch | `fb181a30d6` (#2519), `c39fb3e9c0` (#2528), local `8fb8a184e3`, `0c587edb2b` | rewrite + merge `ops.py`, `config.py` | medium | todo |
| 5 | Cache: keep write horizon on transfer release; copy-ahead of device-only SWA on backed-up victims | `ba3f241ca0`, `e39e1e1c63` | manual (main moved release into `request_retirer`; keep main's `skips_host_backup`) | medium | todo |
| 6 | P/D recipe: TP8 megakernel prefill role (SP+TP, SP+EP), q4 decode role, `MUSE_PD_*` overrides | local `05ef523958`, `bae77fb4ff`, submission `agentx.py` profile table | manual edit of main's `configs/muse_spark/agentic.py` | medium | todo |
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

## Open questions

1. Does a TP8 -> TP8 P/D pair on main ship the DFlash draft KV correctly without the SAL draft writer?
2. Does the megakernel prefill on main produce the draft's captured hidden states in a P/D prefill role?
3. No image exists at the main tip; the dependency lock changed after the newest one (`main-1f9d9f683c`).
