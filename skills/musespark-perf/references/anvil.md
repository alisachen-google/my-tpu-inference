# Anvil for Muse Spark kernel probes

Written 2026-12-03 after five rounds of sweeps for the PP8 prefill kernels. Anvil is the kernel microbench
service named in `HANDOFF.md` section 3: it compiles a case on CPU, runs it on a warm shared TPU7x runner, and
stores a device time, the xprof op list and the compiler's schedule dumps per case. A sweep takes minutes. It
replaced the cdk microbench loop (5 minutes a job plus queue, wall time only) for everything in sections A, X and
D of [detours.md](detours.md).

## 1. Access (as it worked on 2026-12-03)

- The controller answers only inside its own VPC. Its address is in `HANDOFF.md` section 3; the CLI talks to the
  HTTP gateway on port 50070. The analysis VM is not in that VPC.
- What worked: a small VM with no external IP in the controller's network (`alisachen-anvil-vm`, project
  `cloud-tpu-inference-test`, zone `us-central1-c`, about 0.13 USD per hour; it may have been deleted since).
- SSH to that VM works only with the owner's own credentials from the owner's workstation. The agent could not
  use them. So the owner ran one command per round ([run_on_vm.sh](../anvil/run_on_vm.sh)), and the agent wrote the
  recipes before and read the results after. If you are an agent without that access, do the same: hand the owner
  one command. Do not look for another way in.
- Results are in `gs://cloud-tpu-inference-test-anvil-results/sweeps/` and can be read from anywhere with ADC
  (`gcloud auth application-default login`; it expires about once a day).
- The CLI installs from the controller itself (`$ANVIL_URL/v1/sdk/install.sh`, needs `python3-venv`) into
  `~/.local/bin/anvil`. It reads `ANVIL_URL` and `ANVIL_USER`.

## 2. One round

1. Write or edit a recipe in [../anvil/](../anvil/). Write the prediction and what would refute it in your notes
   before submitting.
2. On the machine that can reach the VM (set `ANVIL_VM` to its ssh host alias, plus `ANVIL_URL` and `ANVIL_USER`):

   ```bash
   cd skills/musespark-perf/anvil
   bash run_on_vm.sh vm_status.sh                       # fleet and recent sweeps, read-only
   bash run_on_vm.sh vm_submit.sh base=muse_prefill_rpa_anvil.py \
     "k512=muse_prefill_rpa_anvil.py --env SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:512:2"
   ```

   Each argument of `vm_submit.sh` is one sweep: `label=recipe.py` followed by extra `anvil sweep create`
   arguments. The script prints `label sweeps/<id>` lines and the log path.
3. Wait a few minutes, then read the round from the log:

   ```bash
   python3 read_round.py ~/.cache/muse-anvil/vm_logs/<log>          # or: label=sweeps/<id> ...
   python3 read_round.py --schedule <kernel name part> <log>         # adds the schedule length per bucket
   python3 read_round.py --cached <log>                              # no network, from the local cache
   ```

4. Record the sweep ids with the result. Delete sweeps nobody needs.

`anvil sweep create` arguments we used: `--script <recipe>`, `--roots python,.` (the sglang tree has `sglang`
under `python/` and `sglang_tpu` at its root), `--detach`, `--env K=V` (one sweep per setting), `--compile-only`,
`--llo all`, `--bucket-timeout <seconds>`.

## 3. Recipe rules that cost time

- **Pin the source.** `SOURCE = {"repo", "branch", "commit"}` at module level, commit as 40 hex digits; Anvil
  builds that commit. An optional `"patch"` names a file that is looked up in `patches/` beside the recipe.
- **`SOURCE`, `TOPOLOGY` and `GRID` are literals.** They are read without importing the module. `GRID` maps each
  bucket field to a non-empty list of ints, so encode modes and fractions as ints (the recipes use `mode` 0, 1, 2
  and `skew` times 10). Add `"llo": ["all"]` and `"xprof": ["all"]` to get dumps and op lists.
- **Compile parameters and run parameters.** Fields declared with `bucket_param` make a new program; fields
  declared with `run_param` reuse it. `bucket()` returns the compile bucket: bucket parameters kept, run
  parameters zeroed (`shape.compile_bucket()` does it).
- **Cases compile with no TPU.** Build inputs inside the graph from a cheap hash, and tile a small seed for large
  pools; a random generator over a pool of several GB makes the input program slow to compile.
- **Environment switches.** Set serving defaults with `os.environ.setdefault` so `--env` of the sweep wins. A
  switch that the kernel builder reads once cannot be flipped inside one sweep: use one sweep per setting.
  Note that `--env` reaches `forward()` compilation, NOT runner-side `setup()` / `load_weights()` (round 8:
  setting `MUSE_ROUTE_AMP=0` via `--env` kept the exact same 7-digit runner checksum as `0.032`); to vary
  weight or input construction, pass a `bucket_param` / `run_param` inside `init_inputs()` / `forward()` or
  bake the value into the script.
- **`Unsupported` is not a failure.** Raise it in `bucket()` for grid combinations that make no sense; they are
  counted separately.
- **Custom error metrics.** Anvil compares `forward` with `reference_forward` and reports the worst row (max
  absolute difference over the row's max). For an rms error or any other metric, return `1 + metric` from
  `forward` and ones from the reference: the reported error is then the metric itself. The expert and dense
  recipes do this in a separate accuracy bucket so the timing bucket stays clean.
- **fp4 nibble order.** In the packed NVFP4 expert weights the low nibble is the even k. The accuracy bucket of
  the e4m3 recipe settled it: 0.17% rms against an f32 reference with that order, 141% with the other.
- **Check that the baseline case reproduces serving** before reading a variant: same kernel name as in the
  serving profile, and a time within a few percent of it.
- **The SDK ships recipes for this model.** Its Muse Spark set has the decode megakernel step (a JAX case with
  synthetic weights and a routing bias) and cases that build sglang's ModelRunner. Round 6 pointed the
  megakernel recipe at our decode commit and it ran unchanged. Those recipes are the service's code and are not
  bundled here. A finished sweep's JSON holds the source of the recipe that ran.
- **An accuracy number from a deep model with random weights is void.** Sixty-two random layers amplify any
  rounding difference to order 1. Compare on a few layers and include a bucket that compares a path with
  itself.
- **A ModelRunner case with one rank** needs `TORCH_TPU_TOPOLOGY=1,1,1` in its rank environment (the tree cannot
  look up a topology for one rank), and a model on the stock expert kernel needs JAX not pinned to cpu on the
  compilers (the kernel asks JAX for the chip). Found in round 6. With both fixes the stage compiled further in
  round 7 and then failed: one rank holding a whole stage needs more kernel scratch memory than a chip has.
  A serving stage is compiled under settings this bench does not reproduce. Three rounds, three different
  set-up failures: the one-stage bench is dropped.
- **A sweep's traces are in the results bucket** (`sweeps/<id>/traces/<bucket>/.../*.xplane.pb`, one file
  with all 8 devices). The megakernel's named regions are in it only if the device's region-trace flag is
  set as well; `SGLANG_TPU_MK_TRACE_REGIONS=1` alone records nothing and costs nothing.
- **The megakernel recipe times one fixed input.** All 8 devices and all 5 calls agree to 0.004 ms. Serving
  averages over real inputs and routes; see DECODE.md for the gap.
- **Anvil's output check is the worst row** (largest element difference of a row over that row's largest
  element). One row whose expert choice flips is enough for a value near 2. Compare it with the same check
  on a change that is already served.

## 4. Hazards on the shared fleet

- **A kernel that hangs takes a runner with it.** Key block 1024 compiled, then hung a runner twice (about 7
  minutes each) before Anvil stopped retrying. The fleet showed 3 runners instead of 4 afterwards; whether that
  was the cause is not known. For any new kernel shape submit `--compile-only` first, and give timed sweeps a
  `--bucket-timeout`.
- **Do not submit a round twice.** Every run of `vm_submit.sh` creates new sweeps. Round 3 was run again half an
  hour after a run that had already submitted, and both ran in full. A dropped or slow SSH connection does not
  mean the submit failed: run `vm_status.sh` before submitting again.
- **Quote device time, not wall time.** Wall time includes dispatch: in round 5 it was 1.3x to 10x the device
  time of the same case.
- `anvil sweep check` exists (it compiles and runs the smallest shape of a recipe). We did not use it.
- **Look at the round's logs and the results bucket before saying a round has not run**, every time the
  question comes up, not once. From round 8 on the round script keeps the sweep ids it submitted on the VM
  and refuses a second run.

## 5. Reading a result

Objects in the bucket, per sweep id:

| object | holds |
|---|---|
| `sweeps/<id>.json` | state, counts of done / failed / unsupported buckets, the environment, resolved versions |
| `sweeps/<id>.jsonl` | one row per compile bucket: the compiled units with their summary occupancy, and per run case the device time, top ops and correctness |
| `sweeps/<id>/llo/<bucket>/llo.zip` | the schedule dumps of that bucket |

Reading a schedule dump, the way that worked:

1. **Schedule length.** In the zip, take the file for your kernel whose name ends in `final_bundles.txt`. It has
   one line per cycle. Count the lines of the loop you care about. The `bundles` number in the result row is from
   an earlier compiler stage and was 6% higher in our probe. `read_round.py --schedule` counts the whole file:
   right for a probe that is one unrolled loop. For a full kernel the hot tile is only a part of the program
   (less than half of the lines for the serving attention kernel), so cut the dump at the tile's first and last
   cycle.
2. **Normalize and compare inside one sweep.** Use cycles per unit of work (per chunk). Check once that the
   as-served variant of a probe matches the real kernel; ours was 2% longer.
3. **Capacity.** The utilization report in the same zip states how many of each unit one cycle can hold, and the
   register names in the dump show how many vector registers exist. Read both from the dump of the chip and
   toolchain you run on. Do not carry them over from memory, another chip or a README.
4. **What binds.** Look for a unit that fires at a fixed cadence with no gaps through the hot loop. The summary
   occupancy in the result row averages over the whole compiled program and counts slots, so a unit that is the
   limit can read 30% to 50% there.
5. **Where values wait.** Compare spill stores and fills between variants. A jump means values that used to flow
   from unit to unit now rest in memory, and the variant will be slower whatever the unit counts say.

## 6. The rounds

Times are UTC on 2026-12-03 unless noted. Results are in [detours.md](detours.md) under the item named.

| round | sweep | question | answer |
|---|---|---|---|
| 1 | `sweeps/20261203-040412-ce35` | does the recipe reproduce the serving attention kernel? | yes: 11.37 / 56.91 / 187.79 ms at 30K / 172K / 580K (A) |
| 1 | `sweeps/20261203-040421-106e` | experts: serving against bf16 weights and W4A8 block 256 | X7, X8 |
| 2 | `sweeps/20261203-085535-51e3` | attention baseline again | 11.38 / 56.90 / 187.76 ms |
| 2 | `...085537-8504`, `...085539-6eda`, `...085541-9b10`, `...085542-70a1` | key block 512, 1024, 1280; 3 prefetch buffers | slower, hung, slower, does not compile (A1) |
| 2 | `sweeps/20261203-085544-6166` | experts with fp4 requantized to e4m3 | slower and less accurate (X9, X10) |
| 3 | `sweeps/20261203-100336-687b` (repeat `...103708-b62e`) | can QK pop from both matmul units? compile-only | yes; no gain alone (A8) |
| 3 | `sweeps/20261203-100338-87a5` (repeat `...103710-5d39`) | dense with fp8 activations, JAX | 1.81x and 1.71x (D2) |
| 4 | `sweeps/20261203-204747-bc61` | reorder the attention tile, 22 variants, compile-only | every variant longer (A7) |
| 5 | `sweeps/20261204-013421-fb8e` (2026-12-04 01:34) | dense W8A8 on the torch_tpu path | 1.59x to 1.84x (D2) |
| 6 | `sweeps/20261204-101423-0e8d` (2026-12-04 10:14) | experts W4A8 block 256 at skew 0.5, 0.7, 1.0 | 0.9% to 3.2% faster (X8) |
| 6 | `sweeps/20261204-101425-4b35` | decode megakernel v2 step, 2 to 16 requests of 4 rows; q4 plan on 24 and 48 rows | 5.2 to 19.8 ms; q4 plan 4% to 7% faster (K) |
| 6 | `sweeps/20261204-101435-7b04` | outputs of the q4 plan against the served plan, 62 layers | void: random layers amplify rounding (K) |
| 6 | `sweeps/20261204-101437-1802`, `...101446-6757` | one PP8 stage on sglang's ModelRunner, with and without dense W8A8 | failed at compile and at set-up (section 3) |
| 7 | `sweeps/20261206-103947-2bad`, `...103949-c7d3` (2026-12-06 10:39; again `...111221-7394`, `...111223-be7c`) | the one-stage bench with the two fixes | failed at compile: the one-rank program does not fit a chip's kernel scratch memory. Dropped (D) |
| 7 | `sweeps/20261206-103955-51fd` (again `...111230-f7d8`) | megakernel v2 at 12 and 16 requests, 131K, repeat of round 6 | 14.95 / 14.96 ms and 16.87 / 16.83 ms: within 0.3% of round 6 |
| 7 | `sweeps/20261206-103958-8387` (again `...111232-3b65`) | the same with `SGLANG_TPU_MUSE_MK_ATTN_HOIST_MAX_ROWS=64` | 14.98 / 15.05 ms and 16.78 / 16.90 ms: no effect (K) |
| 7 | `sweeps/20261206-103951-c8b4` (again `...111225-88f1`) | the megakernel's named regions in the profile | not recorded: the sweep did not set the device's region-trace flag |
| 7 | `sweeps/20261206-103953-ecc9` (again `...111228-4b5e`) | outputs of the q4 plan against the served plan on 6 layers; the served plan against itself | self check 0; q4 plan 1.83 at 24 rows and 2.15 at 48 rows on the hidden output (K) |
| 8 | `sweeps/20261207-021015-757f`, `...021027-c5e5` (2026-12-07 02:10 UTC) | `--env MUSE_ROUTE_AMP=0` and `0.016` on the decode megakernel | invalidated: identical 7-digit runner checksum (`1.341028e+02` / `8.053647e+01`) as `0.032`; `--env` did not change runner weights |
| 8 | `sweeps/20261207-021029-6640` (2026-12-07 02:10 UTC) | 6 layers, q4 plan off at 16 and 32 rows against served plan 0 | `out0` 2.10 (16 rows) and 1.76 (32 rows), same order as 24/48 rows in round 7 (K) |

The repeats of round 3 were an accident (section 4); they agree with the first run to 0.4%. Round 7 ran twice
for another reason: the agent had looked for the round's log one second before it appeared, said the round had
not run, and the owner submitted it again. Its repeats agree to 0.1% to 0.7%.

## 7. Bundled files

| file | what |
|---|---|
| [muse_prefill_rpa_anvil.py](../anvil/muse_prefill_rpa_anvil.py) | global attention of one PP8 stage as served; context is a run parameter |
| [muse_prefill_gmm_anvil.py](../anvil/muse_prefill_gmm_anvil.py) | expert `gmm_v2`: serving W4A16, bf16 weights, W4A8 block 256 |
| [muse_prefill_gmm_e4m3_anvil.py](../anvil/muse_prefill_gmm_e4m3_anvil.py) | expert `gmm_v2` with fp4 requantized to e4m3; needs `patches/gmm_fp4_requant.patch` |
| [muse_prefill_dense_anvil.py](../anvil/muse_prefill_dense_anvil.py) | dense projections in JAX: bf16, mixed, fp8 |
| [muse_dense_w8a8_torch_anvil.py](../anvil/muse_dense_w8a8_torch_anvil.py) | dense projections on torch_tpu: bf16 `F.linear` against the tree's W8A8 path |
| [exp2_bf16_check.py](../anvil/exp2_bf16_check.py) | offline accuracy check of the bf16 exp2 polynomial (numpy only) |
| [run_on_vm.sh](../anvil/run_on_vm.sh), [vm_submit.sh](../anvil/vm_submit.sh), [vm_status.sh](../anvil/vm_status.sh) | send a round to the VM, submit, look at the fleet |
| [read_round.py](../anvil/read_round.py) | read a round from the results bucket |

Not bundled: the two compile-only probe recipes of rounds 3 and 4 and the script that counts pops and exps per
unit in a dump. They encode chip-level details that do not belong in this repository; the owner has them.
