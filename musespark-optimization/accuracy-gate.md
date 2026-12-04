# Accuracy gate for a change that alters numerics

Written 2026-12-03. Facts about the tooling were read on the fork `alisachen-google/sglang-torchtpu`, branch
`musespark-pd-prefill-wb` at `c4bc2118e1`. Nothing here has been run by us yet (last section).

## Why the serving benchmark cannot see a numerics regression

- **Acceptance is simulated.** Throughput runs pin the draft acceptance to the golden length
  (`SGLANG_SIMULATE_ACC_LEN`, 3.06 for the 4-token verify) and "commit drafts regardless of the target's logits"
  (`benchmark/tpu/recipe/configs/muse_spark/README.md`, section "Evals"). A worse prefill cannot lower it.
- **Responses are discarded.** The tree's own driver (`run_agentx.sh`) sets
  `AIPERF_DATASET_WEKA_LIVE_ASSISTANT_RESPONSES=0`: the client builds every later prompt from the recorded
  assistant turns, so what the model answers changes nothing downstream. I did not check that the replay command
  of our cdk recipe sets it too.

So tok/s per chip and interactivity stay the same whatever the change does to the model's output. Accuracy needs
its own run.

## What the tree has

| piece | what it is |
|---|---|
| `benchmark/tpu/recipe/configs/muse_spark/accuracy.py` | the backbone alone: the TP8 `server.py` config, no speculative decoding, no prefix cache |
| `.../muse_spark/server_pp8.py` | one-host PP8 serving (pp 8, tp 1), the layout of our prefill pod |
| `.../muse_spark/agentx.py --conc N --eval` | the aggregated serving config with real verification instead of simulated acceptance |
| `benchmark/tpu/run_eval.sh` | runs `sglang.test.run_eval` against a live server: `EVAL_NAME=gsm8k`, `mmlu` and others; `NUM_EXAMPLES` for a subset |
| `benchmark/tpu/run_lm_eval.sh` | runs lm-eval from a YAML under `test/lm_eval_configs/` and checks its baselines |
| `test/lm_eval_configs/Muse-Spark-TPU-MMLU-Pro.yaml` | MMLU-Pro, zero-shot, 50 examples per subject, report-only |

The same README says the submission's GSM8K check ran through InferenceX's lm-eval wrapper, which is private, and
that the tree has no Muse Spark GSM8K config. The megakernel README uses GSM8K as its gate for every dtype change
("Each target still needs numerics + GSM8K A/B").

## The gate, in three levels

| level | what runs | what it shows | cost |
|---|---|---|---|
| 0 | the op alone on Anvil, against the served op | error per op (for the dense switch: 3.8% rms per projection, random weights) | minutes; done for the dense switch |
| 1 | one 4-chip host, PP8 server without speculative decoding or prefix cache, switch off and on | task score with the switch on every forward, prompt and generation | two server starts, one eval each |
| 2 | the P/D pair as served, with real verification (no `SGLANG_SIMULATE_ACC_*`), switch on the prefill only | task score of the pairing, and the measured acceptance length | two P/D starts |

Level 0 is not accuracy: it only says the change is in the same class as rounding activations to 8 bits.

Level 1, per arm:

```bash
# server: server_pp8.py with accuracy.py's overrides (disable_radix_cache), and for the "on" arm
#   SGLANG_TPU_MUSE_DENSE_W8A8=all
MODEL=meta-models/Muse-Spark-Open-816B-A42B-NVFP4 EVAL_NAME=gsm8k NUM_THREADS=8 benchmark/tpu/run_eval.sh
```

- Full GSM8K is 1,319 questions. One run's standard error is 0.6 to 0.9 points at 90% to 95% accuracy, so compare
  the two arms question by question (how many flip each way), not only the two scores.
- Pass: the "on" score is not more than 1.0 point under "off", and the flips are not one-sided.
- `run_eval` defaults to temperature 0 and 2,048 output tokens. Keep both arms identical.

Level 2 adds what level 1 cannot show: the prefill writes the KV with the changed numerics and the decode reads it
with its own. Read two things: the task score, and `accept len` in the decode's `Decode batch` lines against the
"off" arm. Pass: acceptance length within 2%.

## Why the dense switch is a moderate risk, not a known-safe one

- The megakernel README lists fp8 x fp8 dense matmuls as its target; its SP prefill already runs them, its decode
  and TP prefill have not adopted them. By my reading that puts the prefill of the aggregated reference in this
  numerics class; I did not check it in that program's code, nor whether its GSM8K check covered it.
- The patch reuses the tree's own weight quantizer (`quantize_k_major`, one scale per output column) and its W8A8
  product (`apply_tpu_fp8_linear`, one scale per activation row).
- The 3.8% is for random Gaussian weights. Real weights can have heavier tails, which per-column scales handle
  worse.

## Not verified

- None of the three levels has been run for Muse Spark by us.
- `run_eval.sh` with `EVAL_NAME=gsm8k` against Muse Spark: `benchmark/tpu/README.md` notes that GSM8K crashed a
  torch_tpu server of another model on a serve-time recompile (request shapes outside the compiled buckets). If
  it does here, use the lm-eval MMLU-Pro config or compile the missing buckets.
- The dense switch on a TP8 server and on decode-sized batches of a PP8 server (1 to 64 rows): the patch has only
  been timed at 4,096 rows.
- A cdk recipe that starts one of these servers and runs the eval does not exist in this repo yet.
