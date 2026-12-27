# Paired PP8 accuracy and performance runs

Run each client against its own isolated 1P:1D deployment with real sampling, temperature zero and the shipped draft. The client takes VLLM_URL and SERVED_MODEL_NAME from the local benchmark environment. The two models in a pair must have the same tokenizer, serving and cache settings. Compare trials on the same cluster at the same time. Only the change under review should differ within an adjacent pair.

1. Confirm the input data revision and file hashes. Warm the route with 16 requests. Exclude them from the metrics.
2. Submit 24 fixed long documents once and grow them by 100 pairs in each of five subsequent rounds. Ask the same six questions on each turn. Count strict answers from final content and separately track the historical scorer, which also uses the tail of reasoning. Count unanswered questions as missed. The v1 pilot used 500 generated tokens per prompt and exhausted that budget before any of its final answers. Version 2 uses 8,192 without changing prompts or reference values.
3. Submit the 1,319 held-out GSM8K examples with five training demonstrations and concurrency 40. The final numeric answer must follow the requested delimiter. Scores are strict format and answer matches. An incomplete stream invalidates the run.
4. Keep the two compressed client logs outside the repository in stall, named RUN.static.gz. Run the following command from the parent of stall.

```
python3 path/to/metrics.py BASE CANDIDATE
```

Compare total and output tokens per second per serving chip, completed requests per second, P90 interactivity and TTFT per phase. The denominator is eight chips. The repeat score covers 120 growing requests, 720 answer slots. For interactivity, use the tenth percentile of valid user token rates after the first emitted token. Report the rate coverage, truncation counts, paired correctness changes, exact content matches and the agreement count among pairs with all requested fields present. Blank answers must never count as evidence of output agreement. The accuracy interval resamples documents together with all their rounds. A wide interval or zero answered requests does not demonstrate accuracy equivalence.

Run mechanism checks on the service traces. For KV take-back require in-flight take-backs, for PP0 overlap count retries and overlapping launches, for early votes match release times, and for the write fence check draft acceptance and page errors. A trial without the intended event cannot measure its cost. Keep all request-level logs private.
