"""AgentX throughput in a fixed replay window, with no drain in its duration.

Usage: python3 perreq/steady_window.py ACTIVE_CHIPS RUN [RUN ...]
Attribute completed requests and their total tokens to their completion times.
Measure latency and interactivity on requests *started* in each window and use
their full responses, even if completed after it. This avoids selecting faster
finishes near a boundary. These are diagnostics separate from the full score.
"""
import json
from pathlib import Path
from statistics import fmean, quantiles
import sys


def samples(name):
    with Path("perreq", name + ".jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            m, d = row["metrics"], row["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue

            def val(k):
                return (m.get(k) or {}).get("value") or 0

            isl = val("input_sequence_length")
            osl = val("output_sequence_length")
            ttft = val("time_to_first_token")
            itl = val("inter_token_latency")
            rate = val("output_token_throughput_per_user") or (1000 / itl if itl > 0 else 0)
            if not osl or not ttft:
                continue
            yield (d["request_start_ns"], d["request_end_ns"], isl + osl,
                   isl, val("usage_prompt_cache_read_tokens"), ttft / 1000, rate)


def report(name, chips):
    rows = list(samples(name))
    zero = min(r[0] for r in rows)
    for a, b in [(0, 300), (300, 900)]:
        left, right = (zero + t * 10**9 for t in (a, b))
        opened = [r for r in rows if left <= r[0] < right]
        done = [r for r in rows if left <= r[1] < right]
        rates = [r[6] for r in opened if r[6] > 0]
        ttft = [r[5] for r in opened]
        hit = sum(r[4] for r in opened) / sum(r[3] for r in opened)
        print(name, a, b, len(opened), len(done),
              round(len(done) / (b - a), 4),
              round(sum(r[2] for r in done) / chips / (b - a), 2),
              round(100 * hit, 2), round(fmean(ttft), 3),
              round(quantiles(ttft, n=10, method="inclusive")[8], 3),
              len(rates), round(quantiles(rates, n=10, method="inclusive")[0], 2))


if __name__ == "__main__":
    print("run start_s end_s started finished rps total_tok_per_s_chip "
          "prompt_hit_pct avg_ttft_s p90_ttft_s valid_rates p90_interactivity")
    for run in sys.argv[2:]:
        report(run, int(sys.argv[1]))
