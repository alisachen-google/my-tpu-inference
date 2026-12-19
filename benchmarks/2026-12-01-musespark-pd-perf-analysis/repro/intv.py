"""intv.py <export.jsonl> [minutes]: interactivity (tokens/s per user) and time to first token over the timed phase,
optionally only the requests that ended within the first <minutes> of it. p90 is the value 90% of requests beat."""
import json, sys

def pct(v, q):
    v = sorted(v); i = (len(v) - 1) * q / 100.0; lo = int(i); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)
p = sys.argv[1]; cut = float(sys.argv[2]) * 60 if len(sys.argv) > 2 else None
rows = []
for line in open(p):
    try: r = json.loads(line)
    except ValueError: continue
    m, d = r["metadata"], r["metrics"]
    if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled"): continue
    rows.append((m["request_start_ns"], m["request_end_ns"], d))
t0 = min(r[0] for r in rows)
if cut: rows = [r for r in rows if (r[1] - t0) / 1e9 <= cut]
keys = set().union(*[set(r[2]) for r in rows[:200]])
k = "output_token_throughput_per_user" if "output_token_throughput_per_user" in keys else None
iv = [r[2][k]["value"] for r in rows if k in r[2]] if k else []
if not len(iv):
    iv = [1000.0 / r[2]["inter_token_latency"]["value"] for r in rows if "inter_token_latency" in r[2] and r[2]["inter_token_latency"]["value"] > 0]
tt = [r[2]["time_to_first_token"]["value"] / 1e3 for r in rows if "time_to_first_token" in r[2]]
print(f"{p.split('/')[-1]}: {len(rows)} requests, {len(iv)} with interactivity; interactivity p90/p50 {pct(iv,10):.1f}/{pct(iv,50):.1f}; "
      f"TTFT mean/p90 {sum(tt)/len(tt):.1f}/{pct(tt,90):.1f} s")
