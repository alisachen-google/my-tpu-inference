"""cyc.py <profile_export.jsonl> [label]: where a session's cycle goes, by prompt size (timed phase only).

Per request: gap = time from the previous request's end in the same session to this request's start (client side:
replay gap, tool time); ttft; gen = latency - ttft. The size classes are of the request's own prompt length.
"""
import collections, json, sys
import statistics as st

recs = []
for line in open(sys.argv[1]):
    r = json.loads(line)
    m, d = r["metadata"], r["metrics"]
    if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled"):
        continue
    if "request_latency" not in d or "input_sequence_length" not in d:
        continue
    recs.append(dict(
        s=m["x_correlation_id"], conv=m["conversation_id"], turn=m["turn_index"],
        t0=m["request_start_ns"] / 1e9, t1=m["request_end_ns"] / 1e9,
        inp=d["input_sequence_length"]["value"], out=d.get("output_sequence_length", {}).get("value", 0),
        ttft=d.get("time_to_first_token", {}).get("value", 0) / 1e3, lat=d["request_latency"]["value"] / 1e3,
        cached=d.get("usage_prompt_cache_read_tokens", {}).get("value", 0),
    ))
recs.sort(key=lambda r: r["t0"])
T0, T1 = recs[0]["t0"], max(r["t1"] for r in recs)
last = {}
for r in recs:
    p = last.get(r["s"])
    r["gap"] = (r["t0"] - p["t1"]) if p else None
    last[r["s"]] = r
EDGES = [(0, 50e3), (50e3, 100e3), (100e3, 200e3), (200e3, 400e3), (400e3, 1e9)]
N = len(recs); TOK = sum(r["inp"] + r["out"] for r in recs)
print(f"{sys.argv[2] if len(sys.argv) > 2 else sys.argv[1]}: {N} requests in {T1 - T0:.0f} s, {N / (T1 - T0):.3f} req/s, "
      f"{TOK / N / 1e3:.1f}K tokens per request, sessions {len(set(r['s'] for r in recs))}, conversations {len(set(r['conv'] for r in recs))}")
print("| Prompt size | Requests | Share of requests | Share of tokens | Mean prompt | Cached | Gap (client) | TTFT mean / p50 / p90 | Generation | Output tokens | Cycle | TTFT share of cycle |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for lo, hi in EDGES:
    g = [r for r in recs if lo <= r["inp"] < hi]
    if not g:
        continue
    gaps = [r["gap"] for r in g if r["gap"] is not None]
    tt = sorted(r["ttft"] for r in g); gen = [r["lat"] - r["ttft"] for r in g]
    gap = st.mean(gaps) if gaps else float("nan"); cyc = gap + st.mean(tt) + st.mean(gen)
    lab = f"{lo / 1e3:.0f}K to {hi / 1e3:.0f}K" if hi < 1e9 else f"over {lo / 1e3:.0f}K"
    print(f"| {lab} | {len(g)} | {len(g) / N * 100:.1f}% | {sum(r['inp'] + r['out'] for r in g) / TOK * 100:.1f}% | {st.mean(r['inp'] for r in g) / 1e3:.0f}K | "
          f"{sum(r['cached'] for r in g) / max(1, sum(r['inp'] for r in g)) * 100:.0f}% | {gap:.1f} s | {st.mean(tt):.1f} / {tt[len(tt) // 2]:.1f} / {tt[int(len(tt) * .9)]:.1f} s | "
          f"{st.mean(gen):.1f} s | {st.mean(r['out'] for r in g):.0f} | {cyc:.1f} s | {st.mean(tt) / cyc * 100:.0f}% |")
# what the mix would be if every class had the TTFT of the fastest class (same gaps and generation times)
best = min(st.mean(r["ttft"] for r in recs if lo <= r["inp"] < hi) for lo, hi in EDGES if any(lo <= r["inp"] < hi for r in recs))
print(f"lowest class-mean TTFT: {best:.1f} s")
