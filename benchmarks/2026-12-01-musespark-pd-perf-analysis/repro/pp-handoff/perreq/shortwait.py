"""shortwait.py <lanes>:<export.jsonl> ... [--short 16384]: time to first token of short and long requests (by uncached
prompt tokens) in the timed phase, and the share of all lane time that short requests spend waiting above their
median: the most a fix of their queueing can return."""
import json, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
th = int(sys.argv[sys.argv.index("--short") + 1]) if "--short" in sys.argv else 16384
def pct(v, q):
    v = sorted(v); i = (len(v) - 1) * q / 100.0; lo = int(i); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)
print("| Run | Kind | Requests | TTFT median | mean | p90 | p99 | Share of lane time in TTFT | Of which above the kind's median |")
print("|---|---|---|---|---|---|---|---|---|")
for a in args:
    L, p = a.split(":"); L = int(L); rows = []
    for line in open(p):
        try: r = json.loads(line)
        except ValueError: continue
        m, d = r["metadata"], r["metrics"]
        if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled") or "time_to_first_token" not in d: continue
        un = d["usage_prompt_tokens"]["value"] - d.get("usage_prompt_cache_read_tokens", {}).get("value", 0)
        rows.append((m["request_start_ns"], m["request_end_ns"], un, d["time_to_first_token"]["value"] / 1e3))
    dur = (max(r[1] for r in rows) - min(r[0] for r in rows)) / 1e9; lane = L * dur
    for kind, sel in (("short", [r for r in rows if r[2] <= th]), ("long", [r for r in rows if r[2] > th])):
        t = [r[3] for r in sel]; med = pct(t, 50)
        print(f"| {p.split('/')[-1][:-6]} | {kind} | {len(t)} | {med:.1f} s | {sum(t)/len(t):.1f} s | {pct(t,90):.1f} s | {pct(t,99):.1f} s | "
              f"{sum(t)/lane*100:.1f}% | {sum(max(0, x - med) for x in t)/lane*100:.1f}% |")
