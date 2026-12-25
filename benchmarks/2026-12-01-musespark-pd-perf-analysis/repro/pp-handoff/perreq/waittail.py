"""waittail.py <name>:<lanes>:<chips> ...: for each run's per-request export (perreq/<name>.jsonl, timed phase), the
numbers a schedule-policy comparison needs beside tok/s per chip: requests per chip-second, input tokens a request,
the first-token wait (median, mean, p90, p99, longest), the lanes held on average by requests that wait over 60 s,
and the same by prompt size class. A policy that prefers long prompts raises tok/s per chip by the size of the
requests it serves and parks the lanes whose next request is short; these columns show both."""
import json, statistics as st, sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
def val(d, k):
    v = d["metrics"].get(k)
    return v.get("value") if isinstance(v, dict) else v
def pct(x, p): x = sorted(x); return x[min(len(x) - 1, int(p * len(x)))]
CLASSES = ((0, 30e3, "under 30K"), (30e3, 100e3, "30K to 100K"), (100e3, 300e3, "100K to 300K"), (300e3, 1e12, "300K or more"))
runs = []
for a in sys.argv[1:]:
    n, L, ch = a.split(":"); L, ch = int(L), int(ch)
    rows = [json.loads(l) for l in open(f"{HERE}/{n}.jsonl") if l.strip().startswith("{")]
    ph = [d for d in rows if d["metadata"].get("benchmark_phase") in (None, "profiling")
          and isinstance(val(d, "time_to_first_token"), (int, float))]
    t0 = min(d["metadata"]["request_start_ns"] for d in ph); t1 = max(d["metadata"]["request_end_ns"] for d in ph)
    W = (t1 - t0) / 1e9
    recs = [(val(d, "time_to_first_token") / 1000, val(d, "input_sequence_length") or 0, val(d, "output_sequence_length") or 0) for d in ph]
    runs.append((n, L, ch, W, recs))
if os.environ.get("ROWS") == "1":
    # ROWS=1: one line per run instead of one column per run.
    print("| Run | Lanes | Chips | Requests per chip-second | Input a request | Tokens per chip-second | Wait median / mean / longest (s) | Lanes held by waits over 60 s |"); print("|---|---|---|---|---|---|---|---|")
    for n, L, ch, W, recs in runs:
        held = sum(x[0] for x in recs if x[0] > 60) / W
        print(f"| `{n}` | {L} | {ch} | {len(recs) / W / ch:.4f} | {st.mean(x[1] for x in recs) / 1000:.1f}K | {sum(x[1] + x[2] for x in recs) / W / ch:,.0f} | "
              f"{st.median(x[0] for x in recs):.1f} / {st.mean(x[0] for x in recs):.1f} / {max(x[0] for x in recs):.0f} | {held:.1f} ({100 * held / L:.0f}%) |")
    sys.exit(0)
def row(label, f): print(f"| {label} | " + " | ".join(f(r) for r in runs) + " |")
print("| Metric | " + " | ".join(f"`{r[0]}` ({r[1]} lanes, {r[2]} chips)" for r in runs) + " |"); print("|---|" + "---|" * len(runs))
row("Requests", lambda r: f"{len(r[4]):,}")
row("Requests per chip-second", lambda r: f"{len(r[4]) / r[3] / r[2]:.4f}")
row("Input tokens a request", lambda r: f"{st.mean(x[1] for x in r[4]) / 1000:.1f}K")
row("Tokens per chip-second from the export", lambda r: f"{sum(x[1] + x[2] for x in r[4]) / r[3] / r[2]:,.0f}")
row("First-token wait median / mean (s)", lambda r: f"{st.median(x[0] for x in r[4]):.1f} / {st.mean(x[0] for x in r[4]):.1f}")
row("First-token wait p90 / p99 / longest (s)", lambda r: f"{pct([x[0] for x in r[4]], .9):.0f} / {pct([x[0] for x in r[4]], .99):.0f} / {max(x[0] for x in r[4]):.0f}")
row("Requests waiting over 60 s", lambda r: f"{sum(1 for x in r[4] if x[0] > 60)} ({100 * sum(1 for x in r[4] if x[0] > 60) / len(r[4]):.1f}%)")
row("Lanes they hold on average", lambda r: f"{sum(x[0] for x in r[4] if x[0] > 60) / r[3]:.1f} of {r[1]} ({100 * sum(x[0] for x in r[4] if x[0] > 60) / r[3] / r[1]:.0f}%)")
for lo, hi, name in CLASSES:
    def f(r, lo=lo, hi=hi):
        x = [y for y in r[4] if lo <= y[1] < hi]
        if not x: return "none"
        return f"{len(x) / r[3]:.3f} per s; wait {st.mean(y[0] for y in x):.1f} / {pct([y[0] for y in x], .9):.0f} s"
    row(f"Prompts {name}: requests, wait mean / p90", f)
