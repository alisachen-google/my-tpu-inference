"""stalls.py <export.jsonl> ... [--gap 10]: gaps in the timed phase with no request completing for at least --gap
seconds: count, total seconds, share of the timed phase, the longest ones (minute of the phase, seconds)."""
import json, sys
gap = 10.0
args = sys.argv[1:]
if "--gap" in args: gap = float(args[args.index("--gap") + 1]); args = [a for a in args if a.endswith(".jsonl")]
print("| Run | Timed min | Completion gaps of %g s or more | Their total | Share of the phase | Longest (minute: seconds) | Median gap between completions |" % gap)
print("|---|---|---|---|---|---|---|")
for p in args:
    ends = []; starts = []
    for line in open(p):
        r = json.loads(line); m = r["metadata"]
        if m.get("benchmark_phase") != "profiling" or m.get("was_cancelled"): continue
        ends.append(m["request_end_ns"] / 1e9); starts.append(m["request_start_ns"] / 1e9)
    if not ends: print(f"| {p} | no timed rows |"); continue
    ends.sort(); t0 = min(starts); dur = ends[-1] - t0
    d = [(b - a, a) for a, b in zip(ends, ends[1:])]
    big = sorted([x for x in d if x[0] >= gap], reverse=True)
    med = sorted(x[0] for x in d)[len(d) // 2]
    longest = ", ".join(f"{(a - t0) / 60:.0f}: {g:.0f}" for g, a in big[:6])
    print(f"| {p.split('/')[-1][:-6]} | {dur/60:.0f} | {len(big)} | {sum(x[0] for x in big):.0f} s | {sum(x[0] for x in big)/dur*100:.1f}% | {longest} | {med:.2f} s |")
