"""window.py <chips>:<export.jsonl> ... [--at 30,35,40,45,60]: cumulative timed-phase figures after the first N minutes
(requests that ended within N minutes of the timed phase's first request), so runs of different length compare."""
import json, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
at = [30, 35, 40, 45, 60]
if "--at" in sys.argv: at = [float(x) for x in sys.argv[sys.argv.index("--at") + 1].split(",")]; args = [a for a in args if ":" in a]
print("| Run | Chips | " + " | ".join(f"{int(n)} min: tok/s per chip (requests per chip-second, tokens per request)" for n in at) + " |")
print("|---|---|" + "---|" * len(at))
for arg in args:
    chips, p = arg.split(":"); chips = int(chips)
    rows = []
    for line in open(p):
        r = json.loads(line); m, d = r["metadata"], r["metrics"]
        if m.get("was_cancelled") or "input_sequence_length" not in d or m.get("benchmark_phase") != "profiling": continue
        rows.append((m["request_start_ns"], m["request_end_ns"], d["input_sequence_length"]["value"] + d.get("output_sequence_length", {}).get("value", 0)))
    if not rows: print(f"| {p} | {chips} | no timed rows |"); continue
    t0 = min(r[0] for r in rows); full = (max(r[1] for r in rows) - t0) / 6e10
    cells = []
    for n in at:
        if n > full + 1.5: cells.append("n/a"); continue
        w = [r for r in rows if r[1] <= t0 + n * 6e10]; dur = min(n, full) * 60
        tok = sum(r[2] for r in w)
        cells.append(f"{tok/dur/chips:,.0f} ({len(w)/dur/chips:.3f}, {tok/max(len(w),1)/1e3:.1f}K)")
    print(f"| {p.split('/')[-1][:-6]} | {chips} | " + " | ".join(cells) + " |")
