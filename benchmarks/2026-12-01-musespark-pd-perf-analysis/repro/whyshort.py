#!/usr/bin/env python3
"""whyshort.py < profile_export.jsonl : why the mean prompt length of an AgentX run is what it is.

AgentX keeps `concurrency` session trees live. The initial trees start part-way through their recorded session (the
prefix is sent as context, so their requests are long from the first minute); when a tree ends, its lane recycles
to the next root trace of the dataset order, starting at turn 0 with a short prompt. This script splits the
profiled requests into those two kinds of play and reports each kind's requests, tokens and mean prompt length, then
the same by position of the root trace in the dataset order (source_outer_idx).
"""
import collections, json, sys
plays = {}
for line in sys.stdin:
    if not line.strip(): continue
    try: r = json.loads(line)
    except Exception: continue
    md = r.get("metadata", {})
    if md.get("benchmark_phase", "profiling") != "profiling" or r.get("error"): continue
    isl = (r.get("metrics", {}).get("input_sequence_length") or {}).get("value")
    if isl is None: continue
    root = md.get("root_correlation_id") or md.get("x_correlation_id")
    p = plays.setdefault(root, {"n": 0, "tok": 0, "t0": None, "t1": None, "first_root_turn": None, "idx": md.get("source_outer_idx"), "root_n": 0, "sub_n": 0})
    t = md.get("request_start_ns", 0) / 1e9
    p["n"] += 1; p["tok"] += isl
    p["t0"] = t if p["t0"] is None else min(p["t0"], t); p["t1"] = t if p["t1"] is None else max(p["t1"], t)
    if md.get("agent_depth", 0) == 0:
        p["root_n"] += 1
        ti = md.get("turn_index")
        if ti is not None and (p["first_root_turn"] is None or t <= p.get("first_root_t", 1e30)):
            p["first_root_turn"] = ti; p["first_root_t"] = t
        if md.get("source_outer_idx") is not None: p["idx"] = md.get("source_outer_idx")
    else:
        p["sub_n"] += 1
if not plays:
    print("no rows"); sys.exit(1)
T0 = min(p["t0"] for p in plays.values()); T1 = max(p["t1"] for p in plays.values())
N = sum(p["n"] for p in plays.values()); TOK = sum(p["tok"] for p in plays.values())
# An initial play is one already live when the phase opens: its first request comes in the first minutes and its
# first root turn is not turn 0 (a recycled play always opens at turn 0).
init = {k: p for k, p in plays.items() if not (p["first_root_turn"] == 0)}
rec = {k: p for k, p in plays.items() if p["first_root_turn"] == 0}
print(f"requests {N}, mean prompt {TOK / N:,.0f} tokens, {len(plays)} plays over {T1 - T0:.0f} s")
for name, g in (("initial plays (started mid-session)", init), ("recycled plays (started at turn 0)", rec)):
    n = sum(p["n"] for p in g.values()); tok = sum(p["tok"] for p in g.values())
    if not g: print(f"  {name}: none"); continue
    print(f"  {name}: {len(g)} plays, {n} requests ({100 * n / N:.0f}%), {100 * tok / TOK:.0f}% of the tokens, mean prompt {tok / max(n, 1):,.0f}, requests per play {n / len(g):.0f}")
# when do the initial plays end?
ends = sorted((p["t1"] - T0) / 60 for p in init.values())
if ends:
    q = lambda x: ends[min(len(ends) - 1, int(x * len(ends)))]
    print(f"  initial plays' last request, minutes into the phase: p25 {q(.25):.0f}, p50 {q(.5):.0f}, p75 {q(.75):.0f}; still sending in the last 5 minutes: {sum(1 for e in ends if e > (T1 - T0) / 60 - 5)}")
# by position in the dataset order
by = collections.defaultdict(lambda: [0, 0, 0])
edges = [0, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 100000]
for p in plays.values():
    i = p["idx"]
    if i is None: continue
    for lo, hi in zip(edges, edges[1:]):
        if lo <= i < hi:
            b = by[(lo, hi)]; b[0] += p["n"]; b[1] += p["tok"]; b[2] += 1; break
print("  by root trace position in the dataset order: " + "; ".join(f"{lo}-{hi - 1 if hi < 100000 else '...'}: {b[2]} plays, {b[0]} req, mean {b[1] / max(b[0], 1) / 1000:.0f}K" for (lo, hi), b in sorted(by.items())))
idx_init = sorted(p["idx"] for p in init.values() if p["idx"] is not None); idx_rec = sorted(p["idx"] for p in rec.values() if p["idx"] is not None)
print(f"  dataset positions of initial plays: {idx_init[:6]} ... {idx_init[-4:]} ({len(set(idx_init))} distinct); recycled: {idx_rec[:6]} ... {idx_rec[-4:]} ({len(set(idx_rec))} distinct)")
