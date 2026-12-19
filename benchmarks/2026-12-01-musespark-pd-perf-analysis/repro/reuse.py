"""reuse.py <export.jsonl> [capacities in M tokens, comma list]: how much prefix cache the replay needs, and what
an eviction order is worth. Every request touches its conversation's prefix (x_correlation_id; size: the prompt).
A cache of a given token capacity is replayed over the requests in the order they were sent, under three orders
of eviction: least recently used conversation; least recently used ROOT (a request of a sub-agent or of its
parent refreshes every conversation under the same root_correlation_id); and least recently used with the
conversations that never return dropped at once (an oracle). Counted in the timed phase: the requests whose
conversation was served before and is gone, and the prompt tokens they recompute. Also the live set (prefixes
that will be used again) over the phase, and how long a parent waits between its own turns."""
import json, sys, collections
f = sys.argv[1]; caps = [float(x) for x in (sys.argv[2] if len(sys.argv) > 2 else "10,12,14,16,18.5,20,22,25,31").split(",")]
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    v = lambda k: (mx.get(k) or {}).get("value")
    inp = v("usage_prompt_tokens") or v("input_sequence_length"); ttft = v("time_to_first_token")
    if inp is None or ttft is None: continue
    rows.append(dict(s=md["request_start_ns"] / 1e9, e=md["request_end_ns"] / 1e9, ph=md.get("benchmark_phase"), key=md.get("x_correlation_id") or md.get("conversation_id"),
                     root=md.get("root_correlation_id") or md.get("x_correlation_id"), depth=md.get("agent_depth") or 0, inp=inp, c=v("usage_prompt_cache_read_tokens") or 0))
rows.sort(key=lambda r: r["s"])
last_use = {}; last_root = {}
for i, r in enumerate(rows): last_use[r["key"]] = i; last_root[r["root"]] = i
t0 = min(r["s"] for r in rows if r["ph"] == "profiling")
def simulate(cap, order):
    size = {}; stamp = {}; root_of = {}; root_stamp = {}; used = 0; miss = 0; nmiss = 0; seen = set(); big = 0
    for i, r in enumerate(rows):
        k = r["key"]; have = size.pop(k, None)
        if have is not None: used -= have
        if r["ph"] == "profiling" and have is None and k in seen:
            miss += r["inp"]; nmiss += 1; big += r["inp"] >= 200000
        seen.add(k); root_of[k] = r["root"]; root_stamp[r["root"]] = i; stamp[k] = i
        if not (order == "oracle" and last_use[k] == i):
            size[k] = r["inp"]; used += r["inp"]
        while used > cap and size:
            if order == "root": victim = min(size, key=lambda x: (root_stamp[root_of[x]], stamp[x]))
            else: victim = min(size, key=lambda x: stamp[x])
            if victim == k and len(size) > 1: victim = min((x for x in size if x != k), key=lambda x: stamp[x])
            used -= size.pop(victim)
    return nmiss, miss, big
print("| Cache size (M tokens) | Least recently used conversation: requests / M tokens recomputed (prompts of 200K or more) | Least recently used root | Dead conversations dropped at once (oracle) |")
print("|---|---|---|---|")
for c in caps:
    out = [simulate(c * 1e6, o) for o in ("lru", "root", "oracle")]
    print(f"| {c:g} | " + " | ".join(f"{n} / {m/1e6:.2f} ({b})" for n, m, b in out) + " |")
live = {}; samples = []
for i, r in enumerate(rows):
    k = r["key"]
    if last_use[k] == i: live.pop(k, None)
    else: live[k] = r["inp"]
    if r["ph"] == "profiling": samples.append((sum(live.values()), len(live)))
s = sorted(x[0] for x in samples)
print(f"live set in the timed phase (prefixes used again): median {s[len(s)//2]/1e6:.1f}M, p90 {s[int(.9*len(s))]/1e6:.1f}M, max {s[-1]/1e6:.1f}M tokens; live conversations: median {sorted(x[1] for x in samples)[len(samples)//2]}")
# gaps between a conversation's own turns (end of one to start of the next), parents (depth 0 with children) against the rest
prev = {}; has_child = {r["root"] for r in rows if r["depth"] > 0}; gp = []; gc = []; go = []
for r in rows:
    k = r["key"]
    if k in prev and r["ph"] == "profiling":
        g = r["s"] - prev[k]
        (gc if r["depth"] > 0 else gp if r["root"] in has_child else go).append((g, r["inp"]))
    prev[k] = r["e"]
def q(a, p): b = sorted(x[0] for x in a); return b[min(len(b) - 1, int(p * len(b)))] if b else float("nan")
for name, a in (("parents with sub-agents", gp), ("conversations without sub-agents", go), ("sub-agents", gc)):
    print(f"gap between own turns, {name}: {len(a)} turns, p50 {q(a,.5):.0f} s, p90 {q(a,.9):.0f} s, p99 {q(a,.99):.0f} s; over 120 s: {sum(1 for g, _ in a if g > 120)} turns, {sum(i for g, i in a if g > 120)/1e6:.1f}M prompt tokens")
