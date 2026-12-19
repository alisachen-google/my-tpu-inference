import json, sys, collections, math
f = sys.argv[1]
rows = []
for line in open(f):
    r = json.loads(line); md, mx = r["metadata"], r.get("metrics", {})
    v = lambda k: (mx.get(k) or {}).get("value")
    inp = v("usage_prompt_tokens") or v("input_sequence_length")
    if inp is None or v("time_to_first_token") is None: continue
    rows.append(dict(s=md["request_start_ns"] / 1e9, ph=md.get("benchmark_phase"), key=md.get("x_correlation_id"), depth=md.get("agent_depth") or 0, turn=md.get("turn_index") or 0, inp=inp))
rows.sort(key=lambda r: r["s"])
def simulate(cap, score):
    """score(idle_seconds, size, turns_seen) -> larger is evicted first"""
    size = {}; last = {}; turns = collections.Counter(); used = 0; miss = 0; nmiss = 0; big = 0; seen = set()
    for r in rows:
        k = r["key"]; have = size.pop(k, None)
        if have is not None: used -= have
        if r["ph"] == "profiling" and have is None and k in seen:
            miss += r["inp"]; nmiss += 1; big += r["inp"] >= 200000
        seen.add(k); last[k] = r["s"]; turns[k] += 1
        size[k] = r["inp"]; used += r["inp"]
        while used > cap and len(size) > 1:
            victim = max((x for x in size if x != k), key=lambda x: score(r["s"] - last[x], size[x], turns[x]))
            used -= size.pop(victim)
    return nmiss, miss, big
pol = {
    "LRU": lambda idle, sz, n: idle,
    "idle / size^0.5": lambda idle, sz, n: idle / math.sqrt(sz),
    "idle / size": lambda idle, sz, n: idle / sz,
    "idle / turns seen": lambda idle, sz, n: idle / n,
    "idle / turns^0.5": lambda idle, sz, n: idle / math.sqrt(n),
    "idle, single-turn first": lambda idle, sz, n: idle * (4 if n == 1 else 1),
}
print("| Cache size (M tokens) | " + " | ".join(pol) + " |"); print("|---|" + "---|" * len(pol))
for c in (16, 18.5, 20, 22, 25):
    print(f"| {c:g} | " + " | ".join("%d / %.2f (%d)" % ((lambda t: (t[0], t[1] / 1e6, t[2]))(simulate(c * 1e6, s))) for s in pol.values()) + " |")
