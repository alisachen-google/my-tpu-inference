"""pdsim.py <name> [cp=16] [cd=20]: a two-engine model of the KV caches of a 1P:1D run, replaying the request stream
of perreq/<name>.jsonl (warm-up included), to compare eviction policies before building one. Whole conversations;
cp and cd are the engines' pools (chips plus host) in M conversation tokens. cp=16, cd=20 reproduce the four flows
measured in ov64f16b (recomputed because gone 3.83M, recovered by recall 22.4M, pushed 27.0M new to the decode and
21.8M already there).
  Prefill: one LRU. A conversation it evicts is pushed to the decode.
  Decode:  one LRU. A conversation is stamped when the decode serves it and when a push lands (as today: a landing
           is new, and a push that finds the path matches it, which refreshes it).
  Request: reuse from the prefill; else recall from the decode; else recompute ("gone") if it was served before.
Policies for the decode's eviction: lru (today) | own<=H (while the conversations the prefill also holds, i.e. not
pushed since the decode last served them, take more than H tokens, evict the oldest of those; else the oldest of
all). Per policy: tokens recomputed because gone, recalled, pushed, and the whole contexts the prefill has to send
because the decode no longer held a conversation it serves again. A model: compare policies, not levels."""
import json, sys, os, collections
P = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]
CP = float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 else 16e6
CD = float(sys.argv[3]) * 1e6 if len(sys.argv) > 3 else 20e6
recs = []
for line in open(os.path.join(P, name + ".jsonl")):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    p = (mx.get("usage_prompt_tokens") or mx.get("input_sequence_length") or {}).get("value")
    if p: recs.append((md["request_start_ns"], md["conversation_id"], int(p), md.get("benchmark_phase") == "profiling"))
recs.sort()
timed_n = sum(1 for r in recs if r[3])

def run(cp, cd, own_budget=None):
    pf = collections.OrderedDict(); pft = 0
    de = collections.OrderedDict(); det = 0; own = 0     # conversation -> [size, sole]
    seen = {}; out = collections.Counter()
    def de_drop(conv):
        nonlocal det, own
        size, sole = de.pop(conv); det -= size
        if not sole: own -= size
    def de_put(conv, size, sole):
        nonlocal det, own
        if conv in de: de_drop(conv)
        de[conv] = [size, sole]; det += size
        if not sole: own += size
        while det > cd and len(de) > 1:
            victim = None
            if own_budget is not None and own > own_budget:
                victim = next((c for c, v in de.items() if not v[1] and c != conv), None)
            if victim is None: victim = next(c for c in de if c != conv)
            de_drop(victim)
    for _, conv, p, timed in recs:
        in_de = conv in de
        if conv in pf: pft -= pf.pop(conv)
        elif conv in seen and timed: out["recalled" if in_de else "gone"] += min(p, de[conv][0] if in_de else seen[conv])
        if timed and conv in seen and not in_de: out["whole"] += min(p, seen[conv]); out["whole_n"] += 1
        pf[conv] = p; pft += p; seen[conv] = p
        de_put(conv, p, False)
        while pft > cp and len(pf) > 1:
            victim, size = pf.popitem(last=False); pft -= size
            if timed: out["pushed_held" if victim in de else "pushed_new"] += size
            de_put(victim, size, True)
    return out

M = lambda v: f"{v/1e6:.2f}"
base = run(CP, CD)
print(f"{name}: prefill pool {CP/1e6:.1f}M, decode pool {CD/1e6:.1f}M conversation tokens; {timed_n} timed requests")
print("| Decode pool | Decode eviction | Recomputed, gone (M) | vs today | Recalled (M) | Pushed new / already there (M) | Whole contexts sent to the decode (M, requests) |")
print("|---|---|---|---|---|---|---|")
for grow, glabel in ((1.0, "today's"), (80 / 66, "+21% (80 GB per rank)"), (88 / 66, "+33% (88 GB per rank)")):
    for budget, blabel in ((None, "LRU (today)"), (14e6, "own copies 14M at most"), (12e6, "own copies 12M at most"), (10e6, "own copies 10M at most"), (8e6, "own copies 8M at most")):
        o = run(CP, CD + (grow - 1) * 13.23e6 * CD / 19.84e6, budget)
        print(f"| {glabel} | {blabel} | {M(o['gone'])} | {100*(o['gone']/base['gone']-1):+.0f}% | {M(o['recalled'])} | {M(o['pushed_new'])} / {M(o['pushed_held'])} | {M(o['whole'])}, {o['whole_n']} |")
