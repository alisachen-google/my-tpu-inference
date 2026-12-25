"""pdsim2.py <name> [cp=16] [cd=20]: the two-engine cache model of pdsim.py with one more policy for the decode's
eviction, "window W": among the decode's least recently used conversations up to W tokens, evict one the prefill
still holds (served by the decode since it was last pushed) before one only the decode holds (pushed, not served
since); outside the window plain LRU. W=0 is today. Prints recomputes because gone, recalls, and the whole
contexts the prefill must send because the decode dropped a conversation it serves again. A model fitted at 64
lanes; out of sample its levels are off by 35% to 73%: compare rows, do not quote levels."""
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

def run(cp, cd, window=0.0):
    pf = collections.OrderedDict(); pft = 0
    de = collections.OrderedDict(); det = 0       # conversation -> [size, sole]
    seen = {}; out = collections.Counter()
    def de_put(conv, size, sole):
        nonlocal det
        if conv in de: det -= de.pop(conv)[0]
        de[conv] = [size, sole]; det += size
        while det > cd and len(de) > 1:
            victim = None
            if window > 0:
                acc = 0
                for c, v in de.items():
                    if c == conv: continue
                    if acc >= window: break
                    acc += v[0]
                    if not v[1]: victim = c; break
            if victim is None: victim = next(c for c in de if c != conv)
            v = de.pop(victim); det -= v[0]
            out["evicted_sole" if v[1] else "evicted_shared"] += v[0]
    for _, conv, p, timed in recs:
        in_de = conv in de
        if conv in pf: pft -= pf.pop(conv)
        elif conv in seen and timed: out["recalled" if in_de else "gone"] += min(p, de[conv][0] if in_de else seen[conv])
        if timed and conv in seen and not in_de: out["whole"] += min(p, seen[conv]); out["whole_n"] += 1
        pf[conv] = p; pft += p; seen[conv] = p
        de_put(conv, p, False)
        while pft > cp and len(pf) > 1:
            victim, size = pf.popitem(last=False); pft -= size
            de_put(victim, size, True)
    return out

M = lambda v: f"{v/1e6:.2f}"
base = run(CP, CD)
print(f"{name}: prefill pool {CP/1e6:.1f}M, decode pool {CD/1e6:.1f}M")
print("| Decode eviction | Recomputed, gone (M) | vs today | Recalled (M) | Whole contexts sent (M) | requests | Tokens moved per token saved |")
print("|---|---|---|---|---|---|---|")
for w in (0, 0.5e6, 1e6, 2e6, 3e6, 4e6, 6e6, 8e6):
    o = run(CP, CD, w)
    saved = base["gone"] - o["gone"]; moved = o["whole"] - base["whole"]
    ratio = f"{moved/saved:.1f}" if saved > 0 else "n/a"
    print(f"| {'LRU (today)' if not w else 'shared first within the oldest %.1fM' % (w/1e6)} | {M(o['gone'])} | {100*(o['gone']/base['gone']-1):+.0f}% | {M(o['recalled'])} | {M(o['whole'])} | {o['whole_n']} | {ratio} |")
