"""capsim.py <name> [measured "full KV gone" tokens in M] [capacities in M, comma separated]: what a larger KV cache
could return, from the request stream alone (perreq/<name>.jsonl, warm-up included so the cache starts warm).
Model: one LRU cache of whole conversations, sized in conversation tokens (a conversation holds its last prompt).
A request of a conversation that is in the cache reuses min(its prompt, the held prompt); one whose conversation was
evicted recomputes that much ("gone"); a conversation never seen recomputes its prompt whatever the cache ("new").
Prints, per capacity, the timed-phase tokens recomputed because the conversation was evicted, and the capacity
that reproduces the measured figure when one is given. A model: it knows nothing of pages, shared prefixes, the
two engines or the sliding window, so read differences between capacities, not levels."""
import json, sys, os, collections
P = os.path.dirname(os.path.abspath(__file__))
name = sys.argv[1]; measured = float(sys.argv[2]) * 1e6 if len(sys.argv) > 2 and sys.argv[2] not in ("", "-") else None
caps = [float(x) * 1e6 for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [x * 1e6 for x in (12, 14, 16, 18, 20, 22, 24, 26, 28, 32, 36, 40, 48, 64)]
recs = []
for line in open(os.path.join(P, name + ".jsonl")):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    p = (mx.get("usage_prompt_tokens") or mx.get("input_sequence_length") or {}).get("value")
    if not p: continue
    recs.append((md["request_start_ns"], md["request_end_ns"], md["conversation_id"], int(p), md.get("benchmark_phase") == "profiling",
                 int((mx.get("usage_prompt_cache_read_tokens") or {}).get("value") or 0)))
recs.sort()
timed = [r for r in recs if r[4]]
prompt = sum(r[3] for r in timed); read = sum(r[5] for r in timed)
def run(cap):
    held = collections.OrderedDict(); total = 0; seen = {}
    gone = new = hit = 0
    for _, _, conv, p, is_timed, _ in recs:
        if conv in held:
            h = min(p, held[conv]); total -= held.pop(conv)
            if is_timed: hit += h
        elif conv in seen:
            if is_timed: gone += min(p, seen[conv])
        elif is_timed: new += p
        held[conv] = p; seen[conv] = p; total += p
        while total > cap and len(held) > 1:
            _, size = held.popitem(last=False); total -= size
    return gone, new, hit
inf = run(float("inf"))
print(f"{name}: timed requests {len(timed)}, prompt tokens {prompt/1e6:.0f}M, measured cache read {100*read/prompt:.2f}% (uncached {(prompt-read)/1e6:.1f}M)")
print(f"model with no eviction: reusable {100*inf[2]/prompt:.2f}% of prompt tokens; conversations first seen in the timed phase compute {inf[1]/1e6:.1f}M")
print("| Cache (M conversation tokens) | Recomputed because evicted (M) | Share of prompt tokens | Against the first row |")
print("|---|---|---|---|")
rows = [(c, run(c)[0]) for c in caps]
for c, g in rows:
    print(f"| {c/1e6:.0f} | {g/1e6:.2f} | {100*g/prompt:.2f}% | {100*(g/rows[0][1]-1) if rows[0][1] else 0:+.0f}% |")
if measured is not None:
    lo, hi = 1e6, 200e6
    for _ in range(40):
        mid = (lo + hi) / 2
        if run(mid)[0] > measured: lo = mid
        else: hi = mid
    eq = hi; g0 = run(eq)[0]
    print(f"\nthe model reproduces the measured {measured/1e6:.2f}M at a cache of {eq/1e6:.1f}M conversation tokens")
    print("| Change of capacity from there | Cache (M) | Recomputed because evicted (M) | Change |")
    print("|---|---|---|---|")
    for f in (0.9, 1.0, 1.1, 1.21, 1.33, 1.5, 2.0):
        g = run(eq * f)[0]
        print(f"| {100*(f-1):+.0f}% | {eq*f/1e6:.1f} | {g/1e6:.2f} | {100*(g/g0-1) if g0 else 0:+.0f}% |")
