"""coldkinds.py <export.jsonl> [bound=16384]: the timed-phase requests whose prefill computed more than `bound`
tokens (prompt less the cache read the server reports), split by what a decode could know about them: a prompt of a
(source trace, turn, agent depth) never sent before, one sent before and finished, or one whose twin was still in
flight. Shows how often 'this prompt was served before' is a wrong guide to the prefill's work."""
import json, sys, collections
f = sys.argv[1]; bound = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    g = lambda k: (mx.get(k) or {}).get("value")
    inp = g("usage_prompt_tokens") or g("input_sequence_length")
    if inp is None or md.get("request_end_ns") is None: continue
    rows.append((md["request_start_ns"], md["request_end_ns"], md.get("benchmark_phase"), (md.get("source_trace_id"), md.get("turn_index"), md.get("agent_depth")), inp, g("usage_prompt_cache_read_tokens") or 0, md.get("turn_index"), md.get("agent_depth")))
rows.sort()
done = {}      # key -> (end time of the latest finished request, prompt tokens)
cold = collections.Counter(); tok = collections.Counter(); warm = collections.Counter()
allreq = 0
for i, (start, end, phase, key, inp, cached, turn, depth) in enumerate(rows):
    unc = inp - cached
    prior = [(e, p) for (s, e, ph, k, p, c, t, d) in rows[:i] if k == key]
    if phase == "profiling":
        allreq += 1
        if not prior: kind = "never sent before"
        elif all(e > start for e, _ in prior): kind = "sent before, still in flight (a twin)"
        else:
            age = (start - max(e for e, _ in prior if e <= start)) / 6e10
            kind = "sent before and finished, under 5 min ago" if age < 5 else "sent before and finished, 5 to 15 min ago" if age < 15 else "sent before and finished, 15 min or more ago"
        if unc > bound: cold[kind] += 1; tok[kind] += unc
        else: warm[kind] += 1
n = sum(cold.values()); tk = sum(tok.values())
print(f"timed-phase requests {allreq}; prefill work above {bound} tokens: {n} ({n/allreq*100:.1f}%), {tk/1e6:.1f}M uncached tokens")
print("| The same (trace, turn, depth) was | Requests with long prefill work | Share | Uncached tokens (M) | Requests with short prefill work |")
print("|---|---|---|---|---|")
for k in sorted(set(cold) | set(warm), key=lambda k: -cold[k]):
    print(f"| {k} | {cold[k]} | {cold[k]/max(n,1)*100:.0f}% | {tok[k]/1e6:.1f} | {warm[k]} |")
