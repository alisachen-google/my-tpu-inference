"""recordsize.py <export.jsonl> [bound=7168] [sizes in M tokens, comma list]: what a smaller record of served
prefixes would change. The record is modeled as a least-recently-used list of conversation prefixes (one per
x_correlation_id, size: the prompt; prefix blocks shared between conversations are counted once per conversation,
so the sizes run high against the real record's). For each size: of the timed-phase requests whose prefix was
served before and whose prefill work was long (the ones that clog short slots today), how many the record has
forgotten (so they are long before admission), and of those whose prefill work was short, how many it has
forgotten too (they take a long slot for a pass)."""
import json, sys, collections
f = sys.argv[1]; bound = int(sys.argv[2]) if len(sys.argv) > 2 else 7168
sizes = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "10,12,14,16,18.5,21,24,31,64").split(",")]
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    v = lambda k: (mx.get(k) or {}).get("value")
    inp = v("usage_prompt_tokens") or v("input_sequence_length"); ttft = v("time_to_first_token")
    if inp is None or ttft is None: continue
    rows.append(dict(s=md["request_start_ns"] / 1e9, ph=md.get("benchmark_phase"), key=md.get("x_correlation_id"), inp=inp, c=v("usage_prompt_cache_read_tokens") or 0))
rows.sort(key=lambda r: r["s"])
# reuse distance at arrival for every request of a conversation seen before
stack = collections.OrderedDict(); out = []
for r in rows:
    k = r["key"]; d = None; prev = stack.get(k)
    if prev is not None:
        d = prev
        for kk in reversed(stack):
            if kk == k: break
            d += stack[kk]
        del stack[k]
    stack[k] = r["inp"]
    if r["ph"] == "profiling" and prev is not None and r["inp"] - prev <= bound:
        out.append((d, r["inp"] - r["c"]))          # the record (unbounded) calls it short
wrong = [(d, t) for d, t in out if t > bound]; right = [(d, t) for d, t in out if t <= bound]
print(f"record says short: {len(out)}; prefill work long: {len(wrong)} ({sum(t for _, t in wrong)/1e6:.2f}M tokens); short: {len(right)}")
print("| Record size (M tokens, model units) | Long work it has forgotten: requests / M tokens | share of the long work's tokens | Short work it has forgotten: requests | share of short turns |")
print("|---|---|---|---|---|")
tw = sum(t for _, t in wrong)
for s in sizes:
    cw = [(d, t) for d, t in wrong if d > s * 1e6]; cr = [x for x in right if x[0] > s * 1e6]
    print(f"| {s:g} | {len(cw)} / {sum(t for _, t in cw)/1e6:.2f} | {100*sum(t for _, t in cw)/tw:.0f}% | {len(cr)} | {100*len(cr)/len(right):.1f}% |")
