"""recordlearn.py <export.jsonl> [bound=7168]: can the decode's record of served prefixes size itself from what
the prefill reports with every transfer (its cache read)? Replays the export: a request is looked up at its
start and reported at its first token. The record is a least-recently-used list of conversations
(x_correlation_id -> prompt tokens), refreshed when a transfer arrives. Rules compared:
  fixed N    : the record keeps N tokens;
  learn      : when the prefill reports long work for a request the record called short, the record forgets
               that conversation and every one not served since it was (they are older: the prefill evicts
               them first);
  learn+keep : the same, but the record never goes under `floor` tokens (a prefill's device pool).
Counted over the timed phase: long work admitted as short (clogs short slots), short work admitted as long."""
import json, sys, collections
f = sys.argv[1]; bound = int(sys.argv[2]) if len(sys.argv) > 2 else 7168
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    v = lambda k: (mx.get(k) or {}).get("value")
    inp = v("usage_prompt_tokens") or v("input_sequence_length"); ttft = v("time_to_first_token")
    if inp is None or ttft is None: continue
    rows.append(dict(s=md["request_start_ns"] / 1e9, a=md["request_start_ns"] / 1e9 + ttft / 1e3, ph=md.get("benchmark_phase"),
                     key=md.get("x_correlation_id"), inp=inp, work=inp - (v("usage_prompt_cache_read_tokens") or 0)))
ev = sorted([(r["s"], 0, i) for i, r in enumerate(rows)] + [(r["a"], 1, i) for i, r in enumerate(rows)])
print("phases:", dict(collections.Counter(r["ph"] for r in rows)))

def run(fixed=None, learn=False, floor=0):
    rec = collections.OrderedDict(); total = 0; guess = {}
    st = collections.Counter(); sizes = []
    for t, kind, i in ev:
        r = rows[i]; k = r["key"]
        if kind == 0:
            prev = rec.get(k)
            g = prev is not None and r["inp"] - prev <= bound      # short?
            guess[i] = (g, prev is not None)
            if r["ph"] == "profiling":
                long_work = r["work"] > bound
                if g and long_work: st["long as short"] += 1; st["long as short tok"] += r["work"]
                if not g and not long_work and r["inp"] > bound: st["short as long"] += 1
                if not g and long_work: st["long as long"] += 1; st["long as long tok"] += r["work"]
                if g and not long_work: st["short as short"] += 1
                sizes.append(total)
        else:
            g, had = guess[i]
            if learn and g and r["work"] > bound and k in rec:
                # forget this conversation and all older ones, down to the floor
                while rec and total > floor:
                    kk, sz = rec.popitem(last=False); total -= sz
                    if kk == k: break
            if k in rec: total -= rec.pop(k)
            rec[k] = r["inp"]; total += r["inp"]
            if fixed is not None:
                while total > fixed and len(rec) > 1:
                    kk, sz = rec.popitem(last=False); total -= sz
    sizes.sort()
    return st, (sizes[len(sizes) // 2] if sizes else 0), (sizes[0] if sizes else 0)

print("| Rule | Long work admitted as short: requests / M tokens | Long work admitted as long: requests / M tokens | Short work admitted as long | Short as short | Record size, median (min) M |")
print("|---|---|---|---|---|---|")
for name, kw in [("fixed 64M (today)", dict(fixed=64e6)), ("fixed 21M", dict(fixed=21e6)), ("fixed 18.5M", dict(fixed=18.5e6)), ("fixed 16M", dict(fixed=16e6)), ("fixed 14M", dict(fixed=14e6)), ("fixed 12M", dict(fixed=12e6)),
                 ("learn", dict(learn=True)), ("learn, floor 6M", dict(learn=True, floor=6e6)), ("learn, floor 10M", dict(learn=True, floor=10e6)), ("learn, floor 14M", dict(learn=True, floor=14e6))]:
    st, med, mn = run(**kw)
    print(f"| {name} | {st['long as short']} / {st['long as short tok']/1e6:.2f} | {st['long as long']} / {st['long as long tok']/1e6:.2f} | {st['short as long']} | {st['short as short']} | {med/1e6:.1f} ({mn/1e6:.1f}) |")
