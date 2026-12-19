"""lanes.py <lanes>:<export.jsonl> ...: timed-phase request rate, tokens per request and the share that comes from
each lane's first conversation."""
import collections, json, sys
print("| Run | Lanes | Timed min | Requests/s | Tokens per request | Total tok/s | From first conversations: requests | tokens | Their tokens per request | Others' tokens per request | Conversations |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for arg in sys.argv[1:]:
    L, p = arg.split(":"); L = int(L)
    rows = []
    for line in open(p):
        r = json.loads(line); m, d = r["metadata"], r["metrics"]
        if m.get("was_cancelled") or "input_sequence_length" not in d: continue
        rows.append((m["request_start_ns"], m["request_end_ns"], m["conversation_id"], m.get("benchmark_phase"),
                     d["input_sequence_length"]["value"] + d.get("output_sequence_length", {}).get("value", 0)))
    rows.sort(); order = collections.OrderedDict()
    for s, e, c, ph, t in rows: order.setdefault(c, 0)
    first = set(list(order)[:L])
    prof = [r for r in rows if r[3] == "profiling"]
    if not prof: print(f"| {p} | {L} | no timed rows |"); continue
    dur = (max(r[1] for r in prof) - min(r[0] for r in prof)) / 1e9
    n = len(prof); tok = sum(r[4] for r in prof)
    f = [r for r in prof if r[2] in first]; o = [r for r in prof if r[2] not in first]
    ft = sum(r[4] for r in f); ot = sum(r[4] for r in o)
    print(f"| {p.split('/')[-1][:-6]} | {L} | {dur/60:.0f} | {n/dur:.3f} | {tok/n/1e3:.1f}K | {tok/dur/1e3:.0f}K | {len(f)/n*100:.0f}% | {ft/tok*100:.0f}% | "
          f"{(ft/len(f)/1e3 if f else 0):.0f}K | {(ot/len(o)/1e3 if o else 0):.0f}K | {len(set(r[2] for r in prof))} |")
