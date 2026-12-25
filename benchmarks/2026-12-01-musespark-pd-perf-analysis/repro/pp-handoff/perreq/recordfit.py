"""recordfit.py <export.jsonl> [bound=16384]: how well "this prompt's prefix was served before" predicts the
prefill's work. For each timed-phase request, the record's estimate is the prompt less the longest prompt of an
earlier request of the same source trace and agent depth (turn not later) whose first token had come (its KV had
arrived) before this request started; the truth is the prompt less the cache read the server reports. Prints the
2x2 table of kinds and, for the requests the record calls short but the prefill computed long, what they are."""
import json, sys, collections, bisect
f = sys.argv[1]; bound = int(sys.argv[2]) if len(sys.argv) > 2 else 16384
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    g = lambda k: (mx.get(k) or {}).get("value")
    inp = g("usage_prompt_tokens") or g("input_sequence_length"); ttft = g("time_to_first_token")
    if inp is None or ttft is None: continue
    rows.append(dict(s=md["request_start_ns"], kv=md["request_start_ns"] + ttft * 1e6, ph=md.get("benchmark_phase"), key=(md.get("source_trace_id"), md.get("agent_depth")), turn=md.get("turn_index"), inp=inp, c=g("usage_prompt_cache_read_tokens") or 0, ttft=ttft / 1e3))
rows.sort(key=lambda r: r["s"])
by = collections.defaultdict(list)
tab = collections.Counter(); tok = collections.Counter(); wrong = []; age = []
for r in rows:
    served = 0; last = None
    for q in by[r["key"]]:
        if q["kv"] <= r["s"] and q["turn"] <= r["turn"] and q["inp"] <= r["inp"] and q["inp"] > served:
            served = q["inp"]; last = q
    by[r["key"]].append(r)
    if r["ph"] != "profiling": continue
    est = r["inp"] - served; true = r["inp"] - r["c"]
    k = ("record: short" if est <= bound else "record: long", "prefill: short" if true <= bound else "prefill: long")
    tab[k] += 1; tok[k] += true
    if k == ("record: short", "prefill: long"):
        wrong.append((true, r["inp"], (r["s"] - last["kv"]) / 6e10, r["ttft"]))
n = sum(tab.values())
print(f"timed-phase requests {n}")
print("| Record says | Prefill computed | Requests | Share | Uncached tokens (M) |")
print("|---|---|---|---|---|")
for k in sorted(tab): print(f"| {k[0][8:]} | {k[1][9:]} | {tab[k]} | {tab[k]/n*100:.1f}% | {tok[k]/1e6:.1f} |")
if wrong:
    w = sorted(wrong)
    full = sum(1 for t, i, a, _ in w if t > 0.9 * i)
    print(f"record short, prefill long: {len(w)} requests; computed the whole prompt again (over 90%): {full}; median uncached {w[len(w)//2][0]:,}; "
          f"minutes since the prefix was served: median {sorted(x[2] for x in w)[len(w)//2]:.1f}, under 5 min {sum(1 for x in w if x[2] < 5)}, 5 to 15 {sum(1 for x in w if 5 <= x[2] < 15)}, 15 or more {sum(1 for x in w if x[2] >= 15)}")
