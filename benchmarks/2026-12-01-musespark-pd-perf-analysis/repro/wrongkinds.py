"""wrongkinds.py <export.jsonl> <diag-prefill.txt.gz> <YYYY-MM-DD of the run> [bound=7168]: the timed-phase requests
that "this prompt's prefix was served before" calls short and the prefill computed long, each joined to the
prefill's "Recompute diag" line of the same prompt length inside the request's time, and split by what the prefill
had: full KV cached but no usable sliding window, a prefix shorter than the one served (part of it gone), or
nothing at all. Per class: requests, tokens computed, of which cached full KV; and when in the phase they fall."""
import gzip, json, re, sys, collections, calendar, time
f, g, day = sys.argv[1], sys.argv[2], sys.argv[3]; bound = int(sys.argv[4]) if len(sys.argv) > 4 else 7168
rows = []
for line in open(f):
    try: r = json.loads(line)
    except ValueError: continue
    md, mx = r["metadata"], r.get("metrics", {})
    v = lambda k: (mx.get(k) or {}).get("value")
    inp = v("usage_prompt_tokens") or v("input_sequence_length"); ttft = v("time_to_first_token")
    if inp is None or ttft is None: continue
    rows.append(dict(s=md["request_start_ns"] / 1e9, kv=md["request_start_ns"] / 1e9 + ttft / 1e3, ph=md.get("benchmark_phase"), key=(md.get("source_trace_id"), md.get("agent_depth")), turn=md.get("turn_index"), inp=inp, c=v("usage_prompt_cache_read_tokens") or 0))
rows.sort(key=lambda r: r["s"])
diag = collections.defaultdict(list)
pat = re.compile(r"\[(\d+-\d+-\d+ \d+:\d+:\d+) TP0 EP0[^\]]*\] Recompute diag: rid=\S+ isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)")
for line in gzip.open(g, "rt", errors="replace"):
    m = pat.search(line)
    if m:
        t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
        diag[int(m.group(2))].append((t, int(m.group(4)), m.group(5), int(m.group(8)), int(m.group(9)), float(m.group(3))))
by = collections.defaultdict(list); t0 = min(r["s"] for r in rows if r["ph"] == "profiling")
cls = collections.defaultdict(lambda: [0, 0, 0, []]); unmatched = 0
for r in rows:
    served = 0
    for q in by[r["key"]]:
        if q["kv"] <= r["s"] and q["turn"] <= r["turn"] and q["inp"] <= r["inp"] and q["inp"] > served: served = q["inp"]
    by[r["key"]].append(r)
    if r["ph"] != "profiling": continue
    est = r["inp"] - served; true = r["inp"] - r["c"]
    if not (est <= bound and true > bound): continue
    cand = [d for d in diag.get(r["inp"], []) if r["s"] - 2 <= d[0] <= r["kv"] + 2]
    if not cand: unmatched += 1; continue
    t, hit, branch, prefix, unc, waited = cand[0]
    if hit - prefix >= 4096: k = "full KV cached beyond the prefix used (no usable window)"
    elif prefix < served - 4096 and hit < served - 4096: k = "full KV gone for part or all of the served prefix"
    else: k = "other (prefix near the served one)"
    c = cls[k]; c[0] += 1; c[1] += unc; c[2] += max(0, hit - prefix); c[3].append(((r["s"] - t0) / 60, r["inp"], served, hit, prefix, unc))
print(f"record short (bound {bound}), prefill long: matched {sum(c[0] for c in cls.values())}, without a diag line {unmatched}")
print("| What the prefill had | Requests | Tokens computed (M) | Of which full KV was cached (M) | Whole prompt computed | Minute of the phase (quartiles) |")
print("|---|---|---|---|---|---|")
for k, (n, unc, lost, ex) in sorted(cls.items(), key=lambda x: -x[1][1]):
    mins = sorted(e[0] for e in ex); q = lambda p: mins[min(len(mins) - 1, int(p * len(mins)))]
    print(f"| {k} | {n} | {unc/1e6:.2f} | {lost/1e6:.2f} | {sum(1 for e in ex if e[5] > 0.9 * e[1])} | {q(.25):.0f}, {q(.5):.0f}, {q(.75):.0f} |")
for k, (n, unc, lost, ex) in cls.items():
    print(k, "examples (minute, prompt, served, full KV hit, prefix used, computed):", [(round(e[0], 1),) + e[1:] for e in sorted(ex, key=lambda e: -e[5])[:5]])
