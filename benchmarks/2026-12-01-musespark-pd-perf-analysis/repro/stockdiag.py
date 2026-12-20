"""stockdiag.py <name> [page_tokens=256]: where the Full KV is held during the timed phase of a run made with
SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1 (stall/<name>.prefill.gz, .decode.gz; phase from stall/<name>.collect.txt).
1. "[dram-offload] stock" lines of the first rank of each engine, one row every five minutes: tokens on chips
   only, on host only, on both, free host tokens; for the prefill also the tokens its pusher believes a decode holds.
2. "[dram-offload] pages" lines (one page in N, chosen by a hash of the token path, the same on both engines):
   for every sampled minute the pages both engines hold, by where each holds them, scaled to tokens.
3. With the page-age character (diagnostic from 3089247a11): the decode's host pages by how long ago the decode
   last used them, and the share of each age class the prefill also holds; the same for the prefill's host pages.
4. With the "*_s" sums (transfers in flight times seconds): the mean time of a recall, a push and a landing, from
   the growth of the sum over the growth of the matching counter in the "[dram-offload] recall/push/landing" lines."""
import gzip, re, sys, collections, calendar, time
n = sys.argv[1]; page = int(sys.argv[2]) if len(sys.argv) > 2 else 256
win = None
for line in open(f"stall/{n}.collect.txt", errors="replace"):
    m = re.search(r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)", line)
    if m: win = m.groups(); break
def read(side):
    stock, pages, one_in, walk, day = {}, collections.defaultdict(dict), None, [], None
    rank = None
    for raw in gzip.open(f"stall/{n}.{side}.gz", "rt", errors="replace"):
        if "[dram-offload] " not in raw: continue
        head = re.match(r"\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) ([^\]]*)\]", raw)
        if not head: continue
        who = head.group(3).split(" PID")[0]
        rank = rank or who
        if who != rank: continue
        body = raw.split("[dram-offload] ", 1)[1].split()
        if body and body[0] in ("recall", "push", "landing"):
            COUNTERS[side].append((head.group(2), body[0], {k: int(v) for k, v in (kv.split("=") for kv in body[1:] if "=" in kv)}))
            continue
        if len(body) < 2 or not body[1].startswith("minute="): continue
        day = head.group(1)
        minute = int(body[1].split("=")[1])
        if body[0] == "stock":
            stock[minute] = {k: int(v) for k, v in (kv.split("=") for kv in body[2:])}
        else:
            one_in = int(body[2].split("=")[1]); walk.append(int(body[3].split("=")[1]))
            ranked = "rank=tenths" in body[4:6]
            RANKED[side] = RANKED[side] or ranked
            for fp in body[4:]:
                if "=" in fp: continue
                pages[minute][fp[:8]] = fp[8]
                # Before "rank=tenths" the tenth character compared a clock with the tree's logical stamps: unusable.
                AGE[side][minute][fp[:8]] = fp[9] if ranked and len(fp) > 9 else "-"
    return stock, pages, one_in, walk, day
RANKED = {"prefill": False, "decode": False}
COUNTERS = {"prefill": [], "decode": []}; AGE = {"prefill": collections.defaultdict(dict), "decode": collections.defaultdict(dict)}
P, D = read("prefill"), read("decode")
day = P[4] or D[4]
def minute_of(hms): return calendar.timegm(time.strptime(f"{day} {hms}", "%Y-%m-%d %H:%M:%S")) // 60
lo, hi = (minute_of(win[0]), minute_of(win[1])) if win and day else (0, 10**12)
def hm(minute): return time.strftime("%H:%M", time.gmtime(minute * 60))
M = lambda v: f"{v/1e6:.2f}"
for side, (stock, _, _, walk, _) in (("prefill", P), ("decode", D)):
    keys = ["device_only", "both", "host_only", "host_free"] + (["on_decode_device_only", "on_decode_both", "on_decode_host_only"] if side == "prefill" else [])
    print(f"\n{side}: Full-KV tokens (M) by where they are held, first rank, every fifth minute of the timed phase ({win[0] if win else '?'} to {win[1] if win else '?'} UTC)")
    print("| UTC | " + " | ".join(k.replace("_", " ") for k in keys) + " | nodes | walk ms |")
    print("|---|" + "---|" * (len(keys) + 2))
    rows = [m for m in sorted(stock) if lo <= m <= hi]
    for m in rows:
        if m % 5 == 0: print(f"| {hm(m)} | " + " | ".join(M(stock[m].get(k, 0)) for k in keys) + f" | {stock[m]['nodes']} | {stock[m].get('walk_ms', 0)} |")
    late = [m for m in rows if m >= lo + 10]
    if late:
        print("| mean, minute 10 on | " + " | ".join(M(sum(stock[m].get(k, 0) for m in late) / len(late)) for k in keys) + " | | |")
    if walk: print(f"page sample walk: median {sorted(walk)[len(walk)//2]} ms, max {max(walk)} ms")
one_in = P[2] or D[2]
if one_in:
    scale = one_in * page
    name = {"d": "chips only", "b": "chips and host", "h": "host only", "n": "neither"}
    tot = collections.Counter(); k = 0
    print(f"\nPages held by both engines, from the one-in-{one_in} sample (one sampled page = {scale:,} tokens); tokens in M")
    print("| UTC | prefill pages sampled | decode pages sampled | in both | decode host tokens (M) | of which the prefill holds | on its chips only | chips and host | host only | prefill tokens only the prefill holds (M) | decode host tokens only the decode holds (M) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in sorted(set(P[1]) & set(D[1])):
        if not lo <= m <= hi: continue
        p, d = P[1][m], D[1][m]
        dh = {fp for fp, s in d.items() if s in "hb"}
        both = dh & set(p)
        by = collections.Counter(p[fp] for fp in both)
        ph = {fp for fp, s in p.items() if s in "dhb"}
        row = dict(dec=len(dh), both=len(both), d=by["d"], b=by["b"], h=by["h"], ponly=len(ph - dh), donly=len(dh - set(p)))
        if m >= lo + 10:
            tot.update(row); k += 1
        print(f"| {hm(m)} | {len(p)} | {len(d)} | {len(set(p) & set(d))} | {M(len(dh)*scale)} | {M(len(both)*scale)} ({100*len(both)/max(len(dh),1):.0f}%) | {M(by['d']*scale)} | {M(by['b']*scale)} | {M(by['h']*scale)} | {M(len(ph - dh)*scale)} | {M(len(dh - set(p))*scale)} |")
    if k:
        print(f"| mean, minute 10 on ({k} samples) | | | | {M(tot['dec']*scale/k)} | {M(tot['both']*scale/k)} ({100*tot['both']/max(tot['dec'],1):.0f}%) | {M(tot['d']*scale/k)} | {M(tot['b']*scale/k)} | {M(tot['h']*scale/k)} | {M(tot['ponly']*scale/k)} | {M(tot['donly']*scale/k)} |")
        print(f"distinct tokens held by the two engines together (mean): {M((tot['ponly'] + tot['dec'])*scale/k)}M; sampling error of the shared share about +-{100*(max(tot['both'],1)**-0.5):.0f}% relative")
    # The whole picture: every sampled page by where each engine holds it, mean over the samples from minute 10 on.
    mat = collections.Counter(); k = 0
    for m in sorted(set(P[1]) & set(D[1])):
        if not lo + 10 <= m <= hi: continue
        p, d = P[1][m], D[1][m]; k += 1
        for fp in set(p) | set(d): mat[(p.get(fp, "-"), d.get(fp, "-"))] += 1
    if k:
        cols = ["d", "b", "h", "-"]; label = {"d": "chips only", "b": "chips and host", "h": "host only", "-": "not held"}
        print(f"\nTokens (M) by where the prefill (rows) and the decode (columns) hold the page; mean of {k} samples from minute 10 on")
        print("| Prefill \\ decode | " + " | ".join(label[c] for c in cols) + " | row total |")
        print("|---|" + "---|" * (len(cols) + 1))
        for r in cols:
            vals = [mat[(r, c)] * scale / k for c in cols]
            print(f"| {label[r]} | " + " | ".join(M(v) for v in vals) + f" | {M(sum(vals))} |")
        tots = [sum(mat[(r, c)] for r in cols) * scale / k for c in cols]
        print("| column total | " + " | ".join(M(v) for v in tots) + f" | {M(sum(tots))} |")
        held_twice = sum(v for (r, c), v in mat.items() if r != "-" and c != "-") * scale / k
        print(f"distinct tokens in the two trees: {M(sum(tots))}M; held by both engines: {M(held_twice)}M")
    # 3. Age classes.
    agename = {str(i): f"tenth {i + 1}" for i in range(10)}
    agename.update({"0": "tenth 1 (most recently used)", "9": "tenth 10 (evicted first)", "v": "marked next victim"})
    group = lambda a: "v" if a == "v" else ("young (tenths 1-3)" if a in "012" else ("middle (tenths 4-7)" if a in "3456" else "old (tenths 8-10)"))
    if not (RANKED["prefill"] and RANKED["decode"]):
        print("\n(no rank column in these runs: the page lines predate rank=tenths, and their age character is not usable)")
    for side, mine, other, oname in (("decode", D[1], P[1], "prefill"), ("prefill", P[1], D[1], "decode")):
        tab = collections.defaultdict(collections.Counter); k = 0
        for m in sorted(set(P[1]) & set(D[1])):
            if not lo + 10 <= m <= hi: continue
            k += 1
            for fp, st in mine[m].items():
                if st not in "hb": continue
                a = AGE[side][m].get(fp, "-"); o = other[m].get(fp)
                tab[a]["n"] += 1
                if o: tab[a]["held"] += 1
                if o in ("d",): tab[a]["chips"] += 1
                if o in ("h", "b"): tab[a]["host"] += 1
        if k and any(a != "-" for a in tab):
            print(f"\nThe {side}'s host pages by their place in the {side}'s order of last use (tenths of its tree's tokens), and how many the {oname} also holds; tokens in M, mean of {k} samples from minute 10 on")
            print(f"| Place in the order of last use | {side} host tokens | the {oname} also holds | share | of which on its chips only | on its host |")
            print("|---|---|---|---|---|---|")
            for a in [str(i) for i in range(10)] + ["v"]:
                t = tab.get(a)
                if not t: continue
                print(f"| {agename[a]} | {M(t['n']*scale/k)} | {M(t['held']*scale/k)} | {100*t['held']/t['n']:.0f}% | {M(t['chips']*scale/k)} | {M(t['host']*scale/k)} |")
            tot_n = sum(t["n"] for t in tab.values()); tot_h = sum(t["held"] for t in tab.values())
            print(f"| all | {M(tot_n*scale/k)} | {M(tot_h*scale/k)} | {100*tot_h/max(tot_n,1):.0f}% | | |")
    # 3b. The pages both engines hold, by how long ago each engine last used them.
    joint = collections.Counter(); k = 0
    for m in sorted(set(P[1]) & set(D[1])):
        if not lo + 10 <= m <= hi: continue
        k += 1
        for fp in set(P[1][m]) & set(D[1][m]):
            joint[(AGE["prefill"][m].get(fp, "-"), AGE["decode"][m].get(fp, "-"))] += 1
    if k and any(a != "-" and b != "-" for a, b in joint):
        g = collections.Counter()
        for (a, b), v in joint.items():
            if a != "-" and b != "-": g[(group(a), group(b))] += v
        cls = [c for c in ("young (tenths 1-3)", "middle (tenths 4-7)", "old (tenths 8-10)", "v") if any(c in key for key in g)]
        lab = lambda c: "marked next victim" if c == "v" else c
        print(f"\nTokens (M) both engines hold, by their place in the prefill's (rows) and the decode's (columns) order of last use; mean of {k} samples from minute 10 on")
        print("| Prefill \\ decode | " + " | ".join(lab(c) for c in cls) + " | row total |")
        print("|---|" + "---|" * (len(cls) + 1))
        for r in cls:
            vals = [g[(r, c)] * scale / k for c in cls]
            print(f"| {lab(r)} | " + " | ".join(M(v) for v in vals) + f" | {M(sum(vals))} |")
        tots = [sum(g[(r, c)] for r in cls) * scale / k for c in cls]
        print("| column total | " + " | ".join(M(v) for v in tots) + f" | {M(sum(tots))} |")
        allv = sum(g.values()); old_both = sum(v for (a, b), v in g.items() if a in ("old (tenths 8-10)", "v") and b == "old (tenths 8-10)")
        print(f"shared tokens that are old on the decode and old or marked on the prefill (neither engine is using them): {100*old_both/max(allv,1):.0f}%")
else:
    print("no pages lines")
# 4. Mean time in flight.
def at(series, hms, key):
    """The last value of counter ``key`` at or before ``hms``; a day's wrap is not handled (no run crosses 00:00)."""
    v = 0
    for t, _, c in series:
        if t <= hms and key in c: v = c[key]
    return v
if win:
    rows = []
    for side, stock, pairs in (("prefill", P[0], (("pull_s", "recall", "pulls", "recall, asked to inserted"), ("pull_read_s", "recall", "pulls", "recall, of which reading"), ("push_s", "push", "started", "push, offered to settled"))),
                               ("decode", D[0], (("landing_s", "landing", "granted", "landing, granted to finished"), ("offer_s", None, None, "offers open")))):
        ms = [m for m in sorted(stock) if lo <= m <= hi]
        if len(ms) < 2 or not any(k.endswith("_s") for k in stock[ms[-1]]): continue
        span = (ms[-1] - ms[0]) * 60
        for key, tag, counter, label in pairs:
            secs = stock[ms[-1]].get(key, 0) - stock[ms[0]].get(key, 0)
            cnt = None
            if tag:
                ser = [x for x in COUNTERS[side] if x[1] == tag]
                cnt = at(ser, hm(ms[-1]) + ":59", counter) - at(ser, hm(ms[0]) + ":00", counter)
            rows.append((side, label, secs, secs / span if span else 0, cnt))
    if rows:
        print("\nThe offload's transfers in flight over the timed phase (first rank)")
        print("| Engine | Transfer | In flight, transfers x seconds | Mean in flight at once | Count | Mean time of one |")
        print("|---|---|---|---|---|---|")
        for side, label, secs, conc, cnt in rows:
            print(f"| {side} | {label} | {secs:,} | {conc:.2f} | {cnt if cnt is not None else ''} | {(f'{secs/cnt:.1f} s' if cnt else '')} |")
