"""stockdiag.py <name> [page_tokens=256]: where the Full KV is held during the timed phase of a run made with
SGLANG_DRAM_OFFLOAD_STOCK_DIAG=1 (stall/<name>.prefill.gz, .decode.gz; phase from stall/<name>.collect.txt).
1. "[dram-offload] stock" lines of the first rank of each engine, one row every five minutes: tokens on chips
   only, on host only, on both, free host tokens; for the prefill also the tokens its pusher believes a decode holds.
2. "[dram-offload] pages" lines (one page in N, chosen by a hash of the token path, the same on both engines):
   for every sampled minute the pages both engines hold, by where each holds them, scaled to tokens."""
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
        if "[dram-offload] stock minute=" not in raw and "[dram-offload] pages minute=" not in raw: continue
        head = re.match(r"\[(\d{4}-\d\d-\d\d) (\d\d:\d\d:\d\d) ([^\]]*)\]", raw)
        if not head: continue
        who = head.group(3).split(" PID")[0]
        rank = rank or who
        if who != rank: continue
        day = head.group(1)
        body = raw.split("[dram-offload] ", 1)[1].split()
        minute = int(body[1].split("=")[1])
        if body[0] == "stock":
            stock[minute] = {k: int(v) for k, v in (kv.split("=") for kv in body[2:])}
        else:
            one_in = int(body[2].split("=")[1]); walk.append(int(body[3].split("=")[1]))
            for fp in body[4:]: pages[minute][fp[:-1]] = fp[-1]
    return stock, pages, one_in, walk, day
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
else:
    print("no pages lines")
