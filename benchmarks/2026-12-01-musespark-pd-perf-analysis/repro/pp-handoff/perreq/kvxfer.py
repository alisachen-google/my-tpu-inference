"""kvxfer.py <name> [<name> ...]: the decode-DRAM offload's counters and transfer times of static KV check runs
(stall/<name>.prefill.gz, stall/<name>.decode.gz; first rank, last line of each kind), one column per run with a
gain column against the first run."""
import gzip, re, sys
S = "/mnt/disks/scratch/alisachen/ubench-muse/stall/"
def last(path, tag):
    out = None
    with gzip.open(path, "rt", errors="replace") as f:
        for l in f:
            if "[dram-offload] " + tag + " " in l and (" TP0 " in l):
                out = l
    return dict((k, float(v)) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", out.split("[dram-offload]")[1])) if out else {}
def stock(path):
    marked = []; host = []
    with gzip.open(path, "rt", errors="replace") as f:
        for l in f:
            if "[dram-offload] stock " in l and " TP0 " in l:
                d = dict((k, float(v)) for k, v in re.findall(r"(\w+)=(-?[\d.]+)", l.split("[dram-offload]")[1]))
                host.append(d.get("host_only", 0) + d.get("both", 0))
            elif "[dram-offload] pages " in l and " TP0 " in l:
                toks = l.split("[dram-offload] pages ")[1].split()
                v = sum(1 for t in toks if len(t) >= 10 and t[9] == "v"); marked.append((v, sum(1 for t in toks if len(t) >= 10)))
    return host, marked
rows = []
for n in sys.argv[1:]:
    p, d = S + n + ".prefill.gz", S + n + ".decode.gz"
    push, recall, st, land, dst = last(p, "push"), last(p, "recall"), last(p, "stock"), last(d, "landing"), last(d, "stock")
    host, marked = stock(p)
    g = lambda a, b: (a / b) if b else float("nan")
    rows.append((n, [
        ("pushes started", push.get("started", 0)), ("pushes stored", push.get("stored", 0)), ("pushes declined", push.get("declined", 0)),
        ("push, offered to settled, mean (s)", g(st.get("push_s", 0), push.get("started", 0))),
        ("recalls (pulls)", recall.get("pulls", 0)), ("recalled tokens (M)", recall.get("pulled_tokens", 0) / 1e6),
        ("recall, asked to inserted, mean (s)", g(st.get("pull_s", 0), recall.get("pulls", 0))),
        ("recall read, mean (s)", g(st.get("pull_read_s", 0), recall.get("pulls", 0))),
        ("landings on the decode", land.get("landed", 0)), ("landed tokens (M)", land.get("landed_tokens", 0) / 1e6),
        ("landing, granted to finished, mean (s)", g(dst.get("landing_s", 0), land.get("landed", 0))),
        ("prefill host tokens in use, mean (M)", g(sum(host), len(host)) / 1e6),
        ("sampled prefill pages stamped next victim, share (all samples of the job)", g(sum(v for v, _ in marked), sum(t for _, t in marked))),
        ("page sample lines", len(marked)),
    ]))
print("| Offload counter | " + " | ".join("`%s`%s" % (n, "" if i == 0 else " | gain") for i, (n, _) in enumerate(rows)) + " |")
print("|---|" + "---|" * (2 * len(rows) - 1))
for k in range(len(rows[0][1])):
    name, base = rows[0][1][k]; cells = ["%.3g" % base if base < 100 else "%.0f" % base]
    for n, r in rows[1:]:
        v = r[k][1]; cells.append("%.3g" % v if v < 100 else "%.0f" % v)
        cells.append("%+.1f%%" % (100 * (v / base - 1)) if base and base == base and v == v else "")
    print("| %s | %s |" % (name, " | ".join(cells)))
