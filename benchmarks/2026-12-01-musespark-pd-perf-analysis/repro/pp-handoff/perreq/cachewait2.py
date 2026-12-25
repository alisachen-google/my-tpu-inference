"""cachewait2.py <name> ...: the prefill's "Cache wait diag over 60s" lines of the first rank, summed over the timed
phase (stall/<name>.collect.txt gives the phase): scheduler time in each cache wait, tokens written to host, and the
scheduler's stage times. One row per run."""
import gzip, re, sys, collections
def window(n):
    for line in open(f"stall/{n}.collect.txt", errors="replace"):
        m = re.search(r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)", line)
        if m: return m.group(1), m.group(2)
def run(n):
    lo, hi = window(n); rank = None
    ms, cnt, tok, stage, mins = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), 0
    for raw in gzip.open(f"stall/{n}.prefill.gz", "rt", errors="replace"):
        if "Cache wait diag over" not in raw: continue
        head = re.match(r"\[\S+ (\d\d:\d\d:\d\d) ([^\]]*)\]", raw)
        who = head.group(2).split(" PID")[0]; rank = rank or who
        if who != rank or not lo <= head.group(1) <= hi: continue
        mins += 1
        body = re.split(r"Cache wait diag over \d+s:", raw, 1)[1]; span = int(re.search(r"Cache wait diag over (\d+)s", raw).group(1)); secs = secs + span if "secs" in dir() else span
        waits, rest = body.split("; tokens:", 1)
        toks, stages = rest.split("; stages ms:", 1)
        for m in re.finditer(r"(\w+) (\d+) / (\d+) ms", waits): cnt[m.group(1)] += int(m.group(2)); ms[m.group(1)] += int(m.group(3))
        for m in re.finditer(r"(\w+) (\d+)", toks): tok[m.group(1)] += int(m.group(2))
        for m in re.finditer(r"(\w+) (\d+)", stages.split(";")[0]): stage[m.group(1)] += int(m.group(2))
    return mins, ms, cnt, tok, stage
for n in sys.argv[1:]:
    mins, ms, cnt, tok, stage = run(n)
    total = mins * 60000.0  # lines are per 60 s, a few span longer
    print(f"\n{n}: {mins} minutes of the timed phase, first rank of the prefill")
    print("| Wait | Count | Seconds | Share of the phase |"); print("|---|---|---|---|")
    for k, v in sorted(ms.items(), key=lambda x: -x[1]):
        print(f"| {k} | {cnt[k]:,} | {v/1000:.0f} | {100*v/total:.1f}% |")
    print("tokens written to host: " + ", ".join(f"{k} {v/1e6:.1f}M" for k, v in tok.items()) + f" ({sum(tok.values())/1e6/mins*1:.2f}M a minute)")
    st = sum(stage.values())
    print("scheduler stages: " + ", ".join(f"{k} {100*v/max(st,1):.1f}%" for k, v in sorted(stage.items(), key=lambda x: -x[1])))
