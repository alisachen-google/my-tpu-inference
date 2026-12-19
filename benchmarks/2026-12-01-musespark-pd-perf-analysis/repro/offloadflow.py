"""offloadflow.py <name> ...: the decode-DRAM offload's counters over the timed phase of a run (cumulative lines on
rank 0 of stall/<name>.prefill.gz and .decode.gz, differenced between the phase's start and end as read from
stall/<name>.collect.txt). Pulled = tokens the prefill fetched back from the decode's DRAM; adopted = the part of
a pull the prefill still had on its device; landed = new tokens stored on the decode; reused = pushed tokens the
decode already held."""
import gzip, re, sys
def window(n):
    for line in open(f"stall/{n}.collect.txt", errors="replace"):
        m = re.search(r"timed window (\d\d:\d\d:\d\d) to (\d\d:\d\d:\d\d)", line)
        if m: return m.group(1), m.group(2)
def series(path, tag, rank):
    out = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if tag not in line or rank not in line[:60]: continue
            kv = dict((k, int(v)) for k, v in re.findall(r"(\w+)=(\d+)", line.split(tag, 1)[1]))
            if kv: out.append((line[12:20], kv))
    return out
def delta(s, a, b, keys):
    at = lambda t: next((kv for ts, kv in reversed(s) if ts <= t), {})
    x, y = at(a), at(b)
    return {k: y.get(k, 0) - x.get(k, 0) for k in keys}
for n in sys.argv[1:]:
    a, b = window(n)
    rec = delta(series(f"stall/{n}.prefill.gz", "[dram-offload] recall", " TP0 "), a, b, ["offers", "pulls", "pulled_tokens", "filtered_offers", "adopted_backup_tokens", "skipped_local_host"])
    psh = delta(series(f"stall/{n}.prefill.gz", "[dram-offload] push", " TP0 "), a, b, ["started", "stored", "declined", "tail_pushes", "tail_pages_skipped", "prefix_missing"])
    lnd = delta(series(f"stall/{n}.decode.gz", "[dram-offload] landing", " TP0 "), a, b, ["received", "landed", "landed_tokens", "reused_tokens", "prefix_missing"])
    M = lambda v: "%.1fM" % (v / 1e6)
    print(f"{n} ({a} to {b}): pulls {rec['pulls']} of {rec['offers']} offers ({rec['filtered_offers']} offers filtered as redundant); pulled {M(rec['pulled_tokens'])}, of which still on the prefill's device {M(rec['adopted_backup_tokens'])} ({100 * rec['adopted_backup_tokens'] / max(rec['pulled_tokens'], 1):.0f}%), recovered {M(rec['pulled_tokens'] - rec['adopted_backup_tokens'])}")
    print(f"   pushes started {psh['started']}, stored {psh['stored']}, declined {psh['declined']}; tail pushes {psh['tail_pushes']} skipping {M(psh['tail_pages_skipped'] * 256)}; decode landed new {M(lnd['landed_tokens'])}, already held {M(lnd['reused_tokens'])} ({100 * lnd['reused_tokens'] / max(lnd['reused_tokens'] + lnd['landed_tokens'], 1):.0f}% of what was pushed)")
