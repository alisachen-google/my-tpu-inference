"""kvcauses.py <run> [...]: every computed prompt token of an AgentX run by cause.
Reads perreq/<run>.jsonl (client export), stall/<run>.prefill.gz (the prefill's "Recompute diag" lines: its state at a request's
admission) and TRACES, a pickle of the replayed traces with their block hashes (made by kvcauses.py --traces, below).
  new          no earlier request of the run had it
  text differs an earlier request had the same blocks and was used in the last 120 s, and the server still found less of its Full
               KV: the replay client words a fork's context differently
  no window    the server had the Full KV but no sliding window to resume from
  in prefill   a sibling admitted earlier was still computing it
  evicted      it had been cached, and its last use is over 120 s ago
In brackets: requests that computed more than 1,024 tokens for that cause.
Make TRACES once from the trace dataset (JSON lines on stdin), keeping the conversations of the given runs:
  <cat the dataset's .jsonl> | kvcauses.py --traces <run> [...]"""
import collections, gzip, json, os, pickle, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.environ.get("BASE", os.path.dirname(HERE))  # holds perreq/ and stall/
TRACES = os.environ.get("TRACES", os.path.join(HERE, "traces.pkl"))
CAUSES = ("new", "text differs", "no window", "in prefill", "evicted", "rounding")
export = lambda run: open(f"{BASE}/perreq/{run}.jsonl")
value = lambda r, k: (r["metrics"].get(k) or {}).get("value") or 0


def make_traces(runs):
    ids = {json.loads(l)["metadata"]["source_trace_id"] for run in runs for l in export(run)}

    def runs_of(h):  # block ids as [first, length] of consecutive ones
        out = []
        for x in h:
            if out and x == out[-1][0] + out[-1][1]: out[-1][1] += 1
            else: out.append([x, 1])
        return tuple(map(tuple, out))

    def compact(r):
        d = {k: v for k, v in r.items() if k not in ("hash_ids", "requests", "tool_tokens", "system_tokens")}
        if "hash_ids" in r: d["h"] = runs_of(r["hash_ids"])
        if "requests" in r: d["requests"] = [compact(q) for q in r["requests"]]
        return d

    kept = {}
    for raw in sys.stdin.buffer:
        m = re.match(rb'\{"id":\s*"([0-9a-f]+)"', raw); i = m[1].decode() if m else json.loads(raw)["id"]
        if i in ids: t = json.loads(raw); kept[i] = {"requests": [compact(r) for r in t["requests"]]}
    pickle.dump(kept, open(TRACES, "wb")); print(f"kept {len(kept)} of {len(ids)} conversations")


class Trace:
    """Which request of the trace a client request replays."""

    def __init__(self): self.t, self.known = pickle.load(open(TRACES, "rb")), {}

    def streams(self, tr, o):
        """A sub-agent group: its main stream (the largest family by first block) and the one-shot requests ('aux')."""
        if (tr, o) not in self.known:
            q = self.t[tr]["requests"][o]["requests"]; fam = collections.defaultdict(list)
            for i, x in enumerate(q): fam[x["h"][0][0] if x.get("h") else None].append(i)
            main = fam[max(fam, key=lambda z: (len(fam[z]), q[fam[z][0]]["in"]))]; self.known[tr, o] = main, [i for i in range(len(q)) if i not in set(main)]
        return self.known[tr, o]

    def entry(self, m):
        tr, o = m["source_trace_id"], m["source_outer_idx"]
        if tr not in self.t: return None
        x = self.t[tr]["requests"][o]
        if "requests" not in x: return x
        main, aux = self.streams(tr, o); q = re.search(r":aux:(\d+)$", m["conversation_id"])
        L, j = (aux, int(q[1]) + m["turn_index"]) if q else (main, m["turn_index"])
        return x["requests"][L[j]] if j < len(L) else None


def shared(a, b):
    """Blocks two requests have in common from the start."""
    n = 0
    for (x, p), (y, q) in zip(a, b):
        if x != y: break
        n += min(p, q)
        if p != q: break
    return n


DIAG = re.compile(r"\[\S+ (\d\d):(\d\d):(\d\d) ((?:\w+ )*?)PID\d+\] Recompute diag: rid=(\S+) isl=(\d+) waited=[\d.]+s full_kv_hit=(\d+) ")


def admissions(run):
    """prompt length -> [(second, Full KV found)] of each request's first admission, one rank."""
    first, rank = {}, None
    for l in gzip.open(f"{BASE}/stall/{run}.prefill.gz", "rt", errors="ignore"):
        m = DIAG.match(l) if "Recompute diag: rid" in l else None
        if not m: continue
        rank = rank or m[4]
        if m[4] == rank: first.setdefault(m[5], (int(m[1]) * 3600 + int(m[2]) * 60 + int(m[3]), int(m[6]), int(m[7])))
    by = collections.defaultdict(list)
    for t, isl, hit in first.values(): by[isl].append((t, hit))
    return by


def split(run, trace, observe=None):
    R = []
    for l in export(run):
        r = json.loads(l); m = r["metadata"]
        if m["was_cancelled"]: continue
        p, e = int(value(r, "usage_prompt_tokens")), trace.entry(m)
        if not p or e is None or "h" not in e: continue
        s = m["request_start_ns"] / 1e9
        R.append(dict(s=s, f=s + value(r, "time_to_first_token") / 1e3, e=m["request_end_ns"] / 1e9, p=p, c=int(value(r, "usage_prompt_cache_read_tokens")), h=e["h"], tr=m["source_trace_id"], scale=p / e["in"], timed=m["benchmark_phase"] == "profiling"))
    R.sort(key=lambda r: r["s"]); by = admissions(run); family = collections.defaultdict(list)
    for r in R:
        day = r["s"] % 86400; c = [x for x in by.get(r["p"], []) if day - 2 <= x[0] <= r["f"] % 86400 + 2]
        d = min(c, key=lambda x: abs(x[0] - day)) if c else None
        if observe is not None:
            r["candidates"] = len(c)
        r["found"] = min(d[1], r["p"]) if d else 0; r["a"] = r["s"] + max(0, d[0] + 0.99 - day) if d else r["s"]; family[r["tr"]].append(r)
    T = collections.Counter()
    for r in R:
        if not r["timed"]: continue
        flying = done = 0; last = None
        for q in family[r["tr"]]:
            if q is r or q["a"] > r["a"] or (q["a"] == r["a"] and q["s"] > r["s"]): continue
            n = min(int(shared(r["h"], q["h"]) * 64 * r["scale"]), r["p"])
            if q["f"] > r["a"]: flying = max(flying, n)
            elif n > done + 512: done, last = n, q["e"]
            elif n > done - 512 and last is not None: last = max(last, q["e"])
        computed, held = r["p"] - r["c"], max(r["c"], r["found"]); known = max(flying, done, held)
        x = {"new": r["p"] - known, "no window": held - r["c"], "in prefill": max(0, flying - max(done, held))}
        rest = known - held - x["in prefill"]; k = "rounding" if rest <= 1024 else "text differs" if r["a"] - last < 120 else "evicted"; x[k] = x.get(k, 0) + rest
        assert abs(sum(x.values()) - computed) <= 2, (computed, x)
        if observe is not None:
            observe(r["s"], r["e"], computed, r["candidates"], x.copy())
        T["requests"] += 1; T["computed"] += computed
        for k, v in x.items(): T[k] += v; T[k, "n"] += v > 1024
    return T


if __name__ == "__main__":
    if len(sys.argv) < 2: sys.exit(__doc__)
    if sys.argv[1] == "--traces": sys.exit(make_traces(sys.argv[2:]))
    trace, S = Trace(), collections.Counter(); print("| run | requests | computed | " + " | ".join(CAUSES) + " |\n|" + "---|" * (3 + len(CAUSES)))
    row = lambda name, T: print(f"| {name} | {T['requests']:,} | {T['computed']/1e6:.2f}M | " + " | ".join(f"{T[k]/T['computed']:.1%} ({T[k, 'n']})" for k in CAUSES) + " |", flush=True)
    for run in sys.argv[1:]: T = split(run, trace); S.update(T); row(run, T)
    if len(sys.argv) > 2: row("together", S)
