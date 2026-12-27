"""storesize.py <run> <timed start HH:MM:SS> [seconds=3600]: is the decode stage store of a pipeline prefill large enough,
and split well between pages and windows?

1. From the live trace, per quarter of the timed phase: prompt tokens the prefill computed although the decode it asked still
   held their Full KV, but no sliding window to resume from.
2. Replays every push and offer of the run, in log order, through the tree's real StageLayoutStore (the pages of each prompt
   come from the public traces) and compares the answers with the log.
3. The same replay with other sizes: SIZES="GB:ratio,..." (SGLANG_PD_OFFLOAD_STAGE_STORE_GB and
   SGLANG_PD_OFFLOAD_STAGE_PAGES_PER_WINDOW_PAGE); "72:12h" sizes by the host's budget, as fork draft #15 does, instead of by
   the largest rank. First order only: the pushes stay those of the run.

Needs SGLANG_PD_OFFLOAD_TRACE=1 on both engines. Reads $BASE/perreq/<run>.jsonl (client export), $BASE/stall/<run>.prefill.gz,
.decode.gz, .decode2.gz ..., $TRACES (kvcauses.py --traces) and the store of $TREE.
WINDOW_MIB: bytes of one window page on the decode rank that hosts the last stage (its draft included): 7 for Muse Spark, 1 MiB
a Full page. Python 3.8 is enough."""
import bisect, collections, glob, gzip, importlib.util, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kvcauses as K

PAGE, WIN, STRIDE = 256, 8, int(os.environ.get("STRIDE", 32768)) // 256
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
fields = lambda l: dict(x.split("=", 1) for x in l.split() if "=" in x)


def trace_lines(path, rank):
    for l in gzip.open(path, "rt", errors="ignore"):
        if "[dram-offload-trace] ev=" in l and f" {rank} " in l[:40]:
            name, _, rest = l.split("ev=", 1)[1].partition(" ")
            yield sec(l[12:20]), name, fields(rest)


class Run:
    def __init__(self, run):
        stall = f"{K.BASE}/stall/{run}"
        self.requests, self.rooms, self.own = [], {}, {}
        trace, by = K.Trace(), collections.defaultdict(list)
        for l in K.export(run):
            r = json.loads(l); m = r["metadata"]; p, e = int(K.value(r, "usage_prompt_tokens")), trace.entry(m)
            if not p or e is None or "h" not in e: continue
            s = m["request_start_ns"] / 1e9 % 86400
            self.requests.append(dict(s=s, f=s + K.value(r, "time_to_first_token") / 1e3, p=p, h=e["h"], tr=m["source_trace_id"], scale=p / e["in"]))
        self.requests.sort(key=lambda r: r["s"]); self._pages()
        for i, r in enumerate(self.requests): by[r["p"]].append(i)
        for t, ev, k in trace_lines(stall + ".prefill.gz", "PP0"):
            if ev == "bootstrap": self.rooms[k["room"]] = dict(boot=t, sid=k["sid"], p=int(k["prompt"]), recalled=int(k.get("recalled", 0)))
            elif ev == "recall_eval": self.own[k.get("room")] = int(k["device"]) + int(k["host"])
            elif ev == "admit" and k["room"] in self.rooms: self.rooms[k["room"]].setdefault("admit", (t, int(k["device"]) + int(k["host"])))
        used = set()
        for q in sorted(self.rooms.values(), key=lambda q: q["boot"]):
            c = [i for i in by.get(q["p"], []) if i not in used and self.requests[i]["s"] <= q["boot"] + 1.5 and self.requests[i]["f"] >= q.get("admit", (q["boot"],))[0] - 1.5]
            if c: q["req"] = max(c, key=lambda i: self.requests[i]["s"]); used.add(q["req"])
        self.sessions = collections.defaultdict(list)
        for q in self.rooms.values():
            if "req" in q and "admit" in q: self.sessions[q["sid"]].append((q["admit"][0], q["req"]))
        for v in self.sessions.values(): v.sort()
        self.calls, unknown = [], {}
        for path in sorted(glob.glob(stall + ".decode*.gz")):
            # Archived .first.gz and .latest.gz are snapshots of the same
            # role. Replay the canonical merged file only, once per decoder.
            if not re.fullmatch(r"\.decode[0-9]*\.gz", path[len(stall):]):
                continue
            calls = []
            for t, ev, k in trace_lines(path, "TP0"):
                if ev == "store_offer" and "landing_pages" in k: calls.append(("offer", k["room"], int(k["stored_pages"]), int(k["resumable_pages"])))
                elif ev == "store_push" and k["result"] == "stored": calls.append(("push", *self._branch(t, k["sid"], int(k["len"]) // PAGE, int(k.get("windows", 1)), unknown)))
            self.calls.append(calls)
        print(f"{len(self.requests):,} client requests, {len(self.rooms):,} rooms, {sum('req' not in q for q in self.rooms.values())} without a client request; pushes {[sum(c[0] == 'push' for c in C) for C in self.calls]}, offers {[sum(c[0] == 'offer' for c in C) for C in self.calls]}")

    def _pages(self):
        """A name for every page of every prompt: a prompt shares its beginning with the earlier prompt of its trace that shares most."""
        family, fresh = collections.defaultdict(list), 0
        for r in self.requests:
            n, best, src = r["p"] // PAGE, 0, None
            for q in family[r["tr"]]:
                k = min(int(K.shared(r["h"], q["h"]) * 64 * r["scale"]) // PAGE, n, len(q["d"]))
                if k > best: best, src = k, q
            r["d"] = (src["d"][:best] if src else []) + list(range(fresh, fresh + n - best)); fresh += n - best; family[r["tr"]].append(r)

    def _branch(self, t, sid, pages, windows, unknown):
        """(pages, ends of the windows) of a pushed branch: the last prompt of the session that ends there, or passes there."""
        ids = [i for a, i in self.sessions.get(sid, []) if a <= t + 1]; long = [i for i in ids if len(self.requests[i]["d"]) >= pages]
        if long: d = self.requests[([i for i in long if len(self.requests[i]["d"]) == pages] or long)[-1]]["d"][:pages]
        else:
            old = unknown.get(sid, []); d = unknown[sid] = old[:pages] + [(sid, t, x) for x in range(pages - len(old))]
        ends = set()
        for i in ids:                                  # where an earlier prompt of the path ended
            x = self.requests[i]["d"]
            if WIN <= len(x) < pages and x[-1] == d[len(x) - 1]: ends.add(len(x))
        far, near = [], [e for e in sorted(ends) if pages - e < WIN]
        for e in sorted(ends):                         # the last of each resume stride (_windows_inside)
            if pages - e < WIN: continue
            if far and (e - 1) // STRIDE == (far[-1] - 1) // STRIDE: far.pop()
            far.append(e)
        out = (far + near)[-(windows - 1):] if windows > 1 else []
        have = {(e - 1) // STRIDE for e in out}
        for j in range((pages - WIN - 1) // STRIDE - 1, -1, -1):   # more were pushed: chunk ends of a prompt computed whole
            if len(out) >= windows - 1: break
            if j not in have: out.append((j + 1) * STRIDE)
        return d, sorted(out) + [pages]

    def held_without_window(self, t0, seconds):
        said = {c[1]: c for C in self.calls for c in C if c[0] == "offer"}; Q = collections.defaultdict(collections.Counter)
        for room, q in self.rooms.items():
            if "admit" not in q or not 0 <= q["admit"][0] - t0 < seconds: continue
            c, found, x = said.get(room), q["admit"][1], Q[(q["admit"][0] - t0) // 900]
            lost = max(0, c[2] * PAGE - max(found, c[3] * PAGE)) if c else 0
            x["requests"] += 1; x["computed"] += q["p"] - found; x["lost"] += lost; x["n"] += lost > 1024
        print("| minutes | requests | tokens computed | of them held by the asked decode without a window |\n|---|---:|---:|---:|")
        for i in sorted(Q): x = Q[i]; print(f"| {15*i}-{15*i+15} | {x['requests']:,} | {x['computed']/1e6:.1f}M | {x['lost']/1e6:.2f}M = {x['lost']/x['computed']:.1%} ({x['n']} requests) |")

    def replay(self, mod, calls, pages, windows):
        st = mod.StageLayoutStore(page_size=PAGE, pages=pages, window_pages=WIN, windows=windows, resume_stride_pages=STRIDE); out = {}
        for c in calls:
            if c[0] == "push":
                tok = Tokens(c[1])
                if st.retain("", tok, with_window=True): continue
                landing = st.reserve("", tok, with_window=True, window_ends=c[2])
                if landing is not None: st.commit(landing)
            elif "req" in self.rooms.get(c[1], {}):
                tok = Tokens(self.requests[self.rooms[c[1]]["req"]]["d"]); x = st.explain("", tok); st.match("", tok); out[c[1]] = (x["stored_pages"], x["resumable_pages"], c[2], c[3])
        return st, out

    def computed(self, offers, t0, seconds):
        """Tokens computed: per request the more of what the prefill had itself and what its decode could offer."""
        total = 0
        for room, q in self.rooms.items():
            if "admit" not in q or not 0 <= q["admit"][0] - t0 < seconds: continue
            own = self.own.get(room, 0) if q["recalled"] else q["admit"][1]; off = min(offers.get(room, (0, 0))[1], q["p"] // PAGE) * PAGE
            total += q["p"] - (off if off - own >= 2048 else own)
        return total


class Tokens:
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d) * PAGE


def load_store(tree):
    spec = importlib.util.spec_from_file_location("stage_store", tree + "/sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py")
    m = importlib.util.module_from_spec(spec); sys.modules["stage_store"] = m; spec.loader.exec_module(m)
    m._page_digests = lambda scope, tokens, page_size: tokens.d
    return m


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    t0, seconds = sec(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3600
    R, mod = Run(sys.argv[1]), load_store(os.environ["TREE"]); R.held_without_window(t0, seconds)
    live = sum(q["p"] - q["admit"][1] for q in R.rooms.values() if "admit" in q and 0 <= q["admit"][0] - t0 < seconds)
    print(f"\ncomputed in the log: {live/1e6:.1f}M\n| store GB a rank | pages a window page | pages | windows | GiB a decode, all ranks | computed | against the first |\n|---:|---:|---:|---:|---:|---:|---:|"); first = None
    for x in os.environ.get("SIZES", "72:16,72:12,75:12,92:16,92:12,92:10").split(","):
        gb, ratio = float(x.split(":")[0]), int(x.split(":")[1].rstrip("h")); w = int(os.environ.get("WINDOW_MIB", 7))
        n, page, window = (8, 8, 7 * 3 + w) if x.endswith("h") else (1, 1, w)
        pages, windows = mod.size_store(budget_bytes=int(n * gb * 2**30), page_bytes=page * 2**20, window_page_bytes=window * 2**20, window_pages=WIN, pages_per_window_page=ratio)
        offers, check = {}, collections.Counter()
        for calls in R.calls:
            st, out = R.replay(mod, calls, pages, windows); offers.update(out)
            for s, r, ls, lr in out.values(): check["n"] += 1; check["stored"] += abs(s - ls) <= 1; check["resumable"] += abs(r - lr) <= 1; check["replay"] += r; check["log"] += lr
        total = R.computed(offers, t0, seconds); note = ""
        if first is None: first = total; note = f"\n\nThe first row against the log: stored pages within one in {check['stored']/check['n']:.0%} of {check['n']:,} offers, resumable pages in {check['resumable']/check['n']:.0%}, resumable tokens {check['replay']*PAGE/1e6:.0f}M against {check['log']*PAGE/1e6:.0f}M"
        print(f"| {gb:g} | {ratio} | {pages:,} | {windows} | {(8 * pages + WIN * (7 * 3 + w) * windows)/1024:.0f} | {total/1e6:.1f}M | {total/first-1:+.1%} |", flush=True)
        if note: keep = note
    print(keep)
