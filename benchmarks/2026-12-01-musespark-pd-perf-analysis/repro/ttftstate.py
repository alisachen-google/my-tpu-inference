"""ttftstate.py <export.jsonl> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> [short bound=16384]:
first-token waits of the requests that start in each state of the decode, by kind (short: at most `bound`
uncached prompt tokens), with the arrival rate in that state. Tells whether the decode's empty rows are short
turns that take long to arrive (a serving-order problem) or too few short turns arriving (a supply problem)."""
import gzip, json, re, sys, datetime, collections
ex, df, a, b, cap = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
bound = int(sys.argv[6]) if len(sys.argv) > 6 else 16384
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rd = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)\S* TP0[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)')
D = {}
for line in gzip.open(df, 'rt', errors='replace'):
    m = rd.match(line)
    if m and A <= sec(m.group(1)) <= B: D.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4)))
state = {}; last = None; lt = None; secs = collections.Counter()
for t in range(A, B + 1):
    if t in D: v = D[t]; n = len(v); last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v)); lt = t
    if last is None: continue
    r, p, x = last
    if t - lt > 5: r = 0
    k = "at cap" if r >= cap - 0.5 else "below cap, requests waiting for pre-allocation" if p > 0 else "below cap, transfers in flight, none waiting" if x > 0 else "below cap, nothing on the way"
    state[t] = k; secs[k] += 1
def pct(v, q):
    v = sorted(v); i = (len(v) - 1) * q / 100.0; lo = int(i); hi = min(lo + 1, len(v) - 1); return v[lo] + (v[hi] - v[lo]) * (i - lo)
R = collections.defaultdict(list)
for line in open(ex):
    try: r = json.loads(line)
    except ValueError: continue
    m, d = r["metadata"], r.get("metrics") or {}
    if m.get("benchmark_phase") != "profiling" or "time_to_first_token" not in d: continue
    ts = datetime.datetime.utcfromtimestamp(m["request_start_ns"] / 1e9); t = ts.hour * 3600 + ts.minute * 60 + ts.second
    if t not in state: continue
    p = d["usage_prompt_tokens"]["value"]; un = p - d.get("usage_prompt_cache_read_tokens", {}).get("value", 0)
    R[(state[t], "short" if un <= bound else "long")].append((d["time_to_first_token"]["value"] / 1e3, un))
print("| Decode state when the request starts | Share of the phase | Kind | Requests | Starts per second | Uncached tokens, mean | TTFT p25 | median | p75 | p90 |"); print("|---|---|---|---|---|---|---|---|---|---|")
tot = sum(secs.values())
for k in sorted(secs):
    for kind in ("short", "long"):
        v = R.get((k, kind), [])
        if not v: continue
        t = [x[0] for x in v]
        print(f"| {k} | {secs[k]/tot*100:.1f}% | {kind} | {len(v)} | {len(v)/secs[k]:.2f} | {sum(x[1] for x in v)/len(v):.0f} | {pct(t,25):.1f} s | {pct(t,50):.1f} s | {pct(t,75):.1f} s | {pct(t,90):.1f} s |")
