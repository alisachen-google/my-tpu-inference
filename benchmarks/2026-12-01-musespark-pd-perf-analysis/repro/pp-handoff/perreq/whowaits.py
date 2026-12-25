"""whowaits.py <export.jsonl> <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> [bound=16384]: in each state
of the decode, the requests waiting for a first token (time average), split by their uncached prompt tokens on the
prefill (the client's prompt tokens minus cached tokens): at most `bound` (warm on the prefill) or more (cold)."""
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
state = {}; run = {}; last = None; lt = None
for t in range(A, B + 1):
    if t in D: v = D[t]; n = len(v); last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v)); lt = t
    if last is None: continue
    r, p, x = last
    if t - lt > 5: r = 0
    state[t] = "at cap" if r >= cap - 0.5 else "below cap, requests waiting for pre-allocation" if p > 0 else "below cap, transfers in flight, none waiting" if x > 0 else "below cap, nothing on the way"
    run[t] = r
warm = collections.Counter(); cold = collections.Counter(); wtok = collections.Counter(); ctok = collections.Counter(); wprompt = collections.Counter()
for line in open(ex):
    try: r = json.loads(line)
    except ValueError: continue
    m, d = r["metadata"], r.get("metrics") or {}
    if m.get("benchmark_phase") != "profiling": continue
    s = datetime.datetime.utcfromtimestamp(m["request_start_ns"] / 1e9); t0 = s.hour * 3600 + s.minute * 60 + s.second
    ttft = d.get("time_to_first_token", {}).get("value")
    t1 = t0 + int((ttft / 1e3) if ttft is not None else (m["request_end_ns"] - m["request_start_ns"]) / 1e9)
    p = d.get("usage_prompt_tokens", {}).get("value", 0); un = p - d.get("usage_prompt_cache_read_tokens", {}).get("value", 0)
    for t in range(max(t0, A), min(t1, B) + 1):
        if un <= bound: warm[t] += 1; wtok[t] += un; wprompt[t] += p
        else: cold[t] += 1; ctok[t] += un
S = collections.defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0.0])
for t, k in state.items():
    s = S[k]; s[0] += 1; s[1] += warm[t]; s[2] += cold[t]; s[3] += wtok[t]; s[4] += ctok[t]; s[5] += wprompt[t]; s[6] += run[t]
tot = sum(s[0] for s in S.values())
print("| Decode state | Share of the phase | Decode running | Waiting for a first token: warm on the prefill | their uncached tokens each | their prompt each | Waiting: cold on the prefill | their uncached tokens each |"); print("|---|---|---|---|---|---|---|---|")
for k, s in sorted(S.items()):
    n = s[0]; print(f"| {k} | {n/tot*100:.1f}% | {s[6]/n:.1f} | {s[1]/n:.1f} | {s[3]/max(s[1],1)/1e3:.1f}K | {s[5]/max(s[1],1)/1e3:.0f}K | {s[2]/n:.1f} | {s[4]/max(s[2],1)/1e3:.0f}K |")
