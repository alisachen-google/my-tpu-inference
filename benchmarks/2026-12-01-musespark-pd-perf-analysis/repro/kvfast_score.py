"""kvfast_score.py PAIRS N label=benchlog [label=benchlog ...]
Scores the KVVAL lines of a KV_VALIDATE run: each prompt asks for six known values; every asked item stated in
the kept output (reasoning included) is right or wrong. Round 1 is a fresh compute, round 2 is served from cache (cached= tokens)."""
import re, random, json, sys
PAIRS = int(sys.argv[1]); N = int(sys.argv[2])
ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
def truth(i):
    rng = random.Random(1000 + i); v = [rng.randrange(100000) for _ in range(PAIRS)]
    return {k: v[k] for k in ASK}
def load(path):
    rows = {}
    for l in open(path, errors='replace'):
        m = re.search(r'KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$', l.strip())
        if m:
            try: text = json.loads(m.group(6))
            except Exception: text = m.group(6)
            rows[(m.group(1), int(m.group(2)))] = (m.group(3), m.group(4), float(m.group(5)), text)
        elif 'KVVAL' in l and 'ERROR' in l:
            m = re.search(r'KVVAL (round\d) (\d+) ERROR', l)
            if m: rows[(m.group(1), int(m.group(2)))] = None
    return rows
def score(text, t):
    # The reasoning usually fills the token budget, so statements anywhere in the kept text count
    # (the log keeps the last 1,200 characters); the last statement of an item wins.
    ans = text; got = {}
    for m in re.finditer(r'item(\d+)\s*=\s*(\d+)', ans): got[int(m.group(1))] = int(m.group(2))
    return (sum(1 for k in ASK if got.get(k) == t[k]), sum(1 for k in ASK if k in got and got[k] != t[k]),
            sum(1 for k in ASK if k not in got), got)
res = {}
for arg in sys.argv[3:]:
    label, path = arg.split('=', 1); rows = load(path); res[label] = rows
    for rnd in sorted({k[0] for k in rows}):
        R = W = M = n = err = 0; cached = []; ptok = []; secs = []; bad = []
        for i in range(N):
            r = rows.get((rnd, i), 'absent')
            if r == 'absent': continue
            if r is None: err += 1; continue
            a, b, c, got = score(r[3], truth(i)); R += a; W += b; M += c; n += 1
            cached.append(int(r[1]) if r[1].isdigit() else 0); ptok.append(int(r[0]) if r[0].isdigit() else 0); secs.append(r[2])
            if b: bad.append((i, {k: got[k] for k in ASK if k in got and got[k] != truth(i)[k]}))
        if n or err:
            print(f"{label:22s} {rnd}: prompts {n} (errors {err}), prompt tokens mean {sum(ptok)/max(n,1):.0f}, cached mean {sum(cached)/max(n,1):.0f}, secs mean {sum(secs)/max(n,1):.1f} | right {R} wrong {W} missing {M} | wrong: {bad}")
labels = list(res)
if len(labels) >= 2:
    a, b = res[labels[0]], res[labels[1]]
    for rnd in sorted({k[0] for k in rows}):
        same = sum(1 for i in range(N) if a.get((rnd, i)) and b.get((rnd, i)) and a[(rnd, i)][3] == b[(rnd, i)][3])
        both = sum(1 for i in range(N) if a.get((rnd, i)) and b.get((rnd, i)))
        print(f"{labels[0]} vs {labels[1]} {rnd}: identical answers {same} of {both}")
# Pooled over the rounds served from cache (every round but round1), a label may be given more than once
# (label=log label=log2 pools the runs under one label would overwrite, so name them a1, a2 and pass POOL below).
# POOL: labels sharing a prefix up to the first digit are pooled ("control1", "control2" -> "control").
def pooled(labels_):
    R = W = M = F = 0; low = 0; n = 0
    for lb in labels_:
        for (rnd, i), r in res[lb].items():
            if rnd == "round1" or i >= N: continue
            if r is None: F += 1; continue
            a, b, c, _ = score(r[3], truth(i)); R += a; W += b; M += c; n += 1; low += (a <= 2)
    return R, W, M, F, n, low
groups = {}
for lb in labels: groups.setdefault(lb.rstrip("0123456789"), []).append(lb)
print("\n| Cached rounds, pooled | Runs | Prompts | Failed | Right of asked | Wrong of stated | Not stated of asked | Prompts with 2 or fewer right |")
print("|---|---|---|---|---|---|---|---|")
for g, ls in groups.items():
    R, W, M, F, n, low = pooled(ls); asked = max(R + W + M, 1)
    print(f"| {g} | {len(ls)} | {n} | {F} | {R} of {asked} ({100*R/asked:.1f}%) | {W} of {R+W} ({100*W/max(R+W,1):.1f}%) | {M} ({100*M/asked:.1f}%) | {low} ({100*low/max(n,1):.1f}%) |")
