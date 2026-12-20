"""kvfast_subset.py PAIRS LO HI label=benchlog [label=benchlog ...]
Scores prompts LO..HI-1 of KV_VALIDATE runs by round, with kvfast_score.py's rules (an asked item stated in the
kept output is right or wrong; the last statement wins). With two logs of the same label prefix it also says how
many prompts' kept text is identical between them (same=<other label>)."""
import re, random, json, sys
PAIRS, LO, HI = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
def truth(i):
    rng = random.Random(1000 + i); v = [rng.randrange(100000) for _ in range(PAIRS)]
    return {k: v[k] for k in ASK}
def load(path):
    rows = {}
    for l in open(path, errors="replace"):
        m = re.search(r"KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$", l.strip())
        if m:
            try: text = json.loads(m.group(6))
            except Exception: text = m.group(6)
            rows[(m.group(1), int(m.group(2)))] = (int(m.group(4)) if m.group(4).isdigit() else 0, text)
    return rows
def score(text, t):
    got = {}
    for m in re.finditer(r"item(\d+)\s*=\s*(\d+)", text): got[int(m.group(1))] = int(m.group(2))
    return (sum(1 for k in ASK if got.get(k) == t[k]), sum(1 for k in ASK if k in got and got[k] != t[k]), sum(1 for k in ASK if k not in got))
runs = {}
for arg in sys.argv[4:]:
    label, path = arg.split("=", 1); runs[label] = load(path)
print(f"prompts {LO} to {HI - 1}, {6 * (HI - LO)} answers a round")
print("| Run | Round | Prompts | Cached tokens mean | Right | Wrong | Not stated | Right of asked | Wrong of stated |"); print("|---|---|---|---|---|---|---|---|---|")
tot = {}
for label, rows in runs.items():
    for rnd in sorted({k[0] for k in rows}):
        R = W = M = n = 0; cached = []
        for i in range(LO, HI):
            r = rows.get((rnd, i))
            if r is None: continue
            a, b, c = score(r[1], truth(i)); R += a; W += b; M += c; n += 1; cached.append(r[0])
        tot[(label, rnd)] = (R, W, M, n)
        print(f"| {label} | {rnd} | {n} | {sum(cached) / max(n, 1):,.0f} | {R} | {W} | {M} | {100 * R / max(6 * n, 1):.1f}% | {100 * W / max(R + W, 1):.1f}% |")
labels = list(runs)
for a in labels:
    for b in labels:
        if a < b:
            for rnd in sorted({k[0] for k in runs[a]}):
                same = sum(1 for i in range(LO, HI) if runs[a].get((rnd, i)) and runs[b].get((rnd, i)) and runs[a][(rnd, i)][1] == runs[b][(rnd, i)][1])
                print(f"{a} and {b}, {rnd}: kept text identical for {same} of {HI - LO} prompts")
