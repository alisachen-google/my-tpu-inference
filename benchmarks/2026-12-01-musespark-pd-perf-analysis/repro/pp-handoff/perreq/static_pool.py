"""static_pool.py <dir> <patched run> <control run>...: is a static test's loss more than the spread between equal runs, and is the
cached KV intact? Reads <dir>/<run>.txt, the client logs of the static long-prompt test (lines PDBENCH {...}).
At temperature 0 two equal runs still differ in part of their answers, because batches form differently. Wrong KV would make the
patched run agree with the controls less often than the controls agree with each other. Rounds of a document continue one
conversation, so the tests are over documents."""
import itertools, json, random, sys
ph = [f"long{k}" for k in range(1, 7)]
d, test, ctl = sys.argv[1], sys.argv[2], sys.argv[3:]; arms = [test] + ctl
def load(a):
    out = {}
    for l in open(f"{d}/{a}.txt", errors="ignore"):
        if 'PDBENCH {"kind":"row"' in l:
            r = json.loads(l.split("PDBENCH ", 1)[1]); out[r["phase"], r["i"]] = r
    return out
R = {a: load(a) for a in arms}; N = 1 + max(i for p, i in R[test] if p == "long1"); D = range(N)
assert all(R[a]["long1", i]["prompt"] == R[test]["long1", i]["prompt"] for a in ctl for i in D), "the runs do not share their documents"
right = lambda a, p, i: R[a][p, i]["score"].count("R"); same = lambda x, y, p, i: R[x][p, i]["answer"] == R[y][p, i]["answer"]
capped = {(p, i) for a in arms for p in ph for i in D if R[a][p, i]["finish"] != "stop"}
print("| run | right, round 1 | right, rounds 2-6 | outputs cut at the limit |\n|---|---:|---:|---:|")
for a in arms: print(f"| {a} | {sum(right(a,ph[0],i) for i in D)} | {sum(right(a,p,i) for p in ph[1:] for i in D)} | {sum(R[a][p,i]['finish']!='stop' for p in ph for i in D)} |")
pairs = list(itertools.combinations(ctl, 2)); mean = lambda v: sum(v) / len(v)
print(f"\n| identical answers, of {N} | " + " | ".join(f"round {k}" for k in range(1, 7)) + " |\n|---|" + "---:|" * 6)
print("| two controls, mean | " + " | ".join(f"{mean([sum(same(x,y,p,i) for i in D) for x,y in pairs]):.1f}" for p in ph) + " |")
print("| patched and a control, mean | " + " | ".join(f"{mean([sum(same(test,y,p,i) for i in D) for y in ctl]):.1f}" for p in ph) + " |\n")
def perm(rows, n=100000):
    """rows: per document one function value per run being 'the odd one'. One-sided: how often is a random run at least as low?"""
    t = sum(r[0] - mean(r[1:]) for r in rows); rnd = random.Random(1); k = 0
    for _ in range(n):
        s = 0
        for r in rows: j = rnd.randrange(len(r)); s += r[j] - (sum(r) - r[j]) / (len(r) - 1)
        k += s <= t + 1e-9
    return t, k / n
agree = [[sum(same(a, b, p, i) for p in ph[1:] for b in arms if b != a) / len(ctl) for a in arms] for i in D]
t, p = perm(agree); print(f"agreement with the other runs, rounds 2-6, patched minus the controls' mean: {t:+.1f} of {5*N} answers, one-sided p {p:.2f}")
for name, skip in (("all outputs", set()), ("without the document-rounds that any run cut at the limit", capped)):
    t, p = perm([[sum(right(a, q, i) for q in ph[1:] if (q, i) not in skip) for a in arms] for i in D]); print(f"right values, rounds 2-6, {name}: patched {t:+.1f} against the controls' mean, one-sided p {p:.2f}")
print(f"outputs cut at the limit: controls {sum(R[a][p,i]['finish']!='stop' for a in ctl for p in ph for i in D)} of {len(ctl)*6*N}, patched {sum(R[test][p,i]['finish']!='stop' for p in ph for i in D)} of {6*N}")
