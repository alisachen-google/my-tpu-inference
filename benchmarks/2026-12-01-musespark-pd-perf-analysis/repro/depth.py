"""depth.py <a.jsonl> <b.jsonl>: is the prompt mix a function of how far a run gets into the conversation list?

Conversations are numbered in order of first appearance in run B (the run that gets further). For bins of that
order: requests per conversation and tokens per request in each run, and how many of the bin's conversations run
A reached at all.
"""
import collections, json, sys

def load(p):
    conv = collections.OrderedDict()
    rows = []
    for line in open(p):
        r = json.loads(line); m, d = r["metadata"], r["metrics"]
        if m.get("was_cancelled") or "input_sequence_length" not in d: continue
        rows.append((m["request_start_ns"], m["conversation_id"], m.get("benchmark_phase"),
                     d["input_sequence_length"]["value"] + d.get("output_sequence_length", {}).get("value", 0)))
    rows.sort()
    for t, c, ph, tok in rows:
        e = conv.setdefault(c, dict(first=t, n=0, tok=0, nall=0))
        e["nall"] += 1
        if ph == "profiling": e["n"] += 1; e["tok"] += tok
    return conv

A, B = load(sys.argv[1]), load(sys.argv[2])
order = list(B)
print(f"A: {len(A)} conversations seen, B: {len(B)}; A's conversations also in B: {sum(c in B for c in A)}")
ta = sum(e["tok"] for e in A.values()); na = sum(e["n"] for e in A.values())
tb = sum(e["tok"] for e in B.values()); nb = sum(e["n"] for e in B.values())
print(f"timed phase: A {na} requests, {ta/na/1e3:.1f}K tokens per request; B {nb} requests, {tb/nb/1e3:.1f}K")
sb = [B[c] for c in B if c in A]; so = [B[c] for c in B if c not in A]
for lab, s in (("B, conversations A also reached", sb), ("B, conversations A never reached", so)):
    n = sum(e["n"] for e in s); t = sum(e["tok"] for e in s)
    print(f"{lab}: {len(s)} conversations, {n} requests ({n/nb*100:.0f}%), {t/max(n,1)/1e3:.1f}K tokens per request, {n/max(len(s),1):.1f} requests per conversation")
print("| Conversations (order of first appearance in B) | B: requests each | B: tokens per request | Reached by A | A: requests each | A: tokens per request |")
print("|---|---|---|---|---|---|")
step = 100
for i in range(0, len(order), step):
    ids = order[i:i + step]
    n = sum(B[c]["n"] for c in ids); t = sum(B[c]["tok"] for c in ids)
    ia = [c for c in ids if c in A]; n2 = sum(A[c]["n"] for c in ia); t2 = sum(A[c]["tok"] for c in ia)
    print(f"| {i + 1} to {i + len(ids)} | {n/len(ids):.1f} | {t/max(n,1)/1e3:.0f}K | {len(ia)} | {(n2/len(ia) if ia else 0):.1f} | {(str(round(t2/n2/1e3))+'K') if n2 else ''} |")
