"""decbal.py <HH:MM:SS start> <HH:MM:SS end> <diag-decode.txt.gz> <diag-decode.txt.gz> ...: do the decodes of one run
sit empty at the same time, or does one sit empty while requests wait at another? Per decode and per second of the
window: stepping (its first chip completed a decode step in that second) and, from its last 'Decode batch' line of
that second, the requests it holds beyond the running ones: #queue-req (KV arrived, waiting for a slot),
#transfer-req (KV on the way, or the prefill still computing) and #prealloc-req. A decode that prints no line in a
second holds what its last line said only if that line is at most 1 s old; an idle decode prints none.
Prints each decode's idle share, and the idle decode-seconds split by what the OTHER decodes held in that second."""
import gzip, re, sys, collections
a, b, files = sys.argv[1], sys.argv[2], sys.argv[3:]
dev = "0x0x0_TC0"
def sec(t): h, m, s = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
A, B = int(sec(a)), int(sec(b)); W = B - A
rc = re.compile(r"^I\d+ (\d\d:\d\d:\d\d)\.\d+\s+\d+ tpu_pjrt_client\.cc:\d+\] \(" + re.escape(dev) + r"\)ExecutablesComplete\(unquant_")
rb = re.compile(r"^\[\d+-\d+-\d+ (\d\d:\d\d:\d\d) TP0 PID\d+\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)")
D = []
for f in files:
    step = [0] * W; rep = [None] * W
    for l in gzip.open(f, "rt", errors="replace"):
        if l[0] == "I":
            m = rc.match(l)
            if m:
                s = int(sec(m.group(1))) - A
                if 0 <= s < W: step[s] += 1
        elif l[0] == "[":
            m = rb.match(l)
            if m:
                s = int(sec(m.group(1))) - A
                if 0 <= s < W: rep[s] = tuple(int(x) for x in m.groups()[1:])  # running, prealloc, transfer, queue
    D.append((step, rep))
n = len(D)
def held(i, s):
    """(queue, transfer + prealloc) the decode holds beyond its running requests at second s, None if unknown."""
    for k in (s, s - 1):
        if 0 <= k < W and D[i][1][k] is not None:
            r = D[i][1][k]; return r[3], r[1] + r[2]
    return None
print(f"window {W} s, {n} decodes")
print("| Decode | Idle seconds (no step) | Share | Mean running while stepping | Seconds with a request waiting for a slot | Seconds with a transfer or pre-allocation waiting |"); print("|---|---|---|---|---|---|")
for i, (step, rep) in enumerate(D):
    idle = sum(1 for s in range(W) if step[s] == 0)
    run = [r[0] for r in rep if r is not None]
    q = sum(1 for r in rep if r is not None and r[3] > 0); t = sum(1 for r in rep if r is not None and r[1] + r[2] > 0)
    print(f"| {i} | {idle} | {100 * idle / W:.1f}% | {sum(run) / max(len(run), 1):.2f} | {q} ({100 * q / W:.1f}%) | {t} ({100 * t / W:.1f}%) |")
c = collections.Counter(); nidle = collections.Counter()
for s in range(W):
    idle = [i for i in range(n) if D[i][0][s] == 0]
    nidle[len(idle)] += 1
    for i in idle:
        others = [held(j, s) for j in range(n) if j != i and D[j][0][s] > 0]
        if any(o is not None and o[0] > 0 for o in others): c["another decode is stepping with a request waiting for a slot"] += 1
        elif any(o is not None and o[1] > 0 for o in others): c["another decode is stepping with a transfer or pre-allocation waiting"] += 1
        elif others: c["the other stepping decodes hold nothing beyond what runs"] += 1
        else: c["no decode is stepping"] += 1
tot = sum(c.values())
print(f"idle decode-seconds: {tot} of {n * W} ({100 * tot / (n * W):.1f}%)")
print("| What the other decodes held in that second | Decode-seconds | Share of all decode-seconds |"); print("|---|---|---|")
for k, v in c.most_common(): print(f"| {k} | {v} | {100 * v / (n * W):.1f}% |")
print("seconds by number of idle decodes:", " ".join(f"{k}:{v}" for k, v in sorted(nidle.items())))
