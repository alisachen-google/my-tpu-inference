"""decstate.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> <cap> <lanes>: the decode's seconds by state:
at its cap with requests waiting (the decode is the limit), below its cap with requests waiting for pre-allocation
(held back), below its cap with transfers in flight and nothing waiting (waiting on the prefill), below its cap with
nothing on the way (waiting on the client)."""
import gzip, re, sys
f, a, b, cap, L = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d)[^\]]*\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)')
by = {}
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if m and A <= sec(m.group(1)) <= B: by.setdefault(sec(m.group(1)), []).append(tuple(int(m.group(i)) for i in (2, 3, 4, 5)))
st = {"at cap, requests waiting": [0, 0.0], "at cap, none waiting": [0, 0.0], "below cap, requests waiting for pre-allocation": [0, 0.0],
      "below cap, transfers in flight, none waiting": [0, 0.0], "below cap, nothing on the way": [0, 0.0]}
tot = 0; last = None; last_t = None; inserver = 0.0; empty_all = 0.0
for t in range(A, B + 1):
    if t in by:
        v = by[t]; n = len(v); last = (sum(q[0] for q in v) / n, max(q[1] for q in v), max(q[2] for q in v), max(q[3] for q in v)); last_t = t
    if last is None: continue
    r, p, x, q = last
    # The decode logs a line every few steps (3 a second at cap 1, 1.3 at cap 16): a second with no line after a
    # second with no line is a decode that ran no step, whatever its last line said. (Was 5 s: at cap 1 the idle
    # spans, 2.8 s on average, counted as 'at cap'.)
    if t - last_t > 1: r = 0
    tot += 1; inserver += min(r, cap) + p + x + q; e = cap - min(r, cap); empty_all += e
    if r >= cap - 0.5: k = "at cap, requests waiting" if (p + q) > 0 else "at cap, none waiting"
    elif p > 0: k = "below cap, requests waiting for pre-allocation"
    elif x > 0: k = "below cap, transfers in flight, none waiting"
    else: k = "below cap, nothing on the way"
    st[k][0] += 1; st[k][1] += e
print(f"window {tot} s; lanes in the server on average {inserver/tot:.1f} of {L}; decode running mean {cap - empty_all/tot:.1f} of {cap}")
print("| Decode state | Share of the phase | Decode capacity empty in it |"); print("|---|---|---|")
for k, (n, e) in st.items(): print(f"| {k} | {n/tot*100:.1f}% | {e/(cap*tot)*100:.1f}% |")
