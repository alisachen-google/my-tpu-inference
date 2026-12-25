"""stepgaps.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [device=0x0x0_TC0]: where one device of the decode
sits empty. Takes the time from each completion with nothing in flight to the next start on that device and sorts
those empty spans by length. Spans of 0.2 s or more (no decode step at all) are split by what the decode's last
'Decode batch' line before the span reported: requests waiting for pre-allocation (the prefill is late), a transfer
in flight and none waiting, or nothing on the way (the client side is short), and by 5-minute slice of the window.
The device log has microsecond stamps; decstate.py reads whole seconds and carries a line forward, so it counts a
short idle span as the state before it."""
import gzip, re, sys, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
dev = sys.argv[4] if len(sys.argv) > 4 else "0x0x0_TC0"
def sec(t): h, m, s = t.split(":"); return int(h) * 3600 + int(m) * 60 + float(s)
A, B = sec(a), sec(b); W = B - A
rs = re.compile(r"^I\d+ (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client\.cc:\d+\] \(" + re.escape(dev) + r"\)ExecutablesStart")
rc = re.compile(r"^I\d+ (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client\.cc:\d+\] \(" + re.escape(dev) + r"\)ExecutablesComplete\(([^)]*)\): --in_flight_computations_count_: (\d+)")
rb = re.compile(r"^\[\d+-\d+-\d+ \d\d:\d\d:\d\d TP0 PID\d+\] Decode batch, #running-req: (\d+).*?#prealloc-req: (\d+), #transfer-req: (\d+)")
empty_since = None; spans = []; last = None; why = collections.Counter(); per = collections.Counter()
for l in gzip.open(f, "rt", errors="replace"):
    m = rs.match(l)
    if m:
        t = sec(m.group(1))
        if empty_since is not None and A <= t <= B:
            d = t - empty_since; spans.append(d)
            if d >= 0.2:
                k = ("nothing waiting or in transfer" if last in (None, (0, 0)) else
                     "a transfer in flight, none waiting" if last[0] == 0 else "requests waiting for pre-allocation")
                why[k] += d; per[int((empty_since - A) // 300)] += d
        empty_since = None; continue
    m = rc.match(l)
    if m:
        if int(m.group(3)) == 0: empty_since = sec(m.group(1))
        continue
    m = rb.match(l)
    if m: last = (int(m.group(2)), int(m.group(3)))
tot = sum(spans)
print(f"window {W:.0f} s on {dev}; empty {tot:.0f} s ({100 * tot / W:.1f}%) in {len(spans):,} spans")
print("| Empty span | Count | Seconds | Share of the window | Mean (ms) |"); print("|---|---|---|---|---|")
for lo, hi, name in ((0, 0.01, "under 10 ms"), (0.01, 0.2, "10 to 200 ms"), (0.2, 1, "0.2 to 1 s"), (1, 1e9, "over 1 s")):
    x = [s for s in spans if lo <= s < hi]
    print(f"| {name} | {len(x):,} | {sum(x):.0f} | {100 * sum(x) / W:.1f}% | {1000 * sum(x) / max(len(x), 1):.2f} |")
long = sum(why.values())
print(f"no decode step for 0.2 s or more: {long:.0f} s ({100 * long / W:.1f}% of the window)")
print("| The decode's last report before the span | Seconds | Share of the window |"); print("|---|---|---|")
for k, v in why.most_common(): print(f"| {k} | {v:.0f} | {100 * v / W:.1f}% |")
print("seconds by 5-minute slice:", " ".join(f"{k * 5}:{v:.0f}" for k, v in sorted(per.items()) if k >= 0))
