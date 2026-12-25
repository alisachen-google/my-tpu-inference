"""progtime.py <diag-decode.txt.gz> <HH:MM:SS start> <HH:MM:SS end> [device=0x0x0_TC0] [top=14]: device time by
program on one device of an engine, from its execution events. The device runs its queue in order, so a program's
time is taken as the gap from the previous completion (or from the start event when nothing was in flight) to its
own completion. Prints each program's share of the window, launches and mean time, and the time per megakernel
step (window / launches of the most frequent megakernel program)."""
import gzip, re, sys, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
dev = sys.argv[4] if len(sys.argv) > 4 else "0x0x0_TC0"; top = int(sys.argv[5]) if len(sys.argv) > 5 else 14
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])
A, B = sec(a), sec(b)
rx = re.compile(r'^I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client\.cc:\d+\] \(' + re.escape(dev) + r'\)Executables(Start|Complete)(?:\(([^)]*)\))?: [+-]{2}in_flight_computations_count_: (\d+)')
T = collections.defaultdict(float); N = collections.Counter(); prev = None; idle = 0.0; first = last = None
for line in gzip.open(f, 'rt', errors='replace'):
    if 'in_flight_computations_count_' not in line: continue
    m = rx.match(line)
    if not m: continue
    s = sec(m.group(1))
    if s < A or s > B: continue
    t = s + int(m.group(2)) / 1e6; c = int(m.group(5))
    first = first if first is not None else t; last = t
    if m.group(3) == "Start":
        if c == 1:  # the device was empty: its time restarts here
            if prev is not None: idle += t - prev
            prev = t
        continue
    name = re.sub(r'_split\d+', '', m.group(4) or "?")
    if prev is not None: T[name] += t - prev
    N[name] += 1; prev = t
tot = last - first
print(f"window {tot:.0f} s on {dev}; device empty {100 * idle / tot:.1f}%")
print("| Program | Share of the window | Launches | Mean time (ms) |"); print("|---|---|---|---|")
for name, x in sorted(T.items(), key=lambda kv: -kv[1])[:top]:
    print(f"| `{name}` | {100 * x / tot:.1f}% | {N[name]:,} | {1000 * x / N[name]:.2f} |")
rest = sorted(T.items(), key=lambda kv: -kv[1])[top:]
if rest: print(f"| {len(rest)} others | {100 * sum(x for _, x in rest) / tot:.1f}% | {sum(N[n] for n, _ in rest):,} | |")
