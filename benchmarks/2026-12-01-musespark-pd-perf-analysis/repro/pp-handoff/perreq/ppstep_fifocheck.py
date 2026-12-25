"""ppstep_fifocheck.py <log gz>: check the FIFO pairing against the in-flight count each device line carries.
Prints, per device, how often the queue length after a Start/Complete differs from the logged count, for two
parsers: 'any' (finds the I line anywhere in a text line) and 'linestart' (only lines that begin with I)."""
import sys, re, gzip, collections
f = sys.argv[1]
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+(\d+) tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?: [+-]+in_flight_computations_count_: (\d+)')
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
for mode in ('any', 'linestart'):
    q = collections.Counter(); bad = collections.Counter(); n = collections.Counter(); first = {}; unm = 0; mx = collections.Counter()
    for l in gzip.open(f, 'rt', errors='ignore'):
        if 'Executables' not in l: continue
        if mode == 'linestart':
            if l[:1] != 'I': continue
            i = 0
        else:
            i = l.find('I1223 ')
            if i < 0: continue
        m = rx.match(l[i:])
        if not m:
            unm += 1; continue
        d = m.group(3); c = int(m.group(6))
        if m.group(4) == 'Start': q[d] += 1
        elif q[d] > 0: q[d] -= 1
        n[d] += 1
        if q[d] != c:
            bad[d] += 1; first.setdefault(d, m.group(1)); mx[d] = max(mx[d], q[d] - c)
    print(mode, 'unmatched device lines', unm)
    for d in sorted(n): print('  ', d, 'events', n[d], 'queue != logged count', bad[d], 'first at', first.get(d), 'max excess', mx[d])
