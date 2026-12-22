"""ppbusy.py <prefill log gz> <HH:MM:SS start> <HH:MM:SS end> [rank tag, default auto]: what each device of the
prefill did over the timed phase, from the device launch events (Start/Complete pairs, first in first out per
device). Per device: time with a forward program in flight (names with 'fwd' or starting 'unquant'), time with any
program in flight, and the rest (nothing in flight). Then the rank-0 batch lines: steps, new tokens, tokens found
on chips and on the host, sequences a step, the admission queue."""
import sys, re, gzip, collections
f, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
Q = collections.defaultdict(collections.deque); IV = collections.defaultdict(list)
BL = []; tag = sys.argv[4] if len(sys.argv) > 4 else None
for l in gzip.open(f, 'rt', errors='ignore'):
    if l[:1] == 'I':
        if 'Executables' not in l: continue
        m = rx.match(l)
        if not m: continue
        t = sec(m.group(1)); d = m.group(2)
        if m.group(3) == 'Start': Q[d].append(t)
        elif Q[d]:
            s = Q[d].popleft()
            if t >= A and s <= B: IV[d].append((max(s, A), min(t, B), re.sub(r'\d+', '#', m.group(4) or '').replace('tt_jit_', '')))
    elif 'Prefill batch' in l:
        h = l[:60]
        if tag is None: tag = ' PP0 ' if ' PP0 ' in h else ' TP0 EP0 '
        if tag not in h: continue
        t = sec(l[12:20])
        if not (A <= t <= B): continue
        g = lambda k: float(re.search(re.escape(k) + r': ([\d.]+)', l).group(1))
        BL.append((t, g('#new-seq'), g('#new-token'), g('#hbm-hit-token'), g('#host-hit-token'), g('#queue-req'), g('#bootstrap-req')))
def union(iv):
    iv = sorted(iv); tot = 0.0; cs = ce = None
    for s, e in iv:
        if cs is None: cs, ce = s, e
        elif s <= ce: ce = max(ce, e)
        else: tot += ce - cs; cs, ce = s, e
    if cs is not None: tot += ce - cs
    return tot
isf = lambda n: 'fwd' in n or n.startswith('unquant')
print(f'{f.split("/")[-1]}: window {T:.0f} s, rank tag{tag}')
print('| Device | Forward in flight | Any program in flight | Nothing in flight | Forward programs | Mean forward ms |')
print('|---|---|---|---|---|---|')
fs = []; anys = []
for d in sorted(IV):
    fw = [(s, e) for s, e, n in IV[d] if isf(n)]; uf = union(fw); ua = union([(s, e) for s, e, n in IV[d]])
    fs.append(uf / T); anys.append(ua / T)
    print(f'| {d} | {100 * uf / T:.1f}% | {100 * ua / T:.1f}% | {100 * (1 - ua / T):.1f}% | {len(fw)} | {1000 * sum(e - s for s, e in fw) / max(1, len(fw)):.0f} |')
print(f'mean over {len(fs)} devices: forward {100 * sum(fs) / len(fs):.1f}%, any program {100 * sum(anys) / len(anys):.1f}%; least busy device forward {100 * min(fs):.1f}%, most {100 * max(fs):.1f}%')
by = collections.Counter()
for d in IV:
    for s, e, n in IV[d]: by[n] += e - s
tot = sum(by.values())
print('program time summed over devices (launch to completion, overlaps counted twice):', ', '.join(f'{n} {100 * v / tot:.0f}%' for n, v in by.most_common(7)))
n = len(BL); new = sum(x[2] for x in BL); hbm = sum(x[3] for x in BL); host = sum(x[4] for x in BL); seqs = sum(x[1] for x in BL)
print(f'batch lines {n} ({n / T:.2f} a second): new tokens {new / 1e6:.1f}M = {new / T / 1e3:.1f}K a second of the phase, {new / max(1, n):.0f} a step; new sequences {seqs:.0f}; found on chips {hbm / 1e6:.1f}M, loaded from host {host / 1e6:.1f}M ({host / max(1, seqs) / 1e3:.0f}K a sequence)')
c = collections.Counter(min(8192, 1 << max(0, int(x[2]) - 1).bit_length()) for x in BL)
print('step sizes (new tokens, rounded up to a power of two): ' + ', '.join(f'<={k}: {100 * v / n:.0f}% of steps, {100 * sum(x[2] for x in BL if min(8192, 1 << max(0, int(x[2]) - 1).bit_length()) == k) / new:.0f}% of tokens' for k, v in sorted(c.items())))
print(f'admission queue (bootstrap) at a step: mean {sum(x[6] for x in BL) / n:.1f}, engine queue {sum(x[5] for x in BL) / n:.1f}')
