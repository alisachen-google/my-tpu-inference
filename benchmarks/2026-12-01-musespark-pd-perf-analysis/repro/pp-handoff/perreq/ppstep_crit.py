"""ppstep_crit.py <runs.tsv> <start> <end>: what the wave waits for, per wave step (see ppstep_wave.py for the
alignment). The critical device of permute k is the last to arrive. Between the previous permute's completion and
its arrival it was either busy (stage forward, small programs) or had nothing in flight (its host had not launched
yet). Both are multiplied by 8 (every device waits) and summed, by stage of the critical device."""
import sys, bisect, collections
sys.path.insert(0, __file__.rsplit('/', 1)[0])
from ppstep_lib import *
f, a, b = sys.argv[1:4]; A, B = sec(a), sec(b); T = B - A
R = load_runs(f); devs = sorted(R)
ORDER = ['0x0x0_TC0', '0x0x0_TC1', '0x1x0_TC0', '0x1x0_TC1', '1x1x0_TC0', '1x1x0_TC1', '1x0x0_TC0', '1x0x0_TC1']
P = {}; ALLC = {}
for d in devs:
    L = []; rr = R[d]
    for i, (s0, s, t, n) in enumerate(rr):
        if is_ck(n) and not (i + 1 < len(rr) and rr[i + 1][3] == 'uniform_'): L.append((t, s0, s, i))
    P[d] = L
ref = ORDER[1]
k0 = bisect.bisect_left(P[ref], (A,)); k1 = bisect.bisect_right(P[ref], (B,))
off = {d: len(P[d]) - len(P[ref]) for d in devs}
span = P[ref][k1 - 1][0] - P[ref][k0 - 1][0]
busy_c = collections.Counter(); idle_c = collections.Counter(); ncrit = collections.Counter(); nidle = collections.Counter()
idle_hist = collections.Counter(); fwd_c = collections.Counter(); small_c = collections.Counter()
idle_with_fwd = collections.Counter(); idle_no_fwd = collections.Counter()
for k in range(k0, k1):
    arr = {d: P[d][k + off[d]][2] for d in devs}
    dstar = max(arr, key=arr.get); Tall = arr[dstar]
    cprev = P[dstar][k + off[dstar] - 1][0]
    # programs of dstar between its previous permute and this one
    i0 = P[dstar][k + off[dstar] - 1][3]; i1 = P[dstar][k + off[dstar]][3]
    fw = sm = 0.0
    for s0, s, t, n in R[dstar][i0 + 1:i1]:
        if is_fwd(n): fw += t - s
        else: sm += t - s
    gap = max(0.0, Tall - cprev - fw - sm)
    st = ORDER.index(dstar)
    ncrit[st] += 1; fwd_c[st] += fw; small_c[st] += sm; idle_c[st] += gap
    if gap > 0.002: nidle[st] += 1
    if fw > 0: idle_with_fwd[st] += gap
    else: idle_no_fwd[st] += gap
    idle_hist[min(9, int(gap * 1000).bit_length())] += 1
n = k1 - k0
print('critical (last to arrive) device by stage; times x8 as %% of device time (8 x %.0f s):' % span)
print('stage  critical in  its forward  its small programs  nothing in flight (host)   of which in steps where it had a forward / none')
for st in range(8):
    print('  %d    %5.1f%%      %5.1f%%        %5.1f%%             %5.1f%%                      %5.1f%% / %5.1f%%' % (st, 100 * ncrit[st] / n, 100 * fwd_c[st] / span, 100 * small_c[st] / span, 100 * idle_c[st] / span, 100 * idle_with_fwd[st] / span, 100 * idle_no_fwd[st] / span))
print('  all              %5.1f%%        %5.1f%%             %5.1f%%' % (100 * sum(fwd_c.values()) / span, 100 * sum(small_c.values()) / span, 100 * sum(idle_c.values()) / span))
print('host gap of the critical device, ms bins (0, <2, <4, <8, <16, <32, <64, <128, <256, more):', [idle_hist[i] for i in range(10)])
