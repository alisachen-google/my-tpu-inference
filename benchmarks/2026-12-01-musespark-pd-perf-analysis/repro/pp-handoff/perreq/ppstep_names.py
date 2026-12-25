"""ppstep_names.py <runs.tsv> <start HH:MM:SS> <end HH:MM:SS>: per device, launches and device time by program name."""
import sys, collections
f, a, b = sys.argv[1:4]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); T = B - A
cnt = collections.defaultdict(collections.Counter); tot = collections.defaultdict(lambda: collections.defaultdict(float))
for l in open(f):
    d, s0, s, t, n = l.rstrip('\n').split('\t'); s = float(s); t = float(t)
    if t < A or s > B: continue
    cnt[d][n] += 1; tot[d][n] += min(t, B) - max(s, A)
names = sorted({n for d in cnt for n in cnt[d]}, key=lambda n: -sum(tot[d][n] for d in tot))
devs = sorted(cnt)
print('program'.ljust(40), ' '.join(d.rjust(16) for d in devs))
for n in names[:40]:
    print(n[:40].ljust(40), ' '.join(('%6d %5.1f%% %4.0f' % (cnt[d][n], 100 * tot[d][n] / T, 1000 * tot[d][n] / max(1, cnt[d][n]))).rjust(16) for d in devs))
print('busy'.ljust(40), ' '.join(('%5.1f%%' % (100 * sum(tot[d].values()) / T)).rjust(16) for d in devs))
