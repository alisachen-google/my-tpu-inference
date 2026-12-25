"""ppstep_chunks.py <steps.tsv>: why are the steps small?
(1) first chunks (one sequence, cached > 0): new-token bucket against the cached prefix;
(2) runs of continuation steps (one sequence, cached 0, pending falls by exactly the step size): how a prompt's
    uncached part is cut, with the head step (the first chunk) included;
(3) the pending-work step limit of pending_step_limit (pp 8, spread 2, granule 1024): limit = 1024 * ceil(P / 16384),
    P = uncached work outstanding + chunks in flight. For a chain's steps the outstanding work of the request itself
    is known (this step + what is left after it); other requests and chunks in flight only raise P."""
import sys, collections
S = []
for l in open(sys.argv[1]):
    x = l.rstrip('\n').split('\t')
    S.append(dict(t=float(x[0]), seq=int(x[1]), new=int(x[2]), cached=int(x[3]), host=int(x[4]), q=int(x[5]), pend=int(x[6]), bucket=int(x[9]), kind=x[10], prefix=int(x[11]), f=[float(v) for v in x[12:20]]))
n = len(S); tok = sum(s['new'] for s in S)
bk = lambda v: min(8192, max(1, -(-v // 1024)) * 1024)
print('steps %d, new tokens %.2fM' % (n, tok / 1e6))
print('by sequences in the step: ' + ', '.join('%s seq: %d steps (%.0f%%), %.0f%% of tokens' % (k, sum(1 for s in S if (s['seq'] if s['seq'] < 4 else 4) == k), 100 * sum(1 for s in S if (s['seq'] if s['seq'] < 4 else 4) == k) / n, 100 * sum(s['new'] for s in S if (s['seq'] if s['seq'] < 4 else 4) == k) / tok) for k in (1, 2, 3, 4)))
# (1)
pb = [1, 32768, 65536, 131072, 262144, 10**9]; pl = ['<32K', '<64K', '<128K', '<256K', '>=256K']
T = collections.Counter(); F = [s for s in S if s['seq'] == 1 and s['cached'] > 0]
for s in F: T[(bk(s['new']), next(i for i in range(5) if pb[i] <= s['cached'] < pb[i + 1]))] += 1
print('(1) first chunks of one sequence with a cached prefix: %d steps. Rows: new-token bucket; columns: cached prefix %s' % (len(F), pl))
for b in range(1024, 8193, 1024): print('   %5d: %s' % (b, '  '.join('%4d' % T[(b, i)] for i in range(5))))
# (2) chains
chains = []; cur = None
for i, s in enumerate(S):
    cont = i > 0 and s['seq'] == 1 and s['cached'] == 0 and S[i - 1]['pend'] - s['new'] == s['pend'] and S[i - 1]['pend'] > 0
    if cont and cur is not None: cur.append(i)
    else:
        if cur is not None and len(cur) > 1: chains.append(cur)
        cur = [i]
if cur is not None and len(cur) > 1: chains.append(cur)
cs = sum(len(c) for c in chains); ct = sum(S[i]['new'] for c in chains for i in c)
print('(2) chains (a head step followed by >=1 proven continuation steps): %d chains, %d steps (%.0f%% of steps), %.2fM tokens (%.0f%%)' % (len(chains), cs, 100 * cs / n, ct / 1e6, 100 * ct / tok))
h = collections.Counter(); hh = collections.Counter()
for c in chains:
    for i in c[1:]: h[bk(S[i]['new'])] += 1
    hh[min(len(c), 9)] += 1
print('    continuation chunk sizes (bucket: steps): ' + ', '.join('%d: %d' % (k, v) for k, v in sorted(h.items())))
print('    chain length in steps (9 = 9 or more): ' + ', '.join('%d: %d' % (k, v) for k, v in sorted(hh.items())))
# chains whose head is one sequence: uncached work of the request at the head = head new + head pend when the queue adds nothing; use chain total instead
tot = collections.Counter(); lim1 = 0; lim_ok = 0; lim_n = 0; exc = collections.Counter()
small = collections.Counter(); smallsteps = 0
for c in chains:
    if S[c[0]]['seq'] != 1: continue
    u = sum(S[i]['new'] for i in c)  # tokens of this request run in the chain (a lower bound of its uncached part)
    last = S[c[-1]]['pend']
    done = last == 0 or True
    # per step: the request's own outstanding work before the step
    rem = u
    for j, i in enumerate(c):
        s = S[i]
        if j < len(c) - 1 or s['new'] % 1024 == 0:  # a cut chunk (not the tail)
            own_limit = 1024 * max(1, -(-rem // 16384))
            lim_n += 1
            b = bk(s['new'])
            if b == min(8192, own_limit): lim_ok += 1
            elif b > own_limit: exc['larger than the own-work limit (other pending work or chunks in flight raise it)'] += 1
            else: exc['smaller than the own-work limit (cost target, floor or sharing)'] += 1
        rem -= s['new']
    tot[min(8, -(-u // 2048))] += 1
print('(3) cut chunks in single-request chains: %d; equal to 1024*ceil(own outstanding/16384): %d (%.0f%%); %s' % (lim_n, lim_ok, 100 * lim_ok / max(1, lim_n), dict(exc)))
# how many steps does a request of u uncached tokens take: chains whose head and tail are known
print('    single-request chains by tokens run (2K bins, last = 14K+): ' + ', '.join('%dK: %d' % (2 * k, v) for k, v in sorted(tot.items())))
# every step <= 1024: what is it?
le = [i for i, s in enumerate(S) if s['bucket'] == 1024]
inchain = {i for c in chains for i in c}
tail = sum(1 for i in le if S[i]['pend'] == 0 or (i in inchain and S[i]['new'] % 1024))
whole = sum(1 for i in le if i not in inchain and S[i]['seq'] >= 1 and S[i]['pend'] == 0)
print('1024-bucket steps: %d; in a chain %d (of which exactly 1024 tokens: %d); not in a chain %d (of these, nothing pending afterwards: %d)' % (len(le), sum(1 for i in le if i in inchain), sum(1 for i in le if i in inchain and S[i]['new'] == 1024), sum(1 for i in le if i not in inchain), whole))
ex = sum(1 for i in le if S[i]['new'] == 1024); print('    1024-bucket steps with exactly 1024 new tokens: %d; with fewer: %d (mean %.0f tokens)' % (ex, len(le) - ex, sum(S[i]['new'] for i in le if S[i]['new'] < 1024) / max(1, len(le) - ex)))
