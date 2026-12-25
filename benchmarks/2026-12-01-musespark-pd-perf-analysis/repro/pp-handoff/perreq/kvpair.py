"""kvpair.py <pairs> <prompts> <run> [<other run>]: forced-recall check, answers by prompt and by how the cached prefix was served.
For <run>: every cached-round request is tied to its prefill bootstrap line by prompt tokens (bench prompt_tokens = bootstrap
prompt + 1) and to the decode's store_offer line by room; classes: recalled from the store to the end of the stored branch,
recalled but resumed at a kept window (stored_pages > resumable_pages), found in the prefill host/chips without a recall,
computed again (found under half). Prints right of asked, wrong of stated and not stated for each class.
With <other run>: paired difference of right answers a prompt (cached rounds summed) over the prompts, mean and standard error.
Reads stall/<run>.bench.log, stall/<run>.p.live.txt + prefill.gz, stall/<run>.d.live.txt + decode.gz."""
import gzip, re, random, json, sys, statistics, collections, os
PAIRS, N = int(sys.argv[1]), int(sys.argv[2]); S = '/mnt/disks/scratch/alisachen/ubench-muse/stall/'
ASK = [7, PAIRS // 6, PAIRS // 3, PAIRS // 2, 2 * PAIRS // 3, PAIRS - 3]
def truth(i):
    rng = random.Random(1000 + i); v = [rng.randrange(100000) for _ in range(PAIRS)]
    return {k: v[k] for k in ASK}
def bench(name):
    rows = {}
    for l in open(S + name + '.bench.log', errors='replace'):
        m = re.search(r'KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$', l.strip())
        if not m or not m.group(3).isdigit(): continue
        try: text = json.loads(m.group(6))
        except Exception: text = m.group(6)
        got = {}
        for x in re.finditer(r'item(\d+)\s*=\s*(\d+)', text): got[int(x.group(1))] = int(x.group(2))
        t = truth(int(m.group(2)))
        rows[(int(m.group(1)[5:]), int(m.group(2)))] = dict(ptok=int(m.group(3)), cached=int(m.group(4)) if m.group(4).isdigit() else -1,
            secs=float(m.group(5)), right=sum(got.get(k) == t[k] for k in ASK), wrong=sum(k in got and got[k] != t[k] for k in ASK))
    return rows
def lines(name, side):
    seen = set()
    for f in (S + name + ('.p.live.txt' if side == 'p' else '.d.live.txt'), S + name + ('.prefill.gz' if side == 'p' else '.decode.gz')):
        if not os.path.exists(f): continue
        for l in (gzip.open(f, 'rt', errors='replace') if f.endswith('.gz') else open(f, errors='replace')):
            if 'dram-offload-trace' not in l: continue
            if (' PP0 ' if side == 'p' else ' TP0 ') not in l[:44]: continue
            if l in seen: continue
            seen.add(l); yield dict(x.split('=', 1) for x in l.split('] ', 2)[-1].split() if '=' in x)
def classify(name, rows):
    # a prompt keeps one session id over the rounds; its bootstrap lines in time order are rounds 1..R. The session is tied to
    # the prompt index by the whole sequence of prompt token counts over the rounds (bench prompt_tokens = bootstrap prompt + 1).
    bys = collections.defaultdict(list); offer = {}
    for kv in lines(name, 'p'):
        if kv.get('ev') == 'bootstrap' and kv.get('room') != '0': bys[kv['sid']].append(kv)
    for kv in lines(name, 'd'):
        if kv.get('ev') == 'store_offer' and kv.get('room') != '0': offer[kv['room']] = kv
    R = max(r for r, i in rows)
    # token counts differ by a few between the client and the prefill line: take the closest whole sequence, one to one
    cands = []
    for sid, bl in bys.items():
        if len(bl) != R: continue
        t = [int(b['prompt']) for b in bl]
        for i in range(N):
            if all((r, i) in rows for r in range(1, R + 1)):
                cands.append((sum(abs(rows[(r, i)]['ptok'] - t[r - 1] - 1) for r in range(1, R + 1)), sid, i))
    out = {}; used_s = set(); used_i = set()
    for dist, sid, i in sorted(cands):
        if sid in used_s or i in used_i or dist > 4 * R: continue
        used_s.add(sid); used_i.add(i); bl = bys[sid]
        for r, b in enumerate(bl, 1):
            if r == 1: continue
            v = rows[(r, i)]; found = int(b.get('device', 0)) + int(b.get('host', 0)); o = offer.get(b['room'])
            if found < v['ptok'] / 2: out[(r, i)] = 'computed again (found under half)'
            elif b.get('recalled') == '1' and o and int(o.get('stored_pages', 0)) > int(o.get('resumable_pages', 0)): out[(r, i)] = 'recalled, resumed at a kept window'
            elif b.get('recalled') == '1': out[(r, i)] = 'recalled to the end of the stored branch'
            else: out[(r, i)] = 'found on the prefill without a recall'
    for k in rows:
        if k[0] > 1 and k not in out: out[k] = 'not tied to a trace line'
    return out
def tab(rows, keyf, title):
    agg = collections.defaultdict(lambda: [0, 0, 0, 0])
    for k, v in rows.items():
        c = keyf(k, v)
        if c is None: continue
        a = agg[c]; a[0] += 1; a[1] += v['right']; a[2] += v['wrong']; a[3] += 6 - v['right'] - v['wrong']
    print('| %s | Requests | Right of asked | Wrong of stated | Not stated of asked |' % title); print('|---|---|---|---|---|')
    for c, (n, r, w, m) in sorted(agg.items(), key=lambda x: str(x[0])):
        print('| %s | %d | %d of %d (%.1f%%) | %d of %d (%.1f%%) | %d (%.1f%%) |' % (c, n, r, 6 * n, 100.0 * r / (6 * n), w, r + w, 100.0 * w / max(r + w, 1), m, 100.0 * m / (6 * n)))
a = sys.argv[3]; ra = bench(a); cl = classify(a, ra)
print('== %s: %d requests scored' % (a, len(ra)))
tab(ra, lambda k, v: 'round %d%s' % (k[0], ' (computed)' if k[0] == 1 else ''), 'Round')
tab(ra, lambda k, v: cl.get(k), 'Cached rounds, how the prefix was served')
if len(sys.argv) > 4:
    b = sys.argv[4]; rb = bench(b); d = []; da = []; db = []
    for i in range(N):
        x = [v['right'] for (r, j), v in ra.items() if j == i and r > 1]; y = [v['right'] for (r, j), v in rb.items() if j == i and r > 1]
        if x and y and len(x) == len(y): d.append(sum(x) - sum(y)); da.append(sum(x)); db.append(sum(y))
    se = statistics.stdev(d) / len(d) ** 0.5
    print('paired over %d prompts, cached rounds summed: %s mean %.2f, %s mean %.2f right a prompt; difference %.2f (se %.2f, %.1f se); prompts lower/equal/higher %d/%d/%d'
          % (len(d), a, statistics.mean(da), b, statistics.mean(db), statistics.mean(d), se, statistics.mean(d) / se if se else 0, sum(x < 0 for x in d), sum(x == 0 for x in d), sum(x > 0 for x in d)))
    d1 = [ra[(1, i)]['right'] - rb[(1, i)]['right'] for i in range(N) if (1, i) in ra and (1, i) in rb]
    print('computed round, same prompts: difference %.2f right a prompt (se %.2f); |difference| a prompt mean %.2f' % (statistics.mean(d1), statistics.stdev(d1) / len(d1) ** 0.5, statistics.mean(abs(x) for x in d1)))
