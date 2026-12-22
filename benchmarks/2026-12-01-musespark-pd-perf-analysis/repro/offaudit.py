#!/usr/bin/env python3
"""offaudit.py <name> <HH:MM:SS t0> <t1> [giant threshold=50000]
Audit of the decode-DRAM offload of a PP prefill run from stall/<name>.p.live.txt (prefill rank 0 trace) and
stall/<name>.d.live.txt (decode rank 0 trace): what was pushed and stored, what the store evicted and when, what the store
offered to each returning request, what was pulled, and where each large miss comes from."""
import sys, re, collections, statistics as st, bisect
name, a, b = sys.argv[1:4]; TH = int(sys.argv[4]) if len(sys.argv) > 4 else 50000
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
A, B = sec(a), sec(b); PG = 256
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) (\w+) PID\d+\] \[dram-offload-trace\] ev=(\w+) (.*)')
def load(path, tag):
    out = []
    for l in open(path, errors='ignore'):
        m = rx.match(l)
        if not m or m.group(2) != tag: continue
        kv = {}
        for x in m.group(4).split():
            if '=' in x:
                k, v = x.split('=', 1); kv[k] = v
        out.append((sec(m.group(1)), m.group(3), kv))
    return out
P = load('stall/%s.p.live.txt' % name, 'PP0'); D = load('stall/%s.d.live.txt' % name, 'TP0')
I = lambda kv, k: int(float(kv.get(k, 0) or 0))
inw = lambda t: A <= t <= B
# ---------- 1. offload: pushes
pb = {I(kv, 'seq'): (t, kv) for t, e, kv in P if e == 'push_begun'}
pd = {I(kv, 'seq'): (t, kv) for t, e, kv in P if e == 'push_done'}
sp = {I(kv, 'seq'): (t, kv) for t, e, kv in D if e == 'store_push'}
w = [s for s in pb if inw(pb[s][0])]
done = [s for s in w if s in pd]; stored = [s for s in done if pd[s][1].get('stored') == '1']
print('== 1. Pushes (prefill to the decode stage store), timed phase')
print('proposed %d, begun %d, done %d, stored %d, not stored %d, stale %d' % (
    sum(1 for t, e, _ in P if e == 'push_proposed' and inw(t)), len(w), len(done), len(stored), len(done) - len(stored), sum(1 for t, e, _ in P if e == 'push_stale' and inw(t))))
print('  not-stored reasons:', dict(collections.Counter(pd[s][1].get('reason') for s in done if pd[s][1].get('stored') != '1')))
print('  stale reasons:', dict(collections.Counter(kv.get('reason') for t, e, kv in P if e == 'push_stale' and inw(t))))
secs = sorted(float(pd[s][1].get('secs', 0)) for s in done)
print('  tokens pushed %.1fM (len sum), seconds a push p50 %.2f p90 %.2f max %.2f' % (sum(I(pd[s][1], 'len') for s in done) / 1e6, secs[len(secs) // 2], secs[int(.9 * len(secs))], secs[-1]))
both = [s for s in w if s in sp]
print('  decode saw %d of these %d pushes; result %s; length mismatches %d' % (len(both), len(w), dict(collections.Counter(sp[s][1].get('result') for s in both)), sum(1 for s in both if I(sp[s][1], 'len') != I(pb[s][1], 'len'))))
newp = sum(I(sp[s][1], 'new_pages') for s in both); reu = sum(I(sp[s][1], 'reused_pages') for s in both)
cap = max(I(sp[s][1], 'capacity_pages') for s in both); used = [I(sp[s][1], 'used_pages') for s in both]
print('  store capacity %d pages = %.2fM tokens; used p50 %d max %d (over capacity: %d)' % (cap, cap * PG / 1e6, sorted(used)[len(used) // 2], max(used), sum(1 for u in used if u > cap)))
print('  pages written new %d (%.1fM tokens), already there %d (%.1fM): the store turns over %.1f times in the phase, once every %.0f s' % (newp, newp * PG / 1e6, reu, reu * PG / 1e6, newp / cap, (B - A) * cap / max(1, newp)))
# ---------- 2. store life of an entry: pushed (new pages) -> evicted
ev_at = collections.defaultdict(list)       # sid -> [(t, pages)]
unk = 0
for t, e, kv in D:
    if e != 'store_push': continue
    for x in (kv.get('evicted') or '-').split(','):
        if ':' not in x: continue
        s, n = x.rsplit(':', 1)
        try: n = int(n)
        except ValueError: continue
        if s == 'unknown': unk += n if inw(t) else 0; continue
        ev_at[s].append((t, n))
pushes_of = collections.defaultdict(list)   # sid -> [(t, len, new, reused)]
for s, (t, kv) in sorted(sp.items(), key=lambda x: x[1][0]):
    if kv.get('result') == 'stored': pushes_of[kv.get('sid')].append((t, I(kv, 'len'), I(kv, 'new_pages'), I(kv, 'reused_pages')))
ages = []
for sid, evs in ev_at.items():
    pt = [x[0] for x in pushes_of.get(sid, [])]
    for t, n in evs:
        if not inw(t): continue
        i = bisect.bisect_right(pt, t) - 1
        if i >= 0: ages.append((t - pt[i], n))
if ages:
    tot = sum(n for _, n in ages); ages.sort(); acc = 0; q = {}
    for age, n in ages:
        acc += n
        for k in (.1, .5, .9):
            if k not in q and acc >= k * tot: q[k] = age
    print('== 2. Store evictions, timed phase: %d pages of named sessions (%.1fM tokens) + %d pages "unknown"' % (tot, tot * PG / 1e6, unk))
    print('  age of an evicted page since the last push of its session (page-weighted): p10 %.0f s, p50 %.0f s, p90 %.0f s' % (q[.1], q[.5], q[.9]))
# was the prefill still holding the session on host when the store evicted it? host_evict events give the host length over time
hl = collections.defaultdict(list)          # sid -> [(t, after)]
for t, e, kv in P:
    if e == 'host_evict': hl[kv.get('sid')].append((t, I(kv, 'after'), I(kv, 'before'), I(kv, 'stored_len'), kv.get('tracked')))
first_he = {s: v[0][0] for s, v in hl.items()}
dup = nodup = 0
for sid, evs in ev_at.items():
    for t, n in evs:
        if not inw(t): continue
        if sid not in first_he or t < first_he[sid]: dup += n      # the host had not begun to drop this session yet
        else: nodup += n
print('  evicted from the store BEFORE the prefill host began to drop that session: %d pages (%.0f%%); after: %d pages' % (dup, 100.0 * dup / max(1, dup + nodup), nodup))
# ---------- 3. host evictions: was a stored copy there?
he = [(t, kv) for t, e, kv in P if e == 'host_evict' and inw(t)]
tok = sum(I(kv, 'before') - I(kv, 'after') for t, kv in he)
def store_has(sid, t, need):
    """longest stored prefix of sid at time t per the decode trace: last stored push before t, unless evicted after it."""
    ps = [x for x in pushes_of.get(sid, []) if x[0] <= t]
    if not ps: return 0, 'never pushed'
    lt, ln = ps[-1][0], max(x[1] for x in ps[-3:])
    ev = [x for x in ev_at.get(sid, []) if lt < x[0] <= t]
    if ev: return 0, 'evicted from the store'
    return ps[-1][1], 'stored'
c = collections.Counter(); ct = collections.Counter()
for t, kv in he:
    sid = kv.get('sid'); drop = I(kv, 'before') - I(kv, 'after')
    ln, why = store_has(sid, t, I(kv, 'before'))
    k = 'stored copy covers it' if ln >= I(kv, 'before') else ('stored copy shorter' if ln > 0 else why)
    c[k] += 1; ct[k] += drop
print('== 3. Host evictions on the prefill, timed phase: %d events, %.1fM tokens dropped' % (len(he), tok / 1e6))
for k, n in ct.most_common(): print('  %-28s %5d events %6.1fM tokens (%.0f%%)' % (k, c[k], n / 1e6, 100.0 * n / max(1, tok)))
print('  the prefill\'s own field: tracked=1 %d, stored_len >= before %d of %d' % (sum(1 for t, kv in he if kv.get('tracked') == '1'), sum(1 for t, kv in he if I(kv, 'stored_len') >= I(kv, 'before')), len(he)))
# ---------- 4. recall: offers, decisions, pulls
so = {}
for t, e, kv in D:
    if e == 'store_offer': so.setdefault(kv.get('room'), (t, kv))
re_ = {kv.get('room'): (t, kv) for t, e, kv in P if e == 'recall_eval'}
rd = {kv.get('room'): (t, kv) for t, e, kv in P if e == 'recall_decision'}
rdn = {kv.get('room'): (t, kv) for t, e, kv in P if e == 'recall_done'}
adm = [(t, kv) for t, e, kv in P if e == 'admit']
boot = {}
for t, e, kv in P:
    if e == 'bootstrap': boot.setdefault(kv.get('room'), (t, kv))
aw = [(t, kv) for t, kv in adm if inw(t)]
print('== 4. Recall, requests admitted in the timed phase: %d' % len(aw))
rs = collections.Counter(); offered_tok = 0
for t, kv in aw:
    o = so.get(kv.get('room'))
    if not o: rs['no store_offer line'] += 1; continue
    op = I(o[1], 'offered_pages'); rs['offered' if op > 0 else 'nothing: ' + str(o[1].get('reason'))] += 1
print('  what the store answered at bootstrap:', dict(rs.most_common()))
dec = collections.Counter(); need = collections.Counter(); pulled = 0; pulled_tok = 0; used_ok = used_bad = 0; lat = []
for t, kv in aw:
    r = kv.get('room')
    if r not in re_: continue
    off = I(re_[r][1], 'offered'); have = I(re_[r][1], 'device') + I(re_[r][1], 'host')
    gain = off - have
    d = rd.get(r, (0, {}))[1].get('decision', 'no decision line')
    k = 'offer adds >%dK' % (TH // 1000) if gain > TH else ('offer adds 1..%dK' % (TH // 1000) if gain > 0 else 'offer adds nothing (prefill holds as much)')
    dec[(k, d)] += 1
    if r in rdn and rdn[r][1].get('pulled') == '1':
        pulled += 1; pulled_tok += max(0, gain)
        if r in rd: lat.append(rdn[r][0] - rd[r][0])
        found = I(kv, 'device') + I(kv, 'host')
        if found >= off - PG * 8: used_ok += 1
        else: used_bad += 1
for (k, d), n in sorted(dec.items()): print('  %-44s decision=%-14s %5d' % (k, d, n))
print('  pulls completed %d, adding %.1fM tokens; seconds from decision to done p50 %.1f max %.1f; the pulled prefix found at admission: %d yes, %d no' % (
    pulled, pulled_tok / 1e6, sorted(lat)[len(lat) // 2] if lat else 0, max(lat) if lat else 0, used_ok, used_bad))
# ---------- 5. large misses by cause
prev = collections.defaultdict(list)        # sid -> [(t, prompt, found)]
allad = sorted(adm, key=lambda x: x[0])
cause = collections.Counter(); ctok = collections.Counter(); ex = collections.defaultdict(list)
tot_prompt = tot_found = 0; big = 0; bigtok = 0
for t, kv in allad:
    sid = kv.get('sid'); pr = I(kv, 'prompt'); found = I(kv, 'device') + I(kv, 'host'); miss = pr - found
    hist = prev[sid]
    if inw(t):
        tot_prompt += pr; tot_found += found
        if miss > TH:
            big += 1; bigtok += miss
            known = max([p for _, p, _ in hist] or [0])          # longest prompt of the session computed before
            r = kv.get('room'); o = so.get(r)
            avoid = min(known, pr) - found
            if avoid <= TH:
                k = 'new: the session never had this prefix'
            else:
                op = I(o[1], 'offered_pages') * PG if o else 0
                if o and op - found > TH:
                    d = rd.get(r, (0, {}))[1].get('decision', 'no decision line')
                    if r in rdn and rdn[r][1].get('pulled') == '1':
                        k = 'store offered it, pulled, admitted without it'
                    elif d == 'pull':
                        k = 'store offered it, pull decided, not done before admission'
                    else:
                        k = 'store offered it, not pulled (decision=%s)' % d
                elif o and o[1].get('reason') == 'window_missing':
                    k = 'store held pages but could not offer (window_missing)'
                else:
                    ln, why = store_has(sid, o[0] if o else t, pr)
                    ps = [x for x in pushes_of.get(sid, []) if x[0] <= t]
                    if not ps: k = 'never pushed'
                    else:
                        lastp = ps[-1][0]
                        evs = [x for x in ev_at.get(sid, []) if lastp < x[0] <= t]
                        hfirst = [x[0] for x in hl.get(sid, []) if x[0] > lastp]
                        if evs:
                            k = 'pushed and stored; the store evicted it %s the host dropped it' % ('before' if (not hfirst or evs[0][0] < hfirst[0]) else 'after')
                            ex['ages'].append((evs[0][0] - lastp, (hfirst[0] - lastp) if hfirst else None, t - lastp))
                        else:
                            k = 'pushed; store answered %s' % (o[1].get('reason') if o else 'nothing')
            cause[k] += 1; ctok[k] += miss
            if len(ex[k]) < 3: ex[k].append((sid, kv.get('room'), pr, found))
    hist.append((t, pr, found))
print('== 5. Admissions in the timed phase: prompt %.1fM tokens, found %.1f%%; missing more than %dK: %d admissions, %.1fM tokens' % (tot_prompt / 1e6, 100.0 * tot_found / tot_prompt, TH // 1000, big, bigtok / 1e6))
for k, n in ctok.most_common():
    print('  %-66s %4d  %6.1fM tokens (%.0f%%)' % (k, cause[k], n / 1e6, 100.0 * n / max(1, bigtok)))
    for e in ex[k][:2]:
        if k != 'ages': print('       e.g. sid=%s room=%s prompt=%d found=%d' % e)
if ex.get('ages'):
    ag = ex['ages']; m = lambda xs: sorted(xs)[len(xs) // 2]
    print('  for "pushed and stored, then evicted": seconds after the push: store eviction p50 %.0f, host drop p50 %.0f, return p50 %.0f (n=%d)' % (
        m([x[0] for x in ag]), m([x[1] for x in ag if x[1] is not None] or [0]), m([x[2] for x in ag]), len(ag)))
