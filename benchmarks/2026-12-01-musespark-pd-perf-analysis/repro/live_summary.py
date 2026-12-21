#!/usr/bin/env python3
"""live_summary.py <name> [t0 'HH:MM:SS' [t1]]: what the offload and the pipeline did in a run, from
stall/<name>.{p,d}.live.txt (livecap lines). With t0/t1 only the admits, steps and waits inside that window are counted."""
import re, sys, collections, datetime as dt
H = '/mnt/disks/scratch/alisachen/ubench-muse/stall/'
name = sys.argv[1]; t0 = sys.argv[2] if len(sys.argv) > 2 else '00:00:00'; t1 = sys.argv[3] if len(sys.argv) > 3 else '99:99:99'
def ts(l): return dt.datetime.strptime(l[1:20], '%Y-%m-%d %H:%M:%S').timestamp()
def inwin(l): return t0 <= l[12:20] <= t1
def kv(l): return dict(re.findall(r'(\w+)=(\S+)', l))
boot = {}; adm = []; plast = ''; steps = collections.Counter(); stoks = 0; pfirst = None
ev = collections.Counter()
for l in open(H + name + '.p.live.txt', errors='replace'):
    if 'PP0 ' not in l: continue
    if 'dram-offload-trace' in l:
        k = kv(l); ev[k.get('ev')] += inwin(l)
        if k['ev'] == 'bootstrap': boot[k['room']] = ts(l)
        elif k['ev'] == 'admit' and inwin(l):
            p, d, h = int(k['prompt']), int(k['device']), int(k['host']); adm.append((k['room'], ts(l), p, p - d - h))
    elif '[dram-offload] stage push' in l:
        if inwin(l):
            plast = l
            if pfirst is None: pfirst = l
    elif 'Prefill batch' in l and inwin(l):
        m = re.search(r'#new-seq: (\d+), #new-token: (\d+)', l)
        if m: steps[min(int(m[1]), 4)] += 1; stoks += int(m[2])
n = len(adm)
if n:
    tot = sum(a[2] for a in adm); miss = sum(max(a[3], 0) for a in adm); big = [a for a in adm if a[3] > 50000]
    print('%s admits %d prompt %.1fM found %.1f%% | missing >50K: %d = %.1f per 100 admits, %.1fM = %.0f%% of computed' % (
        name, n, tot / 1e6, 100 * (1 - miss / tot), len(big), 100 * len(big) / n, sum(a[3] for a in big) / 1e6, 100 * sum(a[3] for a in big) / max(miss, 1)))
    for lab, sel in (('missing <=8K', lambda a: 0 < a[3] <= 8192), ('all', lambda a: True)):
        w = sorted(a[1] - boot[a[0]] for a in adm if a[0] in boot and sel(a))
        if w: print('   bootstrap->admit wait, %s: n=%d p50 %.0f s p90 %.0f s mean %.1f s' % (lab, len(w), w[len(w) // 2], w[int(.9 * len(w))], sum(w) / len(w)))
ns = sum(steps.values())
if ns: print('   prefill steps %d: one sequence %.1f%%, two or more %.1f%% (%s); tokens %.1fM' % (ns, 100 * steps[1] / ns, 100 * (ns - steps[1] - steps[0]) / ns, dict(sorted(steps.items())), stoks / 1e6))
def delta(first, last, keys):
    a = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', first or '')}; b = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', last or '')}
    return {k: b.get(k, 0) - (a.get(k, 0) if first is not last else 0) for k in keys}, b
if plast:
    d, b = delta(pfirst, plast, ['push_started', 'push_stored', 'push_declined', 'recall_offers', 'recall_pulls', 'recall_held', 'push_stored_tokens', 'push_evicted_stored_tokens', 'push_evicted_unstored_tokens', 'recall_used_tokens', 'recall_too_slow', 'push_not_resumable'])
    print('   prefill (in window): pushes started %d stored %d declined %d = %.2f per admit | offers %d held %d (%.0f%%) pulled %d (%.0f%%) | evicted from host: decode held %.1fM, not held %.2fM (%.1f%%) | recalled and used %.1fM | not_resumable %d too_slow %d' % (
        d['push_started'], d['push_stored'], d['push_declined'], d['push_started'] / max(n, 1), d['recall_offers'], d['recall_held'], 100 * d['recall_held'] / max(d['recall_offers'], 1), d['recall_pulls'], 100 * d['recall_pulls'] / max(d['recall_offers'], 1),
        d['push_evicted_stored_tokens'] / 1e6, d['push_evicted_unstored_tokens'] / 1e6, 100 * d['push_evicted_unstored_tokens'] / max(d['push_evicted_stored_tokens'] + d['push_evicted_unstored_tokens'], 1), d['recall_used_tokens'] / 1e6, d['push_not_resumable'], d['recall_too_slow']))
    print('   prefill events in window:', dict(ev.most_common(12)))
dl = ''; reasons = collections.Counter(); pr = collections.Counter()
for l in open(H + name + '.d.live.txt', errors='replace'):
    if 'TP0 ' not in l: continue
    if '[dram-offload] stage landing' in l: dl = l
    elif 'ev=store_offer' in l and inwin(l): reasons[kv(l).get('reason', 'ok') or 'ok'] += 1
    elif 'ev=store_push' in l and inwin(l): k = kv(l); pr[(k.get('result'), k.get('reason', ''))] += 1
if dl:
    b = {k: float(v) for k, v in re.findall(r'(\w+)=([\d.]+)', dl)}
    print('   decode store (end): pages %d used %d (%.0f%%) windows %d used %d (%.0f%%) | landed %d landed_pages %d reused %d | evicted pages %d windows %d | superseded_windows %d handed_back %d | matched %d miss_not_stored %d miss_no_window %d held %d' % (
        b.get('pages', 0), b.get('used_pages', 0), 100 * b.get('used_pages', 0) / max(b.get('pages', 1), 1), b.get('windows', 0), b.get('used_windows', 0), 100 * b.get('used_windows', 0) / max(b.get('windows', 1), 1),
        b.get('landed', 0), b.get('landed_pages', 0), b.get('reused_pages', 0), b.get('evicted_pages', 0), b.get('evicted_windows', 0), b.get('superseded_windows', 0), b.get('handed_back', 0), b.get('matched', 0), b.get('miss_not_stored', 0), b.get('miss_no_window', 0), b.get('held', 0)))
if reasons: print('   decode offers in window:', dict(reasons.most_common()), '| pushes:', dict(pr.most_common(6)))
