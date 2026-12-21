#!/usr/bin/env python3
"""store_replay.py: replay the pushes and offers one decode recorded in w3ppd8 (old push policy: every finished turn)
through the stage-layout store of the old tree and of the new tree, each session as one chain of pages.
Says what each store would have offered back. The push stream is the recorded one, so this isolates the store's
side (windows kept, eviction order); the new push policy would send less."""
import importlib.util, re, sys, collections, datetime as dt
def load(tree, name):
    spec = importlib.util.spec_from_file_location(name, tree + '/sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py')
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m
T = '/mnt/disks/scratch/alisachen/tmp/'
old, new = load(T + 'wt-pd-ppoff', 'old_store'), load(T + 'wt-pd-ppreach', 'new_store')
PAGE, WIN, STRIDE = 256, 8, 128
def events(dec):
    out = []
    for l in open('/mnt/disks/scratch/alisachen/ubench-muse/stall/w3ppd8.dec%s.off.txt' % dec, errors='replace'):
        if 'dram-offload-trace' not in l: continue
        k = dict(re.findall(r'(\w+)=(\S+)', l)); t = l[12:20]
        if k['ev'] == 'store_push' and k.get('result') == 'stored': out.append((t, 'push', k['sid'], int(k['len']) // PAGE, int(k.get('windows', 1))))
        elif k['ev'] == 'store_offer' and k['room'] != '0': out.append((t, 'offer', k['sid'], int(k['prompt']) // PAGE, int(k['offered_pages'])))
    return out
def run(store, evs, label):
    pushed = {}; res = []
    for t, kind, sid, pages, x in evs:
        if pages < 1: continue
        tokens = [0] * (pages * PAGE)
        if kind == 'push':
            ends = [e for e in range(STRIDE, pages - WIN + 1, STRIDE)]
            if hasattr(store, 'retain') and store.retain(sid, tokens, with_window=True):
                pass
            else:
                landing = store.reserve(sid, tokens, with_window=True, window_ends=ends)
                if landing is not None: store.commit(landing)
            pushed[sid] = max(pushed.get(sid, 0), pages)
        else:
            m = store.match(sid, tokens)
            res.append((t, sid, pages, m.num_pages if m else 0, min(pushed.get(sid, 0), pages), x))
    return res
for dec in ('0-1', '1-0'):
    evs = events(dec)
    a = run(old.StageLayoutStore(page_size=PAGE, pages=34816, window_pages=WIN, windows=272), evs, 'old')
    b = run(new.StageLayoutStore(page_size=PAGE, pages=32160, window_pages=WIN, windows=402, resume_stride_pages=STRIDE), evs, 'new')
    c = run(new.StageLayoutStore(page_size=PAGE, pages=34816, window_pages=WIN, windows=272, resume_stride_pages=STRIDE), evs, 'new, old sizes')
    def summ(res, lab, timed=True):
        res = [r for r in res if (r[0] >= '15:45:32') == timed]
        n = len(res); was = [r for r in res if r[4] > 0]
        lost = [r for r in was if r[3] < 0.5 * r[4]]; big = [r for r in lost if (r[4] - r[3]) * PAGE > 50000]
        print('  %-26s offers %4d, pushed before %4d: offered %.1fM of %.1fM pushed tokens (%.0f%%); less than half offered %3d, of them missing >50K: %3d = %.1fM tokens' % (
            lab, n, len(was), sum(r[3] for r in was) * PAGE / 1e6, sum(r[4] for r in was) * PAGE / 1e6, 100 * sum(r[3] for r in was) / max(1, sum(r[4] for r in was)), len(lost), len(big), sum(r[4] - r[3] for r in big) * PAGE / 1e6))
    print('decode', dec, 'timed phase (from 15:45:32):')
    act = [r for r in a if r[0] >= '15:45:32']
    print('  %-26s offered %.1fM tokens' % ('recorded (real old store)', sum(r[5] for r in act) * PAGE / 1e6))
    summ(a, 'replay, old store'); summ(c, 'replay, new store old sizes'); summ(b, 'replay, new store')
    for lab, s in (('old', a), ('new', b)): pass
