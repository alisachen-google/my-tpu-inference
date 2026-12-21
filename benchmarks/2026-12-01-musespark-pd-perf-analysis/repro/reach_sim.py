#!/usr/bin/env python3
"""reach_sim.py: replay the request arrivals of w3ppd8 (time, session, prompt length, decode) through a model of the
prefill's host pool (one chain a session, least recently used out) and the real stage-layout store class of each tree,
under the old push policy (every finished turn) and the new one (the cold end of the host pool; a request takes its
branch back). Says how much of each prompt is found (prefill host, else the store's offer). The old pair is the
calibration: the run itself found 86.6%."""
import importlib.util, re, sys, collections
def load(tree, name):
    spec = importlib.util.spec_from_file_location(name, tree + '/sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py')
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    m._page_digests = lambda scope, tokens, page_size: [i.to_bytes(4, 'big') for i in range(len(tokens) // page_size)]
    return m
T = '/mnt/disks/scratch/alisachen/tmp/'
old, new = load(T + 'wt-pd-ppoff', 'old_store'), load(T + 'wt-pd-ppreach', 'new_store')
PAGE, WIN, STRIDE = 256, 8, 128
reqs = []
for dec in ('0-1', '1-0'):
    for l in open('/mnt/disks/scratch/alisachen/ubench-muse/stall/w3ppd8.dec%s.off.txt' % dec, errors='replace'):
        if 'ev=store_offer' not in l: continue
        k = dict(re.findall(r'(\w+)=(\S+)', l))
        if k['room'] == '0': continue
        h, m, s = map(int, l[12:20].split(':')); reqs.append((h * 3600 + m * 60 + s, k['sid'], int(k['prompt']) // PAGE, dec))
reqs.sort()
T0 = 15 * 3600 + 45 * 60 + 32
def sim(policy, mod, pages, windows, stride, host_tokens=10_595_840, lead_frac=0.25, service=20):
    """policy 'turn': a session is pushed once its request ended (service seconds after arrival); 'cold': when it
    enters the cold end of the host pool. Host pool in pages."""
    cap = host_tokens // PAGE; lead = int(lead_frac * cap)
    stores = {d: mod.StageLayoutStore(page_size=PAGE, pages=pages, window_pages=WIN, windows=windows, **({'resume_stride_pages': stride} if stride else {})) for d in ('0-1', '1-0')}
    host = collections.OrderedDict()   # sid -> pages held, coldest first
    route = {}; covered = {}           # sid -> decode; sid -> pages the prefill believes the decode holds
    found = tot = 0; big = 0; bigtok = 0; tfound = ttot = 0; pushes = pushed_pages = 0; pending = []
    def push(sid):
        nonlocal pushes, pushed_pages
        n = host.get(sid, 0)
        if n < 1 or covered.get(sid) == n: return
        st = stores[route[sid]]; tokens = range(n * PAGE)
        if hasattr(st, 'retain') and st.retain(sid, tokens, with_window=True): covered[sid] = n; return
        before = st.stats['landed_pages']
        landing = st.reserve(sid, tokens, with_window=True, window_ends=list(range(STRIDE, n - WIN + 1, STRIDE)))
        if landing is not None: st.commit(landing); pushes += 1; pushed_pages += st.stats['landed_pages'] - before
        covered[sid] = n
    def pressure():
        used = sum(host.values())
        while used > cap:
            sid, n = next(iter(host.items())); del host[sid]; used -= n
        if policy == 'cold':
            room = cap - used
            for sid, n in list(host.items()):
                if room >= lead: break
                push(sid); room += n
    for t, sid, pages_, dec in reqs:
        while pending and pending[0][0] <= t:
            _, s = pending.pop(0)
            if policy == 'turn': push(s)
        m = stores[dec].match(sid, range(pages_ * PAGE))
        offered = m.num_pages if m else 0
        held = min(host.get(sid, 0), pages_)
        got = max(held, offered)
        if policy == 'cold' or True:
            if offered and policy == 'cold': covered.pop(sid, None)   # the request takes its branch back
        tot += pages_; found += got
        if t >= T0:
            ttot += pages_; tfound += got
            if (pages_ - got) * PAGE > 50000: big += 1; bigtok += (pages_ - got) * PAGE
        host.pop(sid, None); host[sid] = pages_; route[sid] = dec
        if policy == 'cold': covered.pop(sid, None)
        pressure()
        pending.append((t + service, sid)); pending.sort()
    n = sum(1 for r in reqs if r[0] >= T0)
    st = {k: sum(s.stats.get(k, 0) for s in stores.values()) for k in ('evicted_pages', 'superseded_windows', 'handed_back', 'matched')}
    used = [(s.used_pages, s.used_windows) for s in stores.values()]
    return 'found %.1f%% (timed phase %.1f%%) | timed: missing >50K %3d of %d requests = %.1fM tokens | pushes %d, %.0fM tokens sent | store end %s %s' % (
        100 * found / tot, 100 * tfound / ttot, big, n, bigtok / 1e6, pushes, pushed_pages * PAGE / 1e6, used, st)
print('requests', len(reqs), 'sessions', len({r[1] for r in reqs}))
print('old push policy, old store      :', sim('turn', old, 34816, 272, 0))
print('old push policy, new store      :', sim('turn', new, 32160, 402, STRIDE))
print('new push policy, old store      :', sim('cold', old, 34816, 272, 0))
print('new push policy, new store      :', sim('cold', new, 32160, 402, STRIDE))
print('new policy, new store, lead 0.4 :', sim('cold', new, 32160, 402, STRIDE, lead_frac=0.4))
print('prefill host alone (no store)   :', sim('none', new, 8, 1, STRIDE))
