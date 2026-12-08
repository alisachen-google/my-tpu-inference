import sys, collections, re
sys.path.insert(0, '/home/alisachen_google_com/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis')
from xplane import fields, parse_plane, parse_line
def grp(n):
    if n.startswith('RPA'): return 'attn window' if '-sw' in n else 'attn global'
    if n.startswith('gmm_v2_fused_rs') or 'fused_moe' in n or n.startswith('moe_'): return 'experts (fused-RS gmm)'
    if 'pair_post_combine' in n or 'combine' in n: return 'expert combine'
    if 'xag_qkvg' in n or 'qkvg' in n: return 'qkvg + x AG'
    if 'oproj' in n: return 'o proj a2a'
    if 'ogate' in n or 'o_gate' in n: return 'o gate'
    if 'pool' in n: return 'pool'
    if 'post_ffn' in n: return 'post_ffn (unpool+res)'
    if 'xe_' in n: return 'xe unpack'
    if n.startswith('all-gather') or n.startswith('all-to-all') or 'all_gather' in n: return 'XLA collectives'
    if 'rpa_metadata' in n: return 'rpa schedule'
    if n.startswith('muse_'): return 'other pallas: '+re.sub(r'[_.0-9].*','',n[5:])[:12]
    return 'other XLA'
for path in sys.argv[1:]:
    b = memoryview(open(path, 'rb').read())
    for f, w, v in fields(b):
        if f != 1: continue
        name, lines, meta = parse_plane(bytes(v))
        if not name.startswith('/device:TPU:0'): continue
        for lb in lines:
            try: ln, ts, evs = parse_line(lb)
            except Exception: continue
            if ln == 'XLA Ops':
                c = collections.defaultdict(float); k=collections.defaultdict(int)
                for m, o, du in evs:
                    g=grp(meta.get(m, str(m))); c[g]+=du/1e9/3; k[g]+=1
                tot=sum(c.values())
                print(path.split('/')[-1], 'total %.2f ms/step'%tot)
                for g,t in sorted(c.items(), key=lambda x:-x[1]): print('   %-26s %7.2f ms %5.1f%%  n %d'%(g,t,100*t/tot,k[g]//3))
