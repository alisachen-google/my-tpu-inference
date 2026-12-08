import sys, collections
sys.path.insert(0, '/home/alisachen_google_com/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis')
from xplane import fields, parse_plane, parse_line
def load(path):
    b = memoryview(open(path, 'rb').read()); out={}
    for f, w, v in fields(b):
        if f != 1: continue
        name, lines, meta = parse_plane(bytes(v))
        if not name.startswith('/device:TPU:0'): continue
        for lb in lines:
            try: ln, ts, evs = parse_line(lb)
            except Exception: continue
            c = collections.defaultdict(float); k=collections.defaultdict(int)
            for m, o, du in evs:
                n=meta.get(m, str(m)); c[n]+=du/1e9/3; k[n]+=1
            out[ln]=(c,k)
    return out
if __name__=='__main__':
    for p in sys.argv[1:]:
        o=load(p); print('==',p)
        for ln,(c,k) in o.items():
            tot=sum(c.values()); print(' line',ln,'events',sum(k.values()),'sum ms/step',round(tot,3))
            for n,v in sorted(c.items(),key=lambda x:-x[1])[:45]: print(f'    {n[:60]:60s} {v:8.3f} ms  x{k[n]//3}')
