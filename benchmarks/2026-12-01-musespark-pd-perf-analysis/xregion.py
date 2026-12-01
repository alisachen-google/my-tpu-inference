"""xregion.py <trace> <t0_ms> <t1_ms> <steps>: per-step time of each named region on /device:TPU:0 inside [t0, t1]."""
import sys, collections; sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from xplane import *
b=memoryview(open(sys.argv[1],'rb').read()); t0,t1,steps=float(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
for f,w,v in fields(b):
    if f!=1: continue
    name,lines,meta=parse_plane(bytes(v))
    if name!="/device:TPU:0": continue
    for lb in lines:
        ln,ts,evs=parse_line(lb)
        if ln not in ("XLA TraceMe","XLA Ops"): continue
        tot=collections.Counter();cnt=collections.Counter()
        for mid,off,dur in evs:
            if t0<=off/1e9<t1: tot[meta.get(mid,str(mid))]+=dur; cnt[meta.get(mid,str(mid))]+=1
        print("LINE",ln)
        for k,vv in tot.most_common(16 if ln=="XLA TraceMe" else 4): print(f"   {vv/1e9/steps:8.2f} ms/step  n/step={cnt[k]/steps:8.1f}  {k[:60]}")
