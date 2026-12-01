import sys; sys.path.insert(0, sys.argv[0].rsplit('/',1)[0])
from xplane import *
b=memoryview(open(sys.argv[1],'rb').read()); want=sys.argv[2]; linesel=sys.argv[3].split(','); lim=int(sys.argv[4]); mind=float(sys.argv[5]) if len(sys.argv)>5 else 0
for f,w,v in fields(b):
    if f!=1: continue
    name,lines,meta=parse_plane(bytes(v))
    if name!=want: continue
    for lb in lines:
        ln,ts,evs=parse_line(lb)
        if ln not in linesel: continue
        print("LINE",ln,"ts_ns",ts); n=0
        for mid,off,dur in sorted(evs,key=lambda e:e[1]):
            if dur/1e9<mind: continue
            print(f"  t={off/1e9:9.2f} ms dur={dur/1e9:8.2f}  {meta.get(mid,str(mid))[:70]}"); n+=1
            if n>=lim: break
