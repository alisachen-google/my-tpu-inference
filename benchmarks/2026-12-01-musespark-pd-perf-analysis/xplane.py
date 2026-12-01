"""xplane.py <file.xplane.pb> [plane-substr]: minimal XSpace reader (no tensorflow).
Prints planes, lines and per-event-name totals."""
import sys, collections
def varint(b,i):
    r=0;s=0
    while True:
        c=b[i]; i+=1; r|=(c&0x7f)<<s; s+=7
        if c<0x80: return r,i
def fields(b):
    i=0;n=len(b)
    while i<n:
        k,i=varint(b,i); f,w=k>>3,k&7
        if w==0: v,i=varint(b,i)
        elif w==2: l,i=varint(b,i); v=b[i:i+l]; i+=l
        elif w==1: v=b[i:i+8]; i+=8
        elif w==5: v=b[i:i+4]; i+=4
        else: raise ValueError(w)
        yield f,w,v
def parse_plane(pb):
    name='';lines=[];meta={}
    for f,w,v in fields(pb):
        if f==2: name=v.decode(errors='replace')
        elif f==3: lines.append(v)
        elif f==4:
            k=None;m=None
            for f2,w2,v2 in fields(v):
                if f2==1:k=v2
                elif f2==2:m=v2
            nm=dn=''
            for f3,w3,v3 in fields(m or b''):
                if f3==2: nm=v3.decode(errors='replace')
                elif f3==4: dn=v3.decode(errors='replace')
            meta[k]=dn or nm
    return name,lines,meta
def parse_line(lb):
    name='';ts=0;evs=[]
    for f,w,v in fields(lb):
        if f==2: name=v.decode(errors='replace')
        elif f==11 and w==2: name=v.decode(errors='replace') or name
        elif f==3: ts=v
        elif f==4:
            mid=off=dur=0
            for f2,w2,v2 in fields(v):
                if f2==1: mid=v2
                elif f2==2: off=v2
                elif f2==3: dur=v2
            evs.append((mid,off,dur))
    return name,ts,evs
if __name__=='__main__':
    b=memoryview(open(sys.argv[1],'rb').read()); sub=sys.argv[2] if len(sys.argv)>2 else None
    for f,w,v in fields(b):
        if f!=1: continue
        name,lines,meta=parse_plane(bytes(v))
        print(f"PLANE {name!r} lines={len(lines)} metas={len(meta)}")
        if sub is None or sub not in name: continue
        for lb in lines:
            ln,ts,evs=parse_line(lb)
            if not evs: continue
            tot=collections.Counter();cnt=collections.Counter()
            for mid,off,dur in evs: tot[meta.get(mid,str(mid))]+=dur; cnt[meta.get(mid,str(mid))]+=1
            span=(max(o+d for _,o,d in evs)-min(o for _,o,_ in evs))/1e9
            print(f"  LINE {ln!r} events={len(evs)} span_ms={span:.1f}")
            for k,vv in tot.most_common(25): print(f"     {vv/1e9:10.2f} ms  n={cnt[k]:6d}  {k[:90]}")
