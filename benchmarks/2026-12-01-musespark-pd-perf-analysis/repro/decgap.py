import re, sys, collections
t0, t1 = float(sys.argv[1]), float(sys.argv[2]); WIN=t1-t0
S = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesStart')
D = re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*\(0x0x0_TC0\)ExecutablesComplete\(([^)]*)\)')
B = re.compile(r'\[\d+-\d+-\d+ (\d\d):(\d\d):(\d\d) TP0\] Decode batch, #running-req: (\d+),.*#prealloc-req: (\d+), #transfer-req: (\d+).*#queue-req: (\d+)')
V = re.compile(r'split(\d+)_fwd')
starts=collections.deque(); prev=None; pe=None; pname=None; pn=None
gapk=collections.defaultdict(lambda:[0,0.0]); vby=collections.defaultdict(lambda:[0,0.0]); rows=[]
lastv=None; cyc=collections.defaultdict(lambda:[0,0.0]); lastvstart=None
for l in sys.stdin:
    if l[0]=='I':
        m=S.match(l)
        if m: starts.append(int(m[1])*3600+int(m[2])*60+float(m[3])); continue
        m=D.match(l)
        if m and starts:
            t=int(m[1])*3600+int(m[2])*60+float(m[3]); s=starts.popleft()
            a=s if prev is None else max(s,prev); prev=t
            if t<t0 or a>t1: continue
            name=m[4]; mv=V.search(name) if name.startswith('unquant') else None
            n=(int(mv[1])-1)//2 if mv else None
            if mv:
                vby[n][0]+=1; vby[n][1]+=t-a
                if lastvstart is not None: cyc[n][0]+=1; cyc[n][1]+=a-lastvstart
                lastvstart=a
            if pe is not None and a>pe:
                g=a-pe
                kind='verify' if mv else ('draft' if name.startswith('dflash') else ('spec' if name.startswith('spec_ops') else 'small'))
                pk='verify' if (pname or '').startswith('unquant') else ('draft' if (pname or '').startswith('dflash') else ('spec' if (pname or '').startswith('spec_ops') else 'small'))
                b='<1' if g<.001 else '1-5' if g<.005 else '5-20' if g<.02 else '>20'
                chg=''
                if mv and pn is not None and n!=pn: chg=' bs-change'
                k=(b,pk+'->'+kind+chg); gapk[k][0]+=1; gapk[k][1]+=g
            pe=t; pname=name
            if mv: pn=n
        continue
    m=B.search(l)
    if m:
        t=int(m[1])*3600+int(m[2])*60+int(m[3])
        if t0<=t<=t1: rows.append((int(m[4]),int(m[5]),int(m[6]),int(m[7])))
print("verify forward by batch size: n, count, share of hour, ms each, cycle ms (start to next start)")
for n in sorted(vby):
    c,d=vby[n]; cc,cd=cyc[n]
    print(f"  bs={n:2d} n={c:7d} {100*d/WIN:5.1f}% {1e3*d/c:6.2f} ms  cycle {1e3*cd/max(cc,1):6.2f} ms")
print("idle gaps by size and neighbours (count, seconds, % of hour)")
for k,(c,s) in sorted(gapk.items(), key=lambda x:-x[1][1])[:16]: print(f"  {k[0]:5s} {k[1]:28s} n={c:6d} {s:6.1f} s {100*s/WIN:4.1f}%")
print("batch lines by running-req: share, mean queue, mean transfer, mean prealloc")
g=collections.defaultdict(list)
for r in rows: g[min(r[0]//4*4,16)].append(r)
for k in sorted(g):
    v=g[k]; print(f"  running {k:2d}-{min(k+3,16):2d}: {100*len(v)/len(rows):5.1f}%  queue {sum(x[3] for x in v)/len(v):5.2f}  transfer {sum(x[2] for x in v)/len(v):5.2f}  prealloc {sum(x[1] for x in v)/len(v):5.2f}")
under=[r for r in rows if r[0]<16]
print(f"below cap: {100*len(under)/len(rows):.1f}% of lines; of those, queue>0: {100*sum(1 for r in under if r[3]>0)/len(under):.1f}%, transfer>0: {100*sum(1 for r in under if r[2]>0)/len(under):.1f}%, both 0: {100*sum(1 for r in under if r[3]==0 and r[2]==0)/len(under):.1f}%")
