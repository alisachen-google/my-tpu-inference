import sys,collections
# busy_generic.py <exe file> [window_s]: share of the last window in which device 0 has an executable in flight
f=sys.argv[1]; W=float(sys.argv[2]) if len(sys.argv)>2 else 900.0
ev=[]
for l in open(f,errors='ignore'):
    p=l.split()
    if len(p)<2 or p[0].count(":")!=2 or p[1] not in ("Start","Complete"): continue
    h,m,s=p[0].split(':'); t=int(h)*3600+int(m)*60+float(s)
    ev.append((t, 1 if p[1]=='Start' else -1, p[2] if len(p)>2 else ''))
if not ev: sys.exit('no events')
t_end=ev[-1][0]-5; t0=t_end-W
depth=0; busy=0.0; last=None; names=collections.Counter(); dur=collections.Counter(); open_t=[]
gaps=[]; idle_start=None
for t,d,n in ev:
    if t>t_end: break
    if t>=t0 and last is not None and depth>0: busy+=t-max(last,t0)
    if t>=t0 and depth==0 and last is not None and d==1:
        g=t-max(last,t0)
        if g>0: gaps.append(g)
    if d==1: depth+=1; open_t.append(t)
    else:
        if depth>0:
            depth-=1; st=open_t.pop() if open_t else t
            if t>=t0: names[n]+=1; dur[n]+=t-max(st,t0)
    last=t
print('window %.0f s: device busy %.0f s = %.1f%%; idle gaps: %d, >=20 ms: %d (%.0f s), >=100 ms: %d (%.0f s)'%(W,busy,100*busy/W,len(gaps),sum(1 for g in gaps if g>=0.02),sum(g for g in gaps if g>=0.02),sum(1 for g in gaps if g>=0.1),sum(g for g in gaps if g>=0.1)))
for n,c in sorted(dur.items(), key=lambda x:-x[1])[:8]: print('   %-46s n=%6d total %7.1f s mean %8.2f ms'%(n[:46],names[n],c,1e3*c/max(names[n],1)))
