import sys,re,gzip,collections,pickle
f=sys.argv[1]; T0=22*3600+21*60+53; T1=T0+3540
q=collections.deque(); prev=None; runs=[]
rx=re.compile(r'I1214 (\d\d):(\d\d):(\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
for l in gzip.open(f,'rt',errors='ignore'):
    m=rx.search(l)
    if not m: continue
    t=int(m.group(1))*3600+int(m.group(2))*60+float(m.group(3))
    if m.group(4)=='Start': q.append(t)
    elif q:
        s=q.popleft(); a=s if prev is None else max(s,prev); prev=t
        if T0<=a<=T1: runs.append((a,t,re.sub(r'\d+','#',m.group(5)).replace('tt_jit_','')))
pickle.dump(runs,open(sys.argv[2],'wb'))
names=collections.defaultdict(lambda:[0,0.0])
for a,b,n in runs: names[n][0]+=1; names[n][1]+=b-a
busy=sum(b-a for a,b,n in runs); print(f'runs {len(runs)} busy {busy:.0f} s of 3540')
for n,(c,d) in sorted(names.items(),key=lambda z:-z[1][1])[:16]: print(f'  {n:50s} {c:7d} {d:8.1f} s {1000*d/c:8.2f} ms')
pairs=collections.defaultdict(lambda:[0,0.0,0.0]); idle=0
for i in range(1,len(runs)):
    g=runs[i][0]-runs[i-1][1]
    if g<=0: continue
    idle+=g; p=pairs[(runs[i-1][2],runs[i][2])]; p[0]+=1; p[1]+=g; p[2]=max(p[2],g)
print(f'idle {idle:.0f} s; by (program before gap -> program after gap): count, total s, mean ms, max s')
for k,(c,d,mx) in sorted(pairs.items(),key=lambda z:-z[1][1])[:22]: print(f'  {k[0][:32]:32s} -> {k[1][:32]:32s} {c:7d} {d:7.1f} s {1000*d/c:8.1f} ms  max {mx:.1f}')
