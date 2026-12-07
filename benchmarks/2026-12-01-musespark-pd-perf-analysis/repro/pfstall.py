"""pfstall.py <diag-prefill.txt.gz> <HH:MM:SS start> <HH:MM:SS end>: groups PPTICK-STALL stack reports (SGLANG_PP_TICK_SECTIONS=1) into events and counts them by the frame of the rank that is not in a blocking receive."""
import sys,re,gzip,collections
a,b=[sum(float(x)*m for x,m in zip(s.split(':'),(3600,60,1))) for s in sys.argv[2:4]]
L=[]
for l in gzip.open(sys.argv[1],'rt',errors='ignore'):
    if 'PPTICK-STALL' not in l: continue
    m=re.search(r'PPTICK-STALL rank=(\d+) t_ms=(\d+) after=(\w+) stalled_ms=(\d+) stack=(.*)',l)
    if m:
        t=(int(m[2])/1e3)%86400
        if a<=t<=b: L.append((t,int(m[1]),m[3],int(m[4]),m[5].strip().split(' < ')))
L.sort(); ev=[]
for x in L:
    if ev and x[0]-ev[-1][-1][0]<=2.0: ev[-1].append(x)
    else: ev.append([x])
blocked=('recv_object','_drain_async_work','recv_tensor_dict')
C=collections.Counter(); D=collections.Counter()
for e in ev:
    o=[x for x in e if not any(k in x[4][0] for k in blocked)]
    dur=max(x[3] for x in e)/1e3
    if not o: key='(only blocking receives seen)'
    else:
        x=max(o,key=lambda x:x[3]); key=f'{x[2]}: '+' < '.join(x[4][:3])
    C[key]+=1; D[key]+=dur
print(f'stall events (a rank 1 s or more in one section): {len(ev)}, lower bound of stalled time {sum(D.values()):.0f} s')
for k,v in C.most_common(8): print(f'  n={v:3d} >= {D[k]:5.0f} s  {k[:230]}')
