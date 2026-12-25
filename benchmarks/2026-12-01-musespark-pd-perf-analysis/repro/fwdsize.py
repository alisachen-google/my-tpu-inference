"""fwdsize.py <prefill log gz> <start> <end>: service time of the prefill forward (complete - max(own start, previous complete)) on 0x0x0_TC0,
joined in order with the rows of the scheduler's 'Prefill batch' lines (rows padded up to a power of two)."""
import sys,re,gzip,collections,statistics as st
f,a,b=sys.argv[1:4]; sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
A,B=sec(a),sec(b)
rx=re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+\d+ tpu_pjrt_client.cc:\d+\] \(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?')
rb=re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) [^\]]*\] Prefill batch.*?#new-token: (\d+)')
q=collections.deque(); prev=0; F=[]; R=[]; names=collections.Counter(); busy=0; other=0
for l in gzip.open(f,'rt',errors='ignore'):
    if 'Prefill batch' in l:
        m=rb.match(l)
        if m: R.append((sec(m.group(1)),int(m.group(2))))
        continue
    if '(0x0x0_TC0)Executables' not in l: continue
    m=rx.match(l)
    if not m: continue
    t=sec(m.group(1))
    if m.group(2)=='Start': q.append(t)
    elif q:
        s=max(q.popleft(),prev); prev=t; n=m.group(3) or ''
        if A<=t<=B:
            busy+=t-s
            if 'unquant' in n and 'fwd' in n: F.append((n,(t-s)*1e3)); names[n]+=1
r=[x for x in R if A<=x[0]<=B]
print(f.split('/')[-1],'busy %.1f%%'%(100*busy/(B-A)),'fwd n',len(F),'total %.0f s'%(sum(x[1] for x in F)/1e3),'batches',len(r),'rows/s %.0f'%(sum(x[1] for x in r)/(B-A)),names.most_common(6))
for k in sorted(names):
    v=sorted(x[1] for x in F if x[0]==k); print('  ',k,'n',len(v),'mean %.1f p25 %.1f median %.1f p75 %.1f'%(sum(v)/len(v),v[len(v)//4],v[len(v)//2],v[3*len(v)//4]))
