import sys,re,gzip,collections,pickle,math
runs=pickle.load(open(sys.argv[1],'rb')); f=sys.argv[2]; T0=22*3600+21*60+53
# cycles: start at 'sub' after a gap or after index_copy; record forward start, gap before cycle
cyc=[]; gap=0.0
for i,(a,b,n) in enumerate(runs):
    if i and a-runs[i-1][1]>0.02 and runs[i-1][2]=='index_copy': gap=a-runs[i-1][1]; gs=runs[i-1][1]
    if n.startswith('unquant'):
        cyc.append([a,b,gap,gs if gap else a]); gap=0.0
print('forwards',len(cyc),'with a gap before',sum(1 for c in cyc if c[2]>0),'gap s',sum(c[2] for c in cyc))
B=[]; W=[]
for l in gzip.open(f,'rt',errors='ignore'):
    m=re.match(r'\[2026-12-14 (\d\d):(\d\d):(\d\d) TP0 EP0',l)
    if not m: continue
    t=int(m.group(1))*3600+int(m.group(2))*60+int(m.group(3))
    if 'Prefill batch' in l:
        g=lambda k:int(re.search(re.escape(k)+r': (\d+)',l).group(1))
        B.append((t,g('#new-token'),g('#cached-token'),g('#host-hit-token'),g('#queue-req'),g('#bootstrap-req'),g('#new-seq')))
    elif 'Cache wait diag over' in l:
        w={k:int(ms)/1000 for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l)}
        st={'st_'+k:int(v)/1000 for k,v in re.findall(r'(\w+) (\d+)',re.search(r'stages ms: (.*?);',l).group(1))}
        w.update(st); W.append((t,w))
# greedy monotone match: forward start second vs batch line second (the line prints at dispatch)
j=0; M=[]
for c in cyc:
    s=int(c[0])
    while j<len(B) and B[j][0]<s-1: j+=1
    if j<len(B) and B[j][0]<=s+1: M.append((c,B[j])); j+=1
print('matched',len(M))
def cls(b):
    if b[3]>0: return 'next batch loads from host'
    if b[2]>0: return 'next batch hits on device only'
    return 'next batch has no cached prefix'
agg=collections.defaultdict(lambda:[0,0,0.0,0,0.0])
for c,b in M:
    a=agg[cls(b)]; a[0]+=1
    if c[2]>0: a[1]+=1; a[2]+=c[2]
    a[3]+= (b[4]>0); 
    if c[2]>0 and b[4]>0: a[4]+=c[2]
tot=sum(a[2] for a in agg.values())
print('class: forwards, with gap, gap s (share), mean gap ms, gap s where requests were still queued after this batch')
for k,a in sorted(agg.items(),key=lambda z:-z[1][2]): print(f'  {k:34s} {a[0]:5d} {a[1]:5d} {a[2]:7.1f} s ({100*a[2]/tot:4.1f}%) {1000*a[2]/max(a[1],1):6.0f} ms  queued {a[4]:6.1f} s')
# gap size histogram
h=collections.Counter()
for c,b in M:
    g=c[2]
    if g>0: h['<50ms' if g<.05 else '50-200ms' if g<.2 else '0.2-0.5s' if g<.5 else '0.5-1s' if g<1 else '1-2s' if g<2 else '>2s']+=g
print('gap time by gap length',{k:round(v) for k,v in h.items()})
# host-load gaps vs loaded tokens
import statistics
xs=[(b[3],c[2]) for c,b in M if b[3]>0 and c[2]>0]
for lo,hi in ((0,30000),(30000,100000),(100000,200000),(200000,10**9)):
    v=[g for t,g in xs if lo<=t<hi]
    if v: print(f'  host-loaded {lo//1000}K-{hi//1000}K tokens: n {len(v)} mean gap {1000*sum(v)/len(v):.0f} ms  => {sum(t for t,g in xs if lo<=t<hi)/sum(v)/1000:.0f}K tok per s of gap')
# per-minute: idle vs waits
rows=[]
for t,w in W:
    if not(T0+60<=t<=T0+3540): continue
    idle=sum(c[2] for c in cyc if t-60<=c[0]<t); rows.append((idle,w))
keys=['evict_for_alloc','load_back','ack_wait','backup_for_write_back','st_process_queue','st_other','st_get_next_batch_to_run','st_process_batch_result','st_idle']
def corr(x,y):
    mx=sum(x)/len(x); my=sum(y)/len(y); sx=math.sqrt(sum((a-mx)**2 for a in x)); sy=math.sqrt(sum((b-my)**2 for b in y))
    return sum((a-mx)*(b-my) for a,b in zip(x,y))/(sx*sy) if sx and sy else 0
I=[r[0] for r in rows]; print(f'per minute ({len(rows)} min): device idle mean {sum(I)/len(I):.1f} s; correlation of idle with each scheduler time, and its mean s/min')
for k in keys:
    x=[r[1].get(k,0) for r in rows]; print(f'  {k:28s} r={corr(I,x):+.2f}  mean {sum(x)/len(x):5.1f}')
