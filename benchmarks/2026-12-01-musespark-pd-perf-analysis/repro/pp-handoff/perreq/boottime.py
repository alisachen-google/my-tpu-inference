"""boottime.py <prefill log> <start> <end>: per request on the first rank, seconds between the trace events of a room."""
import re,sys,gzip,collections
f,a,b=sys.argv[1:4]; sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8]); A,B=sec(a),sec(b); E=collections.defaultdict(list)
cnt=collections.Counter()
for l in gzip.open(f,'rt',errors='ignore'):
    if l[:2]!='[2' or 'dram-offload-trace' not in l or not (' PP0 ' in l[:40] or ' TP0 EP0 ' in l[:45]): continue
    t=sec(l[12:20]); ev=re.search(r'ev=(\w+)',l)[1]; cnt[ev]+=A<=t<=B; m=re.search(r'room=(\d+)',l)
    if m: E[m[1]].append((t,ev,dict(re.findall(r'(\w+)=(\S+)',l))))
print(dict(cnt)); seqs=collections.defaultdict(list)
for r,v in E.items():
    if not A<=v[0][0]<=B: continue
    names=[]
    for t,e,k in v:
        n=e+(':'+k['decision'] if 'decision' in k else '')
        if not names or names[-1]!=n: names.append(n)
    seqs[' > '.join(names)].append((v[-1][0]-v[0][0],[t-v[0][0] for t,_,_ in v]))
N=sum(len(v) for v in seqs.values()); tot=sum(x[0] for v in seqs.values() for x in v)
print('rooms',N,'mean first event to last %.2f s'%(tot/N))
for s,v in sorted(seqs.items(),key=lambda x:-sum(y[0] for y in x[1]))[:12]: print('%5d rooms (%.0f%%) mean %.2f s, %.0f%% of all time | %s'%(len(v),100*len(v)/N,sum(x[0] for x in v)/len(v),100*sum(x[0] for x in v)/tot,s[:260]))
print('--- before leaving bootstrap'); S=collections.defaultdict(list); hist=collections.Counter()
for r,v in E.items():
    t={e:x for x,e,_ in reversed(v)}; d=next((k['decision'] for _,e,k in v if 'decision' in k),None)
    if 'bootstrap' not in t or not A<=t['bootstrap']<=B: continue
    if 'recall_offer' in t:
        p=t['bootstrap']-t['recall_offer']; S[(d,'offer to leave')].append(p); hist[(d,min(p,10))]+=p
        S[(d,'offer to decision')].append(t.get('recall_decision',t['bootstrap'])-t['recall_offer'])
        S[(d,'decision to leave')].append(t['bootstrap']-t.get('recall_decision',t['bootstrap']))
        if 'recall_done' in t and 'recall_decision' in t: S[(d,'decision to landed')].append(t['recall_done']-t['recall_decision']); S[(d,'landed to leave')].append(t['bootstrap']-t['recall_done'])
for k,v in sorted(S.items(),key=str): print(k,'n',len(v),'mean %.2f s sum %.0f s = %.2f requests waiting on average'%(sum(v)/len(v),sum(v),sum(v)/(B-A)))
