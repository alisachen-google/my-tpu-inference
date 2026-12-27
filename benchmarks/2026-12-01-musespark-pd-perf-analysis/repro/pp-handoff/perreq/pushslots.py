"""pushslots.py <run> [...]: how the push slots of a pipeline prefill are used while there is something to push (stage 0's offload trace).
A slot that a finished push frees stays empty until the next push begins: the stages propose the next branch only then, and its verdict takes a trip through the pipeline."""
import os,gzip,re,sys,collections,statistics as st
base=os.environ.get('BASE',os.path.dirname(os.path.dirname(os.path.abspath(__file__))))+'/stall/'
def stamp(l):
    m=re.search(r' t=(\d+\.\d+)',l)
    if m: return float(m.group(1))
    s=l[12:24]; return int(s[:2])*3600+int(s[3:5])*60+float(re.match(r'\d\d(?:[.,]\d+)?',s[6:]).group(0).replace(',','.'))
G=[];full=0;press=0;rates=collections.Counter();held=collections.Counter();tot=0;sample=[]
for run in sys.argv[1:]:
    ev=[]
    for l in gzip.open(f'{base}{run}.prefill.gz','rt',errors='ignore'):
        if 'ev=push_' not in l or ' PP0 ' not in l or not re.match(r'\d\d:\d\d:\d\d',l[12:20]): continue
        f=dict(re.findall(r'(\w+)=(\S+)',l.split('trace] ')[1])); ev.append((stamp(l),f))
        if len(sample)<2 and f['ev']=='push_held': sample.append(l[:260].strip())
    fl={};done=[];st_='';begins=[];lastt=None;n=0
    for t,f in ev:
        e=f['ev']
        if lastt is not None and st_=='proposing':
            press+=t-lastt; full+=(t-lastt)*(n>=4)
            tot+=(t-lastt)*n
        lastt=t
        if e=='push_gate': st_=f['state']
        elif e=='push_held': held[f['reason']]+=1
        elif e=='push_begun':
            n+=1; begins.append(t)
            if done and st_=='proposing': G.append(t-done.pop(0))
            elif done: done.pop(0)
        elif e=='push_done':
            n-=1; done.append(t); done=done[-4:]
    for i in range(int(begins[0]),int(begins[-1])): rates[sum(i<=b<i+5 for b in begins)]+=1
for s in sample: print(s)
G=sorted(g for g in G if g<30)
print(f'{len(G)} refills of a freed slot while proposing: median {G[len(G)//2]:.1f} s, mean {st.mean(G):.1f} s, p90 {G[int(.9*len(G))]:.1f} s')
print(f'proposing for {press:.0f} s; all four slots taken {100*full/press:.0f}% of it, mean slots taken {tot/press:.2f}; held at a verdict {dict(held)}')
print('most pushes begun in 5 s:',max(rates),'; windows of 5 s by pushes begun:',{k:rates[k] for k in sorted(rates)})
