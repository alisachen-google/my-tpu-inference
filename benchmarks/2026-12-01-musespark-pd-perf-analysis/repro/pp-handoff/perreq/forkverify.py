"""forkverify.py <name>: every timed request whose full KV was cached past the usable point. Against the client's records of
the same conversation tree (root): is the fork position the end of an earlier prompt (a window is saved there when that turn
ends), or inside one; and how far is the nearest earlier prompt end below it."""
import gzip,re,sys,collections
sys.path.insert(0,'perreq'); from reusepat import load
from losscause import rx
n=sys.argv[1]; w=re.findall(r'(\d\d):(\d\d):(\d\d)',open(f'stall/{n}.collect.txt').read().split('timed window')[1])[:2]; A,B=[int(h)*3600+int(m)*60+int(s) for h,m,s in w]
R=load(n); byL=collections.defaultdict(list); [byL[r['L']].append(r) for r in R]
seen=set(); K=collections.Counter(); M=collections.Counter(); rows=[]
for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='replace'):
    m=rx.match(l) if 'Recompute diag' in l else None
    if not m or m[4] in seen: continue
    seen.add(m[4]); t=int(m[1])*3600+int(m[2])*60+int(m[3]); L,f,sw,p=int(m[5]),int(m[6]),m[7],int(m[10])
    if not A<=t<=B or f-p<=1024 or not byL.get(L): continue
    r=byL[L][0]; prev=[x for x in R if x['root']==r['root'] and x['t']<r['t']]
    own=[x for x in prev if x['c']==r['c']]; oth=[x for x in prev if x['c']!=r['c']]
    ends=sorted({x['L'] for x in prev}); at=[e for e in ends if -256<=e-f<=512]; below=max([e for e in ends if e<f-256],default=0); longest=max([x['L'] for x in prev],default=0)
    kind='at the end of an earlier prompt' if at else ('inside an earlier longer prompt' if longest>f else 'past every earlier prompt of the tree')
    who='sub-agent first turn' if not own and r['dep']>0 else ('later turn' if own else 'first turn')
    K[who,kind]+=1; M[who,kind]+=f-p; rows.append((f-p,L,f,p,who,kind,f-below if below else None,len(own),len(oth),longest))
print(n); [print(f'  {M[k]/1e6:.2f}M in {K[k]}: {k[0]}, fork {k[1]}') for k in sorted(M,key=lambda k:-M[k])]
print('  lost | prompt | full KV to | usable | who | fork position | distance to nearest prompt end below | own / other earlier prompts | longest earlier')
for x in sorted(rows,key=lambda x:-x[0])[:12]: print('  ',*x,sep=' | ')
