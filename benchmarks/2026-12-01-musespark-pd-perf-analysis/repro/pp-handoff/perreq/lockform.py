"""lockform.py <name> [<name> ...]: does a locked KV pool slow the PP prefill at equal context? For trees with PPFORM lines (measurement tree bcf7cc9c00).
Joins each "PPFORM launch" of stage 0 (new tokens, true context of every sequence in it, queue, time since the last launch) with the "Prefill batch" line it
prints right after (locked share of the full pool). Only launches with 5 or more queued. Context = prefix tokens per sequence of the launch, so a continued
chunk of a long prompt counts with the context it really has. Cells: new tokens/s over the time since the previous launch, seconds, share of launches with
7,168 or more new tokens, share of the time spent in passes that launched nothing for lack of memory."""
import re,sys,gzip,collections
sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+float(s[6:])
C=[(0,64e3,'under 64K'),(64e3,192e3,'64K to 192K'),(192e3,400e3,'192K to 400K'),(400e3,9e9,'over 400K')]; L=[(0,.6,'under 60%'),(.6,.8,'60% to 80%'),(.8,.9,'80% to 90%'),(.9,1.01,'over 90%')]
T=collections.defaultdict(lambda:[0.,0,0,0,0.])
for n in sys.argv[1:]:
    a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',open(f'stall/{n}.collect.txt').read()).groups(); A,B=sec(a),sec(b); p=None
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
        if ' PP0 ' not in l[:32]: continue
        if 'PPFORM launch' in l[:70]: p=dict(re.findall(r'(\w+)=(\S+)',l)); p['t']=sec(l[12:20]); continue
        if p is None or 'Prefill batch' not in l: continue
        m=re.search(r'full token usage: ([\d.]+)',l); q,p=p,None
        if not m or not A<=q['t']<=B or int(q['q'])<5: continue
        x=int(q['prefix'])/max(int(q['bs']),1); u=float(m[1]); dt=min(float(q['dt_ms'])/1e3,10.)
        c=next(i for i,k in enumerate(C) if k[0]<=x<k[1]); j=next(i for i,k in enumerate(L) if k[0]<=u<k[1]); t=T[c,j]; nw=int(q['new'])
        t[0]+=dt; t[1]+=nw; t[2]+=1; t[3]+=nw>=7168
        if 'memory' in q['why'] or 'mem_' in q['why']: t[4]+=dt
print('| context per sequence | '+' | '.join(k[2]+' locked' for k in L)+' |\n|---|'+'---|'*len(L))
for i,c in enumerate(C):
    print(f'| {c[2]} | '+' | '.join('-' if T[i,j][0]<4 else f'{T[i,j][1]/T[i,j][0]/1e3:.1f}K ({T[i,j][0]:.0f} s, full {T[i,j][3]/T[i,j][2]:.0%}, refused {T[i,j][4]/T[i,j][0]:.0%})' for j in range(len(L)))+' |')
for j,k in enumerate(L):
    s=[sum(T[i,j][z] for i in range(len(C))) for z in range(5)]
    if s[0]>4: print(f'{k[2]} locked: {s[0]:.0f} s, {s[1]/s[0]/1e3:.1f}K new tokens/s, {s[1]/s[2]:,.0f} tokens a launch, {s[2]/s[0]:.2f} launches/s, refused {s[4]/s[0]:.0%}')
