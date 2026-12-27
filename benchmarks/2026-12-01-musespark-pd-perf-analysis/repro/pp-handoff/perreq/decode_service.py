"""Compare PP and SP decode intervals on one device per decoder at matched sampled load.
Per completed step classify PJRT time since the previous completion, separating empty-queue
time. These intervals include dependencies and are not hardware cycle counts. One-second
binning is descriptive. The two unquant parts include target and draft work. Run on the verified per-role logs from ubench-muse.
"""
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip,re,statistics as st,sys
from decoder_gaps import EXE,BATCH,sec
def service(p):
    name,role=p
    a,b=map(sec,Path('stall',name+'.collect.txt').read_text().split()[2:5:2])
    f=Path('stall',name+'.'+role+'.gz')
    q=defaultdict(list)
    bins=defaultdict(Counter)
    prev=None
    with gzip.open(f) as src:
        for line in src:
            if b'Decode batch' in line and b' TP0 ' in line[:48] and line.startswith(b'[20'):
                if m:=BATCH.search(line): q[sec(line[12:20])].append((int(m[1]),int(m[2])))
                continue
            if b'0x0x0_TC0)Executables' not in line or not (m:=EXE.match(line)):continue
            s=sec(m[1])
            if not a<=s<b:continue
            t=s+int(m[2])/1e6
            if m[3]==b'Start':
                if int(m[5])!=1:continue
                k='empty'
            else:
                n=m[4] or b''
                if n.startswith(b'unquant_'):k='unquant'
                elif n.startswith(b'dflash'):k='draft'
                elif n.startswith(b'spec_ops'):k='spec'
                elif n.startswith(b'tt_jit_index_copy'):k='copy'
                else:k='other'
                if n.startswith(b'dflash2_'):bins[s]['steps']+=1
                if k=='unquant':bins[s]['unquant_parts']+=1
            if prev is not None and t>=prev:bins[s][k]+=(t-prev)*1000
            prev=t
    cols=['unquant','draft','spec','copy','other','empty']
    groups=defaultdict(Counter)
    for s,c in bins.items():
        if not (a+300<=s<min(b,a+(675 if b-a<1200 else 3500)) and s in q and c['steps']>=15):continue
        r,x=map(st.mean,zip(*q[s]))
        key=(round(r),int(x//8))
        c.update(seconds=1,running=r,transfer=x)
        for k in (key,'all',('rows',int((r-.01)//4))):
            groups[k].update(c)
        if b-a >= 3500:
            phase = 'early' if s-a < 1800 else 'late'
            groups[(phase, *key)].update(c)
    total=groups['all']
    assert abs(total['unquant_parts']/total['steps']-2)<.05
    return name,role,groups
def combine(group,weights=None):
    v=Counter()
    for t,c in group.items():
        if weights is None:
            if t!='all':continue
            w=1.
        elif t not in weights:continue
        else:w=weights[t]/c['steps']
        v.update({k:b*w for k,b in c.items()})
    cols=['unquant','draft','spec','copy','other','empty']
    return [round(v['steps']),round(v['running']/v['seconds'],1),round(v['transfer']/v['seconds'],1),*[round(v[k]/v['steps'],3) for k in cols],round(sum(v[k] for k in cols)/v['steps'],3)]
def pair(xs):
    arms={n:defaultdict(Counter) for n in xs}
    print('name role steps running transfer unquant_ms dflash_ms spec_ms index_copy_ms other_ms empty_ms total_ms')
    with ProcessPoolExecutor(4)as p:
        for n,r,g in p.map(service,[(n,r) for n in xs for r in ('decode','decode2') if Path('stall',n+'.'+r+'.gz').exists()]):
            print(n,r,*combine(g),flush=True)
            for k,c in g.items():arms[n][k].update(c)
    x,y=arms.values()
    weights={k:min(x[k]['steps'],y[k]['steps'])for k in x.keys()&y.keys()if isinstance(k,tuple)and isinstance(k[0],int)and min(x[k]['seconds'],y[k]['seconds'])>=5}
    for n,g in arms.items():
        print(n,'matched',*combine(g,weights))
        for i in range(4):
            if ('rows',i) in g:print(n,4*i+1,4*i+4,*combine({'all':g['rows',i]}))
    # Compare within the same part of the measured hour. Identical
    # weights in both periods and arms remove changes in the load mix on
    # this common support. These coarse bins do not match exact KV lengths.
    strata = [k for k in weights if all(
        g[(phase, *k)]['seconds'] >= 5
        for g in (x, y) for phase in ('early', 'late')
    )]
    if strata:
        common = {k:min(g[(phase, *k)]['steps'] for g in (x, y)
                        for phase in ('early', 'late')) for k in strata}
        for n,g in arms.items():
            for phase in ('early', 'late'):
                grid = {k:g[(phase, *k)] for k in common}
                print(n, phase, *combine(grid, common))

if __name__=='__main__':pair(sys.argv[1:])
