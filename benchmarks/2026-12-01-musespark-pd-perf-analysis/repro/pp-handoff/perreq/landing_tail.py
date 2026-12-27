"""Check PP transfer counters against full-batch PJRT tail exposure on each decoder.

The counters reset at roughly 60 s, with wall times rounded to seconds.
Drop boundary seconds and intervals not fully covered by a profile.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re,sys,gzip
from statistics import mean,median
from decoder_gaps import EXE,BATCH,sec

COUNTERS = re.compile(rb'\[raiden-landing\] rooms=(\d+) transfers=(\d+) pages=(\d+) largest=(\d+) multi=(\d+) \| restores=(\d+) pieces=(\d+) pages=(\d+) largest=(\d+)')

def collect(params):
    name,role,cap=params
    a,b=map(sec,Path('stall',name+'.collect.txt').read_text().split()[2:5:2])
    a,b=a+180,min(b,a+(3600 if b-a>3500 else 900))
    last_end=prev=issued=None
    ops=[]
    batches=defaultdict(list)
    steps=defaultdict(list)
    windows=[]
    path=Path('stall',name+'.'+role+'.gz')
    if not path.exists():return []
    with gzip.open(path) as f:
        for line in f:
            if b' TP0 ' in line[:55] and line.startswith(b'[20'):
                if b'Decode batch' in line and (m:=BATCH.search(line)):
                    batches[sec(line[12:20])].append((int(m[1]),int(m[2])))
                if b'[raiden-landing]' in line and (m:=COUNTERS.search(line)):
                    windows.append((sec(line[12:20]),list(map(int,m.groups()))))
            if b'0x0x0_TC0)Executables' not in line or not (m:=EXE.match(line)):
                continue
            s=sec(m[1])
            if not a-1<=s<b+1:continue
            t=s+int(m[2])/1e6
            if m[3]==b'Start':
                if int(m[5])==1:issued=t
                continue
            label=m[4] or b''
            if label.startswith(b'unquant_') and prev:
                ops.append(((t-max(issued or 0,prev))*1e3,label))
            if label.startswith(b'dflash2_'):
                if last_end and len(ops)==2:
                    steps[s].append((*(x[0] for x in ops),1000*(t-last_end),tuple(x[1] for x in ops)))
                ops=[]
                last_end=t
            prev=t
    sel={s:v for s,v in steps.items() if len(v)>=15 and batches[s] and all(r==cap for r,p in batches[s])}
    if not sel:return []
    modal=Counter(row[3] for v in sel.values() for row in v).most_common(1)[0][0]
    out=[]
    for (left,_),(right,counts) in zip(windows,windows[1:]):
        if not a<=left<right<=b or not 55<=right-left<=65:continue
        vals=[row for s in range(left+1,right) for row in sel.get(s,[]) if row[3]==modal]
        if len(vals)<120:continue
        h=sum(row[1]>5 for row in vals)
        pending=[mean(p for q,p in batches[s]) for s in range(left+1,right) if s in sel]
        out.append((name,role,cap,left,right,*counts,len(vals),h,h/len(vals),mean(r[0] for r in vals),
                    mean(r[1] for r in vals),mean(r[2] for r in vals),median(r[2] for r in vals),mean(pending)))
    return out

if __name__=='__main__':
    print('job role cap start end rooms transfers pages largest multi restores pieces restore_pages largest_restore n slow fraction first_ms second_ms step_ms median_ms pending')
    items=[(p.split(':')[1],r,int(p.split(':')[0])) for p in sys.argv[1:] for r in ('decode','decode2')]
    with ProcessPoolExecutor(5) as pool:
        for window in pool.map(collect,items):
            for record in window:print(*record,flush=True)
