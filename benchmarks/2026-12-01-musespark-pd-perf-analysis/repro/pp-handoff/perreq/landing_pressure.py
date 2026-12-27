"""Decode landing traffic vs local KV pressure, at minute counter boundaries.

Use TP0 only and discard incomplete windows. HBM observations are TP0
batch samples. Page totals are full pages delivered via the pipeline.
"""
import collections,gzip,re,sys
from pathlib import Path
from statistics import mean,median
from concurrent.futures import ProcessPoolExecutor
from landing_tail import COUNTERS,sec

sample = re.compile(rb'#running-req: (\d+).*?full token usage: ([\d.]+).*?pre-allocated usage: ([\d.]+).*?#transfer-req: (\d+)')
def collect(params):
    n,role=params
    a,b=map(sec,Path('stall',n+'.collect.txt').read_text().split()[2:5:2])
    b=min(b,a+(3600 if b-a>3500 else 900))
    dest=Path('stall',n+'.'+role+'.gz')
    if not dest.exists():return []
    windows=[]
    samples=collections.defaultdict(list)
    for line in gzip.open(dest):
        if not line.startswith(b'[20') or b' TP0 ' not in line[:52]:continue
        if b'Decode batch' in line and (m:=sample.search(line)):
            samples[sec(line[12:20])].append(tuple(map(float,m.groups())))
        if b'[raiden-landing]' in line and (m:=COUNTERS.search(line)):
            windows.append((sec(line[12:20]),list(map(int,m.groups()))))
    out=[]
    for (i,_),(j,counts) in zip(windows,windows[1:]):
        if not a<=i<j<=b or not 55<=j-i<=65:continue
        pts=[p for t in range(i+1,j) for p in samples[t]]
        if len(pts)<10 or not counts[0]:continue
        batches,used,pinned,wait=zip(*pts)
        out.append((n,role,i-a,len(pts),mean(batches),mean(used),mean(pinned),mean(wait),
                    mean(x>=.85 for x in used),*counts[:5],counts[2]/counts[0]))
    if not out:
        raise RuntimeError((n,role,len(samples),len(windows)))
    return out
if __name__=='__main__':
    print('job role age n run hbm prealloc pending high rooms transfers pages largest multi pages_per_room')
    with ProcessPoolExecutor(4)as pool:
        for rows in pool.map(collect,[(n,r) for n in sys.argv[1:] for r in ('decode','decode2')]):
            for row in rows:print(*row,flush=True)
