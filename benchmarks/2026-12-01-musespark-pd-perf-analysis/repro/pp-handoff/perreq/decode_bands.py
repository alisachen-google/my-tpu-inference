"""Summarize decode pressure in the steady window. Run from ubench-muse.

Each observation is a periodic TP0 log sample, not a per-request rate.
Read .latest exports if present and keep only the measured interval.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
import re, gzip, sys, json

line_re = re.compile(rb'Decode batch, #running-req: (\d+).*?accept len: ([0-9.]+).*?#prealloc-req: (\d+), #transfer-req: (\d+).*?gen throughput \(token/s\): ([0-9.]+)')
def sec(t):
    h, m, s = map(int, t.split(':'))
    return h*3600 + m*60 + s

def parse(x):
    name, role = x
    digest = json.loads(Path('stall', name+'.digest.json').read_text())
    a = sec(digest['time'].split()[1])
    b = 3600 if digest['secs']>=3600 else 900
    f = Path('stall', name+'.'+role+'.latest.gz')
    if not f.exists():
        f = Path('stall', name+'.'+role+'.gz')
    data = []
    with gzip.open(f) as stream:
        for line in stream:
            if b'Decode batch,' not in line or b' TP0 ' not in line[:60] or not line.startswith(b'[20'):
                continue
            t = (sec(line[12:20].decode())-a)%86400
            if 300<=t<b and (m:=line_re.search(line)):
                n, ac, q, tr, total = map(float, m.groups())
                if n and total>0:
                    data.append((t,n,ac,q,tr,total/n))
    assert data and max(d[0] for d in data)>b-10, (name,role,len(data))
    return data

def dump(name, data):
    print(name,'samples',len(data),'mean running',round(mean(x[1] for x in data),2),
          'share above 12 (%)',round(100*mean(x[1]>12 for x in data),2),
          'active-row share above 12 (%)',round(100*sum(x[1] for x in data if x[1]>12)/sum(x[1] for x in data),2))
    for lo,hi in [(1,4),(5,8),(9,12),(13,16)]:
        g=[x for x in data if lo<=x[1]<=hi]
        if g:
            print(' ',lo,hi,len(g),*[round(mean(col),3) for col in list(zip(*g))[1:]])

if __name__=='__main__':
    print('running band, samples, mean running, acceptance, prealloc, transfer, aggregate tokens/s divided by sampled running count')
    with ProcessPoolExecutor(max_workers=6) as pool:
        for name in sys.argv[1:]:
            roles=[r for r in ('decode','decode2') if Path('stall',name+'.'+r+'.gz').exists()]
            groups=list(pool.map(parse,[(name,r) for r in roles]))
            dump(name,sum(groups,[]))
