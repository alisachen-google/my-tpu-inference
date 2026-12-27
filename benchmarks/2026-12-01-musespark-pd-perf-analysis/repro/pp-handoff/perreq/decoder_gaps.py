"""Estimate decode dispatch gaps on the first TPU core, grouped by whole-second load.

Run from ubench-muse, with archived role-correct logs and collect.txt.
The last completion before an empty-to-nonempty transition bounds time
without a queued executable. It need not be time lost on the critical path.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import re
import statistics
import sys

EXE = re.compile(rb'^I\d{4} (\d\d:\d\d:\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client\.cc:\d+\] '
                 rb'\(0x0x0_TC0\)Executables(Start|Complete)(?:\(([^)]*)\))?: '
                 rb'[+-]{2}in_flight_computations_count_: (\d+)')
BATCH = re.compile(rb'Decode batch,.*?#running-req: (\d+).*?#transfer-req: (\d+)')

def sec(s):
    return 3600*int(s[:2])+60*int(s[3:5])+int(s[6:8])

def summarize(name):
    n, role = name
    path = Path('stall')
    a, b = map(sec,(path/(n+'.collect.txt')).read_text().split()[2:5:2])
    q = defaultdict(list)
    by_sec = defaultdict(Counter)
    data = []
    prev = last = None
    first = None
    with gzip.open(path/(n+'.'+role+'.gz')) as src:
        for line in src:
            if b'Decode batch' in line and b' TP0 ' in line[:48] and line.startswith(b'[20'):
                if m:=BATCH.search(line):
                    q[sec(line[12:20])].append((int(m[1]),int(m[2])))
                continue
            if b'0x0x0_TC0)Executables' not in line or not (m:=EXE.match(line)):
                continue
            s = sec(m[1])
            if not a<=s<b:continue
            t = s+int(m[2])/1e6
            if first is None:first=t
            last=t
            if m[3]==b'Start':
                if int(m[5])==1:
                    if prev is not None and t>prev[0]:
                        data.append((s,(t-prev[0])*1e3,prev[1]))
                        by_sec[s]['gap']+=(t-prev[0])*1e3
                    prev=(t,'<start>')
                continue
            program=re.sub(r'_split\d+', '', (m[4] or b'?').decode('ascii','replace'))
            if program.startswith('unquant_') and prev is not None:
                by_sec[s]['step']+=.5
                by_sec[s]['kernel']+=(t-prev[0])*1e3
            prev=(t,program)
    if not data or not q:
        raise ValueError('incomplete events '+n+' '+role)
    counts=Counter()
    for s,gap,p in data:counts[p]+=gap
    bins = [(0,.2),(.2,1),(1,5),(5,20),(20,100),(100,float('inf'))]
    parts=[round(sum(x for _,x,_ in data if low<=x<high)/1e3,2) for low,high in bins]
    groups=defaultdict(Counter)
    for s,v in by_sec.items():
        if s<a+300 or s>=min(a+900,b) or s not in q:continue
        running,xfers=map(statistics.mean,zip(*q[s]))
        if not (5<=running<=12):continue
        # Keep this as a secondary association check. Decode progress and
        # transfer counts sample changing batches, at one-second granularity.
        key=('5-8' if running<=8 else '9-12', 'low' if xfers<8 else 'high')
        groups[key].update(v)
        groups[key].update(dict(samples=1,bs=running,xfer=xfers))
    output=[f'{n} {role} duration {last-first:.2f}s gaps_s {parts} top_s '+
            str([(p,round(x/1e3,3)) for p,x in counts.most_common(4)])]
    for key,v in sorted(groups.items()):
        if v['samples']<15 or not v['step']:continue
        output.append(f"{n} {role} {key} n={v['samples']} bs={v['bs']/v['samples']:.2f} "
                      f"xfer={v['xfer']/v['samples']:.2f} gap_ms={v['gap']/v['step']:.3f} "
                      f"verify_ms={v['kernel']/v['step']:.3f}")
    return '\n'.join(output)

if __name__=='__main__':
    jobs=[(n,r) for n in sys.argv[1:] for r in ['decode','decode2']
          if Path('stall',n+'.'+r+'.gz').is_file()]
    with ProcessPoolExecutor(5) as pool:
        for result in pool.map(summarize,jobs):print(result,flush=True)
