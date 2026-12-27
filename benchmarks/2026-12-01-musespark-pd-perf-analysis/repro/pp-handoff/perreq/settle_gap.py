"""From the benchmark directory: python3 perreq/settle_gap.py RUN ...
Aggregate PP tick distances around successful host prefix pulls. Only phases
traced by PP0 and followed by a PP0 bootstrap in the timed window.
Log timestamps at second resolution. Counts of PP0 batch lines are proxies
for iterations, as the scheduler can advance without a batch.
"""
from collections import defaultdict
from pathlib import Path
from statistics import mean
import gzip,re,sys


def measure(n):
    events=defaultdict(lambda:defaultdict(dict))
    pattern=re.compile(rb'^\[20\S+ (\d\d:\d\d:\d\d) PP(\d) PID\d+\] .*?ev=(recall_offer|recall_decision|recall_landed|recall_done|bootstrap) room=(\d+) ')
    t=Path('stall',n+'.collect.txt').read_text()
    a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t).groups()
    def sec(s):return sum(int(x)*k for x,k in zip(s.split(':'),(3600,60,1)))
    a,b=map(sec,(a,b))
    count=0
    with gzip.open(Path('stall',n+'.prefill.gz'))as source:
        for line in source:
            if b' PP0 ' in line[:36] and b'Prefill batch,' in line: count+=1
            if b'dram-offload-trace' not in line:continue
            m=pattern.match(line)
            if not m:continue
            at,stage,event,room=m.groups()
            if event==b'recall_decision' and b'decision=pull' not in line:continue
            if event==b'recall_done' and b'pulled=True' not in line and b'pulled=1' not in line:continue
            events[room][event.decode()][int(stage)]=(sec(at.decode()),count)
    deltas=[]
    for v in events.values():
        if 0 not in v['recall_done'] or 0 not in v['bootstrap'] or 0 not in v['recall_decision']:continue
        boot,j=v['bootstrap'][0]
        if not a<=boot<=b:continue
        c,i=v['recall_done'][0]
        deltas.append((c-v['recall_decision'][0][0],boot-c,j-i,int(j>i),int(j-i>=2),int(j-i>=5)))
    print(n,'n',len(deltas),'decision→done0, done0→bootstrap s, PP0 batches, ≥1, ≥2, ≥5 batch shares',*[round(mean(c),3) for c in zip(*deltas)],flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:measure(n)
