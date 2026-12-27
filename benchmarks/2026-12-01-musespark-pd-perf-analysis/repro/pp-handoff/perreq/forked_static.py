"""Audit long PP0 cache hits vs actual forwards on the 24 x 6 fork test.

Measure coverage per phase by admission order because server timestamps have
only second resolution. Require each phase's full multiset of prompt lengths
to match the client. Count batches over all five repeat phases combined.
"""
from collections import Counter
from pathlib import Path
import gzip
import json
import re
import sys


def inspect(run):
    stats = Path("stall", run + ".static.gz")
    phases = {}
    with gzip.open(stats,"rt",errors="replace") as stream:
        for line in stream:
            if "PDBENCH {" not in line:
                continue
            obj,_ = json.JSONDecoder().raw_decode(line.split("PDBENCH ",1)[1])
            if obj["kind"]=="row" and obj["phase"].startswith("long"):
                phases.setdefault(obj["phase"],[]).append(obj["isl"])
    assert sorted(phases)==["long"+str(i) for i in range(1,7)]
    rows = []
    pushes = Counter()
    batches = []
    rooms = set()
    with gzip.open(Path("stall",run+".prefill.gz"),"rt",errors="replace") as stream:
        for line in stream:
            if ' PP0 ' not in line[:54]:
                continue
            if 'ev=admit ' in line:
                row = dict(re.findall(r'(\w+)=(\S+)',line))
                if int(row['prompt'])>120000:
                    assert row['room'] not in rooms
                    rooms.add(row['room'])
                    rows.append(tuple(int(row[k]) for k in ('prompt','device','host')))
            elif 'ev=push_begun ' in line:
                pushes[int(re.search(r'pushes_inflight=(\d+)',line)[1])]+=1
            elif 'Prefill batch,' in line:
                batches.append(int(re.search(r'#new-token: (\d+)',line)[1]))
    assert len(rows)==144
    for i in range(6):
        assert sorted(phases[f'long{i+1}'])==sorted(p for p,_,_ in rows[i*24:i*24+24])
    def coverage(name, rounds):
        samples = [row for i,row in enumerate(rows) if i//24+1 in rounds]
        tokens = sum(p for p,_,_ in samples)
        hit = sum(d+h for _,d,h in samples)
        print(run,name,"turns",len(samples),"tokens",tokens,"cached",hit,
              "computed",tokens-hit,"hit_pct",round(100*hit/tokens,3))
        return tokens-hit
    count = coverage('fork',[3,5])+coverage('extension',[2,4,6])
    # Ignore trailing one-token probes after final long output. Count any
    # probes inside the window and report the residual independently.
    while batches and batches[-1]==1:
        batches.pop()
    total = n = 0
    for step in reversed(batches):
        total += step
        n += 1
        if total>=count:
            break
    assert 0<=total-count<=sum(step==1 for step in batches[-n:])
    print(run,"PP0 repeat batches",n,"actual new tokens",total,
          "peak pushes",max(pushes),"above four",sum(c for i,c in pushes.items() if i>4))


if __name__=="__main__":
    for run in sys.argv[1:]:
        inspect(run)
