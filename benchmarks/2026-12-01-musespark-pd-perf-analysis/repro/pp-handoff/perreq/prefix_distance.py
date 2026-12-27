"""Replay page reuse distance across all decoders. No physical routing or eviction inference.

An interval is from the last comparable prefix's end to first admission. Count
distinct 256-token prompt pages admitted in the interval over both decoders.
Use projected page sharing (storesize.Run._pages) and the same matching and
120s cutoff as prefix_route. Does not include calls already active at the
beginning, cross-trace deduplication or generated pages.
"""
from bisect import bisect_right
from collections import Counter,defaultdict
from types import SimpleNamespace
import sys
from prefix_route import histories, old_prefixes, Trace
from storesize import Run, PAGE


def distances(run, trace):
    requests, family = histories(run, trace)
    Run._pages(SimpleNamespace(requests=requests))
    old = {id(row[0]):row for row in old_prefixes(requests, family)}
    times=[]
    last_seen={}
    latest=Counter()
    groups=defaultdict(Counter)
    loss=Counter()
    for r in sorted(requests,key=lambda x:(x['a'],x['s'])):
        if id(r) in old:
            _,key,lag,last,residual,done,same,held = old[id(r)]
            if key=='same':
                i=bisect_right(times,last)
                dist=PAGE*sum(v for j,v in latest.items() if j>=i)
                miss=residual if residual>1024 else 0
                bucket=next(x for x in [10,15,20,25,30,35,40,50,1000] if dist<x*1e6)
                for label in ['all','distance<%04dM'%bucket,'lag<600' if lag<600 else 'lag>=600',
                              'full_loss' if held<=1024 else 'partial_or_hit']:
                    groups[label].update(turns=1,known=done,lost=miss,nmiss=int(miss>0))
                if miss: loss[r['tr']]+=miss
        j=len(times)
        for page in r['d']:
            prev=last_seen.get(page)
            if prev is not None:
                latest[prev]-=1
                if not latest[prev]:del latest[prev]
            last_seen[page]=j
        latest[j]=len(r['d'])
        times.append(r['a'])
    print(run,'same key, >=120s gap. Mutually exclusive distance bins. Aggregate projected tokens.',flush=True)
    print('range turns known missing missing_turns fraction')
    for label,z in sorted(groups.items()):
        print(label,*[z[k] for k in ['turns','known','lost','nmiss']],round(z['lost']/z['known'],4))
    print('traces with loss',len(loss),'largest 5', [v for _,v in loss.most_common(5)],flush=True)


if __name__=='__main__':
    trace=Trace()
    for name in sys.argv[1:]: distances(name,trace)
