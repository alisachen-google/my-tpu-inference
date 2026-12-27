"""Compare interactivity distributions conditional on client load at first token.

Integrate active streams before each first token using all profiled requests.
Count the streams and sum of input lengths in the prior 1 s, *excluding*
the focal request, without looking at how long it went on to run. This
proxy for decode load omits requests in transfer, padding and KV reuse.
Use only same-site, concurrent 3600 s controls or pairs of 900 s pilots. Counts are descriptive:
the request mix and arrival process depend on the serving policy.
"""
from bisect import bisect_right
from collections import defaultdict
from itertools import accumulate
from statistics import mean,quantiles
import sys
from steady_window import samples


def load(name):
    rows=[]
    for start,stop,total,prompt,hit,ttft,rate in samples(name):
        a=start*1e-9
        rows.append((a,a+ttft,stop*1e-9,prompt,total-prompt,rate))
    return rows


def exposures(data,low,high):
    events=defaultdict(lambda:[0,0])
    for _,s,t,n,_,_ in data:
        if t>s:
            for when,w in ((s,1),(t,-1)):
                events[when][0]+=w
                events[when][1]+=n*w
    xs=sorted(events)
    paths=[]
    for col in (0,1):
        height=list(accumulate(events[x][col] for x in xs))
        integral=list(accumulate([0]+[(y-x)*h for x,y,h in zip(xs,xs[1:],height)]))
        assert height[-1]==0
        paths.append((height,integral))
    def area(x):
        j=bisect_right(xs,x)-1
        if j<0:return [0,0]
        return [v[j]+(x-xs[j])*h[j] for h,v in paths]
    for a,s,t,p,n,rate in data:
        if low<=s<high and rate>0 and t>s:
            r,l=[x-y for x,y in zip(area(s),area(s-1))]
            yield (rate,r,l/1e6,p,n)


def quantiles_at_weight(data):
    acc=0
    threshold=.1*sum(w for rate,w in data)
    for rate,w in sorted(data):
        acc+=w
        if acc>=threshold:return rate


def analyze(names, *, pilot=False):
    rows=list(map(load,names))
    begin=[min(r[0] for r in v) for v in rows]
    assert max(begin)-min(begin)<1800
    low=max(begin)+(180 if pilot else 300)
    high=min(begin)+(900 if pilot else 3500)
    assert low < high
    print('common seconds',round(high-low))
    arms=[list(exposures(v,low,high)) for v in rows]
    for n,arm in zip(names,arms):
        cut=quantiles([r[0] for r in arm],n=10,method='inclusive')[0]
        for k,sub in [('overall',arm),('slowest10pct',[r for r in arm if r[0]<=cut])]:
            print(n,k,len(sub),'p90 threshold',round(cut,2),'mean other streams, Mtokens, input, output',
                  *[round(mean(col),3) for col in list(zip(*sub))[1:]])
    for mode in ('mix','streams','context'):
        buckets=[]
        for arm in arms:
            index=defaultdict(list)
            for rate,r,l,p,n in arm:
                key=(int(p//100000),bisect_right((32,128,512,1024,4096),n))
                if mode in ('streams','context'):key+=(int(r//2),)
                if mode=='context':key+=(int(l*2),)
                index[key].append(rate)
            buckets.append(index)
        support=buckets[0].keys()&buckets[1].keys()
        w={k:min(len(b[k]) for b in buckets) for k in support}
        q=[quantiles_at_weight([(r,w[k]/len(b[k])) for k in support for r in b[k]]) for b in buckets]
        print(mode,'effective turns',sum(w.values()),'bins',len(support),'P90',*[round(v,2) for v in q],
              'percent change',round(100*(q[1]/q[0]-1),2))


if __name__=='__main__':
    pilot = sys.argv[1:2] == ['--pilot']
    names = sys.argv[2:] if pilot else sys.argv[1:]
    assert len(names) == 2
    analyze(names, pilot=pilot)
