"""Screen exposure to a context budget. Emit only per-arm distributions.

Aggregate both decoders when there are two. Count only streams with observed
first and last times, including those without an interactivity sample. Do
not infer the actual per-rank assignment. At each first token, integrate over
the preceding second, and separately over streaming (descriptive, selected
by its own duration). No generated tokens or shared prefix deduplication.
"""
from collections import defaultdict
from itertools import accumulate
from bisect import bisect_right
from statistics import mean
from pathlib import Path
from streamcheck import percentile
from stream_exposure import load
import sys

def profile(name):
    data=load(name)
    events=defaultdict(lambda:[0,0])
    decoders=1+int(Path('stall',name+'.decode2.gz').exists())
    for _,s,t,n,_,_ in data:
        if t>s:
            for when,w in ((s,1),(t,-1)):
                events[when][0]+=w
                events[when][1]+=w*n
    times=sorted(events)
    def integral(col):
        heights=list(accumulate(events[t][col]/decoders for t in times))
        assert heights[-1]==0
        areas=list(accumulate([0]+[h*(b-a) for h,a,b in zip(heights,times,times[1:])]))
        def area(x):
            i=bisect_right(times,x)-1
            return areas[i]+heights[i]*(x-times[i]) if i>=0 else 0
        return area
    count,tokens=map(integral,[0,1])
    total=[]
    for _,s,t,n,p,r in data:
        if r and t>s and s>times[0]+300:
            total.append((r,count(s)-count(s-1),(tokens(s)-tokens(s-1))/1e6,
                          (count(t)-count(s))/(t-s),(tokens(t)-tokens(s))/(t-s)/1e6,p,n))
    p90=percentile([x[0] for x in total],10)
    print(name,'per-decoder averages after 300 s. n, P90, mean streams, mean M input, %turns, %tail, mean output, mean input')
    def show(s,x,n):
        if x:
            print(s,len(x),percentile([r[0] for r in x],10),round(mean(r[n] for r in x),2),round(mean(r[n+1] for r in x),2),
                  round(len(x)*100/len(total),1),round(sum(r[0]<=p90 for r in x)*100/sum(r[0]<=p90 for r in total),1),
                  round(mean(r[5] for r in x)),round(mean(r[6] for r in x)))
    for n,label in [(1,'before'),(3,'during')]:
        show(label,total,n)
        for counts in [(0,9.5),(9.5,100)]:
            for low,high in [(0,1.5),(1.5,2),(2,2.5),(2.5,100)]:
                show((counts[0],low),[r for r in total if counts[0]<=r[n]<counts[1] and low<=r[n+1]<high],n)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        profile(arg)
