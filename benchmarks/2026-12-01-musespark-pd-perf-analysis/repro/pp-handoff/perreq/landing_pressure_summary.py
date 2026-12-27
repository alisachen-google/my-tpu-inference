import sys,collections
from statistics import mean,correlation
g=collections.defaultdict(list)
for f in sys.argv[1:]:
 for l in open(f).read().splitlines()[1:]:
  n,r,*a=l.split()
  a=list(map(float,a))
  if a[0]>=180:g[n,r].append(a)
def stats(z):
 return len(z),[round(mean(q[i] for q in z),3) for i in [2,3,4,5,6,7,9,12]]
for k,z in g.items():
 print(*k,*stats(z),'corr HBM,prev_HBM,prealloc,running,waiting,pages/room(t-1)',[round(correlation([q[12] for q in z[1:]], [q[i] for q in (z[:-1] if prev else z[1:])]),2) for i,prev in [(3,0),(3,1),(4,0),(2,0),(5,0),(12,1)]])
 low=sorted(z,key=lambda q:q[3]);i=len(z)//2
 print('lo-hi',stats(low[:i]),stats(low[-i:]))
