"""First-order sensitivity with fixed writes and offers on the two decode stores.

Run as storesize.py with the same environment and trace-enabled profiles.
Only the choice among eligible leaves changes. Keep handed-back leaves first.
Negative powers prioritize retaining shallower branches, positive retain deep
ones. depth is prefix length in pages. 'recent' excludes the newest half of
the age range, and selects the shortest of the older branches.
"""
import collections, os, sys, inspect, textwrap
from pathlib import Path
import storesize as s
import pickle

def load(run):
    # The trusted local cache is only for repeated searches within one run.
    if 'REPLAY_DIR' not in os.environ: return s.Run(run)
    path=Path(os.environ['REPLAY_DIR'])/(run+'.pkl')
    if path.exists():
        with path.open('rb') as f:return pickle.load(f)
    obj=s.Run(run)
    with path.open('xb') as f:pickle.dump(obj,f,protocol=5)
    return obj

def key(n,clock):
    if n.stamp < 0 or policy=='control':return 0 if n.stamp<0 else 1,n.stamp,n.depth,n.digest
    age=1+clock-n.stamp
    if policy=='recent':
        return 1,n.depth,-age,n.digest
    return 1,-age/(n.depth**float(policy)),n.stamp,n.depth,n.digest

def replay(name):
    global policy
    R=load(name)
    start=s.sec(Path('stall',name+'.collect.txt').read_text().split()[2])
    mod=s.load_store(os.environ['TREE'])
    cls=mod.StageLayoutStore
    body=textwrap.dedent(inspect.getsource(cls._evict_leaf))
    assert body.count('node = min(')==1
    body=body.replace('node = min(leaves, key=lambda n: (n.stamp, n.depth, n.digest))', '''if policy=='recent':
        threshold=(self._clock+min(x.stamp for x in leaves))//2
        leaves=[x for x in leaves if x.stamp<=threshold]
    node = min(leaves, key=lambda n:key(n,self._clock))''')
    assert 'key(n,self._clock)' in body
    exec(body,globals())
    cls._evict_leaf=globals()['_evict_leaf']
    for policy in sys.argv[2:] or ['control','0.25','0.5','1','recent','-0.5']:
        counts=collections.Counter()
        offers={}
        for calls in R.calls:
            st,ans=R.replay(mod,calls,59424,619)
            offers.update(ans);counts.update(st.stats)
        cost=R.computed(offers,start,3600)
        if policy=='control':ref=cost
        print(name,policy,cost,round(100*(cost/ref-1),3),
              [R.computed(offers,start+i*900,900) for i in range(4)],
              [counts[k]for k in ('landed_pages','evicted_pages','superseded_windows','miss_no_window')],flush=True)

if __name__=='__main__':replay(sys.argv[1])
