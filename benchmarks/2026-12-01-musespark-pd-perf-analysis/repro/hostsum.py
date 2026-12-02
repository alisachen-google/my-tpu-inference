import sys, pickle, collections, re
d = pickle.load(open(sys.argv[1], 'rb')); h = d['/host:CPU']
ev = sorted((ts / 1e6 + o / 1e9, du / 1e9, n) for (ln, i), (ts, evs) in h.items() for n, o, du in evs)
t0=ev[0][0]; t1=max(a+b for a,b,_ in ev); print('span ms', t1-t0, 'events', len(ev))
tot=collections.Counter(); cnt=collections.Counter()
for a,du,n in ev:
    k=re.sub(r'\d+','#',n)[:70]; tot[k]+=du; cnt[k]+=1
for k,v in tot.most_common(28): print(f"{v:10.1f} ms  n={cnt[k]:6d}  avg={v/cnt[k]:8.3f}  {k}")
def union(sel):
    iv=sorted((a,a+du) for a,du,n in ev if sel(n)); u=0; ce=None; cs=None
    for a,b in iv:
        if ce is None or a>ce:
            if ce is not None: u+=ce-cs
            cs,ce=a,b
        else: ce=max(ce,b)
    if ce is not None: u+=ce-cs
    return u
print('union TransferFromDevice', union(lambda n:'TransferFromDevice' in n))
print('union TransferToDevice', union(lambda n:'TransferToDevice' in n))
print('union any Transfer', union(lambda n:'Transfer' in n))
print('union fwd Execute', union(lambda n:'Execute (' in n and '_fwd' in n))
print('union any Execute', union(lambda n:'Execute (' in n))
