import sys,re,collections
ms=collections.Counter(); cnt=collections.Counter(); tok=collections.Counter(); n=0; lb=0; secs=0
for l in sys.stdin:
    if 'Load-back wait diag' not in l or ' TP0' not in l: continue
    n+=1; m=re.search(r'over (\d+)s: load-backs (\d+)',l); secs+=int(m[1]); lb+=int(m[2])
    for name,c,t,k in re.findall(r'(\w+) (\d+) / (\d+) / (\d+)',l.split('tok:',1)[1]): cnt[name]+=int(c); ms[name]+=int(t); tok[name]+=int(k)
print('lines',n,'window s',secs,'load-backs',lb)
for k in ('prepare','load','load_room','load_room_ack','load_room_sync','load_alloc_sync','h2d_issue','h2d_issue_to_ack','h2d_blocked'):
    if cnt[k]: print('  %-18s n=%5d  %7.1f s = %5.2f%% of window  %6.0f ms each  %.1fM tok'%(k,cnt[k],ms[k]/1e3,100*ms[k]/1e3/max(secs,1),ms[k]/cnt[k],tok[k]/1e6))
others=[k for k in cnt if k not in ('prepare','load','load_room','load_room_ack','load_room_sync','load_alloc_sync','h2d_issue','h2d_issue_to_ack','h2d_blocked')]
for k in others: print('  %-18s n=%5d  %7.1f s'%(k,cnt[k],ms[k]/1e3))
