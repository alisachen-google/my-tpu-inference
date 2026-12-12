import sys,re,collections
ms=collections.Counter(); cnt=collections.Counter(); n=0; secs=0; st=collections.Counter()
for l in sys.stdin:
    if 'Cache wait diag over' not in l or ' TP0' not in l: continue
    n+=1; secs+=int(re.search(r'over (\d+)s',l)[1]); a=l.split('s: ',1)[1]; head=a.split('; tokens:')[0]
    for name,c,t in re.findall(r'(\w+) (\d+) / (\d+) ms',head): cnt[name]+=int(c); ms[name]+=int(t)
    m=re.search(r'stages ms: ([^;]*)',l)
    if m:
        for name,t in re.findall(r'(\w+) (\d+)',m[1]): st[name]+=int(t)
print('lines',n,'window s',secs)
for k,v in sorted(ms.items(),key=lambda kv:-kv[1])[:9]: print('  %-24s n=%6d %7.0f s = %5.1f%%'%(k,cnt[k],v/1e3,100*v/1e3/max(secs,1)))
print('  stages:',', '.join('%s %.1f%%'%(k,100*v/1e3/max(secs,1)) for k,v in sorted(st.items(),key=lambda kv:-kv[1])))
