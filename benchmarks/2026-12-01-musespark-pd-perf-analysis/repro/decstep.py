import re,sys,collections,gzip
S=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*ExecutablesStart')
D=re.compile(r'^I\d+ (\d\d):(\d\d):(\d\d\.\d+) .*ExecutablesComplete\(([^)]*)\)')
t=lambda m:int(m[1])*3600+int(m[2])*60+float(m[3])
starts=collections.deque(); by=collections.defaultdict(list); prev=0; allp=collections.Counter(); alls=collections.Counter()
for l in gzip.open(sys.argv[1],'rt',errors='replace'):
    if 'ExecutablesStart' in l:
        m=S.match(l)
        if m: starts.append(t(m))
    elif 'ExecutablesComplete' in l:
        m=D.match(l)
        if m and starts:
            s=starts.popleft(); e=t(m); d=(e-max(s,prev))*1e3; prev=e; nm=m[4]
            allp[nm]+=1; alls[nm]+=d
            if nm.startswith('unquant') and nm.endswith('_fwd'): by[nm].append(d)
tot=sum(sum(v) for v in by.values()); print('verify total s %.0f, all programs s %.0f'%(tot/1e3,sum(alls.values())/1e3))
rows=[]
for nm,v in by.items():
    v2=sorted(v); rows.append((int(re.search(r'split(\d+)',nm)[1]),len(v),sum(v)/1e3,100*sum(v)/tot,sum(v)/len(v),v2[len(v)//10],v2[len(v)//2],v2[int(len(v)*.9)],v2[int(len(v)*.99)]))
for r in sorted(rows): print('split%-3d n=%7d sum=%6.0fs %5.1f%% mean=%6.2f p10=%6.2f p50=%6.2f p90=%6.2f p99=%7.2f'%r)
print('other programs by time:'); 
for nm,s in sorted(alls.items(),key=lambda kv:-kv[1])[:40]:
    if not (nm.startswith('unquant') and nm.endswith('_fwd')): print('  %-50s n=%7d %6.0fs mean %.3f ms'%(nm[:50],allp[nm],s/1e3,s/allp[nm]))
