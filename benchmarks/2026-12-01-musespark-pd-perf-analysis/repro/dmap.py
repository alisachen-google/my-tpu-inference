import gzip,re,sys,collections,bisect,statistics as st
def t(s): h,m,x=s.split(':'); return int(h)*3600+int(m)*60+float(x)
f=sys.argv[1]; ev=[]; db=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if '(0x0x0_TC0)ExecutablesComplete(block_spec' in l:
        m=re.match(r'I\d+ (\S+) .*split(\d+)_fwd',l); ev.append((t(m.group(1)),int(m.group(2))))
    elif 'Decode batch' in l:
        m=re.match(r'\[\S+ (\S+) .*#running-req: (\d+).*accept len: ([\d.]+)',l)
        if m: db.append((t(m.group(1)),int(m.group(2)),float(m.group(3))))
ts=[e[0] for e in ev]; mp=collections.defaultdict(collections.Counter); acc=[]
for tt,r,a in db[len(db)//4:]:
    i=bisect.bisect(ts,tt)-1
    if i>0 and tt-ts[i]<1: mp[ev[i][1]][r]+=1; acc.append(a)
for k in sorted(mp): print(k,mp[k].most_common(3))
print('accept len mean %.2f'%st.mean(acc))
