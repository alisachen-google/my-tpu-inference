import gzip,re,sys,collections,statistics as st
def t(s): h,m,x=s.split(':'); return int(h)*3600+int(m)*60+float(x)
for f in sys.argv[1:]:
    ev=[]
    for l in gzip.open(f,'rt',errors='ignore'):
        if '(0x0x0_TC0)ExecutablesComplete(' not in l: continue
        m=re.match(r'I\d+ (\S+) .*ExecutablesComplete\((\w+?)_L\d+_split(\d+)_fwd\)',l)
        if m: ev.append((t(m.group(1)),m.group(2),int(m.group(3))))
    ev=ev[len(ev)//3:]
    # step = from one block_spec completion to the next
    bs=[e for e in ev if e[1]=='block_spec_worker']
    per=collections.defaultdict(list)
    for a,b in zip(bs,bs[1:]):
        d=b[0]-a[0]
        if 0<d<0.2: per[b[2]].append(d*1e3)
    # within-step: draft->spec->unquant gaps
    seq=collections.defaultdict(list)
    for a,b in zip(ev,ev[1:]):
        d=(b[0]-a[0])*1e3
        if 0<d<200: seq[(a[1][:6],b[1][:6])].append(d)
    tot=sum(sum(v) for v in per.values())
    print(f,'steps',len(bs),'span %.0f s, in-step time %.0f s'%(bs[-1][0]-bs[0][0],tot/1e3))
    for k in sorted(per,key=lambda k:-sum(per[k]))[:10]:
        v=per[k]; print('  split%-4d n=%6d median %.2f ms mean %.2f share %.1f%%'%(k,len(v),st.median(v),st.mean(v),100*sum(v)/tot))
    for k,v in sorted(seq.items(),key=lambda x:-sum(x[1]))[:6]: print('   gap',k,'n=%d median %.2f mean %.2f'%(len(v),st.median(v),st.mean(v)))
