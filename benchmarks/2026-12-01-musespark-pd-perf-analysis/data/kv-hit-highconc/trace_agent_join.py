import sys,re,calendar,collections,time
rc=collections.defaultdict(list)
for l in open('rc.j-e8f486f1-4d2d-4323-b291.txt'):
    m=re.search(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) TP0.*rid=(\w+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)',l)
    if not m: continue
    ep=calendar.timegm(tuple(int(m[i]) for i in range(1,7)))
    rc[int(m[8])].append((ep,m[7],float(m[9]),int(m[10]),m[11],int(m[12]),int(m[13]),int(m[14]),int(m[15])))
conv=collections.defaultdict(list); byisl=collections.defaultdict(list)
for l in open('cli.j-e8f486f1.txt'):
    f=l.split()
    if f[6]=='None': continue
    r=(float(f[4]),float(f[5]),int(f[6]),f[0],f[1],f[2],f[3],f[9],f[7])
    conv[f[0]].append(r); byisl[r[2]].append(r)
hm=lambda t: time.strftime('%H:%M:%S',time.gmtime(t))
lost=[l.split() for l in open('lost.j-e8f486f1-4d2d-4323-b291.txt')]
N=int(sys.argv[1]) if len(sys.argv)>1 else 8
for unc,rid,isl in lost[:N]:
    isl=int(isl)
    ep=[x for x in rc[isl] if x[1]==rid][0][0]
    c=min(byisl[isl],key=lambda c:abs(c[0]-ep))
    print('=== LOST rid',rid,'isl',isl,'conv',c[3],'depth',c[5])
    for e in sorted(conv[c[3]]):
        if e[0]>c[0]+1: 
            if e[0]<c[0]+900: pass
            else: continue
        if e[0]<c[0]-1500: continue
        d=[x for x in rc[e[2]] if e[0]-5<=x[0]<=e[1]+5]
        ds=' | '.join('%s w=%.0f fk=%d swa=%s hp=%d hl=%d pre=%d unc=%d'%(hm(x[0]),x[2],x[3],x[4],x[5],x[6],x[7],x[8]) for x in d[:3])+(' (+%d)'%(len(d)-3) if len(d)>3 else '')
        print('  turn',e[4],e[6][:4],hm(e[0]),'->',hm(e[1]),'isl',e[2],'osl',e[8],'err',e[7],'::',ds)
