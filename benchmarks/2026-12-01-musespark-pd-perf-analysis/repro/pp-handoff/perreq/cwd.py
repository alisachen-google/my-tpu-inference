import sys,re,collections,gzip
f,t0,t1=sys.argv[1],sys.argv[2],sys.argv[3]
S=collections.defaultdict(lambda: collections.defaultdict(lambda:[0,0.0])); N=collections.Counter()
for l in gzip.open(f,'rt',errors='replace'):
    if 'Cache wait diag over' not in l: continue
    m=re.match(r'\[\d+-\d+-\d+ (\d+:\d+:\d+) (\S+)',l)
    if not m or not (t0<=m.group(1)<=t1): continue
    st=m.group(2); N[st]+=1
    for k,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms',l):
        S[st][k][0]+=int(c); S[st][k][1]+=float(ms)
for st in sorted(S):
    if len(sys.argv)>4 and st not in sys.argv[4:]: continue
    wall=N[st]*60.0
    print(st,'minutes',N[st],'| % of wall, calls:', '; '.join('%s %.1f%% (%d)'%(k,100*v[1]/1000/wall,v[0]) for k,v in sorted(S[st].items(), key=lambda x:-x[1][1]) if v[1]/1000/wall>0.002))
