import sys
f,t0,n=sys.argv[1],float(sys.argv[2]),int(sys.argv[3])
tok=0;b=0;big=0;sizes=[]
for l in open(f):
    r=l.rstrip('\n').split('\t')
    if len(r)<3 or not r[2]: continue
    t=float(r[0])
    if not (t0+60e3<t<t0+3600e3): continue
    b+=1
    for x in r[2].split():
        tl,_,pl=x.split(':'); e=int(tl)-int(pl); tok+=e; sizes.append(e)
sizes.sort()
print('batches %d  chunks %d  prefilled tokens %.1fM (%.0f tok/s)  per request %.0f tok, %.2f batches;  chunk p50 %d p90 %d'%(b,len(sizes),tok/1e6,tok/3540,tok/n,b/n,sizes[len(sizes)//2],sizes[int(.9*len(sizes))]))
