"""pairsum.py <ctl prefix> <new prefix> <pairs, comma> [pairs not in the same hour]: paired gains (mean, standard error) from stall/<name>.collect.txt and the prefill logs. Run from ubench-muse."""
import re,sys,subprocess,statistics as s,math,gzip
A,B,P=sys.argv[1],sys.argv[2],[int(x) for x in sys.argv[3].split(',')]; off={int(x) for x in sys.argv[4].split(',')} if len(sys.argv)>4 else set(); R={}
for i in P:
  for k in (A,B):
    n=f'{k}{i}'; t=open(f'stall/{n}.collect.txt').read(); b=open(f'stall/{n}.boot.txt').read()
    m=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t)
    ph=re.search(r'intvty p90/p50=([\d.]+)/[\d.]+ ttft mean/p90=([\d.]+)/([\d.]+)',t) or re.search(r'p90/p50 ([\d.]+)/[\d.]+; TTFT mean/p90 ([\d.]+)/([\d.]+)',t)
    q=subprocess.run(['python3','qtime.py',f'../stall/{n}.prefill.gz',m[1],m[2]],cwd='perreq',capture_output=True,text=True).stdout
    j=re.search(r'\| 30\+ \| (\d+)%',q); w=re.search(r'by time ([\d.]+), bootstrap ([\d.]+)',q); new=c=0
    for l in gzip.open(f'stall/{n}.prefill.gz','rt',errors='ignore'):
      if 'Prefill batch' in l and ' PP0 ' in l[:60] and m[1]<=l[12:20]<=m[2]:
        x=re.search(r'#new-token: (\d+).*#cached-token: (\d+)',l)
        if x: new+=int(x[1]); c+=int(x[2])
    R[n]=dict(rps=float(re.search(r'rps=([\d.]+)',t)[1]),chip=float(re.search(r'chip=(\d+)',t)[1]),p90=float(ph[1]),ttft=float(ph[2]),ttft90=float(ph[3]),jam=float(j[1]) if j else 0.,queue=float(w[1]),boot=float(w[2]),cached=100*c/max(1,c+new)); print(n,{a:round(v,3) for a,v in R[n].items()})
def g(m,ids,rel):
  d=[(R[f'{B}{i}'][m]/R[f'{A}{i}'][m]-1)*100 if rel else R[f'{B}{i}'][m]-R[f'{A}{i}'][m] for i in ids]
  return d,s.mean(d),s.stdev(d)/math.sqrt(len(d))
for nm,ids in(('all',P),('same hour',[i for i in P if i not in off])):
  print('--',nm,len(ids),'pairs')
  for m,rel in(('rps',1),('chip',1),('p90',1),('ttft',1),('ttft90',1),('cached',0),('jam',0),('queue',0),('boot',0)):
    d,a,e=g(m,ids,rel); print(f'{m:7s} {"%" if rel else "abs"} mean {a:+.2f} se {e:.2f} up {sum(x>0 for x in d)}/{len(d)} | control {s.mean(R[f"{A}{i}"][m] for i in ids):.2f} new {s.mean(R[f"{B}{i}"][m] for i in ids):.2f} |',*['%+.1f'%x for x in d] if m in('rps','chip') else '')
