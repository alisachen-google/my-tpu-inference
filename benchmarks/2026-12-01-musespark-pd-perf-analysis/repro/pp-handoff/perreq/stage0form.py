"""stage0form.py <run>.prefill.gz <hh:mm:ss from> <hh:mm:ss to>: where the time between two launches goes on the first prefill stage, ms, by tokens found in the host cache
(launches with 5 or more requests queued). 'slot' is the wait for the result of the slot to be reused, 'fence' the wait for the device before pages are reused.
Needs the step diagnostics (PPFORM lines, branch muse-main-pd-pp-formdiag)."""
import gzip,re,sys,collections
f,a,b=sys.argv[1:4]; sec=lambda s:int(s[:2])*3600+int(s[3:5])*60+int(s[6:8]); A,B=sec(a),sec(b)
R=[]
for l in gzip.open(f,'rt',errors='ignore'):
    if 'PPFORM launch' not in l: continue
    m=re.search(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP0',l)
    if not m or not A<=sec(m[1])<=B: continue
    R.append({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',l.split('PPFORM launch')[1])})
R=[r for r in R if r['q']>=5 and r['empty']==0]
print(len(R),'launches with 5 or more queued, no missed pass; mean interval %.0f ms'%(sum(r['dt_ms'] for r in R)/len(R)))
seg=['slot','form','match','evict','hostload','fence','launch','result','release','vote','chunk','hievt','ingest','boot','xchg','handoff','other']
print('host-hit tokens | launches |',' | '.join(['dt']+seg))
for lo,hi in ((0,1),(1,50e3),(50e3,150e3),(150e3,300e3),(300e3,600e3),(600e3,9e9)):
    x=[r for r in R if lo<=r['host']<hi]
    if x: print(f"{lo/1e3:.0f}K-{hi/1e3:.0f}K | {len(x)} |",' | '.join('%.0f'%(sum(r.get(k,0) for r in x)/len(x)) for k in ['dt_ms']+seg))
print('all |',len(R),'|',' | '.join('%.0f'%(sum(r.get(k,0) for r in R)/len(R)) for k in ['dt_ms']+seg))
