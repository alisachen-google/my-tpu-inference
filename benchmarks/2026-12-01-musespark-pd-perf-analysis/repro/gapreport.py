#!/usr/bin/env python3
"""gapreport.py <muse.json> <spep.rows> <pp.rows> <agg.rows> <agg small-cap.rows>: distance of the TPU7x curves to VR200 and GB300, per chip and per dollar.
muse.json = public InferenceX rows (see gpucurve.py); *.rows = output of dashrows.sh <sheet>. Straight lines between measured points; nothing is extrapolated.
Prices per chip-hour (team convention): TPU7x 1.03, GB300 2.31, VR200 3.61. Needed tok/s per TPU chip for equal cost = GPU value x 1.03 / GPU price."""
import json,sys
P={'tpu':1.03,'gb300':2.31,'vr200':3.61}
rows=json.load(open(sys.argv[1]))
def front(pts):                                  # keep points no other point beats on both axes
    return sorted(p for p in pts if not any(q[0]>=p[0] and q[1]>=p[1] and q!=p for q in pts))
def gpu(hw): return front([(r['metrics']['p90_intvty'],r['metrics']['tput_per_gpu'],f"{r['framework']} {r['num_prefill_gpu']}+{r['num_decode_gpu']} c{r['conc']} {r['date']}") for r in rows if r['hardware']==hw and r['metrics'].get('p90_intvty')])
def tpu(f):
    o=[]
    for l in open(f):
        c=[x.strip() for x in l.split('|')]
        if len(c)<9 or not c[0].startswith('j-') or c[4]=='-' : continue
        o.append((float(c[5]),float(c[4]),c[0],c[6],float(c[7])/1e3))
    return front(o)
def at(cv,x):
    if x<cv[0][0]: return cv[0][1],'below first point: its value is a floor'
    for a,b in zip(cv,cv[1:]):
        if a[0]<=x<=b[0]: return a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]),'interpolated'
    return None,'past the last point'
vr,gb=gpu('vr200'),gpu('gb300'); sp,pp,ag,sc=(tpu(f) for f in sys.argv[2:6])
print('VR200 frontier:',[(round(a,1),round(b),c) for a,b,c in vr]); print('GB300 frontier:',[(round(a,1),round(b),c) for a,b,c in gb]); 
for n,c in (('SP+EP P/D',sp),('PP P/D',pp),('aggregated sheet',ag),('aggregated small cap',sc)): print(n,'frontier:',[(p[0],round(p[1])) for p in c])
print('\n| p90 interactivity | TPU point (measured) | job | lanes | mean TTFT s | VR200 per GPU (interp.) | TPU per $ vs VR200 | tok/s per chip needed | missing | GB300 per GPU (interp.) | TPU per $ vs GB300 |\n|'+'---|'*11)
def table(cv):
    for p in cv:
        v,_=at(vr,p[0]); g,_=at(gb,p[0]); need=v*P['tpu']/P['vr200'] if v else None; ng=g*P['tpu']/P['gb300'] if g else None
        print(f"| {p[0]:.1f} | {p[1]:,.0f} | `{p[2]}` | {p[3]} | {p[4]:.1f} | {v:,.0f} | {p[1]/need-1:+.0%} | {need:,.0f} | {need/p[1]-1:+.0%} | {g:,.0f} | {p[1]/ng-1:+.0%} |" if v and g else f"| {p[0]:.1f} | {p[1]:,.0f} | `{p[2]}` | - |")
print('SP+EP P/D'); table(sp); print('PP P/D'); table(pp); print('aggregated sheet'); table(ag); print('aggregated small cap'); table(sc)
print('\nP/D (SP+EP) against the aggregated lines at the same p90'); print('| p90 | P/D | aggregated sheet | P/D vs it | aggregated small cap | P/D vs it |\n|---|---|---|---|---|---|')
for p in sp:
    a,na=at(ag,p[0]); s,ns=at(sc,p[0]); print(f"| {p[0]:.1f} | {p[1]:,.0f} | "+(f"{a:,.0f} | {p[1]/a-1:+.1%}" if a else '- | -')+' | '+(f"{s:,.0f}{' (floor)' if 'floor' in ns else ''} | {p[1]/s-1:+.1%}" if s else '- | -')+' |')
