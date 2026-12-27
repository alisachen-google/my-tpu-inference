#!/usr/bin/env python3
"""gapfig.py <muse.json> <spep.rows> <pp.rows> <agg.rows> <out.png>: tokens per dollar against p90 interactivity, TPU7x lines beside VR200 and GB300.
Same inputs and prices as gapreport.py. Only measured or published points carry a marker; the lines between them only guide the eye."""
import json,sys
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
P={'tpu':1.03,'gb300':2.31,'vr200':3.61}; rows=json.load(open(sys.argv[1]))
front=lambda p:sorted(a for a in p if not any(b[0]>=a[0] and b[1]>=a[1] and b!=a for b in p))
gpu=lambda h:front([(r['metrics']['p90_intvty'],r['metrics']['tput_per_gpu']*.0036/P[h]) for r in rows if r['hardware']==h and r['metrics'].get('p90_intvty')])
def tpu(f):
    c=[[x.strip() for x in l.split('|')] for l in open(f)]
    return front([(float(x[5]),float(x[4])*.0036/P['tpu']) for x in c if len(x)>8 and x[0].startswith('j-') and x[4]!='-'])
S=[('TPU7x P/D, SP+EP',tpu(sys.argv[2]),'#257de0',2.6),('VR200 (2026-12-19)',gpu('vr200'),'#f47230',2),('GB300 (2026-12-07, -18)',gpu('gb300'),'#00b894',2),
   ('TPU7x aggregated',tpu(sys.argv[4]),'#f2a600',2),('TPU7x P/D, PP',tpu(sys.argv[3]),'#ee7fac',2)]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#191919','axes.edgecolor':'#c9c9c9','xtick.color':'#666666','ytick.color':'#666666'})
f,a=plt.subplots(figsize=(10,5.6),dpi=160); f.patch.set_facecolor('#ffffff'); a.set_facecolor('#ffffff'); X=620
for n,p,c,w in S:
    q=[]
    for i,(x,y) in enumerate(p):
        if x<=X: q.append((x,y)); continue
        if q: u,v=p[i-1]; q.append((X,v+(y-v)*(X-u)/(x-u)))
        break
    a.plot(*zip(*q),color=c,lw=w,label=n,zorder=3 if w>2 else 2,solid_capstyle='round'); m=[t for t in p if t[0]<=X]
    a.plot(*zip(*m),'o',color=c,ms=7,mec='#ffffff',mew=1.4,zorder=4 if w>2 else 3)
for t,x,y in (('VR200',338,130),('SP+EP P/D',268,118),('GB300',384,33),('aggregated',350,78),('PP P/D',138,90)): a.text(x,y,t,color='#191919',fontsize=11)
a.set_xlim(50,X); a.set_ylim(0,210); a.set_xlabel('p90 interactivity (tokens/s per user)',color='#666666'); a.set_ylabel('million tokens per dollar',color='#666666')
a.grid(axis='y',color='#ececec',lw=1); a.set_axisbelow(True); [a.spines[s].set_visible(False) for s in ('top','right','left')]; a.tick_params(length=0)
a.set_title('SP+EP P/D is 17% to 30% behind VR200 per dollar and ahead of GB300 at every point',loc='left',fontsize=13,fontweight='bold',pad=30)
a.legend(loc='lower left',bbox_to_anchor=(-.01,1.0),ncol=5,frameon=False,fontsize=9.5,handlelength=1.4,columnspacing=1.6,labelcolor='#666666')
f.text(.01,.01,'Muse Spark, AgentX. Dots: measured (TPU) or published (GPU, InferenceX). Per chip-hour: TPU7x $1.03, GB300 $2.31, VR200 $3.61.',fontsize=8.5,color='#666666')
f.tight_layout(rect=(0,.03,1,1)); f.savefig(sys.argv[5])
