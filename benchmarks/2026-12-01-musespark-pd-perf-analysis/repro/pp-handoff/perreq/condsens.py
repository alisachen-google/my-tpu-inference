"""condsens.py: the case most favourable to decode-computed turns: extends batched every 3 s, half-price extends, and
the prefill's cache relieved (cache moves per request back to the 64-lane level)."""
import condsim as c
P=0.8; B=c.sim('h2c16a',16,P)['rpc']
for n in ('h2c16a','h2c24l80'):
    L=c.lanes(n)
    for cap in (24,32):
        for nm,kw in (('X=0',{}),('X=2000, as measured',dict(X=2000)),('extend every 3 s',dict(X=2000,interval=3.0)),('extend every 3 s, half price',dict(X=2000,interval=3.0,smalldiv=.5)),('+ 64-lane cache moves',dict(X=2000,interval=3.0,smalldiv=.5,move=.132)),('X=0 + 64-lane cache moves',dict(move=.132))):
            r=c.sim(n,cap,P,L=L,**kw); print({'h2c16a':64,'h2c24l80':80}[n],cap,nm,'%.4f %+.1f%% p90 %.0f p50 %.0f ttft %.1f pf %.2f ext %.2f'%(r['rpc'],100*(r['rpc']/B-1),r['p90'],r['p50'],r['ttft'],r['pf'],r['ext']),flush=True)
