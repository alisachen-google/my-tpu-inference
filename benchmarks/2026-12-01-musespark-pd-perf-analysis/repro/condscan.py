"""condscan.py: gain of decode-computed short follow-up turns in condsim.py (requests per chip-s, p90), against X=0."""
import condsim as c
P=0.8
r=c.sim('h2c16l72',16,P); print('check, not fitted: h2c16l72 req %+.1f%% p90 %.0f/145 ttft %.1f/20.1'%(100*(r['rpc']/.2396-1),r['p90'],r['ttft']))
B=c.sim('h2c16a',16,P); print('base 64 lanes cap 16: %.4f p90 %.0f'%(B['rpc'],B['p90']))
print('| lanes | cap | X | back | req/chip-s | gain on base | p90 | p50 | TTFT | prefill busy | extend share of decode | turns per extend |')
for n in ('h2c16a','h2c24l80'):
    L=c.lanes(n)
    for cap in (16,24,32):
        for X in (0,1000,2000,4000,8000):
            for back in (('recall','compute') if X else ('recall',)):
                r=c.sim(n,cap,P,X=X,back=back,L=L); print('|',{'h2c16a':64,'h2c24l80':80}[n],'|',cap,'|',X,'|',back if X else '-','| %.4f | %+.1f%% | %.0f | %.0f | %.1f | %.2f | %.2f | %.1f |'%(r['rpc'],100*(r['rpc']/B['rpc']-1),r['p90'],r['p50'],r['ttft'],r['pf'],r['ext'],r['ereq']),flush=True)
