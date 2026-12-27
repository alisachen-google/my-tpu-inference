"""poolsize.py: what the PP8 prefill's full-KV pool would be under other memory settings, from the free memory each stage reports after its pools
(boot lines "available_gpu_mem", run b-byp2) and the sizing code (kv_cache_configurator._profile_available_bytes, HybridSWAPoolConfigurator,
pp_buffered.hbm_reserve_bytes). Free before the pools = free after + pools. The compiled programs loaded in between are not known, so the model is
calibrated on the stage that binds today: its pool must come out as 2,807,040 tokens; the other stages carry the same offset. An estimate, to be
checked at the next boot ("max_total_num_tokens=" and "Reserving ... GB")."""
G=1<<30; HBM=97012*2**20/G; PAGE=256; FULL=4096; PIPE=9*8192
TODAY=dict(full=2807040,swa=247808)
# stage: free GiB after the pools, bytes a window token (target layers + draft on the last stage), hand-off reserve GiB
S={'PP0':(15.27,12288,2.63),'PP1-6':(24.30,12288,9.88),'PP7':(15.71,8192+20480,7.25)}
def cap(stage,share,ratio=.0625,pruned=0.,reserve=None,off=0.):
    free,swa,res=S[stage]; res=res if reserve is None else reserve
    before=free+(TODAY['full']*FULL+TODAY['swa']*swa)/G+(pruned if stage=='PP7' else 0)+off
    b=(before-HBM*(1-share)-res)*G-PIPE*swa
    return int(b//(FULL+ratio*swa))//PAGE*PAGE, before
off=0.
for _ in range(60): off+=(TODAY['full']-cap('PP7',.9,off=off)[0])*(FULL+.0625*S['PP7'][1])/G
print(f'offset that makes PP7 give today\'s pool: {off:.2f} GiB (programs loaded after the budget was taken)')
def left(stage,full,swa_t,pruned):
    free,swa,res=S[stage]; return free+(TODAY['full']-full)*FULL/G+(TODAY['swa']-swa_t)*swa/G+(pruned if stage=='PP7' else 0)-res
print('| setting | PP0 | PP1-6 | PP7 | pool (the smallest) | gain | GiB left beside the hand-off: PP0 / middle / PP7 |\n|---|---|---|---|---|---|---|')
for name,kw in [('today: share 0.90',dict(share=.9)),('share 0.93',dict(share=.93)),('share 0.95',dict(share=.95)),
  ('0.90, unused draft weights dropped (7.70 GiB)',dict(share=.9,pruned=7.7)),('0.92, dropped',dict(share=.92,pruned=7.7)),('0.93, dropped',dict(share=.93,pruned=7.7)),('0.95, dropped',dict(share=.95,pruned=7.7)),
  ('0.95, dropped, window ratio 0.04',dict(share=.95,pruned=7.7,ratio=.04))]:
    c={s:cap(s,off=off,**kw)[0] for s in S}; m=min(c.values()); sw=int(m*kw.get('ratio',.0625))//PAGE*PAGE+PIPE
    l=[left(s,m,sw,kw.get('pruned',0.)) for s in S]
    print(f'| {name} | '+' | '.join(f'{c[s]/1e6:.2f}M' for s in S)+f' | **{m/1e6:.2f}M** | {m/TODAY["full"]-1:+.0%} | '+' / '.join(f'{x:.1f}' for x in l)+' |')
