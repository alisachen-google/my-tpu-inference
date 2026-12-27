"""offer_cost.py <tree>: CPU time of one offer of the decode, through the hook's own way of handing the prompt over, for prompts of several lengths, trace off and on"""
import sys,time,random,statistics as st,logging,types
from array import array
from types import SimpleNamespace
T=sys.argv[1]; sys.path[:0]=[T+'/python',T]
from sglang_tpu.disaggregation.decode_dram_offload import decode_stage_branches as B, stage_layout_store as S, offload_trace as O
import inspect,sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks as H
logging.getLogger(O.__name__).addHandler(logging.NullHandler()); logging.getLogger(O.__name__).propagate=False; logging.getLogger(O.__name__).setLevel(logging.INFO)
src=inspect.getsource(H._send_kv_metadata); as_list='tokens=list(req.origin_input_ids[:limit])' in src; assert as_list or 'tokens=req.origin_input_ids[:limit]' in src
P=256; out=[]
for n in (19968,49920,114176,199936,399872):
    r=random.Random(n); ids=array('q',[r.randrange(200000) for _ in range(n+1)]); row=[]
    for traced in (False,True):
        store=S.StageLayoutStore(page_size=P,pages=51200,window_pages=8,windows=400,resume_stride_pages=128)
        held=ids[:n-4*P]; l=store.reserve((None,None),held,with_window=True,window_ends=list(range(128,len(held)//P,128))); store.commit(l)
        rec=SimpleNamespace(store=store,tracer=O.Tracer() if traced else None); ch=SimpleNamespace(offer_stage_prefix=lambda *a:None,release_prefix_offer=lambda r:None,drain_host_reads=lambda:None,host_prefix_pending=lambda r:False)
        off=B.DecodeStageBranchOfferer(channel=ch,lockstep=SimpleNamespace(min_max=lambda x:(x,x)),receiver=rec,owned_rooms=lambda:()); x=[]
        for room in range(25):
            t=time.perf_counter(); off.offer_stage_prefix(room=room,tokens=list(ids[:n]) if as_list else ids[:n],scope=(None,None)); x.append(1e3*(time.perf_counter()-t)); off.settle_offers()
        assert off.stats['offers']==25; row.append(st.median(x))
    out.append((n,row))
print(sys.version.split()[0],'list' if as_list else 'array',' | '.join(f'{n:,}: off {a:.1f} on {b:.1f}' for n,(a,b) in out))
