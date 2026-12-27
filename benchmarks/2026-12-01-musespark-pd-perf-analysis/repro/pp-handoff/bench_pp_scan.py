"""CPU floor for the PP receive scan in an idle drain with empty source maps."""
import time,threading,statistics as st,runpy
from sglang_tpu.disaggregation.raiden.pool_transfer import RaidenPoolTransfer, Receive
from sglang_tpu.disaggregation.receiver_poll import poll_receivers
from sglang.srt.disaggregation.utils import _poll_with_failure_injection
def test_scan():
    t = runpy.run_path('test/registered/unit/disaggregation/test_raiden_failure_handling.py')
    for n in [8,16,24,32]:
        f=t['TestPipelineReceiverPolling']()
        mgr=f.manager()
        receivers=f.receivers(mgr,n)
        for r in receivers:mgr.request_status[r.bootstrap_room]=mgr.request_status[t['ROOM']]
        pipeline=RaidenPoolTransfer.__new__(RaidenPoolTransfer)
        pipeline.manager=mgr
        pipeline.lock=threading.RLock()
        pipeline.engine=pipeline.side=None
        pipeline.receives={r.bootstrap_room:Receive([],[],None,{0},{}) for r in receivers}
        pipeline.cleared=set()
        pipeline.done_send=set()
        pipeline.done_recv=set()
        pipeline.failed=set()
        pipeline.producer=False
        mgr.attn_tp_rank=1
        mgr._pipeline=pipeline
        mgr._drain_engine=pipeline.poll
        cases=[lambda:_poll_with_failure_injection(receivers),lambda:poll_receivers(_poll_with_failure_injection,receivers)]
        assert cases[0]()==cases[1]()
        vals=[[],[]]
        for i in range(11):
            for j in (i%2,1-i%2):
                begin=time.perf_counter()
                for _ in range(100):cases[j]()
                vals[j].append((time.perf_counter()-begin)*1e4)
        print("rooms",n,"us",*[round(st.median(x),1)for x in vals],flush=True)
