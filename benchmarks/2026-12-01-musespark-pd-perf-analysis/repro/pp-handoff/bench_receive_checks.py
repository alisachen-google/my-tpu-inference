"""Compare actual pre/post poll_receive methods on Receive fixtures. Run in patch checkout, parent path as argv[1]."""
from pathlib import Path
import time,sys,gc,statistics as st,ast,runpy,itertools
import sglang_tpu.disaggregation.raiden.pool_transfer as pool
helpers=runpy.run_path("test/registered/unit/hardware_backend/tpu/test_raiden_pipeline.py")
def load(p):
    path=Path(p)/"sglang_tpu/disaggregation/raiden/pool_transfer.py"
    m,=[x for x in ast.walk(ast.parse(path.read_text())) if isinstance(x,ast.FunctionDef) and x.name=="_poll_receive"]
    g=vars(pool).copy()
    exec(compile(ast.Module([m],[]),str(path),"exec"),g)
    return g["_poll_receive"]
before=load(sys.argv[1])
after=pool.RaidenPoolTransfer._poll_receive
def cases():
    t=helpers["transfer"](attn_tp_size=2)
    out=[]
    for rank,late,failed,done,accepted,part,group,armed,landed,inflight in itertools.product(range(2),range(2),range(2),range(2),range(2),range(3),range(3),range(2),range(2),range(2)):
        def probe(fn):
            t.manager.attn_tp_rank=rank
            t.failed={1} if failed else set()
            t.done_recv={1} if done else set()
            t._parts_landed=lambda x:landed
            calls=[]
            t._release_all_admission=lambda *a:calls.append(1)
            v=helpers["receive"]()
            v.accepted=bool(accepted)
            if late:v.deadline=time.monotonic()-1000
            if armed:v.armed_until=time.monotonic()+600
            for k,x in ((part,v.parts),(group,v.groups)):
                if k:x[1]=dict(future=None,accepted=k==2,armed_until=0.)
            if inflight:v.rings[()]=dict(future=None,accepted=False,armed_until=time.monotonic()+600)
            fn(t,1,v)
            return bool(t.failed),bool(calls)
        assert probe(before)==probe(after)
        out.append(1)
    print(len(out),'state comparisons passed',flush=True)
def timing(q,pattern,rank):
    t=helpers["transfer"](attn_tp_size=2,attn_tp_rank=rank)
    entries=list(enumerate([helpers["receive"]() for i in range(q)]))
    for i,v in entries:
        if pattern=='mix' and i%2:
            v.accepted=i%4==1
            if not v.accepted:v.parts[0]=dict(future=None,accepted=True,armed_until=0.)
        elif pattern=='accepted':v.accepted=True
    loops=max(80,50000//(q*q))
    def once(fn):
        start=time.thread_time_ns()
        for _ in range(loops*q):
            for k,v in entries:fn(t,k,v)
        return (time.thread_time_ns()-start)/loops/1000
    a=[];b=[]
    for i in range(12):
        if i%2: b.append(once(after));a.append(once(before))
        else:a.append(once(before));b.append(once(after))
    a,b=map(st.median,[a[2:],b[2:]])
    print(rank,pattern,q,round(a,2),round(b,2),round(b-a,2),round(100*(b/a-1),1),flush=True)
cases()
gc.disable()
print("rank pattern rooms parent_us head_us delta_us percent")
for r in (0,1):
    for kind in ("waiting","mix","accepted"):
        for q in (4,12,20,24):
            timing(q,kind,r)
