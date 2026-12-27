"""When does a PP prefill let go of a request's KV? The real release vote, run by eight concurrent stages.

Real code: SchedulerPPMixin.event_loop_pp_disagg_prefill with its launch hook, release vote and result-point hook, and
PPConsensusStore over zmq. Stand-ins: the forward (a serial device per stage, FWD seconds, that needs the previous
stage's output), the transfer (starts once every stage has handed its share over, lasts a drawn time) and the release
itself (recorded, not freed). Requests per launch, transfer times and client aborts are drawn from a seed.

Modes: result = every stage hands over at its own result point (what runs today);
       close  = early close, votes at the result point only;
       vote   = early close and votes before the result point (branch muse-main-pd-pp-early-vote).

Checked for every request: all stages release it in the same iteration with the same verdict, none before its own
result point or while the decode still reads, none twice, none left over, and no vote is left in the store.

Run inside the unit-test container, from a tree of that branch:
  MODES=result,close,vote ut.sh <tree> -s <this file>
SCALE shortens the clock (0.25: four times faster than real time); times are printed in unscaled seconds."""
import os, random, statistics, sys, threading, time
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, "test/registered/unit/hardware_backend/tpu")
import test_pp_disagg_wave_multistage as ms  # the loops' test harness of the tree
import torch
from sglang.srt.disaggregation import pp_consensus_store
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers import scheduler_pp_mixin
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.model_executor.forward_mode import ForwardMode

SCALE = float(os.environ.get("SCALE", 0.25))
FWD = 0.256 * SCALE
SIZE = 8
STEPS = int(os.environ.get("STEPS", 240))
SEEDS = [int(x) for x in os.environ.get("SEEDS", "1,2").split(",")]
XFER = tuple(float(x) * SCALE for x in os.environ.get("XFER", "0.05,0.35").split(","))
ABORT = float(os.environ.get("ABORT", 0.0))


class Room:
    """One request's transfer, shared by the stages: the decode reads once all shares are handed over."""

    def __init__(self, lasts):
        self.lasts, self.lock, self.given, self.start = lasts, threading.Lock(), set(), None

    def hand_over(self, rank, at):
        with self.lock:
            self.given.add(rank)
            if len(self.given) == SIZE and self.start is None:
                self.start = at

    def ended(self):
        with self.lock:
            return self.start is not None and time.monotonic() >= self.start + self.lasts

    def reading(self):
        with self.lock:
            return self.start is not None and self.start <= time.monotonic() < self.start + self.lasts


class Sender:
    def __init__(self, room):
        self.room, self.done, self.failed = room, False, False

    def poll(self):
        if self.failed:
            return KVPoll.Transferring if self.room.reading() else KVPoll.Failed
        self.done = self.done or self.room.ended()
        return KVPoll.Success if self.done else KVPoll.Transferring


class Clock:
    """Forward i of stage k starts after stage k-1's forward i and its own forward i-1."""

    def __init__(self):
        self.lock, self.end = threading.Condition(), {}

    def run(self, rank, i, stop):
        with self.lock:
            while rank and (rank - 1, i) not in self.end:
                self.lock.wait(0.05)
                if stop.is_set():
                    raise ms.Stopped
            ready = self.end[rank - 1, i] if rank else 0
        time.sleep(max(0, ready - time.monotonic()))  # the hand-off: the loop waits for the activations
        with self.lock:
            start = max(time.monotonic(), max((e for (r, _), e in self.end.items() if r == rank), default=0))
            self.end[rank, i] = start + FWD
            for key in [k for k in self.end if k[1] < i - 40]:
                del self.end[key]
            self.lock.notify_all()
        return self.end[rank, i]


class Info:
    """broadcast_object for PPConsensusStore."""

    def __init__(self):
        self.ready, self.value = threading.Event(), None

    def broadcast_object(self, obj, src=0):
        if obj is not None:
            self.value = obj
            self.ready.set()
        assert self.ready.wait(20)
        return self.value


def run(mode, seed):
    rng = random.Random(seed)
    schedule = [ForwardMode.EXTEND] * STEPS
    plan = [[(rng.uniform(*XFER), rng.random()) for _ in range(rng.choice((0, 1, 1, 1)))] for _ in range(STEPS)]
    rooms = [[Room(lasts) for lasts, _ in step] for step in plan]
    # An abort reaches every stage in the same iteration, 1 to 20 iterations after the launch.
    aborts = {}
    for n, step in enumerate(plan):
        for m, (_, draw) in enumerate(step):
            if draw < ABORT:
                aborts.setdefault(n + rng.randint(1, 20), []).append((n, m))
    fabric, clock, info = ms.Fabric(SIZE), Clock(), Info()
    log = [dict() for _ in range(SIZE)]  # rank -> (n, m) -> facts
    errors, stages = fabric.errors, []

    def build(rank):
        sched, wave = ms.stage(fabric, rank, DisaggregationMode.PREFILL, schedule)
        sched._pp_init_wave = lambda: None
        sched.test_parallel.attn_tp_rank = sched.test_parallel.attn_cp_rank = 0
        for name in ("_pp_pd_stage_ready", "_pp_pd_create_transfer_votes", "_pp_pd_get_prefill_transferred_ids"):
            delattr(sched, name)  # back to the real methods
        sched.pp_group.broadcast_object = info.broadcast_object
        sched._deferred_chunked_sender_aborts, sched.attn_cp_cpu_group, sched.attn_tp_cpu_group = [], None, None
        step, live = [-1], {}
        ingest = sched.ingest_requests

        def receive(**kw):
            data = ingest(**kw)
            step[0] = data[1]
            for key in aborts.get(step[0], ()):
                req = live.get(key)
                if req is None:
                    continue
                if req in sched.disagg_prefill_transfer_queue:  # as _abort_prefill_transfer
                    if req.disagg_kv_sender.poll() != KVPoll.Success:
                        req.disagg_kv_sender.failed = True
                else:
                    req.aborted = True  # its result point drops it
            return data

        sched.ingest_requests = receive

        def launch(mb_id, cur, proxy, metadata, queue):
            n = cur.ordinal
            end = clock.run(rank, n, fabric.stop)
            cur.reqs = [
                SimpleNamespace(key=(n, m), disagg_kv_sender=Sender(room), pp_transfer_vote_id=None,
                                pp_drain_vote_id=None, aborted=False)
                for m, room in enumerate(rooms[n])
            ]
            for req in cur.reqs:
                live[req.key] = req
                log[rank][req.key] = {"launch": time.monotonic()}
                if mode != "result":  # early close: at launch, on the last stage once its forward has ended
                    req.disagg_kv_sender.room.hand_over(rank, end)
            return SimpleNamespace(ordinal=n), Mock()

        sched._pp_launch_batch = launch
        sched._pp_recv_proxy = lambda cur: None
        sched._pp_send_proxy = lambda result: None
        sched._pp_commit_proxy_send_work = lambda: None
        sched._pp_pd_send_deferred_output = lambda mb_id: None

        def outputs(first_rank_mb, next_mb, before_forward=False):
            batch = sched.mbs[next_mb]

            def synchronize():
                while batch is not None:
                    with clock.lock:
                        end = clock.end.get((SIZE - 1, batch.ordinal))
                    if end is not None:
                        return time.sleep(max(0, end - time.monotonic()))
                    if fabric.stop.wait(0.001):
                        raise ms.Stopped

            return None, None, SimpleNamespace(synchronize=synchronize)

        sched._pp_commit_send_output_work_and_preprocess_output_tensors = outputs

        def result_point(batch, result):
            for req in batch.reqs:
                log[rank][req.key].update(result=time.monotonic(), result_step=step[0])
                if req.aborted:
                    log[rank][req.key].update(released=time.monotonic(), release_step=step[0], verdict="dropped")
                    live.pop(req.key)
                    continue
                if mode == "result":
                    req.disagg_kv_sender.room.hand_over(rank, time.monotonic())
                sched.disagg_prefill_transfer_queue.append(req)

        sched._pp_process_batch_result = result_point

        def release(consensus):
            consensus = consensus or {}
            done = [r for r in sched.disagg_prefill_transfer_queue if r.pp_transfer_vote_id in consensus]
            for req in done:
                sched.disagg_prefill_transfer_queue.remove(req)
                live.pop(req.key)
                failed = consensus[req.pp_transfer_vote_id]
                if req.disagg_kv_sender.room.reading() or not (failed or req.disagg_kv_sender.room.ended()):
                    errors.append(AssertionError(f"stage {rank} released {req.key} under the decode's read"))
                log[rank][req.key].update(released=time.monotonic(), release_step=step[0],
                                          verdict="failed" if failed else "ok")
            left = len(consensus) - len(done)
            if left:
                errors.append(AssertionError(f"stage {rank}: {left} decided transfers it does not hold"))
            return []

        sched.process_disagg_prefill_transfer_queue = release

        class KV:
            def on_forward_launched(self, scheduler, mb_id, batch, result):
                return batch.reqs if mode == "vote" else ()

            def concluded_before_result(self, scheduler, reqs):
                return [r.disagg_kv_sender.room.ended() for r in reqs]

        sched.disagg_prefill_bootstrap_queue.kv_manager = KV()

        def idle():
            if step[0] > STEPS and not sched.disagg_prefill_transfer_queue:
                with fabric.lock:
                    fabric.done.add(rank)
                    if len(fabric.done) == SIZE:
                        fabric.stop.set()

        sched.on_idle = idle
        return sched

    stages[:] = [build(rank) for rank in range(SIZE)]
    local = threading.local()

    def main(sched):
        local.parallel = sched.test_parallel
        try:
            sched.event_loop_pp_disagg_prefill()
        except ms.Stopped:
            pass
        except Exception as error:
            errors.append(error)
            fabric.stop.set()

    with (
        patch.object(torch.accelerator, "current_stream"),
        patch.object(scheduler_pp_mixin, "get_parallel", side_effect=lambda: local.parallel),
        patch.object(pp_consensus_store, "get_local_ip_auto", return_value="127.0.0.1"),
        patch.object(scheduler_pp_mixin, "poll_and_all_reduce_attn_cp_tp_group",
                     side_effect=lambda pollers, *groups: [p.poll() for p in pollers]),
        patch.object(scheduler_pp_mixin, "ScheduleBatch", side_effect=lambda **kw: SimpleNamespace(**kw)),
    ):
        threads = [threading.Thread(target=main, args=(s,), daemon=True) for s in stages]
        for t in threads:
            t.start()
        fabric.stop.wait(STEPS * FWD * 1.5 + 60)
        stalled = not fabric.stop.is_set()
        fabric.stop.set()
        for t in threads:
            t.join(timeout=5)
    assert not stalled, fabric.describe()
    assert not errors, errors[:3]
    time.sleep(0.2)  # the last deletes travel to rank 0
    store = stages[0]._pp_transfer_votes
    assert not store._local_map and not any(store._peer_map.values()), "votes left in the store"
    for s in stages:
        assert not s._pp_early_transfers and not s.disagg_prefill_transfer_queue
        s._pp_transfer_votes.close()
    keys = [(n, m) for n, step in enumerate(plan) for m in range(len(step))]
    for key in keys:
        facts = [log[rank][key] for rank in range(SIZE)]
        assert len({(f["release_step"], f["result_step"], f["verdict"]) for f in facts}) == 1, (key, facts)
        assert all(f["release_step"] > f["result_step"] or f["verdict"] == "dropped" for f in facts), (key, facts)
    first = [log[0][key] for key in keys if 20 < key[0] < STEPS - 20]
    kinds = {v: sum(f["verdict"] == v for f in first) for v in ("ok", "failed", "dropped")}
    ok = [f for f in first if f["verdict"] == "ok"]
    return ([(f["result"] - f["launch"]) / SCALE for f in ok], [(f["released"] - f["result"]) / SCALE for f in ok], kinds)


def test_votes():
    print(f"\n{SIZE} stages, forward {FWD / SCALE * 1e3:.0f} ms, transfer {XFER[0] / SCALE:.2f} to {XFER[1] / SCALE:.2f} s, "
          f"{STEPS} launches, seeds {SEEDS}, aborts {ABORT:.0%}, clock x{1 / SCALE:.0f}")
    print("| mode | requests: ok, failed, dropped | launch to result, mean s | result to release: mean, p50, p90 s | hold, mean s |")
    print("|---|---|---|---|---|")
    for mode in os.environ.get("MODES", "result,close,vote").split(","):
        a, b, kinds = [], [], {}
        for seed in SEEDS:
            x, y, k = run(mode, seed)
            a += x
            b += y
            kinds = {v: kinds.get(v, 0) + n for v, n in k.items()}
        q = statistics.quantiles(b, n=10)
        print(f"| {mode} | {', '.join(str(n) for n in kinds.values())} | {statistics.mean(a):.2f} | "
              f"{statistics.mean(b):.2f}, {statistics.median(b):.2f}, {q[8]:.2f} | {statistics.mean(a) + statistics.mean(b):.2f} |", flush=True)
