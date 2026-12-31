"""One producer to eight consumers, then one consumer from eight producers.

Use the tested source tree on PYTHONPATH. No accelerator, transport, RPC or
allocation of real KV pages. Measures READY handling of the cut sequence
only. Every cut has already been registered. A separate correctness pass
checks the expanded geometry for every piece. No real inputs are used.
"""

from collections import Counter
import gc
import hashlib
import json
from statistics import median
from threading import RLock
from time import perf_counter_ns
from sglang_tpu.disaggregation.raiden import pool_transfer as p

ROOM = 167
N = 8
CAP = 24


class Manager:
    pp_size = 1
    _state_lock = RLock()
    _aborted = set()
    _timeout_s = 180

    @staticmethod
    def _require_frames(msg, kind, number):
        if len(msg) != number or msg[0] != kind:
            raise ValueError


def world(count):
    w = object.__new__(p.RaidenPoolTransfer)
    w.rank = 0
    w.controller = "stage"
    w.unit_fields = dict(
        job_name="example", data_name="full", job_replica_id="stage", data_replica_idx=0
    )
    w.workers = N
    w.stage_tp = 1
    w.manager = Manager()
    w.manager.pp_size = N
    w.lock = RLock()
    w.engine = object()
    w.pools = [dict(tag="layer" + str(k)) for k in range(16)]
    w.ring = w.side = None
    w.failed = set()
    w._logged_cut_range = False
    w.replies = {
        ROOM: {str(k): dict(attn_tp_size=N, accepts_cut_ranges=True) for k in range(N)}
    }
    w.early = {ROOM: dict(parts=[])}
    for i in range(count):
        part = w._add_part(w.early[ROOM], i * CAP, list(range(CAP)), cut=True)
        part["registered"] = True
    wire = []
    w._send = lambda dest, msg: wire.append((dest, msg))

    def produce():
        wire.clear()
        for part in w.early[ROOM]["parts"]:
            part["replied"].clear()
        if hasattr(w, "_reply_parts"):
            w._reply_parts(ROOM)
        else:
            for part in w.early[ROOM]["parts"]:
                w._reply_part(ROOM, part)

    produce()
    by_rank = Counter(dst for dst, _ in wire)
    assert len(by_rank) == N and len(set(by_rank.values())) == 1
    frames = []
    for k in range(N):
        for dst, msg in wire:
            if dst == str(k):
                meta = json.loads(msg[2])
                meta["rank"] = k
                meta["unit"]["data_replica_idx"] = k
                frames.append([*msg[:2], json.dumps(meta).encode(), msg[3]])
    d = object.__new__(p.RaidenPoolTransfer)
    d.manager = Manager()
    d.lock = RLock()
    request = p.Receive(
        full=list(range(count * CAP + 1)),
        side=[],
        aux_index=None,
        ranks=set(range(N)),
        sources={},
    )
    d.receives = {ROOM: request}

    def consume():
        request.parts.clear()
        for msg in frames:
            d.on_message(msg)

    consume()
    assert set(request.parts) == set(range(count))
    normalized = []
    for i in range(count):
        assert set(request.parts[i]["sources"]) == set(range(N))
        for k, source in request.parts[i]["sources"].items():
            assert (
                source["rank"],
                source["part"],
                source["start"],
                source["full"],
                source["cut"],
            ) == (k, i, i * CAP, CAP, True)
            normalized.append(source)
    sig = hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()
    return produce, consume, len(wire), sum(len(m[2]) for _, m in wire), sig


def time_us(fn, r):
    for _ in range(4):
        fn()
    blocks = []
    for _ in range(11):
        before = perf_counter_ns()
        for _ in range(r):
            fn()
        blocks.append((perf_counter_ns() - before) / (1000 * r))
    return round(median(blocks), 2)


if __name__ == "__main__":
    gc.disable()
    for count in [1, 2, 3, 5, 21, 64, 138]:
        produce, consume, messages, body, sig = world(count)
        print(
            count,
            messages,
            body,
            time_us(produce, max(9, 550 // count)),
            time_us(consume, max(5, 150 // count)),
            sig[:16],
            flush=True,
        )
