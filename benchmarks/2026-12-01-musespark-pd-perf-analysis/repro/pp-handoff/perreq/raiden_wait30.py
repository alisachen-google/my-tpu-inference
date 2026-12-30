"""Local Raiden PP receiver cost for page waiters plus live transfers.

Run from a serving checkout with its CPU dependencies and PYTHONPATH=python:.
There is no network, Gloo or TPU work. The native completion stream is empty.
Half the registered receivers have been accepted. Each waiting receiver has a
handshake and no destination. CPU times include both receiver lists.
"""

import argparse
import gc
import statistics
import time

from raiden_interval29 import KVPoll, RaidenKVReceiver, make


def build(rank, registered, waiting):
    sched, _ = make(registered, rank, 1, True)
    live = sched.disagg_decode_transfer_queue.queue
    mgr = live[0].kv_mgr
    waiters = []
    for room in range(registered + 1, registered + waiting + 1):
        receiver = RaidenKVReceiver.__new__(RaidenKVReceiver)
        receiver.kv_mgr = mgr
        receiver.bootstrap_room = room
        receiver.conclude_state = None
        receiver.init_time = None
        receiver._handshake_start = time.time()
        receiver._handshake_timeout = 600
        receiver._started = False
        mgr.request_status[room] = KVPoll.WaitingForInput
        waiters.append(receiver)
    assert len(mgr._pipeline.receives) == registered
    return waiters + live


def measure(rank, registered, waiting):
    receivers = build(rank, registered, waiting)
    expect = [r.kv_mgr.request_status[r.bootstrap_room] for r in receivers]
    assert [r.poll() for r in receivers] == expect
    samples = []
    for _ in range(13):
        start = time.thread_time_ns()
        for _ in range(128):
            for receiver in receivers:
                receiver.poll()
        samples.append((time.thread_time_ns() - start) / 128000)
        assert [r.poll() for r in receivers] == expect
    assert all(r.conclude_state is None for r in receivers)
    for r in receivers[:waiting]:
        assert not r._started and r.init_time is None
    return round(statistics.median(samples[2:]), 2)


def paired(parent):
    """Alternate the two poll implementations on the exact same receiver list.

    Load the parent receiver module from a matching base checkout. The only
    other production diff adds a method used exclusively in the treatment.
    Both passes leave these inactive native streams unchanged.
    """
    import importlib.util
    from pathlib import Path

    path = Path(parent, "sglang_tpu/disaggregation/raiden/receiver.py")
    spec = importlib.util.spec_from_file_location("base_receiver", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    pollers = [old.RaidenKVReceiver.poll, RaidenKVReceiver.poll]
    gc.disable()
    for rank in [0, 1]:
        for live, wait in [(15, 0), (15, 4), (15, 9), (15, 16), (10, 10), (4, 9)]:
            rs = build(rank, live, wait)
            mgr = rs[0].kv_mgr
            engine = mgr._pipeline.engine
            original = engine.poll_stats_with_details
            expected = [mgr.request_status[r.bootstrap_room] for r in rs]
            for poll, count in zip(pollers, [live + wait, live], strict=True):
                calls = []

                def count_poll():
                    calls.append(1)
                    return original()

                engine.poll_stats_with_details = count_poll
                assert [poll(r) for r in rs] == expected
                assert len(calls) == count, (rank, live, wait, len(calls), count)
                engine.poll_stats_with_details = original

            samples = [[], []]
            for k in range(14):
                for j in [k % 2, 1 - k % 2]:
                    poll = pollers[j]
                    start = time.thread_time_ns()
                    for _ in range(96):
                        for r in rs:
                            poll(r)
                    samples[j].append((time.thread_time_ns() - start) / 96000)
                    assert [poll(r) for r in rs] == expected
            assert all(r.conclude_state is None for r in rs)
            a, b = [statistics.median(x[2:]) for x in samples]
            paired_us = [v - u for u, v in zip(samples[0][2:], samples[1][2:])]
            print(
                "PAIR", rank, live, wait, round(a, 2), round(b, 2),
                round(100 * (b / a - 1), 2),
                sum(x < 0 for x in paired_us),
                flush=True,
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", help="path to the matching baseline checkout")
    args = parser.parse_args()
    if args.parent:
        paired(args.parent)
    else:
        gc.disable()
        for rank in [0, 1]:
            for live, waiting in [(15, 0), (15, 4), (15, 9), (15, 16), (10, 10), (4, 9)]:
                print("POLL", rank, live, waiting, measure(rank, live, waiting), flush=True)
