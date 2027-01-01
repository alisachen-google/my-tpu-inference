"""Cost of emitting the offload join event for two ready requests.

Run inside a checkout with the admission trace, using its CPU test environment.
Alternating order. No device or cluster access. Compare the wrapper overhead
with a no-op upstream returning the same schedule result. A sink formats
real log messages in memory and discards them without measuring CRI writes.
"""

import logging
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.observability.req_time_stats import SchedulerReqTimeStats
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.disaggregation.decode_dram_offload import offload_trace


class Sink(logging.Handler):
    events = 0

    def emit(self, record):
        msg = self.format(record)
        if "ev=decode_join " not in msg:
            raise AssertionError("unexpected event")
        self.events += 1


def row(i):
    clock = SchedulerReqTimeStats(disagg_mode=DisaggregationMode.DECODE)
    clock.set_decode_transfer_queue_entry_time(ts=2)
    clock.set_wait_queue_entry_time(ts=3)
    clock.set_forward_entry_time(ts=5)
    return SimpleNamespace(
        rid="user",
        bootstrap_room=i,
        arrival_seq=i,
        time_stats=clock,
        origin_input_ids=range(12345),
    )


def bench(count=1200):
    x = SimpleNamespace(tree_cache=None, waiting_queue=[None] * 5)
    r = SimpleNamespace(reqs=[None] * 2)
    b = SimpleNamespace(reqs=[row(0), row(1)])

    def none(*args):
        return None

    def two(*args):
        return b

    sink = Sink()
    log = logging.Logger("bench", logging.INFO)
    log.addHandler(sink)
    rows = hooks.DecodeDramOffloadExtension(
        landing=None, source=None, tracer=offload_trace.Tracer()
    )
    quiet = hooks.DecodeDramOffloadExtension(landing=None, source=None)

    def wrap(fn):
        return hooks._trace_prebuilt_batch(fn, x, r)

    samples = {}
    for label, extension, fn in [
        ("empty", rows, none),
        ("other_rank", quiet, two),
        ("trace_rank", rows, two),
    ]:
        with (
            patch.object(hooks, "_extension", lambda cache: extension),
            patch.object(offload_trace, "logger", log),
        ):
            data = []
            for j in range(20):
                dt = [0, 0]
                for arm in (0, 1) if j % 2 == 0 else (1, 0):
                    use = (lambda: wrap(fn)) if arm else (lambda: fn(x, r))
                    start = time.thread_time_ns()
                    for _ in range(count):
                        use()
                    dt[arm] = (time.thread_time_ns() - start) / count / 1e3
                if j >= 2:
                    data.append(dt[1] - dt[0])
            samples[label] = round(statistics.median(data), 4)
    if sink.events != 40 * count:
        raise AssertionError("missing emitted messages")
    print("median_increment_us", samples, "events", sink.events)


if __name__ == "__main__":
    bench()
