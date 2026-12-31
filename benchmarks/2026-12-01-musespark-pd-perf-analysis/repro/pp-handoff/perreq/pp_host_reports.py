"""Microbenchmark PP host-report drains on CPU from the serving tree.

Run the same command on both revisions, with repo root and python/ in
PYTHONPATH. Native engines are test doubles. Each returns an empty report.
No I/O, transfers, deadlines, or page copies are timed.
"""

from collections import Counter
from statistics import median
import timeit

from sglang_tpu.raiden_transfer import RaidenKVTransfer
from sglang_tpu.testing.decode_dram_offload import (
    FakeNativeManager,
    _bare_decode_manager,
    with_offload,
)


class Counted(FakeNativeManager):
    calls = 0

    def poll_stats_with_details(self):
        self.calls += 1
        return super().poll_stats_with_details()


def owner():
    transfer = RaidenKVTransfer.__new__(RaidenKVTransfer)
    transfer._mgr = Counted()
    transfer._host_transfers = {}
    transfer._withdrawn = set()
    return transfer


def run(n, owners, done):
    if not 0 <= owners <= n or (n and not owners):
        raise ValueError
    chan = with_offload(_bare_decode_manager()).dram_offload_channel
    pools = [owner() for _ in range(owners)]
    chan._reads.update({f"saved-{i}": True for i in range(done)})
    for i in range(n):
        if not chan._start_read(
            f"transfer-{i}", i + 1, "127.0.0.1:1", [i], [i], pools[i % owners]
        ):
            raise RuntimeError("read registration failed")
    chan.drain_host_reads()
    calls = Counter(t._mgr.calls for t in pools)
    per_pass = sum(key * v for key, v in calls.items())
    repeat = max(250, 4000 // max(1, n))
    samples = timeit.repeat(chan.drain_host_reads, number=repeat, repeat=11)
    assert len(chan._read_transfers) == n and len(chan._reads) == n + done
    assert sum(t._mgr.calls for t in pools) == (repeat * 11 + 1) * per_pass
    print(n, owners, done, per_pass, round(1e6 * median(samples) / repeat, 3))


if __name__ == "__main__":
    print("pending owners done native_calls median_us")
    for n, owners, done in [
        (0, 0, 0),
        (0, 0, 64),
        (1, 1, 0),
        (2, 1, 0),
        (2, 2, 0),
        (4, 1, 0),
        (4, 2, 0),
        (4, 4, 0),
        (8, 2, 0),
        (8, 8, 0),
        (16, 4, 16),
        (32, 4, 0),
        (32, 32, 0),
    ]:
        run(n, owners, done)
