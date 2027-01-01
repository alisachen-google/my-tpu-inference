"""Synthetic probe for two overlapping PP window endpoints.

Reproduce the *shape* of a seven-page discrepancy on an eight-page window.
The data are generated and independent of the historical check. An identical
error count is not proof that any historical device bytes were correct.
"""

import inspect
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

from sglang_tpu.disaggregation.decode_dram_offload import stage_prefill_ops as ops


def pages(end, version=0):
    return [version * 4096 + p for p in range(end - 8, end)]


def one(check_all, stage, kind, corrupt=None):
    unit = 256
    scope = ("synthetic", stage)
    token = list(range(unit * 1148))
    check = ops.PageByteCheck(unit)
    transfer = SimpleNamespace(
        layer_num=2,
        _mgr=SimpleNamespace(
            read_block_bytes=lambda layer, page: (
                f"{stage}.{kind}.{layer}.{page}".encode()
            )
        ),
    )
    pool = SimpleNamespace(transfer=transfer)
    # First push includes an interior point at 535. The terminal window
    # of this push shares no pages with it. Use a second point to leave
    # a gap in the sequence, independent of the resolution of that push.
    items = [(535, pages(535)), (800, pages(800)), (1148, pages(1148))]
    if check_all:
        positions = []
        ids = ops._lay_out_windows(items, positions=positions)
        assert ids == positions and len(set(ids)) == 24
        check.record(scope, token, pool, ids, kind, positions=positions)
    else:
        check.record(scope, token, pool, items[-1][1], kind)
    # A later 534-page offer has different valid bytes on the seven
    # shared pages. Its existence does not replace the stored copy.
    check.record(scope, token[: 534 * unit], pool, pages(534, 1), kind)
    received = pages(535)
    if corrupt is not None:
        received[corrupt] += 8192
    with patch.object(ops.logger, "error"):
        errors = check.verify(scope, token[: 535 * unit], pool, received, kind)
    assert errors == check.stats["mismatched_pages"]
    return Counter(check.stats)


def main():
    new = "positions" in inspect.signature(ops.PageByteCheck.record).parameters
    cohorts = [(i, "window") for i in range(8)] + [(7, "draft window")]
    for check_all in [False, True] if new else [False]:
        c = sum((one(check_all, *arm) for arm in cohorts), Counter())
        assert c == (
            Counter(verified_pages=72)
            if check_all
            else Counter(mismatched_pages=63, unknown_pages=9)
        )
        print("all windows" if check_all else "end only", dict(c))
        if check_all:
            for offset in range(8):
                c = sum(
                    (one(check_all, *arm, corrupt=offset) for arm in cohorts), Counter()
                )
                assert c == Counter(verified_pages=63, mismatched_pages=9)
            print("single-page corruptions detected", 8 * len(cohorts))


if __name__ == "__main__":
    main()
