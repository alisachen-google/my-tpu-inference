"""Check the trace against the ordinary and blocked eviction fixtures."""

import csv
import logging
import sys
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import torch
from sglang_tpu.disaggregation.decode_dram_offload import dram_offload_hooks as hooks
from sglang_tpu.disaggregation.decode_dram_offload import offload_trace

import pp_blocked_tail as blocked
import pp_extend_eviction as ordinary

shared = offload_trace.Tracer()


def exercise(build, name, run):
    stream = []
    tracer = shared if len(sys.argv) == 3 else offload_trace.Tracer()
    idx = tracer.extend_checks
    tracer._write = lambda event, fields: stream.append((event, fields))
    src = blocked if name.startswith("pinned") else ordinary
    factory = src.build

    def build_traced(*args, **kwargs):
        cache, alloc = factory(*args, **kwargs)
        hooks._traced_prefills.clear()
        hooks._trace_prefill_evictions(cache, None, tracer)
        return cache, alloc

    with patch.object(src, "build", build_traced), redirect_stdout(StringIO()):
        row = run()
    events = [t for ev, t in stream if ev == "extend_room"]
    assert tracer.extend_checks == idx + 1
    if src is ordinary:
        pressure = row["spare_pages"] < max(row["demand_pages"], row["old_pages"])
    else:
        pressure = True
    emit = pressure or idx & (idx + 1) == 0
    assert len(events) == int(emit), (idx, len(events), name)
    if not emit:
        assert not (row["full_written"] or row["window_written"] or row["waits"])
        return None
    assert events[0]["check"] == idx + 1
    fields = events[0]
    assert fields["room_ns"] > 0
    p = fields["page"]

    def ceil(n):
        return (n + p - 1) // p

    assert fields["free"] == min(fields["full"], fields["window"])
    assert fields["free_after"] == min(fields["full_after"], fields["window_after"])
    if src is ordinary:
        assert fields["free"] == row["spare_pages"] * p
        assert ceil(fields["demand"]) == row["demand_pages"]
        assert (fields["full_after"] - fields["full"]) == row["full_evicted"] * p
        assert (fields["window_after"] - fields["window"]) == row["window_evicted"] * p
        assert fields["full_after"] >= row["physical_pages"] * p
        assert fields["window_after"] >= row["physical_pages"] * p
        written = row["full_written"] + row["window_written"]
        ok = True
    else:
        assert fields["free"] == blocked.FREE
        assert fields["window"] == blocked.WINDOW_FREE
        assert fields["rows"] == row["requests"] and fields["demand"] == row["demand"]
        assert fields["full_after"] - fields["full"] == row["writeback_pages"] * p
        assert fields["window"] == fields["window_after"]
        written = row["writeback_pages"]
        ok = bool(row["success"])
    assert fields["allocated"] == int(ok)
    physical = row["physical_pages"] * p if src is ordinary else row["bound"]
    assert ok == (fields["free_after"] >= physical)
    for k in ("full", "window"):
        assert fields[k + "_after"] - fields[k + "_final"] == (physical if ok else 0)
    return dict(
        build=build,
        case=name,
        ok=int(ok),
        physical=physical,
        pages_written=written,
        **fields,
    )


def cases(build):
    for i, shape in enumerate(ordinary.SHAPES):
        for size in (8, 4, 1):
            for where in ("full", "both", "window"):
                for level in ("ample", "exact", "tight", "one_more"):
                    name = f"ordinary_{i}_{size}_{where}_{level}"
                    yield exercise(
                        build,
                        name,
                        lambda: ordinary.test_shape(shape, size, where, level),
                    )
    for reverse in (False, True):
        for spare in (14, 32, 0, 7, 8, 9, 10, 11):
            for rows in range(1, 5):
                name = f"pinned_{int(reverse)}_{spare}_{rows}"
                yield exercise(build, name, lambda: blocked.case(reverse, spare, rows))


if __name__ == "__main__":
    torch.set_num_threads(1)
    blocked.copy_ahead_module.install(cache_cls=blocked.UnifiedRadixCache)
    logging.disable(logging.ERROR)
    for owner, method, impl in hooks.trace_patch_targets():
        if method == "take_extend":
            hooks._wrap(owner, method, impl)
    writer = None
    for x in cases(sys.argv[1]):
        if x is None:
            continue
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(x), lineterminator="\n")
            writer.writeheader()
        writer.writerow(x)
        sys.stdout.flush()
