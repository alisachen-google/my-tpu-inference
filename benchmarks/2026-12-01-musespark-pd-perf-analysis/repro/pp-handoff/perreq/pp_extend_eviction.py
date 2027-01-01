"""Exercise ordinary unpinned FULL+window eviction and write-back on the CPU.

All keys, K/V buffer contents and headroom settings are synthetic. A controller
double transfers the CPU buffers and controls write completion. No TPU DMA.
"""

import csv
import logging
import sys
from array import array
from contextlib import redirect_stdout
from io import StringIO

import torch

from pp_blocked_tail import (
    FULL,
    PAGE,
    SWA,
    InsertParams,
    MatchPrefixParams,
    RadixKey,
    UnifiedRadixCache,
    _attach_write_back,
    _node,
    alloc_paged_token_slots_extend,
    build,
    copy_ahead_module,
    h,
)

SHAPES = (
    (1,),
    (256,),
    (4096,),
    (510, 257),
    (1, 1, 1, 1),
    (1724, 1724, 1724, 1724),
    (256, 1024, 384, 7, 350),
    (8192,),
)


class Tensors(h._FakeRaidenController):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.copies = []

    def write(
        self, device_indices, priority=None, node_id=-1, extra_pools=None, flush=True
    ):
        dest = super().write(device_indices, priority, node_id, extra_pools, flush)
        assert dest is not None
        self.record(1, device_indices, dest)
        for t in extra_pools or ():
            if t.name == h.PoolName.SWA and t.device_indices is not None:
                self.record(0, t.device_indices, t.host_indices)
        return dest

    def record(self, layer, source, target):
        assert target is not None and len(source) == len(target)
        self.copies.append((layer, len(target)))
        for j in (0, 1):
            self.cpu[layer][j][target.long()] = self.cache_kv[layer][j][source.long()]


def test_shape(shape, size, where, level):
    rows = len(shape)

    def pages(k):
        return (k + PAGE - 1) // PAGE

    tokens = sum(shape)
    bound = sum(map(pages, shape))
    old = pages(tokens) + rows
    assert bound < old
    spare = {"ample": old, "exact": bound, "tight": bound - 1, "one_more": bound + 1}[
        level
    ]
    room_f = spare if where != "window" else old + 1
    room_s = spare if where != "full" else old + 1
    cap = (max(room_f, room_s) + size) * PAGE
    cache, allocator = build(cap, PAGE)
    ctrl = _attach_write_back(
        cache,
        host_capacity=2 * cap,
        swa_host_capacity=2 * cap,
        copy_ahead_tokens=0,
        controller_cls=Tensors,
    )
    # A single unpinned prefix with both pools resident.
    length = size * PAGE
    d = allocator.full_attn_allocator.alloc(length)
    w = allocator.swa_attn_allocator.alloc(length)
    allocator.set_full_to_swa_mapping(d, w)
    key = RadixKey(array("q", [17] * length))
    cache.insert(InsertParams(key=key, value=d))
    node = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
    leaf = _node(cache, node)
    assert leaf.parent.parent is None and not leaf.backuped
    assert len(leaf.key) == length
    for inner, n in (
        (allocator.full_attn_allocator, room_f),
        (allocator.swa_attn_allocator, room_s),
    ):
        diff = inner.available_size() - n * PAGE
        if diff:
            assert inner.alloc(diff) is not None
    assert allocator.full_available_size() == room_f * PAGE
    assert allocator.swa_available_size() == room_s * PAGE
    kv = allocator.get_kvcache()
    ctrl.cache_kv = [(kv.get_key_buffer(i), kv.get_value_buffer(i)) for i in (0, 1)]
    ctrl.cpu = [
        [torch.zeros((2 * cap,) + t.shape[1:], dtype=t.dtype) for t in pair]
        for pair in ctrl.cache_kv
    ]
    originals = []
    for i, ids in enumerate([w, d]):
        originals.append([])
        for j, t in enumerate(ctrl.cache_kv[i]):
            v = (
                ((torch.arange(length * 4) * 73 + 19 * i + 31 * j) % 251 - 125)
                .reshape(length, 1, 4)
                .to(t.dtype)
            )
            t[ids.long()] = v
            originals[i].append(v.clone())
    pref = torch.zeros(rows, dtype=torch.int32)
    seq = torch.tensor(shape, dtype=torch.int32)
    last = torch.full((rows,), -1, dtype=torch.int32)
    demand = allocator.get_extend_allocation_demand(
        pref, seq, conservative_num_tokens=tokens + rows * PAGE, shard_size=1
    )
    out = alloc_paged_token_slots_extend(
        cache, pref, pref, seq, seq, last, tokens, return_host=True
    )
    assert len(out) == tokens and len(set(out.tolist())) == tokens
    new = allocator.translate_loc_from_full_to_swa(out)
    assert int(new.min()) >= PAGE and len(set(new.tolist())) == tokens
    # Actually overwrite new slots to catch aliases with retained entries.
    for i, ids in enumerate([new, out]):
        for t in ctrl.cache_kv[i]:
            t[ids.long()] = 222
    assert not ctrl.ack_write_queue and not ctrl.write_queue
    drained = 0
    for i, comp in enumerate([SWA, FULL]):
        part = leaf.component_data[comp]
        if part.value is not None:
            ids = (
                part.value
                if i == 1
                else allocator.translate_loc_from_full_to_swa(
                    leaf.component_data[FULL].value
                )
            )
            src = ctrl.cache_kv[i]
        else:
            ids = part.host_value
            src = ctrl.cpu[i]
        assert ids is not None, (where, level, i, ctrl.copies)
        for j in (0, 1):
            assert torch.equal(src[j][ids.long()], originals[i][j]), (
                where,
                level,
                i,
                j,
            )
        drained += len(ids)
    assert drained == 2 * length
    f = allocator.full_available_size() + bound * PAGE - room_f * PAGE
    s = allocator.swa_available_size() + bound * PAGE - room_s * PAGE
    assert f >= 0 and s >= 0
    if spare >= pages(demand):
        assert f == s == 0 and not ctrl.copies
    else:
        assert f or s
    allocator.free(out)
    assert (
        allocator.full_available_size() == room_f * PAGE + f
        and allocator.swa_available_size() == room_s * PAGE + s
    )
    return dict(
        build=sys.argv[1],
        shape=".".join(map(str, shape)),
        victim_pages=size,
        limiter=where,
        free=level,
        old_pages=old,
        physical_pages=bound,
        spare_pages=spare,
        demand_pages=pages(demand),
        full_evicted=f // PAGE,
        window_evicted=s // PAGE,
        full_written=ctrl.host.used // PAGE,
        window_written=ctrl.swa_host.used // PAGE,
        waits=len(ctrl.waits),
        checked_slots=drained,
        new_slots=len(out),
    )


def main():
    torch.set_num_threads(1)
    copy_ahead_module.install(cache_cls=UnifiedRadixCache)
    logging.disable(logging.ERROR)
    writer = None
    for shape in SHAPES:
        for size in (8, 4, 1):
            for where in ("full", "both", "window"):
                for level in ("ample", "exact", "tight", "one_more"):
                    with redirect_stdout(StringIO()):
                        record = test_shape(shape, size, where, level)
                    if writer is None:
                        writer = csv.DictWriter(
                            sys.stdout, fieldnames=list(record), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(record)
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
