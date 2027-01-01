"""Run numeric continuation cases through the PP planner and admission paths.

Run at the parent with --control, then on the candidate with no flag. Use
the test suite on PYTHONPATH. These are shape checks with enough memory
and a stubbed successful restore. The candidate must reject a cut
that takes more than one granule away from an otherwise lone chunk. They are not a hardware benchmark, a KV
validator, or a simulation of queue evolution or simultaneous senders.
"""

from collections import Counter, defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock
import csv
import sys
from test_pp_chunk_scheduler import published_topology, token_sharer, turn
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang_tpu.pp_chunk_scheduler import PipelineChunkSharer, TpuPipelinePrefillAdder
from sglang_tpu.pp_chunks import StepCostModel


def trial(row, control, fixture):
    n, tag, ex = row[:3]
    p, w, left, cut, limit, host, anchor, tail = map(int, row[3:11])
    ladder = list(map(float, row[12:]))
    buckets = list(range(1024, 8193, 1024))
    cost = StepCostModel(
        buckets,
        dict(zip(buckets, ladder)),
        float(row[11]),
        300.0,
        1024,
        (327932, 64, 512),
        True,
    )
    parent = turn("long", p, left)
    candidate = turn("short", host, anchor + tail - host)
    candidate.prefix_len = 0
    candidate.cache_request_handle = None
    candidate.host_hit_length = host
    candidate.load_back_prefix_len = anchor
    candidate.needs_host_load_back = lambda: True
    cache = fixture[0]
    base = token_sharer()
    base._tree_cache = cache
    policy = SimpleNamespace(tree_cache=cache)
    base._prefill_work = lambda r: SchedulePolicy._shortest_prefill_work(policy, r)
    share = PipelineChunkSharer(base, cost=cost, step_limit=lambda: limit)
    got = share.chunk_limit(
        chunked_req=parent,
        waiting_queue=[candidate],
        budget=8192,
        page_size=256,
        prefix_matched=True,
    )
    selected = share.can_join(req=candidate, rem_chunk_tokens=8192 - cut)
    if control or w - cut > cost.granularity:
        assert got is None and not selected, (got, cut, row)
        return (n, tag, ex), Counter(cases=1)
    assert selected and got == cut, (got, cut, row)
    _, allocator, r = fixture
    r.prefix_len = 0
    r.host_hit_length = host
    r.host_loaded_length = 0
    r.load_back_prefix_len = anchor
    r.num_matched_prefix_tokens = host
    r.full_untruncated_fill_ids = r.origin_input_ids = range(anchor + tail)
    r.last_node = 1
    r.materialized_host_hit_len.return_value = host
    cache.init_load_back.return_value = (anchor, 3)
    cache.init_load_back.reset_mock()
    obj = TpuPipelinePrefillAdder(
        page_size=256,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=None,
        new_token_ratio=1.0,
        rem_input_tokens=8192,
        rem_chunk_tokens=8192 - cut,
        cost=cost,
        step_limit=limit,
    )
    obj._account(cut, p)
    obj.can_run_list.append(parent)
    obj.add_one_req(r, True, None)
    assert len(obj.can_run_list) == 2 and obj.new_chunked_req is None, row
    assert (r.prefix_len, r.extend_len) == (anchor, tail)
    assert obj.step_tokens == cut + tail and obj.step_pairs == cut * p + tail * anchor
    assert obj.step_schedule == cost.pairs(cut, p) + cost.pairs(tail, anchor) <= 327932
    assert obj.rem_chunk_tokens == 8192 - cut - obj.ceil_paged_tokens(tail) >= 0
    assert cache.init_load_back.call_count == 1
    assert cache.init_load_back.call_args.args[0].host_hit_length == host
    assert (
        obj.log_device_hit_tokens == anchor - host and obj.log_host_hit_tokens == host
    )

    def bucket(t):
        return next(b for b in buckets if b >= t)

    prev = cost.step_ms(bucket(w), p * w, w * w)
    now = cost.step_ms(bucket(obj.step_tokens), obj.step_pairs, obj.step_squares)
    assert now <= 300.1 or obj.step_tokens <= 2048, (now, row)
    return (n, tag, ex), Counter(
        cases=1,
        selected=1,
        admitted=1,
        model_before=prev,
        model_after=now,
        bigger=int(now > prev),
        above=int(now > 300.1),
        same=int(cut == w),
        resident=anchor - host,
        host=host,
        tail=tail,
        displaced=w - cut,
    )


if __name__ == "__main__":
    control = "--control" in sys.argv
    with published_topology(pp_size=8):
        if control:
            cache = MagicMock(spec=UnifiedRadixCache)
            fixture = cache, None, None
        else:
            from test_pp_chunk_scheduler import restored_join

            adder, r = restored_join()
            cache = adder.tree_cache
            allocator = adder.token_to_kv_pool_allocator
            allocator.page_size = 256
            allocator.available_size.return_value = 1 << 24
            fixture = cache, allocator, r
        cache.staged_storage_prefix_end.return_value = 0
        totals = defaultdict(Counter)
        with open(sys.argv[1]) as f:
            for row in csv.reader(f):
                key, v = trial(row, control, fixture)
                totals[key].update(v)
        fields = "cases selected admitted model_before model_after bigger above same resident host tail displaced".split()
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["run", "limit", "population", *fields])
        for k, v in sorted(totals.items()):
            out.writerow([*k, *[round(v[j], 4) for j in fields]])
