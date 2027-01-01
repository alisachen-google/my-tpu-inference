"""Exercise the real unified write-back cache, shared allocator, matcher,
planner, load and host acknowledgement over deterministic CPU rows.
Run with the TPU and memory-cache unit-test directories on PYTHONPATH.
"""

import csv
import sys
from types import SimpleNamespace
import torch
from unittest.mock import patch
import test_unified_hicache_transfer_lifecycle as fixture
from test_unified_hicache_transfer_lifecycle import (
    TestLoadBackAdmission,
    InsertParams,
    RadixKey,
    array,
    EvictParams,
    PAGE,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import SchedulePolicy
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang_tpu.pp_chunk_scheduler import PipelineChunkSharer, TpuPipelinePrefillAdder
from sglang.srt.managers.scheduler_components.prefill_chunk_sharer import (
    PrefillChunkSharer,
)
from sglang_tpu.pp_chunks import StepCostModel


def seed(t, ids, base):
    expected = t.rows.seed(ids, base)
    t.full_v[t.rows.full_rows(ids)] = -expected[0]
    t.swa_v[t.rows.swa_rows(ids)] = -expected[1]
    return expected


def add(t, keys, base):
    ids = t.allocator.alloc(len(keys))
    expected = seed(t, ids, base)
    boundary = len(keys) - t.window
    t.cache.insert(
        InsertParams(
            key=RadixKey(array("q", keys)),
            value=ids,
            component_evicted_seqlens={t.window_slot: boundary},
        )
    )
    t.allocator.free_swa(ids[:boundary])
    return expected


def run(fork, evict, tail, control):
    t = TestLoadBackAdmission()
    t.setUp()
    try:
        factory = fixture._unified_swa_bundle

        def capture(**kwargs):
            bundle = factory(**kwargs)
            router = bundle.token_to_kv_pool.layer_router
            t.full_v = router.view("full").get_value_buffer(0)
            t.swa_v = router.view("swa").get_value_buffer(0)
            return bundle

        with patch.object(fixture, "_unified_swa_bundle", capture):
            c = t._cache(write_policy="write_back", tokens=192)
        assert c._tree_core_backend == "python"
        keys = list(range(64))
        expected = add(t, keys, 100)
        if fork:
            add(t, keys[:40] + list(range(100, 124)), 200)
        e = c.evict(EvictParams(num_tokens=evict))
        # Dirty a fresh allocation after eviction so the reload also
        # exercises slot reuse. Never write to a freed or pinned row.
        churn = t.allocator.alloc(64)
        seed(t, churn, 600)
        t.allocator.free(churn)
        req = Req(
            "old",
            None,
            array("q", keys + list(range(200, 200 + tail))),
            SamplingParams(max_new_tokens=1),
        )
        req.init_next_round_input(c)
        prompt = Req(
            "other", None, array("q", range(300, 428)), SamplingParams(max_new_tokens=1)
        )
        prompt.refresh_fill_ids()
        m = t._match(keys)
        anchor = req.load_back_prefix_len
        host = req.host_hit_length
        assert (req.prefix_len, host, anchor) == (
            m.device_prefix_len,
            m.host_hit_length,
            m.load_back_prefix_len,
        )
        orig = (req.prefix_len, host, anchor)
        policy = SimpleNamespace(tree_cache=c)
        base = PrefillChunkSharer(
            min_tokens=PAGE,
            tree_cache=c,
            prefill_work=lambda r: SchedulePolicy._shortest_prefill_work(policy, r),
            scan_limit=16,
        )
        buckets = list(range(PAGE, 33, PAGE))
        cost = StepCostModel(
            buckets,
            dict.fromkeys(buckets, 10.0),
            0.0,
            11.0,
            PAGE,
            floor_counts_step=True,
        )
        planner = PipelineChunkSharer(base, cost=cost, step_limit=lambda: 32)
        limit = planner.chunk_limit(
            chunked_req=prompt,
            waiting_queue=[req],
            budget=32,
            page_size=PAGE,
            prefix_matched=True,
        )
        joined = planner.can_join(req=req, rem_chunk_tokens=32 - (limit or 32))
        expect = host == 64 or bool(
            host > 0 and anchor == 64 and tail <= PAGE and not control
        )
        assert joined == expect, (fork, evict, tail, orig, limit, joined)
        assert req.prefix_len == orig[0] and req.host_hit_length == orig[1]
        adder = TpuPipelinePrefillAdder(
            page_size=PAGE,
            tree_cache=c,
            token_to_kv_pool_allocator=t.allocator,
            running_batch=None,
            new_token_ratio=1.0,
            rem_input_tokens=32,
            rem_chunk_tokens=32 - (limit or 32),
            cost=cost,
            step_limit=32,
        )
        adder._account(limit or 32, 0)
        adder.can_run_list.append(prompt)
        checked = 0
        lock_count = 0
        physical = 0
        if joined:
            req.init_next_round_input(c)
            assert limit == 32 - ((tail + PAGE - 1) // PAGE) * PAGE
            physical = c.full_load_back_tokens(req.best_match_node)
            result = adder.add_one_req(req, True, None)
            assert len(adder.can_run_list) == 2 and adder.new_chunked_req is None, (
                orig,
                result,
            )
            assert (req.prefix_len, req.extend_len, req.host_loaded_length) == (
                64,
                tail,
                64,
            )
            assert req.materialized_host_hit_len() == host
            assert (
                adder.log_device_hit_tokens == 64 - host
                and adder.log_host_hit_tokens == host
            )
            assert adder.step_pairs == tail * 64 and adder.step_tokens == limit + tail
            assert adder.rem_chunk_tokens == 0
            (op,) = t.controller.load_queue
            (swa_move,) = [m for m in op.pool_transfers if m.name == t.window_pool]
            assert len(op.host_indices) == len(op.device_indices) == physical == host
            assert (
                len(swa_move.host_indices) == len(swa_move.device_indices) == t.window
            )
            c.ready_to_load_host_cache()
            c.loading_check()
            ids = c.prefix_device_indices(req)
            full = t.rows.full[t.rows.full_rows(ids)]
            window = t.rows.swa[t.rows.swa_rows(ids[-t.window :])]
            assert torch.equal(full, expected[0]), "FULL mismatch"
            assert torch.equal(window, expected[1][-t.window :]), "window mismatch"
            assert torch.equal(t.full_v[t.rows.full_rows(ids)], -expected[0])
            assert torch.equal(
                t.swa_v[t.rows.swa_rows(ids[-t.window :])], -expected[1][-t.window :]
            )
            assert t._locks(req.last_node) == (1, 0, 0)
            checked = len(full) + len(window)
            c.unlock(req.lock)
            lock_count = sum(t._locks(req.last_node))
            assert lock_count == 0
        else:
            assert not t.controller.load_queue
        assert t.allocator.verify_byte_accounting() == []
        c.sanity_check()
        return dict(
            fork=int(fork),
            target=evict,
            evicted=e.num_tokens_evicted,
            tail=tail,
            device=orig[0],
            host=host,
            anchor=anchor,
            joined=int(joined),
            physical=physical,
            rows=checked,
            locks=lock_count,
        )
    finally:
        t.doCleanups()


if __name__ == "__main__":
    w = None
    for fork in (False, True):
        for evict in [4, 8, 12, 16, 24, 28, 36, 64]:
            for tail in (1, 3, 4, 5):
                r = run(fork, evict, tail, "--control" in sys.argv)
                if not w:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(r), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(r)
                sys.stdout.flush()
