"""Stress the real paged FULL and SWA CPU pools during D preallocation and decode.

Uses SGLang's CPU fixture, reference allocation, fake transfer and synthetic
token patterns. Compares unmodified scheduler flags with paired ordering.
Runs from the matching serving checkout via the SGLang CPU environment.
"""

import gc
import random
import statistics
import sys
import time
from array import array
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path.cwd() / "test/registered/unit/mem_cache"))

import swa_cache_world as world
import test_swa_cap as fixture
import torch
from sglang.srt.disaggregation import decode
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.allocation_sizing import page_aligned_decode_alloc_lens
from sglang.srt.mem_cache.common import checkpoint_kv_cache
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_utils import allocate_and_assign_decode_cache

PAGE = 256
WINDOW = 2047


def new_pool(size):
    fixture.PAGE = world.PAGE = PAGE
    fixture.WINDOW = world.WINDOW = WINDOW
    t = fixture.TestSWACapAnchorReclaim()
    w = fixture.DecodeWorld(full_tokens=262144, swa_tokens=size)
    q = t._pd_decode_queue(w)
    q.num_reserved_decode_tokens = 512
    q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(available_size=lambda: 32)
    return w, q, t


def newreq(i, length, max_tokens):
    return Req(
        f"{i}",
        "",
        array("q", [i + 3]) * length,
        SamplingParams(temperature=0, max_new_tokens=max_tokens),
    )


def step_batch(w, reqs, accept):
    b = SimpleNamespace(
        reqs=reqs,
        tree_cache=w.cache,
        token_to_kv_pool_allocator=w.allocator,
        forward_mode=ForwardMode.DECODE,
        forward_iter=reqs[0].decode_batch_idx,
    )
    b._evict_swa = ScheduleBatch._evict_swa.__get__(b)
    b._window_eviction_trigger = lambda interval: (
        ScheduleBatch._window_eviction_trigger(b, interval)
    )
    start = time.thread_time_ns()
    ScheduleBatch.maybe_evict_swa(b)
    elapsed = time.thread_time_ns() - start
    cur, nxt, delta = page_aligned_decode_alloc_lens(reqs, reserve=16, page_size=PAGE)
    if delta:
        rows = torch.tensor([r.kv.req_pool_idx for r in reqs], dtype=torch.int64)
        allocate_and_assign_decode_cache(
            tree_cache=w.cache,
            req_to_token_pool=w.req_to_token_pool,
            req_pool_indices=rows,
            cur_kv_lens_cpu=torch.tensor(cur, dtype=torch.int32),
            nxt_kv_lens_cpu=torch.tensor(nxt, dtype=torch.int32),
            num_needed_tokens=delta,
            batch_size=len(reqs),
            device="cpu",
        )
    for r, end in zip(reqs, nxt):
        r.kv.kv_allocated_len = end
        r.kv.kv_committed_len += accept
        r.output_ids.extend([r.origin_input_ids[0] + 100] * accept)
        r.decode_batch_idx += 1

    return elapsed


def make_batch(n, size, length):
    w, q, t = new_pool(size)
    with (
        t._pd_decode_config(),
        patch.object(decode, "_is_tpu", True),
        get_context().override_server_args(
            schedule_policy="lpf",
            speculative_algorithm="DFLASH",
            speculative_num_draft_tokens=8,
        ),
    ):
        assert not q._keep_insert_boundary() and q._uses_swa_tail_prealloc()
        items = [
            fixture.DecodeRequest(
                req=newreq(i, length, 8192), kv_receiver=None, waiting_for_input=True
            )
            for i in range(n)
        ]
        fixture.move(items, q.queue)
        done, fail = q.move_preallocated(q.transfer_queue.queue)
        assert not fail
        return w, q, t, [d.req for d in done]


def check_slots(w, reqs):
    # Validate every row a next q8 step could consume, across all requests.
    table = w.req_to_token_pool.req_to_token
    vals = []
    for r in reqs:
        cur = r.kv.kv_committed_len
        lo = max(cur - WINDOW, 0)
        full = table[r.kv.req_pool_idx, lo : cur + 8].long()
        assert len(full) == cur + 8 - lo and int(full.min()) > 0
        swa = w.allocator.translate_loc_from_full_to_swa(full)
        assert int(swa.min()) > 0
        vals.append(torch.stack([full, swa.long()]))
    indices = torch.cat(vals, dim=1)
    for v in indices:
        assert len(v) == len(torch.unique(v))


def run(cap, extra, mode, length=4097, gen=3328, accept=8, check=False):
    from sglang.srt.speculative import spec_utils

    spec_utils.get_last_loc = lambda table, rows, lens: table[
        rows.long(), lens.long() - 1
    ].long()
    spec_utils._use_torch_native = True
    size = 118784
    with (
        envs.SGLANG_OPT_RELEASE_PREFILL_SWA.override(mode == "release"),
        envs.SGLANG_OPT_SWA_CAP.override(mode == "cap"),
    ):
        w, q, t, done = make_batch(cap + extra, size, length)
        assert len(done) == cap + extra
        reqs = done[:cap]
        samples = []
        costs = []
        with (
            t._pd_decode_config(),
            patch.object(decode, "_is_tpu", True),
            get_context().override_server_args(
                schedule_policy="lpf",
                speculative_algorithm="DFLASH",
                speculative_num_draft_tokens=8,
            ),
        ):
            for r in reqs:
                r.output_ids.append(105)
                checkpoint_kv_cache(r, w.cache)
            assert all(r.kv.cache_protected_len == length // PAGE * PAGE for r in reqs)
            for i in range(0, gen, accept):
                elapsed = step_batch(w, reqs, accept)
                free = w.allocator.swa_available_size()
                reclaim = w.cache.window_evictable_size("swa")
                active = size - free - reclaim
                assert free >= 0 and active >= 0
                if check and (i % 128 == 0 or i + accept >= gen):
                    w.evict(10**6)
                    check_slots(w, reqs)
                costs.append(elapsed)
                samples.append((active, size - free))
            nodes = len(w.cache.tree_core.root_node.children)
            stack = list(w.cache.tree_core.root_node.children.values())
            while stack:
                v = stack.pop()
                nodes += len(v.children)
                stack.extend(v.children.values())
            if check:
                for r in reqs:
                    w.finish(r)
                for r in done[cap:]:
                    fixture.release_kv_cache(r, w.cache, checkpoint=False)
                w.evict(10**6, 10**6)
                assert (
                    w.allocator.swa_available_size() == size
                    and w.allocator.full_available_size() == 262144
                )
    return [
        max(s[0] for s in samples),
        samples[-1][0],
        max(s[1] for s in samples),
        nodes,
        statistics.mean(costs) / 1e3,
        sorted(costs)[int(0.9 * len(costs))] / 1e3,
    ]


if __name__ == "__main__":
    torch.set_num_threads(1)
    rng = random.Random(9898)
    modes = ["default", "release", "cap"]
    for size in [45056, 49152, 51200, 53248, 59392, 118784]:
        print(
            "ADMIT",
            size,
            *[len(make_batch(n, size, 6397)[-1]) for n in (15, 20, 21)],
            flush=True,
        )
    for c, e in [(1, 0), (3, 12), (4, 16), (5, 16)]:
        for m in modes:
            print("WINDOW", c, e, m, run(c, e, m)[:4], flush=True)
    for m in modes:
        for length in [4096, 4097, 4351]:
            print(
                "CHECK",
                m,
                length,
                run(5, 16, m, length=length, check=True)[:4],
                flush=True,
            )
    for c in [4, 5]:
        for k in range(14):
            rng.shuffle(modes)
            for m in modes:
                x = run(c, 16, m, gen=3072, accept=4)
                print("COST", c, k, m, *x, flush=True)
                gc.collect()
