"""Exercise the hybrid D checkpoint, tail clamp, lock and eviction on CPU.

Run with the project CPU test environment, from a matching serving checkout.
The Python radix tree and request logic are real. CPU tensors stand in for
the transfer, allocator, device KV and logits. Synthetic positions only.
"""

import json
import sys
from array import array
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.schedule_batch import Req, ReqKvInfo
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang_tpu import pd_decode_swa_hicache as pd
from sglang_tpu.testing import decode_dram_offload as fixture

sys.path.insert(0, str(Path.cwd() / "test/registered/unit/hardware_backend/tpu"))
import test_decode_dram_offload_chip_prefix as cp  # noqa: E402

PAGE = 256
WINDOW = 2047


def make_cache():

    with patch.object(fixture, "HYBRID_PAGE", PAGE):
        cache, alloc = fixture.hybrid_cache(window=WINDOW)
    alloc.window_pool_names.return_value = ["swa"]
    cache.components[cp.ComponentType.SWA]._swa_kv_pool_host = None
    cache.tree_core.has_swa_host_pool = False
    cache.cache_controller.extra_hosts.clear()
    cache.cache_controller.decode_dram_extension = (
        cp.dram_offload_hooks.DecodeDramOffloadExtension(
            landing=None, source=None, serves_from_chips=True
        )
    )
    pd._full_only_host_caches.add(cache)
    pd._restore_gated_caches.add(cache)
    queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
    queue.tree_cache = cache
    queue.scheduler = SimpleNamespace(enable_decode_hicache=True)
    queue.token_to_kv_pool_allocator = alloc
    queue._uses_swa_tail_prealloc = lambda: True
    # The TPU branch of DecodePreallocQueue._keep_insert_boundary is false.
    queue._keep_insert_boundary = lambda: False
    queue._storage = lambda: cache.kv_storage()
    cache.kv_storage().window_tails.side_effect = lambda length, **kwargs: {
        "swa": window_tail_len(length, WINDOW, PAGE, **kwargs)
    }
    return cache, queue


def req_for(tokens):
    return Req("dry", "", array("q", tokens), SamplingParams(max_new_tokens=8192))


def probe(queue, tokens):
    req = req_for(tokens)
    original = MagicMock(side_effect=AssertionError("skipped the TPU hook"))
    m = pd._match_prefix_and_lock(original, queue, req)
    assert not m.l2_host_hit_length and not m.l3_storage_hit_length
    return req, m.prefix_indices


def run(ilen, olen, extra, *, fork=False, abort=False, enabled=True):
    assert ilen > 0 and olen > 0 and extra >= 0
    tree, q = make_cache()
    if not enabled:
        tree.cache_controller.decode_dram_extension = (
            cp.dram_offload_hooks.DecodeDramOffloadExtension(
                landing=None, source=None, serves_from_chips=False
            )
        )
    prompt = list(range(ilen))
    generated = list(range(ilen, ilen + olen))
    written = ilen + olen - 1
    # Place logical pages on nonsequential rows. A matching length without
    # matching locations must fail. P writes the prompt. The final sampled
    # token is pending and has no committed KV.
    pages = (written + PAGE - 1) // PAGE
    slots = list(range(1, pages + 1))
    Random(written).shuffle(slots)
    physical = (torch.tensor(slots)[:, None] * PAGE + torch.arange(PAGE)).flatten()[
        :written
    ]
    origin = torch.zeros((pages + 1) * PAGE, dtype=torch.int64)
    origin[physical[:ilen]] = 1
    origin[physical[ilen:]] = 2
    row = physical.clone()[None, :]
    pool = tree.req_to_token_pool
    pool.req_to_token = row
    pool.write.side_effect = row.__setitem__
    r, initial = probe(q, prompt)
    assert not len(initial)
    cp.dram_offload_hooks._decode_add(MagicMock(), q, r)
    assert bool(r.skip_radix_cache_insert) == (not enabled)
    r.output_ids = array("q", generated)
    r.kv = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=written,
        kv_allocated_len=written,
        cache_protected_len=0,
    )
    r.finished_reason = "abort" if abort else "stop"
    r.finished_len = olen
    assert r.owned_kv_len() == written
    cp.release_kv_cache(r, tree, checkpoint=not abort)
    assert cp.host_is_untouched(tree)
    retained = tree.evictable_size()
    assert retained == (0 if abort or not enabled else written // PAGE * PAGE)
    following = prompt + generated + list(range(70000, 70000 + extra))
    if fork:
        following[ilen] += 200000
    nxt, indices = probe(q, following)
    markers = origin[indices]
    p = int((markers == 1).sum())
    d = int((markers == 2).sum())
    bound = max(0, len(following) - WINDOW) // PAGE * PAGE
    expected = (
        0
        if abort or not enabled
        else min(ilen if fork else written, bound) // PAGE * PAGE
    )
    assert torch.equal(indices.cpu().long(), physical[:expected]), (
        len(indices),
        expected,
    )
    assert p == min(expected, ilen) and p + d == expected
    # Drop all available pages while the match is locked. Unlock next,
    # then force eviction of the previously protected part as well.
    with cp.hooked_eviction():
        tree.evict(cp.EvictParams(num_tokens=written + PAGE))
        assert cp.host_is_untouched(tree)
        assert len(tree.path_device_indices(nxt.last_node)) == expected
        tree.unlock(nxt.lock)
        tree.evict(cp.EvictParams(num_tokens=written + PAGE))
    assert not cp.tree_nodes(tree) and cp.host_is_untouched(tree)
    last, after = probe(q, following)
    assert not len(after)
    tree.unlock(last.lock)
    return dict(
        enabled=enabled,
        input_tokens=ilen,
        output_tokens=olen,
        added=extra,
        fork=fork,
        aborted=abort,
        retained=retained,
        p=p,
        d=d,
        held=expected,
        post_eviction=len(after),
    )


if __name__ == "__main__":
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=PAGE)
    )
    original = pd.SWAComponent.create_match_validator

    def validate(comp, *args, **kwargs):
        return pd._create_swa_match_validator(original, comp, *args, **kwargs)

    checkpoint = cp.UnifiedRadixCache.checkpoint

    def check(cache, req, **kwargs):
        return cp.dram_offload_hooks._checkpoint(checkpoint, cache, req, **kwargs)

    with (
        patch.object(pd.SWAComponent, "create_match_validator", validate),
        patch.object(cp.UnifiedRadixCache, "checkpoint", check),
    ):
        cases = [
            run(8193, 513, 0),
            run(8193, 3073, 0),
            run(8193, 3073, 2048),
            run(8193, 3073, 2048, fork=True),
            run(8193, 3073, 2048, abort=True),
            run(8193, 3073, 2048, enabled=False),
        ]
        for item in cases:
            print(json.dumps(item), flush=True)
        rng = Random(2184)
        options = [
            1,
            2,
            255,
            256,
            257,
            511,
            512,
            513,
            2046,
            2047,
            2048,
            2049,
            4095,
            4096,
        ]
        for i in range(128):
            run(
                rng.randrange(1, 8) * PAGE + rng.choice(options),
                rng.choice(options),
                rng.choice(options + [0]),
                fork=bool(i % 3 == 0),
                abort=bool(i % 17 == 0),
                enabled=i % 13 != 0,
            )
        print("verified", len(cases) + 128)
