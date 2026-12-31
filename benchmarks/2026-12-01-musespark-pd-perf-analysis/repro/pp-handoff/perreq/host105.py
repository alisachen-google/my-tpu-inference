"""Exercise D host slot construction with a real SWA allocator and a CPU table.

Compare the function from the checkout to the same function from a trusted
local parent. Optionally include a third checkout of the same allocator.
Only the single function under test is swapped. Use --paths for the local
.d98 inputs or omit it to use synthetic lengths. Never export user text.
"""

import argparse
import gc
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sglang_tpu.allocator_tpu as implementation
import torch
from sglang.srt.disaggregation.decode import alloc_for_decode_prealloc
from sglang.srt.managers.schedule_batch import ReqKvInfo
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.platforms import current_platform
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang_tpu.kv_free_fence import install_kv_free_fence

PAGE = 256
WIN = 2047


def load(path, label):
    spec = importlib.util.spec_from_file_location("_slots_" + label, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.alloc_extend_vectorized_cpu


def examples(paths):
    if not paths:
        for delta in [2115, 4096, 65536, 131137, 262144, 600000, 848366]:
            yield "synthetic", delta + 512, 512
        return
    for f in paths:
        for _, rows in json.loads(f.read_bytes()):
            for _, _, _, p, o, observed, _ in rows:
                held = ((p + PAGE - 1) // PAGE - observed) * PAGE
                assert 0 <= held <= p
                yield f.stem, p, held


class Pools:
    def __init__(self, limit, sort=True):
        self.table = ReqToTokenPool(
            size=1, max_context_len=limit, device="cpu", enable_memory_saver=False
        )
        self.table.host_resident = True
        with (
            patch.object(
                current_platform,
                "get_paged_allocator_cls",
                return_value=implementation.TpuPagedTokenToKVPoolAllocator,
            ),
            patch.object(
                current_platform, "keeps_swa_index_mapping_on_host", return_value=True
            ),
        ):
            self.a = SWATokenToKVPoolAllocator(
                size=limit,
                size_swa=16 * PAGE,
                page_size=PAGE,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=Mock(spec=BaseSWAKVPool, swa_req_ring_size=None),
                need_sort=sort,
                req_to_token_pool=self.table,
            )
        install_kv_free_fence(
            self.a,
            synchronize_device=lambda: None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        self.storage = StaticKVStorage(self.table, self.a)
        self.limit = limit

    def one(self, p, held):
        tail = window_tail_len(p, WIN, PAGE, keep_insert_boundary=False)
        assert p - held >= tail, (p, held, tail)
        req = SimpleNamespace(kv=ReqKvInfo())
        a = self.a
        # Reserve real FULL pages for the held portion before starting the timer.
        prefix = a.full_attn_allocator.alloc(held, return_host=True) if held else None
        names = a.window_pool_names()
        t = time.perf_counter_ns()
        loc = alloc_for_decode_prealloc(
            self.storage,
            a,
            req=req,
            fill_len=p,
            delta_len=p - held,
            prefix_len=held,
            total_prefix_len=held,
            prefix_indices=prefix,
            uses_swa_tail=True,
            window_tails=dict.fromkeys(names, tail),
            req_to_token_pool=self.table,
            peer_state_types=(),
        )
        ns = time.perf_counter_ns() - t
        assert loc.device.type == "cpu" and len(loc) == p - held
        swa = a.full_to_swa_index_mapping[loc.long()]
        assert not swa[: len(loc) - tail].any() and bool(swa[-tail:].gt(0).all())
        a.free(loc)
        if held:
            a.full_attn_allocator.free(prefix)
        for pool in [a.full_attn_allocator, a.swa_attn_allocator]:
            pool.merge_and_sort_free()
            assert pool.available_size() == pool.size
        return ns, loc, swa


def stats(y):
    x = np.array(y, dtype=float) / 1e6
    mean, x50, x90, x99 = [x.mean(), *np.percentile(x, [50, 90, 99])]
    return list(map(lambda v: round(float(v), 5), [mean, x50, x90, x99, x.sum() / 1e3]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("--other", type=Path)
    parser.add_argument("--paths", type=Path, nargs="+")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--trace", type=Path)
    ns = parser.parse_args()
    torch.set_num_threads(1)
    gc.disable()
    options = dict(base=load(ns.parent, "base"))
    if ns.other:
        options["other"] = load(ns.other, "other")
    options["direct"] = implementation.alloc_extend_vectorized_cpu
    jobs = list(examples(ns.paths))
    if ns.limit:
        jobs = jobs[: ns.limit]
    limit = PAGE * ((max(x[1] for x in jobs) + PAGE - 1) // PAGE + 20)
    pools = Pools(limit)
    for fn in options.values():
        implementation.alloc_extend_vectorized_cpu = fn
        for _ in range(3):
            pools.one(min(limit, 65536), 0)
    groups = defaultdict(lambda: defaultdict(list))
    csv = []
    count = 0
    for rep in range(ns.repeat):
        for idx, (name, p, held) in enumerate(jobs):
            times = {}
            arm = list(options)
            if (idx + rep) % 2:
                arm.reverse()
            if len(arm) == 3:
                shift = ((idx + rep) // 2) % 3
                arm = arm[shift:] + arm[:shift]
            ref = None
            for label in arm:
                implementation.alloc_extend_vectorized_cpu = options[label]
                ns1, loc, swa = pools.one(p, held)
                times[label] = ns1
                if ref is None:
                    ref = loc, swa
                else:
                    assert torch.equal(ref[0], loc) and torch.equal(ref[1], swa)
            count += len(loc)
            cat = (
                str(p - held)
                if not ns.paths
                else str(
                    sum(p - held >= k for k in (4096, 65536, 131072, 262144, 524288))
                )
            )
            for label, t in times.items():
                for key in ("all", cat):
                    groups[name, key][label].append(t)
            if ns.trace:
                csv.append([idx, rep, p, held, *[times[k] for k in options]])
            if idx and idx % 2000 == 0:
                print("checked", idx, file=sys.stderr, flush=True)
    if ns.trace:
        if str(ns.trace) == "-":
            for row in csv:
                print("timing", *row)
        else:
            np.save(ns.trace, np.array(csv, dtype=np.int64))
    print("checked slots", count, "calls", len(jobs) * ns.repeat)
    for (name, k), z in sorted(groups.items()):
        print(name, k, len(z["base"]), {j: stats(z[j]) for j in options})


if __name__ == "__main__":
    main()
