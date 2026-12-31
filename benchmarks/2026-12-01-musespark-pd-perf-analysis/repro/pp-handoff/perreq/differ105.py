"""Compare mixed single-row layouts with the original token expansion."""

import importlib.util
import random
import sys

import torch
from sglang_tpu.allocator_tpu import alloc_extend_vectorized_cpu as candidate


def verify(base, n):
    rng = random.Random(84120)
    units = (1, 2, 3, 4, 8, 13, 16, 32, 64, 128, 256, 512, 1024)
    kinds = [torch.int32, torch.int64]
    count = 0
    for i in range(n):
        ps = rng.choice(units)
        start = rng.randrange(ps * 30)
        ext = rng.choice(
            [
                0,
                1,
                ps - start % ps,
                ps * 2 + 1,
                rng.randrange(20 * ps),
                rng.randrange(100 * ps),
            ]
        )
        total = start + ext
        # Test both exact-size and oversized input page tables.
        rows = (total + ps - 1) // ps - (start + ps - 1) // ps
        width = rng.choice([1, 1, 1, 2, 3])
        last = (13 * ps + (start - 1) % ps) if start else -1
        arg = [torch.tensor([v], dtype=rng.choice(kinds)) for v in (start, total, last)]
        pages = torch.arange(5000, 5000 + rows + 3, dtype=rng.choice(kinds))
        if i % 2:
            pages = pages[:rows]
        if i % 3:
            pages = pages.flip(0)
        if i % 4 == 1:
            pages = torch.stack([pages, pages], 1)[:, 0]
        if i % 19 == 0:
            pages.add_(2**20)
        orig = [t.clone() for t in [*arg, pages]]
        expected = torch.full(((ext + 2) * width,), -122, dtype=rng.choice(kinds))
        trial = expected.clone()
        base(*arg, pages, expected[1::width], ps)
        candidate(*arg, pages, trial[1::width], ps)
        assert torch.equal(expected, trial), (i, width, ext, ps)
        assert all(torch.equal(a, b) for a, b in zip(orig, [*arg, pages]))
        count += ext
    return count


def study(fn):
    from torch.profiler import ProfilerActivity, profile

    inputs = [torch.tensor([n], dtype=torch.int64) for n in (65536, 665536, 69887)]
    pages = torch.arange(62, 62 + 2344, dtype=torch.int32)
    buf = torch.empty((600000,), dtype=torch.int32)
    fn(*inputs, pages, buf, 256)
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        fn(*inputs, pages, buf, 256)
    use = [ev.self_cpu_memory_usage for ev in prof.events()]
    print(
        "self positive bytes",
        sum(max(z, 0) for z in use),
        "max",
        max(use),
        "allocations >= 1MiB",
        sum(z >= 2**20 for z in use),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location("control", sys.argv[1])
    parent = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parent
    spec.loader.exec_module(parent)
    base = parent.alloc_extend_vectorized_cpu
    with torch.inference_mode():
        print("inference", verify(base, 7371))
    print("normal", verify(base, 7371))
    study(base)
    study(candidate)
