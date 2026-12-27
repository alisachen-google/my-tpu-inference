"""Measure prefix probes against two stage stores with synthetic tokens.

Run from the experiment directory. Arguments are two checkouts and a PP job
label. Derive only lengths from the TP0 offer events in each decode log.
Output has aggregate counts and timings. No prompt text is required.
"""
from array import array
from concurrent.futures import ThreadPoolExecutor
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import random
import re
from statistics import mean, median, quantiles
import sys
from pathlib import Path
from time import thread_time_ns


def read(path):
    rows = []
    with gzip.open(path) as f:
        for line in f:
            if b"ev=store_offer" not in line or b" TP0 " not in line[:55]:
                continue
            data = dict(re.findall(rb"(\w+)=(\d+)", line))
            if b"stored_pages" not in data:
                continue
            pages = int(data[b"prompt"]) // 256
            depth = int(data[b"stored_pages"])
            landing = int(data[b"landing_pages"])
            rows.append((pages, depth, landing))
    return rows


def load(tree, name):
    path = Path(tree, "sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py")
    spec = spec_from_file_location(name, path)
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def profile(before, after, name):
    paths = sorted(Path("stall").glob(name + ".decode*.gz"))
    paths = [p for p in paths if re.search(r"\.decode[0-9]*\.gz$", str(p))]
    assert len(paths) in (1, 2)
    with ThreadPoolExecutor(2) as pool:
        rows = [row for group in pool.map(read, paths) for row in group]
    assert rows
    total = sum(n for n, _, _ in rows)
    saved = sum(max(0, n - p - l - 1) for n, p, l in rows)
    print(name, "offers", len(rows), "first miss", sum(p+l == 0 for _, p, l in rows),
          "pages", total, "skippable including explain", saved, round(saved / total, 5), flush=True)
    rnd = random.Random(6320)
    sample = rnd.sample(rows, min(len(rows), 2000))
    depth = max(n for n, _, _ in sample)
    arr = array("q", range(256)) * (depth+1)
    stores = []
    scope = (None, None)
    for i, tree in enumerate([before, after]):
        mod = load(tree, "store" + str(i))
        store = mod.StageLayoutStore(page_size=256, pages=depth+1)
        store.commit(store.reserve(scope, arr))
        stores.append(store)
    groups = {"all": [], "first": [], "near_full": []}
    for i, (n, p, _) in enumerate(sample):
        assert p <= n
        # Construct the measured prefix length outside the timed section.
        # No sliding windows, pins or transport, so this times only the
        # packed array slice, lookup and match construction.
        inp = arr[:n*256+1]
        inp[256*p] = -1
        times = [0, 0]
        for j in ((0,1) if i % 2 else (1,0)):
            start = thread_time_ns()
            result = stores[j].match(scope, inp[:-1])
            times[j] = (thread_time_ns() - start) / 1e6
            assert (result.num_pages if result else 0) == p
            del result
        groups["all"].append(times)
        if p == 0:
            groups["first"].append(times)
        if n and p/n >= .95:
            groups["near_full"].append(times)
    for group, timings in groups.items():
        if not timings:
            continue
        x, y = zip(*timings)
        print(group, len(x), "mean,median,p90 CPU ms", *[
            [round(fn(v), 4) for fn in (mean, median, lambda a: quantiles(a, n=10)[8])]
            for v in (x, y)], "mean delta %", round(100*(mean(y)/mean(x)-1), 2))


if __name__ == "__main__":
    profile(*sys.argv[1:])
