"""Compare tighter substitute fallback distances with the same pressure traces."""

import argparse
import contextlib
import csv
import inspect
import sys
import textwrap
from pathlib import Path
from unittest.mock import patch

import leaf_replay
import storesize
from pp_window_replay import compare

from pp_window_geometry import actual, geometry, solve


def modified(path, mode):
    m = original(path)
    if not hasattr(m.StageLayoutStore, "_spare_to_reclaim"):
        return m
    method = m.StageLayoutStore
    source = textwrap.dedent(inspect.getsource(method._distant_fallback))
    assert source.count("stride = self.resume_stride_pages") == 1
    width = {
        "window": "self.window_pages",
        "two": "self.window_pages * 2",
        "near": "max(1,self.window_pages-1)",
        "share": "self.window_pages",
        "keep": "self.resume_stride_pages",
    }[mode]
    source = source.replace("_distant_fallback", "_expensive_alternative").replace(
        "stride = self.resume_stride_pages", f"stride = {width}"
    )
    ns = dict(vars(m))
    exec(compile(source, "_expensive_alternative", "exec"), ns)
    method._expensive_alternative = ns["_expensive_alternative"]
    b = textwrap.dedent(inspect.getsource(method._spare_to_reclaim))
    assert b.count("free >= needed and not self._distant_fallback(node)") == 1
    code = "free >= needed and not self._expensive_alternative(node)"
    if mode == "share":
        code = "0 < needed == free and not self._expensive_alternative(node)"
    b = b.replace("free >= needed and not self._distant_fallback(node)", code)
    exec(compile(b, "_spare_to_reclaim", "exec"), ns)
    method._spare_to_reclaim = ns["_spare_to_reclaim"]
    return m


original = storesize.load_store

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--modes", nargs="+", default=["window", "two", "near", "share"])
    p.add_argument("--windows", type=int, default=495)
    p.add_argument("--cases", nargs="+", default=["prior"])
    a = p.parse_args()
    wr = None
    for n in a.names:
        with contextlib.redirect_stdout(sys.stderr):
            run = leaf_replay.load(n)
        link, _ = actual(n, run)
        orig = run.calls
        for case in a.cases:
            run.calls = [list(calls) for calls in orig]
            for (j, i), g in link.items():
                k, br, ends = orig[j][i]
                if geometry(ends) == g:
                    continue
                v = solve(len(br), *g, ends, case)
                if v:
                    run.calls[j][i] = (k, br, v)
            for mode in a.modes:
                with patch.object(
                    storesize, "load_store", lambda path: modified(path, mode)
                ):
                    for r in compare(n, run, a.parent, a.arm, 47520, a.windows):
                        d = dict(mode=mode, case=case, **r)
                        if wr is None:
                            wr = csv.DictWriter(
                                sys.stdout, fieldnames=list(d), lineterminator="\n"
                            )
                            wr.writeheader()
                        wr.writerow(d)
                        sys.stdout.flush()
        del run, orig
