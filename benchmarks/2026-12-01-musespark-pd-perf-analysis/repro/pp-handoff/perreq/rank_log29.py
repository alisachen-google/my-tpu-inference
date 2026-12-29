"""Extract rank-zero offload events even when a preceding line lacks a newline.
Write an independent view under a new root. Read original server archives only.
"""

import argparse
import gzip
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def extract(root, base, out, run, leg, role):
    path = base / "stall" / (run + "." + leg + ".gz")
    if not path.is_file():
        return
    folder = out / "ex29-final-events" / run
    f = folder / (run + "-" + role + "-0.part")
    before = root / "ex29-final-events" / run / f.name
    if not before.exists():
        return
    pattern = re.compile(
        rb"\[20\d\d-\d\d-\d\d \d\d:\d\d:\d\d (?:PP0|TP0) PID\d+\] \[dram-offload-trace\] ev=\w+"
    )
    more = Counter()
    n = 0
    with gzip.open(path, "rb") as src, f.with_suffix(".wip").open("wb") as dst:
        for line in src:
            if b"[dram-offload-trace]" not in line:
                continue
            hdr = list(pattern.finditer(line))
            for i, m in enumerate(hdr):
                last = hdr[i + 1].start() if i + 1 < len(hdr) else len(line)
                dst.write(line[m.start() : last].rstrip() + b"\n")
                n += 1
                if m.start():
                    more[m[0].split(b"ev=")[-1].decode()] += 1
    f.with_suffix(".wip").replace(f)
    print(run, role, n, "recovered", dict(more), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--pp-only", action="store_true")
    a = p.parse_args()
    os.umask(0o077)
    root = Path.cwd()
    assert a.out.resolve() != root
    with ThreadPoolExecutor(4) as pool:
        tasks = []
        for run in a.names:
            folder = a.out / "ex29-final-events" / run
            folder.mkdir(parents=True, exist_ok=True)
            for where, src in [
                (
                    folder / "router.log",
                    root / "ex29-final-events" / run / "router.log",
                ),
                (a.out / (run + ".r28"), root / (run + ".r28")),
            ]:
                if not where.exists():
                    where.symlink_to(src)
                assert where.resolve() == src.resolve()
            for leg, role in (
                ("prefill", "prefill-0"),
                ("decode", "decode-0"),
                ("decode2", "decode-1"),
                ("decode3", "decode-2"),
            ):
                if not a.pp_only or leg == "prefill":
                    tasks.append(
                        pool.submit(extract, root, a.base, a.out, run, leg, role)
                    )
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
