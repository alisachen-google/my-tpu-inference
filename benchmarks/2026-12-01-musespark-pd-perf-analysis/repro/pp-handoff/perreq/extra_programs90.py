"""Anonymous per-core PJRT timing for decoder interval attribution.

Read CRI archives for one decoder, in the same UTC day as rank_cycle29.
Keep only the three types of calls between main and subsequent draft.
"""

import argparse
import gzip
import re
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np
from pjrt_submission29 import STAMP, CORE

OP = rb"(block_spec_worker_\w+|spec_ops_\w+|tt_jit_index_copy)"
MARK = re.compile(
    STAMP
    + rb"(?:(Start|Finish) scheduling program "
    + OP
    + rb" on device "
    + CORE
    + rb"|\("
    + CORE
    + rb"\)ExecutablesComplete\("
    + OP
    + rb"\))"
)
KIND = {b"Start": 0, b"Finish": 1, None: 2}


def parse(folder, rank, out):
    files = sorted(
        p
        for p in folder.rglob("sglang-server.0.*.gz")
        if p.parent.parent.name.endswith("-decode-" + str(rank))
    )
    parents = set()
    data = defaultdict(lambda: array("q"))
    for f in files:
        with gzip.open(f) as raw:
            for line in raw:
                if (
                    b"block_spec_worker_" not in line
                    and b"spec_ops_" not in line
                    and b"tt_jit_index_copy" not in line
                ):
                    continue
                for m in MARK.finditer(line):
                    parents.add(f.parent)
                    name = m[6] or m[9]
                    typ = (
                        "commit"
                        if name.startswith(b"block_")
                        else "copy"
                        if name.startswith(b"tt_")
                        else "seed"
                        if name.startswith(b"spec_ops_L102_")
                        else "other"
                    )
                    key = (m[7] or m[8]).decode()
                    t = (
                        (int(m[1]) * 60 + int(m[2])) * 60 + int(m[3])
                    ) * 1_000_000 + int(m[4])
                    data[f"{key}_{typ}_{KIND[m[5]]}"].append(t)
    if len(parents) != 1:
        raise ValueError("expected exactly one D pod")
    arrays = {k: np.sort(v) for k, v in data.items()}
    np.savez(out, **arrays)
    print(
        out,
        len(arrays),
        {k: len(v) for k, v in arrays.items() if k.startswith("0x0x0_TC0")},
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("rank", type=int, choices=(0, 1))
    p.add_argument("out")
    a = p.parse_args()
    parse(a.folder, a.rank, a.out)
