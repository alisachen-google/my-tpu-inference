"""Validate group markers in FP4 owner tails and weight static control paths.

Only supports the q8 baseline traces with 4 or 5 requests and the checked
compiler output layout. We count contiguous pieces of the static listing,
not executed instructions, cycles, time, critical path or device performance.
"""

from collections import Counter
import re
from pathlib import Path
import json
from tp_bundles109 import read, TARGET, loops


def decode(lines, cutoff=400_000):
    by_req = {}
    for _, key, _, _, _, levels in lines:
        n = int(key.split("_")[1].split("x")[0])
        assert n in (4, 5) and len(levels) == 8
        x = by_req.setdefault(n, Counter())
        for t, marks in levels[1:-1]:
            ids = []
            for offset, duration, kind in marks:
                if kind in ("ex_p4", "ex_p8"):
                    letter = "a" if kind == "ex_p4" else "b"
                    ids.append(letter if duration > cutoff else letter.upper())
                elif kind in ("ex_c8", "ex_full"):
                    ids.append("C" if kind == "ex_c8" else "F")
            seq = "".join(ids)
            chunks = re.findall(r"a+A(?:b+B)?C?F*", seq)
            # 32 live rows in 8 blocks of 4, or 40 live in 7 of 8 blocks of 6.
            # Each live block has an ex_p4 drain in these particular captures.
            # Refuse to infer the empty blocks when that isn't true.
            assert len(chunks) == (8 if n == 4 else 7) and "".join(chunks) == seq
            x.update(chunks + [""] * (8 - len(chunks)))
    return by_req


def schedule(path):
    rows = read(path)
    labels = re.compile(r"Start(?:/End empty)? region (\d+)")
    pc = {k: n for n, (_, line) in enumerate(rows) for k in labels.findall(line)}
    ls = loops(rows)

    def paired(lo, hi):
        if not 2500 < hi - lo < 3500:
            return False
        s = "\n".join(line for _, line in rows[lo:hi])
        return (
            s.count("= vmatmul") == 192
            and s.count("= vmatprep") == 1728
            and s.count("= dma.hbm_to_vmem") == 32
        )

    p4, p8 = [(a, b) for a, b in ls if paired(a, b)]
    lo, hi = max((a, b) for a, b in ls if a < p4[0] and b > p8[1])
    jumps = {
        n: pc[k]
        for n, (_, line) in enumerate(rows[lo:hi], lo)
        for k in TARGET.findall(line)
    }
    assert jumps[hi - 1] == lo
    # After p4: optional bypass of the entire tail, bypass of p8, bypass
    # of residual dispatch. First p8 body when present falls through.
    start = jumps[min(jumps)]
    assert p4[1] < start < p8[0]
    (skip8,) = [
        (a, b)
        for a, b in jumps.items()
        if start <= a < p8[0] and p8[1] + 40 < b < p8[1] + 150
    ]
    (skipbody,) = [
        (a, b)
        for a, b in jumps.items()
        if skip8[1] <= a < skip8[1] + 16 and b > hi - 100
    ]
    gate = [
        (a, b) for a, b in jumps.items() if start <= a < skip8[0] and b == skipbody[1]
    ]
    assert len(gate) <= 1

    # Omit the same dispatch body (including the full path) for all variants,
    # regardless of the number of additional experts. Only compare dispatch
    # overhead through the first residual test and owner closing suffix.
    def length(jump):
        return jump[1] - jump[0] - 1

    def cost(seq):
        if not any(k in seq for k in "bCF") and gate:
            return hi - start - length(gate[0])
        out = hi - start - length(skipbody)
        count = seq.count("b")
        if count == 0:
            return out - length(skip8)
        return out + (count - 1) * (p8[1] - p8[0])

    return dict(
        begin=start - lo, group=hi - lo, loop=p8[1] - p8[0], bypass=bool(gate)
    ), cost


def report(rows, folder, tags):
    hist = decode(rows)
    assert hist == decode(rows, 150_000) == decode(rows, 800_000)
    for n, c in sorted(hist.items()):

        def count(ch):
            return sum(k.count(ch) * v for k, v in c.items())

        h = Counter()
        for k, v in c.items():
            h["".join(ch for ch in k if ch in "BCF")] += v
        print(n, sum(c.values()), c[""], dict(h), count("a"), count("b"))
        ref = None
        for t in tags:
            path = folder / ("aot-" + t + "8" + str(n))
            meta, cost = schedule(path)
            if ref is None:
                ref = cost
            delta = {k: cost(k) - ref(k) for k in c}
            print(
                t,
                meta["group"],
                meta["loop"],
                cost(""),
                cost("C"),
                cost("bB"),
                round(sum(delta[k] * v for k, v in c.items()) / sum(c.values()), 4),
                min(delta.values()),
                max(delta.values()),
            )


if __name__ == "__main__":
    import sys

    rows = [json.loads(s) for s in Path(sys.argv[1]).read_text().splitlines()]
    report(rows, Path(sys.argv[2]), sys.argv[3:])
