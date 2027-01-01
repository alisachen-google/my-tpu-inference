"""Align only numeric PP0 batches to stage-zero PJRT times. Private input.
Errors and stale launches are excluded. Outputs are not DMA durations."""

import csv
import sys
from pathlib import Path

from pp_shape43 import load_details, stages, summary_shift


def extract(name, block):
    g = stages(name)
    g, info = load_details(g, Path("stall", name + ".prefill.gz"))
    d = g["ORDER"][0]
    seq = g["R"]
    f = g["F"][d]
    shift = summary_shift(f, g["BL"], seq, block)
    mapping = {}
    count = 0
    for i in seq:
        j = i - shift
        t, tokens, q = g["BL"][j]
        n, new, cache, hbm, host = info[j]
        start, done, split = f[i]
        assert tokens == new and cache == hbm + host and n > 0 and new > 0
        pad = -(-new // block) * block
        assert mapping.setdefault(split, pad) == pad
        if abs(start - t) > 5:
            continue
        previous = g["prev"][d][i]
        begin = max(previous, start)
        services = []
        for layer in g["ORDER"]:
            launched, finished, _ = g["al"][layer][i]
            spent = finished - max(launched, g["prev"][layer][i])
            services.append(round(max(0, spent) * 1e3, 5))
        assert services[0] == round(max(0, done - begin) * 1e3, 5)
        count += 1
        yield dict(
            start=round(start, 6),
            finish=round(done, 6),
            group=int((start - g["A"]) // 60),
            idx=i,
            seq=n,
            new=new,
            pad=pad,
            queue=q,
            hbm=hbm,
            host=host,
            gap=round(max(start - previous, 0) * 1e3, 5),
            queued=round(max(previous - start, 0) * 1e3, 5),
            **{f"p{k}": v for k, v in enumerate(services)},
        )
    assert len(set(mapping.values())) == len(mapping)
    print(len(seq), count, shift, len(mapping), file=sys.stderr)


if __name__ == "__main__":
    writer = None
    for row in extract(sys.argv[1], int(sys.argv[2])):
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
