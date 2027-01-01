"""Compare the first paired expert loop in two TPU compiler schedules.

Use the archived JSON from tp_bundles109.py for each report. Supplying the
final schedule directory also measures the position of W13 issue sites. This
is a compile-time metric, including mutually exclusive layer-group branches.
"""

import argparse
import json
import csv
import sys
from pathlib import Path
import numpy as np
from tp_bundles109 import read, DMA


def measure(source, folder=None):
    r = json.loads(source.read_text())
    full = r["full"]
    pair = [
        w
        for w in r["loops"]
        if (w["body"]["mat"], w["body"]["prep"], w["body"]["dma"]) == (192, 1728, 32)
    ]
    assert len(pair) == 2
    x = pair[0]
    hot = x["body"]
    assert hot["waits"] == 2 and hot["branches"] == 1
    result = dict(
        program=full["bundles"],
        vm_program=full["vmem_spill_refs"],
        sm_program=full["smem_spill_refs"],
        loop=hot["bundles"],
        vm=hot["vmem_spill_refs"],
        sm=hot["smem_spill_refs"],
        wait=hot["waits"],
        matrix=hot["mat"],
        prep=hot["prep"],
        dma=hot["dma"],
        granules=hot["dma_granules"],
        second_loop=pair[1]["body"]["bundles"],
        weight_mean="",
        weight_first="",
        weight_last="",
    )
    if folder:
        body = read(folder)[x["begin"] : x["end"]]
        positions = [
            (int(v), i) for i, (_, s) in enumerate(body) for v in DMA.findall(s)
        ]
        assert (
            len(positions) == hot["dma"]
            and sum(v for v, i in positions) == hot["dma_granules"]
        )
        largest = max(v for v, i in positions)
        sites = [i for v, i in positions if v == largest]
        assert len(sites) == 8
        result.update(
            weight_mean=np.mean(sites), weight_first=min(sites), weight_last=max(sites)
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", nargs="+", help="tag:stats_json[:schedule_directory]")
    params = parser.parse_args()
    writer = None
    for entry in params.spec:
        tag, stats, *path = entry.split(":")
        row = dict(tag=tag, **measure(Path(stats), Path(path[0]) if path else None))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)
