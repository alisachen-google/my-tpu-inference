"""Report size of the complete global program and the unmasked full-query path.
Static instruction bundles in every branch include multiple mutually exclusive
regions. The straight-line path is a single branch-delimited block selected
by both matrix and exponent counts for the 2-KV-head configuration.
"""

import argparse
import csv
import sys
from pathlib import Path
from tp_bundles109 import metrics, read


def counts(path, window=False):
    data = read(path, "*RPAm-p256-*-final_bundles.txt")
    all_code = metrics(data)
    blocks = []
    b = 0
    for pc, (_, line) in enumerate(data):
        if "sbr." in line:
            blocks.append(metrics(data[b : pc + 1]))
            b = pc + 1
    blocks.append(metrics(data[b:]))
    if window:
        return all_code, {}, blocks
    (full,) = [
        block for block in blocks if block["mat"] == 3328 and block["exp"] == 8192
    ]
    return all_code, full, blocks


def compare(tag, parent, after):
    window = tag.endswith("s")
    a, x, parts = counts(parent, window)
    b, y, other = counts(after, window)
    if x != y or window and (a != b or parts != other):
        raise ValueError("A control changed")
    return dict(
        case=tag,
        parent_bundles=a["bundles"],
        candidate_bundles=b["bundles"],
        parent_spill_refs=a["vmem_spill_refs"],
        candidate_spill_refs=b["vmem_spill_refs"],
        full_query=x.get("bundles"),
        full_matrix=x.get("mat"),
        full_exponents=x.get("exp"),
        full_vm_refs=x.get("vmem_spill_refs"),
        parent_wait=a["waits"],
        candidate_wait=b["waits"],
        parent_dma=a["dma"],
        candidate_dma=b["dma"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "cases",
        nargs="+",
        help="label,baseline_dir,candidate_dir, with label ending in s only for sliding windows",
    )
    opts = p.parse_args()
    rows = []
    for z in opts.cases:
        tag, old, new = z.split(",")
        rows.append(compare(tag, Path(old), Path(new)))
    out = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    out.writeheader()
    out.writerows(rows)


if __name__ == "__main__":
    main()
