"""Break down historical local restore traces. Preserve failures and missing states separately."""

from pathlib import Path
import argparse
import gzip
import re
import numpy as np


def sample(path):
    rows = []
    with gzip.open(path, "rt", errors="replace") as f:
        for line in f:
            if "ev=local_full_restore " not in line:
                continue
            m = re.search(r"\bTP(\d+)\b", line)
            if not m or int(m[1]):
                continue
            d = dict(re.findall(r"\b(\w+)=([0-9.eE+-]+)(?: |$)", line))
            vals = [
                float(d[k])
                for k in (
                    "pages",
                    "took",
                    "read_s",
                    "write_s",
                    "upload_s",
                    "check_s",
                    "verified",
                )
            ]
            rows.append(vals)
    a = np.array(rows)
    if not len(rows):
        print("no restores")
        return
    assert np.all(a[:, :6] >= 0)
    remain = a[:, 1] - a[:, 2:6].sum(axis=1)
    assert np.min(remain) >= -1e-6
    mat = np.column_stack([a[:, :6], remain])
    print(
        "count",
        len(a),
        "verified",
        int(a[:, -1].sum()),
        "totals",
        np.round(mat.sum(axis=0), 4),
        "median",
        np.round(np.median(mat, axis=0), 4),
    )
    print(
        "us/page",
        np.round(mat.sum(axis=0)[1:] / a[:, 0].sum() * 1e6, 1),
        "shares",
        np.round(mat.sum(axis=0)[2:] / a[:, 1].sum(), 3),
    )
    print(
        "p10/50/90 ms per 256 pages",
        np.round(np.percentile(256000 * a[:, 1] / a[:, 0], [10, 50, 90]), 1),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="+")
    for f in p.parse_args().folder:
        (path,) = list(f.glob("logs/*-decode-0/*/sglang-server.log.gz"))
        print(f.name)
        sample(path)
