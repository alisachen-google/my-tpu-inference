"""Export private, page-resolution D accesses and checkpoint times for dual98.

Uses the sampled D-admit times from segment66. Each row stores inferred
page sharing and lengths, never raw prompts or completions. Keep it local.
"""

import argparse
import json
import math
from pathlib import Path

from output_tail72 import client_lengths, extend
from timing97 import intervals


def prepare(index, client):
    groups = json.loads(index.read_bytes())
    lookup = client_lengths(client)
    first = intervals(client)
    result = []
    for g in groups:
        lengths = [lookup[r[0]] for r in g[1]]
        sizes, rows = extend(g, lookup)
        out = []
        for row, info, d in zip(rows, lengths, g[1], strict=True):
            s, e, _, total, _, actual, path, (a, b, _, _) = row
            stop, p, o = info
            ft = min(e, max(s, first[d[0]]))
            assert e == stop and e >= ft >= s and total == b and b >= a
            assert sum(sizes[idx] for idx in path) == math.ceil((p + o - 1) / 256)
            out.append([s, ft, e, p, o, actual, path])
        result.append((sizes, out))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("index", type=Path)
    p.add_argument("client", type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.index, args.client), separators=(",", ":")))
