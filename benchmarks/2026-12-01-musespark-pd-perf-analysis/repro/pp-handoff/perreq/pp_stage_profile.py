"""Profile individual PP stage calls without adding simultaneous tensor cores.
The operators within one local stage are grouped by the name of their
executable. Report the median of the larger duration on the two cores.
"""

import re
import sys
import statistics
import csv
import tarfile
from pathlib import Path
from collections import Counter
from xplane_pb2 import XSpace
from xplane_pp43 import op_kind


def kind(op):
    cat = op_kind(op)
    if cat == "experts":
        return "w2" if op.startswith("%gmm_v2-w2rp-sc-") else "w13"
    if cat:
        return cat
    if op.startswith("%pp_dense"):
        if re.search(r"= bf16\[\d+,8192\]", op):
            return "final_dense"
        return "router"
    for k, z in [
        ("%pp_xe_pack", "pack"),
        ("%pp_wsum", "wsum"),
        ("%pp_pre_quant", "prequant"),
        ("%rpa_metadata", "rpa_plan"),
    ]:
        if op.startswith(k):
            return z
    return ""


def groups(plane):
    modules = []
    ops = []
    for line in plane.lines:
        if line.name not in ("XLA Modules", "XLA Ops"):
            continue
        for ev in line.events:
            op = plane.event_metadata[ev.metadata_id].name
            start = line.timestamp_ns * 1000 + ev.offset_ps
            end = start + ev.duration_ps
            if line.name == "XLA Modules":
                m = re.search(r"\b(\w+)_L(\d+)_split(\d+)_fwd\b", op)
                if m:
                    modules.append((start, end, *m.groups()))
            else:
                ops.append((start, end, op))
    assert modules and len(modules) == 3, len(modules)
    answer = []
    for start, end, mode, first, sp in sorted(modules):
        count = Counter()
        cost = Counter()
        blocks = []
        final = None
        last = start
        layers = 0
        for a, b, op in sorted(ops):
            if not start <= a < end:
                continue
            assert start <= a <= b <= end
            k = kind(op)
            if not k:
                continue
            if k == "qkvg":
                blocks.append([a, 0, 0, 0])
                layers += 1
            if k in ("global", "swa"):
                blocks[-1][1 + (k == "swa")] += b - a
            if k == "w13":
                blocks[-1][3] += 1
            if k == "final_dense":
                final = b
            count[k] += 1
            cost[k] += b - a
            assert a >= last - 100
            last = b
        assert layers == 8 and count["final_dense"] == 1 and final is not None, (
            layers,
            count,
        )
        assert count["w2"] == 8 and count["w13"] >= 8 and count["wsum"] == 8
        assert (
            count["router"] == 8
            and count["projection"] == 8
            and count["other_dot"] == 7
        )
        assert all((b == 0) != (c == 0) for _, b, c, _ in blocks)
        cost["tail"] = end - final
        assert sum(cost.values()) <= end - start
        cost["other"] = end - start - sum(cost.values())
        cost["stage"] = end - start
        answer.append((mode, int(first), int(sp), count["w13"], cost))
    return answer


def run(label, path):
    with tarfile.open(path, "r|*") as tar:
        for f in tar:
            if not f.isfile() or not f.name.endswith(".xplane.pb"):
                continue
            parts = Path(f.name).parts
            case = "/".join(parts[1 : parts.index("plugins")])
            if not re.fullmatch(r"c[0-9]+_m[0-9]+_l[0-9]+", case):
                raise ValueError("unknown key")
            z = XSpace.FromString(tar.extractfile(f).read())
            assert not z.errors
            cores = {
                p.name: groups(p)
                for p in z.planes
                if p.name in ("/device:TPU:0", "/device:TPU:1")
            }
            assert len(cores) == 2
            keys = {a[:4] for core in cores.values() for a in core}
            (key,) = keys
            summary = dict(
                name=label,
                case=case,
                program=key[0],
                first=key[1],
                split=key[2],
                w13_launch=key[3],
            )
            for k in "stage qkvg global swa standalone_gate projection router pack w13 w2 wsum other_dot final_dense tail prequant rpa_plan other".split():
                samples = [max(v[i][4][k] for v in cores.values()) for i in range(3)]
                summary[k] = round(statistics.median(samples) / 1e6, 4)
            yield summary


if __name__ == "__main__":
    w = None
    for pair in sys.argv[1:]:
        name, path = pair.split("=", 1)
        for q in run(name, Path(path)):
            if w is None:
                w = csv.DictWriter(sys.stdout, list(q), lineterminator="\n")
                w.writeheader()
            w.writerow(q)
