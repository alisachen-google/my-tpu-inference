"""Attribute PP time to token buckets within one scored AgentX window.

Run in the private directory that holds stall/. The PP0 launch log and its
batch summary have different clock resolution. Use FIFO order anchored at
the end of the log (allow a single unmatched end record), require an exact program-to-bucket mapping, and check
launch timestamps. Do not infer individual prompt lengths for packed rows.
The PP0 busy estimate is the service proxy used by stagewait.py. All stage
times sum durations on devices and may overlap across different batches.
"""

import argparse
import csv
import gzip
import re
import sys
from collections import Counter
from pathlib import Path

from pp_dispatch30 import stages

DETAIL = re.compile(
    r"#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    r"#hbm-hit-token: (\d+), #host-hit-token: (\d+)"
)


HEADER = re.compile(
    r"\[\d{4}-\d{2}-\d{2} (\d{2}):(\d{2}):(\d{2}) PP0 PID\d+\] Prefill batch, "
)
QUEUE = re.compile(r"#queue-req: (\d+)")


def batch_details(lines):
    # Concurrent logging can append a PP0 summary to the end of an unrelated
    # JSON record. Recover that summary without parsing or exposing the JSON.
    for line in lines:
        if "Prefill batch," not in line or " PP0 " not in line:
            continue
        headers = list(HEADER.finditer(line))
        for i, header in enumerate(headers):
            stop = headers[i + 1].start() if i + 1 < len(headers) else len(line)
            m = DETAIL.match(line, header.end(), stop)
            q = QUEUE.search(line, header.end(), stop)
            if not m or not q:
                raise ValueError("missing PP0 fields")
            detail = tuple(map(int, m.groups()))
            h, minute, sec = map(int, header.groups())
            batch = (3600 * h + 60 * minute + sec, detail[1], int(q[1]))
            yield batch, detail, not header.start()


def load_details(g, path):
    with gzip.open(path, "rt", errors="ignore") as source:
        pairs = list(batch_details(source))
    if [x for x, _, plain in pairs if plain] != g["BL"]:
        raise ValueError("unaligned standalone summaries")
    if len(pairs) > len(g["BL"]):
        print("recovered inline summaries", len(pairs) - len(g["BL"]), file=sys.stderr)
    return dict(g, BL=[x for x, _, _ in pairs]), [d for _, d, _ in pairs]


def summary_shift(forward, batches, indices, block):
    """Recover one unmatched log-end record only with an exact shape check.

    Check the entire window without reordering or dropping interior rows.
    Prefer the end anchor. Permit an adjacent anchor only on long windows,
    with several shapes, a unique match and close timestamps throughout.
    """
    anchor = len(forward) - len(batches)
    if len(indices) < 128:
        return anchor

    def valid(shift):
        mapping, reverse = {}, {}
        for i in indices:
            j = i - shift
            if not 0 <= j < len(batches):
                return False
            launch, _, program = forward[i]
            t, tokens, _ = batches[j]
            size = -(-tokens // block)
            if (
                mapping.setdefault(program, size) != size
                or reverse.setdefault(size, program) != program
            ):
                return False
            if shift != anchor and abs(launch - t) > 5:
                return False
        return shift == anchor or len(mapping) >= 3

    if valid(anchor):
        return anchor
    choices = [s for s in (anchor - 1, anchor + 1) if valid(s)]
    if len(choices) != 1:
        raise ValueError("no unique program-aligned PP0 offset")
    print("adjusted end anchor by", choices[0] - anchor, file=sys.stderr)
    return choices[0]


def align(g, info, block):
    first = g["ORDER"][0]
    forward, batches = g["F"][first], g["BL"]
    if len(info) != len(batches):
        raise ValueError("different batch counts")
    shift = summary_shift(forward, batches, g["R"], block)
    mapping, result, slow = {}, [], 0
    for i in g["R"]:
        j = i - shift
        if j < 0 or j >= len(batches):
            raise ValueError("batch index outside log")
        t, tokens, queue = batches[j]
        seq, new, cached, hbm, host = info[j]
        launch, end, split = forward[i]
        if seq < 1 or new != tokens or new <= 0:
            raise ValueError(f"unmatched PP0 row {i}")
        if host + hbm != cached:
            raise ValueError("inconsistent cache counters")
        rows = -(-new // block) * block
        if mapping.setdefault(split, rows) != rows:
            raise ValueError(f"multiple buckets for program {split} at {i}")
        # Validate the shape even for a late summary. Exclude it from the
        # cost breakdown instead of inferring timing through a long stall.
        if abs(launch - t) > 5:
            slow += 1
            continue
        total = 0
        for rank, dev in enumerate(g["ORDER"]):
            issued, done, _ = g["al"][dev][i]
            service = max(0, done - max(issued, g["prev"][dev][i], end if rank else 0))
            end = done
            total += service
            if not rank:
                p0 = service
        result.append((rows, seq, new, cached, queue, p0, total))
    if not result or len(set(mapping.values())) != len(mapping):
        raise ValueError("expected one program per bucket")
    if slow:
        print(f"excluded {slow}/{len(g['R'])} late batch summaries", file=sys.stderr)
    return result


def summarize(data, block, cut):
    tags = {}
    for rows, seq, new, cached, queue, p0, total in data:
        kinds = [
            "all",
            f"rows_{rows}",
            "short" if rows < cut else "large",
            "single" if seq == 1 else "packed",
        ]
        if seq == 1:
            kinds.append("partial" if new < rows else "full")
        if seq == 1 and new < rows and new % block <= block // 2 and new % block:
            kinds.append("partial_half")
        if seq == 1 and cached >= 131072:
            kinds.append("prefix_ge128k")
        if queue >= 5:
            kinds.append("backlog")
            kinds.append("backlog_short" if rows < cut else "backlog_large")
        for tag in kinds:
            d = tags.setdefault(tag, Counter())
            d.update(steps=1, tokens=new, padding=rows - new, p0_s=p0, stages_s=total)
    for tag in sorted(tags):
        d = tags[tag]
        out = dict(group=tag)
        for key in ("steps", "tokens", "padding", "p0_s", "stages_s"):
            out[key] = round(d[key], 5)
            out[key + "_pct"] = (
                round(100 * d[key] / tags["all"][key], 4) if tags["all"][key] else None
            )
        out["p0_ms_per_step"] = round(1000 * d["p0_s"] / d["steps"], 4)
        yield out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--block", type=int, default=1024)
    ap.add_argument("--cut", type=int, default=4096)
    args = ap.parse_args()
    if args.block <= 0 or args.cut <= 0 or args.cut % args.block:
        raise ValueError("cut must be a positive multiple of the block size")
    g = stages(args.name)
    g, info = load_details(g, Path("stall", args.name + ".prefill.gz"))
    data = align(g, info, args.block)
    rows = list(summarize(data, args.block, args.cut))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
