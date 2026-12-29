"""Extract the first TPU execution track per worker for the PP80 and AGG replay.

Role mapping follows the West8 two-decoder JobSet and the reference AGG
program names. Call with trace, start and end in epoch seconds, and an
unused output prefix. Input traces must include device events."""

import gzip
import sys
from pathlib import Path

import orjson


def main():
    path, start, end, dest = sys.argv[1:]
    raw = orjson.loads(gzip.decompress(Path(path).read_bytes()))
    if isinstance(raw, dict):
        raw = raw["traceEvents"]
    tracks = {
        (e["pid"], e["tid"]): []
        for e in raw
        if e.get("name") == "thread_name" and e["args"]["name"].endswith(":0x0x0_TC0")
    }
    lo, hi = float(start) * 1e6, float(end) * 1e6
    for e in raw:
        if e.get("ph") != "X" or not lo <= e["ts"] <= hi:
            continue
        seq = tracks.get((e["pid"], e["tid"]))
        if seq is not None:
            seq.append((e["ts"], e["name"], e["dur"]))
    del raw
    for i, ((p, t), events) in enumerate(sorted(tracks.items())):
        events.sort()
        if any(e[1].startswith("dflash_draft_worker_") for e in events):
            role = "decode" if "-0-1-" in p else "decode2"
        elif any(e[1].startswith("ops_L1933_") for e in events):
            role = "unified"
        else:
            role = "prefill"
        q = Path(str(dest) + "." + role + ".events.gz")
        print(i, role, len(events), flush=True)
        with gzip.open(q, "xb", compresslevel=1) as f:
            f.write(orjson.dumps(events))


if __name__ == "__main__":
    main()
