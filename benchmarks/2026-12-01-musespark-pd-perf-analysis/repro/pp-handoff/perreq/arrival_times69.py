"""Recover sub-second stdout times for the first P checkpoint and row release.

Private CRI shards and request keys are used only to align records. No raw
token, room or request IDs should be printed or committed.
"""

from pathlib import Path
import gzip
import json
import re
import argparse
from datetime import datetime, timezone
import numpy as np
from turn_eviction import routes
from phase_tail30 import route_index
import orjson

ADMIT = re.compile(rb"ev=admit room=(\d+) sid=\S+ prompt=(\d+) device=(\d+) host=(\d+)")
RELEASE = re.compile(
    rb"PP prefill row released rid=(\S+) ok: launch->result ([.\d]+) ms, result->release ([.\d]+) ms, hold ([.\d]+) ms"
)
DIA = re.compile(rb"Recompute diag: rid=(\S+) isl=(\d+) .*?prefix=(\d+) uncached=(\d+)")
BATCH = re.compile(rb"Prefill batch, #new-seq: (\d+), #new-token: (\d+)")
PREFIX = re.compile(
    rb"^(\d{4}-\d\d-\d\d)T(\d\d):(\d\d):(\d\d\.\d+)(Z|[+-]\d\d:\d\d) (stdout|stderr) F "
)


def read_pp(path):
    paths = sorted(path.rglob("sglang-server.0.*.gz"))
    paths = [p for p in paths if p.parent.parent.name.endswith("-prefill-0")]
    if not paths or len({p.parent for p in paths}) != 1:
        raise ValueError("expected one prefill")
    days = set()
    rows = {}
    rel = {}
    diag = {}
    batches = []
    for p in paths:
        with gzip.open(p, "rb") as f:
            for line in f:
                if b" PP0 " not in line[:110]:
                    continue
                m = PREFIX.match(line)
                if not m:
                    continue
                stamp = datetime.fromisoformat(
                    line.split(b" ", 1)[0].decode().replace("Z", "+00:00")
                ).astimezone(timezone.utc)
                days.add(stamp.date())
                s = (
                    stamp.hour * 3600
                    + stamp.minute * 60
                    + stamp.second
                    + stamp.microsecond * 1e-6
                )
                if a := ADMIT.search(line):
                    key = a[1].decode()
                    if key in rows:
                        raise ValueError("duplicate room")
                    rows[key] = (s, *map(int, a.groups()[1:]))
                elif a := RELEASE.search(line):
                    if a[1] in rel:
                        raise ValueError("reused request")
                    op, tail, hold = np.array(a.groups()[1:], float) * 0.001
                    if abs(op + tail - hold) > 0.0002:
                        raise ValueError("bad hold")
                    rel[a[1]] = (s, s - hold, s - tail, op, tail)
                elif a := DIA.search(line):
                    diag.setdefault(a[1], (s, *map(int, a.groups()[1:])))
                elif a := BATCH.search(line):
                    batches.append((s, *map(int, a.groups())))
    if len(days) != 1:
        raise ValueError("expected one day of logs")
    return rows, rel, diag, batches


def raw_holds(path, role):
    files = [
        p
        for p in sorted(path.rglob("sglang-server.0.*.gz"))
        if p.parent.parent.name.endswith("-decode-" + str(role))
    ]
    if not files or len({p.parent for p in files}) != 1:
        raise ValueError("missing CRI shards")
    pattern = re.compile(
        rb"\[20\d\d-\d\d-\d\d (\d\d):(\d\d):(\d\d) TP0 [^\]]+\] Raiden pipeline room (\d+): this decode holds (\d+) tokens, receives (\d+) pages"
    )
    table = {}
    for p in files:
        with gzip.open(p, "rb") as f:
            while data := f.read(2**20):
                data += f.readline()
                if b"this decode holds" not in data:
                    continue
                for match in pattern.finditer(data):
                    h, m, s, room, n, size = map(int, match.groups())
                    if str(room) in table or n % 256 or n <= 0:
                        raise ValueError("invalid prefix log")
                    table[str(room)] = (h * 3600 + m * 60 + s, n, size)
    if not table:
        raise ValueError("empty holds")
    return table


def assemble(name, events, root, cache):
    admit, release, diag, batches = read_pp(root / name)
    client = Path("perreq", name + ".jsonl")
    folder = events / name
    mapped = routes(client, folder / "router.log")
    decisions = route_index(folder)
    if len(decisions) != 2:
        raise ValueError("require 1P2D")
    holds = []
    for role in ("decode", "decode2"):
        saved = cache / f"{name}.{role}.holds53.json"
        if saved.exists():
            data = json.loads(saved.read_bytes())
            holds.append(data[0])
        else:
            holds.append(raw_holds(root / name, len(holds)))
    rows = []
    missed = 0
    with client.open("rb") as f:
        for line in f:
            row = orjson.loads(line)
            meta = row["metadata"]
            if meta["benchmark_phase"] != "profiling" or meta.get("was_cancelled"):
                continue
            s = meta["request_start_ns"] / 1e9
            route = mapped.get(s)
            if not route or str(route["room"]) not in admit:
                missed += 1
                continue
            role = decisions[route["decision"]]
            room = str(route["room"])
            if room in holds[1 - role]:
                raise ValueError("worker mismatch")
            start = s % 86400
            end = meta["request_end_ns"] / 1e9 % 86400
            m = row["metrics"]

            def val(k, m=m):
                return m.get(k, {}).get("value", 0)

            when, n, d, h = admit[room]
            size = val("usage_prompt_tokens") or val("input_sequence_length")
            ftt = start + val("time_to_first_token") / 1000
            if n != size or d + h > n or not start < end:
                raise ValueError("prompt or clock mismatch")
            t, held, pages = holds[role].get(room, (0, 0, -(-n // 256)))
            if (held // 256) + pages != -(-n // 256):
                raise ValueError("page count")
            rows.append(
                (
                    start,
                    ftt,
                    end,
                    role,
                    when,
                    n,
                    d,
                    h,
                    n - d - h,
                    held,
                    pages,
                    t,
                    val("output_sequence_length"),
                    val("output_token_throughput_per_user"),
                )
            )
    releases = sorted(release.values())
    matched = np.array([(*diag[k], *release[k]) for k in diag if k in release])
    print(
        "records, missing, admits, releases, diagnostics, linked",
        len(rows),
        missed,
        len(admit),
        len(release),
        len(diag),
        len(matched),
        flush=True,
    )
    return dict(
        rows=np.array(sorted(rows)),
        releases=np.array(releases),
        diagnostic=matched,
        batches=np.array(batches),
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    for k in ("events", "root", "cache", "out"):
        cli.add_argument("--" + k, required=True, type=Path)
    args = cli.parse_args()
    a = assemble(args.name, args.events, args.root, args.cache)
    with args.out.open("xb") as dest:
        np.savez_compressed(dest, **a)


if __name__ == "__main__":
    main()
