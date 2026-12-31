"""Resolve an offline request's decode worker by key and clock bounds.

A completed profile can omit unfinished requests at the drain. A count-only
join drops every turn sharing a key with an extra router entry. Here the
millisecond UTC timestamp in a router line must intersect the interval from
client start to first token. The same record must not fit another request.
Never extrapolate based on the nearest timestamp, or change the raw files.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from math import isfinite


def assignment(windows, records):
    """Return only mutually unique matches. All bounds are integer ns."""
    hits = defaultdict(list)
    used = Counter()
    starts = Counter(start / 1e9 for key, start, _ in windows)
    for idx, (key, start, stop) in enumerate(windows):
        if stop < start:
            raise ValueError("invalid request interval")
        for j, (at, record) in enumerate(records.get(key, ())):
            if at <= stop and at + 1_000_000 > start:
                hits[idx].append((j, record))
                used[key, j] += 1
    out = {}
    for idx, (key, start, _) in enumerate(windows):
        t = start / 1e9
        if len(hits[idx]) == 1 and starts[t] == 1:
            j, entry = hits[idx][0]
            if used[key, j] == 1:
                out[t] = entry
    return out


def bounded_routes(profile, log, *, include_time=False):
    """Optionally include the UTC millisecond routing log time as decision_ns."""
    windows = []
    with profile.open() as lines:
        for line in lines:
            item = json.loads(line)
            meta = item["metadata"]
            start, end = meta["request_start_ns"], meta["request_end_ns"]
            ft = ((item.get("metrics") or {}).get("time_to_first_token") or {}).get(
                "value"
            )
            if ft is not None and isfinite(ft) and ft > 0:
                end = min(end, start + round(ft * 1e6))
            windows.append((meta["x_correlation_id"], start, end))
    records = defaultdict(list)
    decoder = json.JSONDecoder()
    with log.open(errors="replace") as lines:
        for line in lines:
            if '"pool":"decode"' not in line or '{"room"' not in line:
                continue
            entry = decoder.raw_decode(line[line.index('{"room"') :])[0]
            clock = datetime.strptime(line[1:24], "%Y-%m-%d %H:%M:%S,%f")
            stamp = clock.replace(tzinfo=timezone.utc)
            ns = int(stamp.timestamp()) * 1_000_000_000 + stamp.microsecond * 1000
            if include_time:
                if "decision_ns" in entry:
                    raise ValueError("unexpected source clock field")
                entry["decision_ns"] = ns
            records[entry["key"]].append((ns, entry))
    return assignment(windows, records)
