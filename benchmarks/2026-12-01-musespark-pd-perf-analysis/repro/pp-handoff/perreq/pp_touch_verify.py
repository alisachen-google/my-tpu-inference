"""Check recency-only ablations and sum logical KV activity across four independent traces."""

import csv
import sys
from pathlib import Path

NAMES = [76, 84, 70, 62]
TOTALS = "waiting bootstrap extra requests prompt server_hit hit device reads full_read window_read writes full_written window_written ahead sync waits declined reclaims only_window with_window window_only_writes".split()


def load(folder, prefix):
    if folder.is_file():
        with folder.open() as f:
            return [
                {k: v for k, v in row.items() if k != "series" and v != ""}
                for row in csv.DictReader(f)
                if row["series"] == prefix
            ]
    data = []
    for i in NAMES:
        with (folder / f"{prefix}{i}.csv").open() as f:
            data.extend(csv.DictReader(f))
    return data


def get(rows, **match):
    return [r for r in rows if all(str(v) == r[k] for k, v in match.items())]


def stats(rows):
    assert len(rows) == len(NAMES) == len(set(r["name"] for r in rows))
    return {k: sum(int(row.get(k, 0)) for row in rows) for k in TOTALS}


def confirm(left, right):
    assert sorted(r["name"] for r in left) == sorted(r["name"] for r in right)
    for a in left:
        (b,) = get(right, name=a["name"])
        diff = {k: (a[k], b[k]) for k in set(a) & set(b) if a[k] != b[k]}
        assert not diff, (a["name"], diff)


def main():
    src = [Path(p) for p in sys.argv[1:]]
    strict = len(src) == 4 or (len(src) == 1 and src[0].is_file())
    if len(src) == 1:
        src = src * 4
    if strict:
        original = load(src[3], "actual")
        borrowed = load(src[3], "borrow")
        assert len(original) == len(borrowed) == 32 and borrowed == original
    pick = load(src[0], "pick")
    rates = load(src[1], "rate")
    base = load(src[2], "base")
    before = load(src[3], "before")
    actual = load(src[3], "actual")
    final = load(src[3], "final")
    opts = dict(policy="lru", queue="route", phase=0, mode="native", ratio=48)
    plain = get(base, **opts)
    confirm(get(pick, plan="none"), plain)
    confirm(get(rates, cadence=32), plain)
    confirm(get(pick, plan="new"), get(actual, **opts))
    out = None

    def line(arm, rows):
        nonlocal out
        s = stats(rows)
        s["touches"] = s["waiting"] + s["bootstrap"] + s["extra"]
        s["miss"] = s["prompt"] - s["hit"]
        v = rows[0]
        r = dict(arm=arm, ratio=v["ratio"], mode=v["mode"], phase=v["phase"], **s)
        if out is None:
            out = csv.DictWriter(sys.stdout, list(r), lineterminator="\n")
            out.writeheader()
        out.writerow(r)

    for plan in dict.fromkeys(r["plan"] for r in pick):
        line(plan, get(pick, plan=plan))
    for cadence in (32, 4, 8, 16, 64):
        line(f"interval-{cadence}", get(rates, cadence=cadence))
    for ratio in (16, 48):
        for policy, queue in [
            ("fifo", "route"),
            ("lru", "ready"),
            ("lru", "off"),
            ("lru", "offer"),
        ]:
            line(
                f"{policy}-{queue}",
                get(base, policy=policy, queue=queue, ratio=ratio, phase=0),
            )
        for mode in ("native", "latenative"):
            for phase in (0, 16):
                p = dict(
                    policy="lru", queue="route", phase=phase, mode=mode, ratio=ratio
                )
                a, b = get(before, **p), get(actual, **p)
                if len(a) != 4 or len(b) != 4:
                    if not strict:
                        continue
                    raise RuntimeError(p)
                if mode == "native":
                    confirm(a, get(base, **p))
                    if phase == 0:
                        f = get(final, **p)
                        if len(f) == 4 or strict:
                            confirm(f, b)
                for col in (
                    "requests",
                    "prompt",
                    "server_hit",
                    "waiting",
                    "bootstrap",
                    "events",
                    "refreshes",
                ):
                    assert all(t[col] == u[col] for t, u in zip(a, b, strict=True))
                assert all(int(t["extra"]) == 0 for t in a)
                line("parent", a)
                line("arrival", b)
    for ratio in (32, 64):
        rows = get(final, ratio=ratio)
        if len(rows) == 4 or strict:
            line("arrival", rows)


if __name__ == "__main__":
    main()
