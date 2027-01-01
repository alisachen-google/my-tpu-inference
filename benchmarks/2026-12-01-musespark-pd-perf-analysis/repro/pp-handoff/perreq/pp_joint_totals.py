"""Summarize the joint-prefix experiment, verifying every private row array.

The old and new names denote source trees c258d02625 and 4f298c2b36
with the same joint coverage patch. All emitted counts are per PP stage.
"""

from pathlib import Path
import csv
import sys
import itertools
import numpy as np

SCREEN = [
    "ready",
    "readyjoint",
    "readywindow",
    "readyreuse",
    "readyjointwindow",
    "readyjointreuse",
    "readywindowreuse",
    "readyjointwindowreuse",
    "readyeval",
    "readyfilter",
    "readyexact",
    "readyjointsplit",
    "readyjointpin",
    "late",
    "latejoint",
    "readysettled",
    "readyjointsettled",
]
SPLITS = (16, 32, 48, 64)
METRICS = (
    "requests prompt hit device full_read window_read full_written window_written waits "
    "declined no_room seen covered held ok dropped pulled remote_win adopted_backup_tokens "
    "joint joint_pages joint_ok joint_ok_pages tip lost lost_pages repaired stale holds "
    "extra_lookup subwindow"
).split()


def collect(path, label, den):
    store = {}
    for z in csv.DictReader(path.open()):
        tag = z["variant"]
        ratio = int(z["ratio"])
        key = tag, ratio
        assert key not in store and (ratio == den or tag in ("ready", "readyjoint"))
        assert (
            z["source_kind"],
            z["share"],
            z["mode"],
            z["stride"],
            z["phase"],
            z["extra_end"],
        ) == ("scaled", "30", "native", "131072", "0", "0")
        suf = ",".join(z[k] for k in ("variant", "ratio", "share", "mode", "phase"))
        v = np.load(path.with_name(path.stem + "-" + suf + ".npy"), allow_pickle=False)
        assert v.shape == (int(z["requests"]), 12)
        n, device, hit, rd, valid, real_d, real_h, kind, offer, lead, moved, depth = v.T
        assert (
            np.all(v >= 0)
            and np.all(device <= hit)
            and np.all(hit <= depth)
            and np.all(depth <= n)
        )
        for k, a in [
            ("pulled", moved),
            ("prompt", n),
            ("device", device),
            ("hit", hit),
            ("full_read", rd),
        ]:
            assert a.sum() == int(z[k])
        assert np.all(moved <= offer) and np.all((offer > 0) == (kind > 0))
        assert np.all(real_d + real_h <= n)
        assert int(z["seen"]) == np.sum(kind == 1 if "settled" in tag else kind != 0)
        assert sum(
            int(z[k]) for k in ("held", "covered", "dropped", "ok", "stale", "no_room")
        ) == int(z["seen"])
        row = dict(name=z["name"], source=label, den=ratio, arm=tag)
        row.update({k: int(z[k]) for k in METRICS})
        row.update(
            miss=int((n - hit).sum()),
            strict=int(valid.sum()),
            visible=int((kind > 0).sum()),
            transported=int((kind == 1).sum()),
        )
        store[key] = (row, v)
    assert set(store) == (
        {(t, den) for t in SCREEN}
        | set(itertools.product(["ready", "readyjoint"], SPLITS))
    )
    ref = store["ready", den][1]
    for (tag, ratio), (row, v) in store.items():
        assert np.array_equal(ref[:, [0, 4, 5, 6, 7, 8]], v[:, [0, 4, 5, 6, 7, 8]])
        before = store["ready", ratio][1]
        diff = v - before
        for col, ix in [("remote", 10), ("read", 3), ("device", 1), ("hit", 2)]:
            a = diff[:, ix]
            row[col + "_more_n"] = int((a > 0).sum())
            row[col + "_less_n"] = int((a < 0).sum())
            row[col + "_more"] = int(a[a > 0].sum())
            row[col + "_less"] = int(-a[a < 0].sum())
        both = (v[:, 10] == 0) & (before[:, 10] == 0)
        fewer = diff[:, 10] < 0
        row["read_delta_neither"] = int(diff[both, 3].sum())
        row["read_delta_less_remote"] = int(diff[fewer, 3].sum())
        yield row


def main():
    writer = None
    for label, base in [("old", 16), ("new", 48)]:
        for load in (62, 70, 76, 84):
            for row in collect(
                Path(sys.argv[1]) / (label + str(load) + ".csv"), label, base
            ):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    main()
