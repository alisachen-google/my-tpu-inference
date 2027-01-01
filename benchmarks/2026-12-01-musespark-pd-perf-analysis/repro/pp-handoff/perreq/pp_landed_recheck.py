"""Distinguish a successful transport vote, insertion marker and usable hit."""

from collections import Counter
from pathlib import Path
import sys, csv
from pp_recall_overlap import raw
from collections import defaultdict
import json


def events(path):
    out = defaultdict(lambda: defaultdict(list))
    for s in path.open():
        r, k, t, _, e = json.loads(s)
        if k == "recall_decision" and e["decision"] != "pull":
            continue
        out[r][k].append(t)
    return out


def one(compact, clocks, n):
    c = Counter()
    t = events(clocks / (n + ".cri"))
    for r, v in raw(compact / (n + ".compact")).items():
        if len(v["recall_done"]) != 1 or v["recall_done"][0].get("pulled") != "1":
            continue
        c["done"] += 1
        if any(
            len(v[k]) != 1
            for k in (
                "recall_eval",
                "recall_offer",
                "recall_landed",
                "bootstrap",
                "admit",
                "recall_decision",
            )
        ):
            continue
        stamp = t.get(r, {})
        ks = ["recall_decision", "recall_done", "bootstrap", "admit"]
        if any(len(stamp.get(k, ())) != 1 for k in ks):
            continue
        if any(stamp[a][0] > stamp[b][0] for a, b in zip(ks, ks[1:])):
            continue
        ev = v["recall_eval"][0]
        boot = v["bootstrap"][0]
        ad = v["admit"][0]
        if (
            ad["sid"] != boot["sid"]
            or ad["sid"] != ev["sid"]
            or ad["prompt"] != boot["prompt"]
        ):
            continue
        d = int(ev["device"])
        h = int(ev["host"])
        amount = int(ev["offered"])
        if amount != int(v["recall_done"][0]["pages"]) * 256:
            continue
        arrived = int(boot["recalled"])
        used = int(ad["device"]) + int(ad["host"])
        resumed = int(boot["device"]) + int(boot["host"])
        assert arrived in (0, 1)
        c.update(
            check=1,
            offered=amount,
            recorded=arrived,
            recorded_tokens=amount * arrived,
            below=int(used < amount),
            below_gap=max(0, amount - used),
            boot_below=int(resumed < amount),
            usable=int(used >= amount),
            without_local=int(d + h == 0),
        )
        if not arrived:
            c.update(
                unmarked=1,
                unmarked_tokens=amount,
                unmarked_gain=max(0, used - d - h),
                unmarked_gap=max(0, amount - used),
                unmarked_unused=min(amount, max(0, amount - used)),
                unmarked_zero=int(used == 0),
                unmarked_full=int(used >= amount),
                unmarked_ms=round(float(v["recall_landed"][0]["took"]) * 1000),
                unmarked_prior=d + h,
            )
        elif used < amount:
            c.update(marked_gap=amount - used, marked_below=1)
    return dict(
        name=n,
        **{
            k: c[k]
            for k in "done check offered recorded recorded_tokens usable without_local boot_below below below_gap unmarked unmarked_tokens unmarked_gain unmarked_gap unmarked_zero unmarked_full unmarked_ms unmarked_prior marked_gap marked_below".split()
        },
    )


if __name__ == "__main__":
    w = None
    for n in sys.argv[3:]:
        q = one(*map(Path, sys.argv[1:3]), n)
        if w is None:
            w = csv.DictWriter(sys.stdout, list(q), lineterminator="\n")
            w.writeheader()
        w.writerow(q)
