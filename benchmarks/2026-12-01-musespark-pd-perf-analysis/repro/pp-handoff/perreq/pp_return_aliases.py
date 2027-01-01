"""Describe temporal overlap of recalls and same-head admissions.
A same-head prior checkpoint is a candidate only. It never authorizes KV reuse.
"""

import csv, sys
from pathlib import Path
from collections import defaultdict, Counter
from pp_landed_recheck import events
from pp_recall_overlap import raw


def observations(compact, clocks, n):
    ts = events(clocks / (n + ".cri"))
    info = raw(compact / (n + ".compact"))
    by = defaultdict(list)
    for r, v in info.items():
        d = ts.get(r, {})
        if len(d.get("admit", [])) != 1 or len(v["admit"]) != 1:
            continue
        a = v["admit"][0]
        by[a["sid"]].append(
            (d["admit"][0], r, int(a["prompt"]), int(a["device"]), int(a["host"]))
        )
    for r, v in info.items():
        if len(v["recall_done"]) != 1 or v["recall_done"][0]["pulled"] != "1":
            continue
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
        d = ts.get(r, {})
        ks = ["store_offer", "recall_decision", "recall_done", "bootstrap", "admit"]
        if any(len(d.get(k, [])) != 1 for k in ks):
            continue
        offer, start, end, boot, admit = (d[k][0] for k in ks)
        if not offer <= start <= end <= boot <= admit:
            continue
        ev = v["recall_eval"][0]
        a = v["admit"][0]
        b = v["bootstrap"][0]
        if a["sid"] != b["sid"] or a["sid"] != ev["sid"] or a["prompt"] != b["prompt"]:
            continue
        amount = int(ev["offered"])
        assert amount == int(v["recall_done"][0]["pages"]) * 256
        prior = int(ev["device"]) + int(ev["host"])
        used = int(a["device"]) + int(a["host"])
        early = int(b["device"]) + int(b["host"])
        group = "registered" if b["recalled"] == "1" else "missing"
        atdev = int(a["device"])
        same = [
            t
            for t, k, leng, device, host in by[a["sid"]]
            if k != r and t < admit and leng >= amount
        ]
        intervals = [
            (-float("inf"), offer - 5),
            (offer - 5, offer),
            (offer, start),
            (start, end),
            (end, boot),
            (boot, admit),
        ]
        q = dict(
            n=1,
            pages=amount // 256,
            pre=prior // 256,
            request=int(a["prompt"]) // 256,
            done_ms=round(1000 * (end - start)),
            flight=round(1000 * float(v["recall_landed"][0]["took"])),
            reserve_ms=round(1000 * (start - offer)),
            prior_zero=int(prior == 0),
            boot=int(early >= amount),
            bootlong=int(early > amount),
            bootdev=int(int(b["device"]) >= amount),
            used=int(used >= amount),
            more=int(used > amount),
            device=int(atdev >= amount),
            later=int(early < amount and used >= amount),
        )
        for i, (left, right) in enumerate(intervals):
            q[f"prior_{i}"] = int(any(left <= t < right for t in same))
        for label, lo, hi in [
            ("before", offer, start),
            ("during", start, end),
            ("live", offer, admit),
            ("recent", offer - 5, admit),
        ]:
            ok = any(lo <= t < hi for t in same)
            q[label] = int(ok)
            q[label + "_pages"] = int(ok) * amount // 256
        hh = int(a["host"])
        hd = int(b["host"])
        shortfall = max(0, amount - early)
        same_hit = hh == hd and used > early
        q.update(
            host_unchanged=int(hh == hd),
            same_gain=int(same_hit),
            same_device=int(atdev == int(b["device"])),
            same_full=int(hh == hd and used == early),
            same_long=int(same_hit and used > amount),
            host_higher=int(hh > hd),
            host_lower=int(hh < hd),
            below_same=int(shortfall > 0 and same_hit),
            below_same_pages=(amount // 256) * int(shortfall > 0 and same_hit),
            below_same_large=int(shortfall > 0 and same_hit and amount >= 65536),
            below_no_live=int(shortfall > 0 and same_hit and not q["live"]),
            below_no_recent=int(shortfall > 0 and same_hit and not q["recent"]),
            wait_after=round(1000 * (admit - boot)),
            zero_early=int(early == 0),
            zero_early_same=int(early == 0 and same_hit),
            extra_device=(atdev - int(b["device"])) // 256,
        )
        yield group, q


def main():
    w = None
    for n in sys.argv[3:]:
        c = defaultdict(Counter)
        for label, r in observations(*map(Path, sys.argv[1:3]), n):
            c[label].update(r)
        for k, z in c.items():
            q = dict(name=n, kind=k, **z)
            if w is None:
                w = csv.DictWriter(sys.stdout, list(q), lineterminator="\n")
                w.writeheader()
            w.writerow(q)


if __name__ == "__main__":
    main()
