"""Attribute a matched fresh-token difference to observed affinity decisions.

Use the candidate's router and the two complete client profiles. A move
is an observed worker change, not proof that the previous worker had KV.
Requires spill_replay29.py and the proposed router implementation on the
Python path. Use only for jobs started with the production gate settings.
"""

from collections import defaultdict
from pathlib import Path
import sys
from statistics import fmean
from paired_recency import history, band
from turn_eviction import routes, prior_rows
from spill_replay29 import recheck


def measure(root, name, ref):
    path = root / (name + ".r28")
    logs = root / "ex29-final-events" / name
    choices = routes(path, logs / "router.log")
    reqs = prior_rows(path)
    turns, pred = history(path)
    other, peer = history(root / (ref + ".r28"))
    rows = defaultdict(list)

    def action(k, prev):
        past = reqs.get(prev)
        old = choices.get(past.start) if past else None
        cur = choices.get(turns[k].start)
        if not old or not cur:
            return "unknown"
        pin = old["decision"]
        if cur["decision"] == pin:
            return "stay"
        if cur.get("rejection") != "primary:load":
            return "other move"
        loads = dict(cur["sampled_references"])
        if pin not in loads or len(loads) != 2:
            return "unscored move"
        held = recheck(
            turns[k].prompt,
            past.prompt,
            turns[k].start - past.start,
            loads[pin],
            min(v for worker, v in loads.items() if worker != pin),
        )
        return "would stay" if held else "would move"

    for k in turns.keys() & other.keys():
        left, right = turns[k], other[k]
        if left.output != right.output:
            continue
        label = band(pred.get(k), peer.get(k), 120)
        result = action(k, pred[k][0]) if k in pred else "no previous"
        pair = (left, right)
        rows[label, result].append(pair)
        rows["all", "all"].append(pair)
        if k in pred:
            rows["candidate", result].append(pair)
        if label == "both older" and left.rate and right.rate:
            rows["old rated", result].append(pair)

    print(
        name,
        ref,
        "age | route | n | large excess / deficit | new gap | mean new L R | mean TTFT L R | large TTFT L R | sum input L-R",
    )
    for (label, p), pairs in sorted(rows.items()):
        delta = [l.new - r.new for l, r in pairs]
        large = [(l, r) for l, r in pairs if l.new - r.new >= 65536]
        if (
            label in ("both recent", "candidate")
            and not large
            and abs(sum(delta)) < 50000
        ):
            continue
        print(
            label,
            p,
            len(pairs),
            len(large),
            sum(v <= -65536 for v in delta),
            sum(delta),
            *(
                round(fmean(getattr(r, field) for r in side), 2)
                for field in ("new", "ttft")
                for side in zip(*pairs)
            ),
            *(round(fmean(r.ttft for r in side), 2) for side in zip(*large)),
            sum(l.prompt - r.prompt for l, r in pairs),
            sep=" | ",
        )


if __name__ == "__main__":
    measure(Path(sys.argv[1]), *sys.argv[2:4])
