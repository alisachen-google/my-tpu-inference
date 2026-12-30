import json
from collections import defaultdict
from pathlib import Path

from target_mix import extract

from turn_eviction import routes


def states(profile, folder):
    mapping = routes(profile, folder / "router.log")
    turns, missing = extract(profile)
    assert not missing
    groups = defaultdict(list)
    for q in sorted(turns.values(), key=lambda t: t.start + t.ttft):
        if mapping.get(q.start):
            groups[mapping[q.start]["decision"]].append(q)
    batches = defaultdict(list)
    for worker in groups.values():
        live = []
        for q in worker:
            when = q.start + q.ttft
            live = [t for t in live if t.end > when]
            if len(live) < 6:
                batches[len(live) + 1].append([t.prompt for t in live] + [q.prompt])
            live.append(q)
    return batches


def screen(rows):
    print("offered rows, count, median thousand tokens, over each threshold")
    for k, candidates in sorted(rows.items()):
        if k < 2:
            continue
        sums = sorted(sum(v) for v in candidates)
        limits = {
            2: [393216, 524288, 655360],
            3: [589824, 655360, 786432],
            4: [1179648, 1310720, 1441792],
            5: [917504, 1048576, 1179648],
            6: [786432, 917504, 1048576],
        }[k]
        print(
            k,
            len(sums),
            round(sums[len(sums) // 2] / 1000),
            *[f"{z}={sum(s > z for s in sums)}" for z in limits],
        )


if __name__ == "__main__":
    from argparse import ArgumentParser

    p = ArgumentParser(
        description="Measure prompt lengths at the client first token using actual decoder routes."
    )
    p.add_argument("events", type=Path)
    p.add_argument("names", nargs="+")
    p.add_argument("--local-lengths", type=Path)
    args = p.parse_args()
    result = {}
    for n in args.names:
        batch = states(Path("perreq", n + ".jsonl"), args.events / n)
        print(n)
        screen(batch)
        result[n] = batch
    if args.local_lengths:
        with args.local_lengths.open("x") as f:
            json.dump(result, f)
