"""Check held readers and cancellation while replaying PP layout variants."""

import argparse
from collections import Counter
import json
import os

import leaf_replay
from store_integrity import verify
from storesize import load_store


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("run")
    cli.add_argument("grid", nargs="*", default=["60:12", "64:12"])
    args = cli.parse_args()
    if not __debug__:
        raise RuntimeError("Use Python assertions")
    os.environ["HOST_SIZE"] = "1"
    run = leaf_replay.load(args.run)
    store = load_store(os.environ["TREE"])
    for cell in args.grid:
        gb, ratio = map(int, cell.split(":"))
        for delay in (0, 8):
            total = Counter()
            for calls in run.calls:
                total.update(verify(run, calls, store, gb, ratio, delay))
            assert min(total[k] for k in ["matched", "checked_swa", "evicted"]) > 0
            assert bool(total["aborted"]) == bool(delay)
            print(
                json.dumps(dict(gb=gb, ratio=ratio, delay=delay, **total)), flush=True
            )


if __name__ == "__main__":
    main()
