"""Build a private two-D page replay index from a complete PP profile.

Run in the analysis directory with stall/, perreq/, and the trace sources
used by retention53. Keep the generated page index and timestamps local.
Only aggregate counts go to stdout.
"""

import argparse
import json
import os
from pathlib import Path
from unittest.mock import patch

from pp_route_bracket import bounded_routes
from prep98 import prepare
import reload53
from retention53 import tasks
from segment66 import compact


def build(name, folder, events):
    profile = Path("perreq", name + ".jsonl")
    expected = json.loads(Path("stall", name + ".digest.json").read_text())
    if expected["output_error"] or expected["good"] != expected["profiled"]:
        raise ValueError("Incomplete client measurements")
    with patch.object(reload53, "routes", bounded_routes):
        groups, stats = tasks(name, folder, events)
    good = expected["good"]
    if (
        len(groups) != 2
        or sum(map(len, groups)) != good
        or stats["unmapped"]
        or stats["offers"] != good
        or stats["inside"] != good
    ):
        raise ValueError("Require one route and one admission per profiled request")
    source = folder / (name + ".compressed66.json")
    output = folder / (name + ".d98")
    if source.exists() or output.exists():
        raise FileExistsError("Use a fresh private directory")
    with source.open("x") as f:
        json.dump([compact(group) for group in groups], f, separators=(",", ":"))
    rows = prepare(source, profile)
    if [len(g[1]) for g in rows] != list(map(len, groups)):
        raise ValueError("Incomplete page index")
    with output.open("x") as f:
        json.dump(rows, f, separators=(",", ":"))
    print(
        name,
        "workers",
        list(map(len, groups)),
        "profiled",
        good,
        "indexed",
        stats["indexed"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("folder", type=Path)
    parser.add_argument("events", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.folder.mkdir(exist_ok=True, parents=True)
    build(args.name, args.folder, args.events)
