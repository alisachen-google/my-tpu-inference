"""TP0 running and ready queue observations inside measured static phases."""
from collections import Counter
import json
from pathlib import Path
import sys

from metadata_cap import role_data


def analyze(windows):
    path = Path(windows)
    job = path.name.removesuffix(".windows.json")
    rows = role_data(Path("stall", job + ".decode.gz"))
    for phase, (start, end) in json.loads(path.read_text()).items():
        # Include complete seconds only. Samples are emitted per step interval,
        # so counts describe observations and are not estimates of wall time.
        observed = [
            (int(running), int(ready))
            for t, group in rows.items()
            if 0 <= (t - start) % 86400 <= end - start - 1
            for running, _, _, _, ready in group
        ]
        assert observed, (job, phase)
        levels = Counter(running for running, ready in observed if ready > 0)
        print(job, phase, "samples", len(observed), "peak", max(observed)[0],
              "ready>0 by running", dict(sorted(levels.items())))


if __name__ == "__main__":
    for windows in sys.argv[1:]:
        analyze(windows)
