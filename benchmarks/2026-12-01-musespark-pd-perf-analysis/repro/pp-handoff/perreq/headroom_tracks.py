"""Extract TC0 for the precise client boundaries in decode_headroom.py.

Run from the same working directory as peak_chip_time.py. Symlinks are OK.
Files start with exact- and are opened exclusively. The log resolution is
one second. Compare aggregate bucket counts with all-rank measurements.
"""

import os, sys, subprocess
from pathlib import Path
from chip_time29 import window
from decode_headroom import SPECS

p = Path(__file__).resolve().parent


def work(n):
    assert n in SPECS
    agg = n == "peer"
    start, end = window(n)
    f = (
        Path("peer28-perfetto.json.gz")
        if agg
        else Path(os.environ["BASE"], "stall", n + ".trace.json.gz")
    )
    prefix = "exact-" + ("ref29" if agg else n)
    assert f.is_file() and not list(Path(".").glob(prefix + ".*.events.gz"))
    subprocess.run(
        [sys.executable, p / "first_track.py", f, str(start), str(end), prefix],
        check=True,
    )
    for role in ["unified"] if agg else ["decode", "decode2"]:
        log = (
            Path("peer28-agentx.log.gz")
            if agg
            else Path(os.environ["BASE"], "stall", n + "." + role + ".gz")
        )
        base = prefix + "." + role
        subprocess.run(
            [
                sys.executable,
                p / "load_programs.py",
                role,
                base + ".events.gz",
                log,
                base + ".avg29",
            ],
            check=True,
        )


if __name__ == "__main__":
    for n in sys.argv[1:] or SPECS:
        work(n)
