"""Compare actual West8 PP0 singleton scheduler rows with the kernel test shapes."""

import argparse
from pathlib import Path

from pp8_rehome_replay import names, output
from pp8_shape_mix import collect, timed


def sample(name):
    calls, _ = collect(name, *timed(name))
    long_solo = [r for r in calls if r[1] == 1 and r[2] >= 131072]
    if not long_solo:
        raise ValueError("no matching samples")

    def count(rows):
        return {
            "batches": len(rows),
            "new_tokens": sum(r[0] for r in rows),
            "q_le_512": sum(r[0] <= 512 for r in rows),
            "q_513_1023": sum(512 < r[0] < 1024 for r in rows),
            "q_1024": sum(r[0] == 1024 for r in rows),
            "q_4096": sum(r[0] == 4096 for r in rows),
            "q_8192": sum(r[0] == 8192 for r in rows),
            "q_300": sum(r[0] == 300 for r in rows),
            "tested_token_pair": sum(
                (r[2], r[0])
                in {
                    (131072, 300),
                    (131072, 1024),
                    (131072, 4096),
                    (131072, 8192),
                    (524288, 1024),
                }
                for r in rows
            ),
        }

    for tag, b in [
        ("all", calls),
        ("long_solo", long_solo),
        ("long_solo_q5", [r for r in long_solo if r[5] >= 5]),
        ("long_solo_512k", [r for r in long_solo if r[2] >= 524288]),
    ]:
        yield dict(name=name, group=tag, **count(b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    output([row for n in names[:3] for row in sample(n)], args.dest)
