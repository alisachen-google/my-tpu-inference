"""Join exact PP0 work and launch classifications across non-overlapping full minutes."""

import csv
import sys
import numpy as np
from pathlib import Path
from pp_ratio_budget import seconds


def split(run, x, factor):
    start, stop = map(
        seconds, Path("stall", run + ".collect.txt").read_text().split()[2:5:2]
    )
    bins = (stop - start) // 60
    pos = ((x[:, 0] - start) // 60).astype(int)
    assert len(x) > 0 and (pos >= 0).all() and pos.max() <= bins
    ok = pos < bins
    occupied = np.bincount(pos, weights=x[:, 10] / 1000, minlength=bins)
    high = occupied[pos] * factor > 60
    for name, k in [("high", ok & high), ("other", ok & ~high)]:
        time = x[k, 10] / 1000
        new = x[k, 2]
        queue = x[k, 5]
        prefix = x[k, 3]
        host = x[k, 4]
        rows = x[k, 1]
        dur = 60 * len(np.unique(pos[k]))
        assert dur > 0

        def share(index):
            return time[index].sum() / time.sum()

        yield dict(
            run=run,
            group=name,
            minutes=dur // 60,
            busy=time.sum() / dur,
            rows=rows.sum() / dur,
            steps=len(time) / dur,
            in_tokens=(new + prefix).sum() / dur,
            new_s=new.sum() / dur,
            host_s=host.sum() / dur,
            new_frac=new.sum() / (new + prefix).sum(),
            query_size=new.mean(),
            small=share(new <= 1024),
            large=share(new > 7168),
            queued=share(queue >= 5),
            over_target=share(time > 0.3),
            multi=share(rows >= 2),
            us_new=time.sum() * 1e6 / new.sum(),
            slack=((x[k, 9] - new).sum() / x[k, 9].sum()),
        )


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    cases = []
    for path in sys.argv[2:]:
        with open(path) as f:
            for r in csv.DictReader(f):
                if r["proposed_d"] != "3":
                    continue
                x = np.loadtxt(
                    directory / (r["run"] + ".steps"),
                    usecols=(*range(10), *range(12, 20)),
                )
                assert np.all(x[:, 9] == np.ceil(x[:, 2] / 1024) * 1024)
                cases.extend(split(r["run"], x, float(r["total_required"])))
    out = csv.DictWriter(sys.stdout, fieldnames=cases[0], lineterminator="\n")
    out.writeheader()
    out.writerows(
        {
            k: (round(float(v), 6) if isinstance(v, (float, np.floating)) else v)
            for k, v in r.items()
        }
        for r in cases
    )
