"""Replay #190 eligibility on resolved PP8 rows. Outputs counts, not time gains."""
import argparse
import csv
from pathlib import Path

import numpy as np
from pp_edge_census import work


def exposure(path):
    with np.load(path, allow_pickle=False) as src:
        rows = src["rows"].astype(np.int64)
        x = src["x"]
    step, prefix, width = rows.T
    count = np.bincount(step, minlength=len(x))
    ok = count > 0
    np.testing.assert_array_equal(count[ok], x[ok, 1])
    np.testing.assert_array_equal(np.bincount(step, weights=width, minlength=len(x))[ok], x[ok, 2])
    def mask(kind, take):
        ix, _, _, base, savings = work(rows, kind)
        selected = np.zeros(len(x), bool)
        saved = 0
        for _, hit, delta in savings[:take]:
            selected[step[ix[hit]]] = True
            saved += int(hit.sum()) * delta
        return selected, round(100 * saved / int(base.sum()), 6)
    swa, sless = mask("swa", 4)
    glob, gless = mask("global", 2)
    odd = np.zeros(len(x), bool)
    odd[step[(prefix % 512 == 256) & (width >= 512)]] = True
    np.testing.assert_array_equal(swa, odd)
    row4 = (count[step] == 1) & (width == 4096)
    exact = row4 & (prefix == 65792)
    residue = row4 & (prefix % 1024 == 256)
    affected = swa | glob
    return dict(name=path.name.removesuffix(".rows.npz"), resolved=int(ok.sum()),
                excluded=int((~ok).sum()), swa=int(swa.sum()), global_attn=int(glob.sum()),
                both=int((swa & glob).sum()), either=int(affected.sum()),
                swa_only=int((swa & ~glob).sum()), global_only=int((glob & ~swa).sum()),
                swa_pct_less=sless, global_pct_less=gless, single_4096=int(row4.sum()),
                single_4096_mod256=int(residue.sum()), single_4096_exact=int(exact.sum()),
                pp0_ms=round(float(x[ok, 10].sum()), 3),
                either_ms=round(float(x[affected, 10].sum()), 3),
                same_residue_ms=round(float(x[step[residue], 10].sum()), 3),
                exact_ms=round(float(x[step[exact], 10].sum()), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("tables", nargs="+", type=Path)
    opt = parser.parse_args()
    rows = [exposure(p) for p in sorted(opt.tables)]
    with opt.out.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
