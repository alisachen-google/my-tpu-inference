"""Build non-identifying per-arm timing-independent counts from replay files."""

import csv
import sys
from pathlib import Path

import numpy as np


def variant_name(z):
    """Keep the arm names used by the original single-purpose runners."""
    variant = z["variant"]
    extra = int(z.get("extra_end", 0))
    stride = int(z.get("stride", 131072))
    minimum = int(z.get("minimum", 0))
    if variant != "ready" or (not extra and stride == 131072):
        return variant
    if extra:
        assert minimum in (0, 32768) and stride == 131072
        return variant + ("long" if minimum else "") + str(extra)
    return variant + str(stride)


def collect(label, source, matched):
    with source.open() as f:
        for z in csv.DictReader(f):
            q = z["name"]
            suffix = ",".join(
                z[i] for i in ("variant", "ratio", "share", "mode", "phase")
            )
            m = np.load(matched / (q + ".matched.npy"))
            a = np.load(source.with_name(source.stem + "-" + suffix + ".npy"))
            n, d, t, r, valid, dev, host, kind, offer, lead, moved, full = a.T
            assert np.all(n >= full) and np.all(full >= t) and np.all(t >= d)
            assert np.sum(moved) == int(z["pulled"])
            assert np.sum(r) == int(z["full_read"])
            assert np.sum(d) == int(z["device"])
            assert np.sum(t) == int(z["hit"])
            assert np.sum(n) == int(z["prompt"])
            assert len(a) == int(z["requests"])
            assert np.all(dev + host <= n)
            j = m[:, 0]
            real = m[:, 4] - m[:, 3]
            guess = (full[j] - t[j]) * 256
            assert np.all(valid[j] == 1)
            assert np.all((dev[j] + host[j]) * 256 == m[:, 3])
            out = dict(
                name=q,
                source=z["source_kind"],
                arm=label,
                arrival=variant_name(z),
                ratio=z["ratio"],
                share=z["share"],
                phase=z["phase"],
            )
            out.update(
                {
                    k: z[k]
                    for k in "requests prompt hit device full_read full_written waits window_read window_written sync ahead pulled remote_win ok dropped no_room redundant branch mid".split()
                }
            )
            s = valid == 1
            out.update(
                lead=int((lead > 0).sum()),
                miss=(n - t).sum(),
                long_blocks=((n - t) // 32).sum(),
                full_gap=(full - t).sum(),
                valid=s.sum(),
                observed=(dev + host).sum(),
                simulated=t[s].sum(),
                equal=(dev[s] + host[s] == t[s]).sum(),
                device_same=(d[s] == dev[s]).sum(),
                compared=len(j),
                full_long=guess.sum() // 256,
                real_long=real.sum() // 256,
                gap_intersection=np.minimum(guess, real).sum() // 256,
            )
            yield out


def write_group(matched, lst):
    w = None
    seen = set()
    for key in lst:
        label, source = key.split("=", 1)
        for row in collect(label, Path(source), matched):
            k = tuple(list(row.values())[:7])
            assert k not in seen, k
            seen.add(k)
            if w is None:
                w = csv.DictWriter(sys.stdout, list(row), lineterminator="\n")
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    write_group(Path(sys.argv[1]), sys.argv[2:])
