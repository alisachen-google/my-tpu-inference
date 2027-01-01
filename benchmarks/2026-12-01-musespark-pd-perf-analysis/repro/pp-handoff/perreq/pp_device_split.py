"""One-factor changes to the device Full/SWA split at the limiting stage.

Only estimates capacities. Actual device startup must confirm allocator and
all-rank headroom, admission safety and host side capacities separately.
"""

import argparse
import csv
import gc
import logging
import sys
from fractions import Fraction

PAGE = 256


def pools(base, window, ratio, slots=13, chunk=8192, alignment=8):
    """Deployment model in Full-page bytes. Three and seven are measured ratios."""
    layers = 3
    if ratio == 16:
        return base, window
    assert ratio > 16
    # A smaller window shifts bytes to Full. At the previous token limit
    # the first seven stages require 3x as many bytes per window token.
    # The last needs 7x, so changing in this direction gives it more slack.
    d = int(base * Fraction(16 + layers, 16) / Fraction(ratio + layers, ratio))
    d = d // PAGE * PAGE
    w = (
        (d // ratio // PAGE * PAGE + slots * chunk)
        // (alignment * PAGE)
        * (alignment * PAGE)
    )
    assert d >= base and w <= window
    for r in [3, 7]:
        assert d + r * w <= base + r * (base / 16 + slots * chunk)
    return d, w


def main():
    from pp_dual_replay import PAGE as replay_page
    from pp_dual_replay import WIDTH, h, paths, run, torch

    assert replay_page == PAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--ratios", type=int, nargs="+", default=[16, 32, 64, 48, 24])
    ap.add_argument("--device", type=int, default=5032960)
    ap.add_argument("--swa", type=int, default=419840)
    ap.add_argument("--host", type=int, default=10937600)
    ap.add_argument("--window-host", type=int, default=1562624)
    ap.add_argument("--copy", type=int, default=128)
    ap.add_argument("--order", default="arrival")
    ap.add_argument("--plans", default="native")
    ap.add_argument("--policies", default="lru")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    logging.disable(logging.ERROR)
    torch.set_num_threads(1)
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    data = list(paths(a.source, a.order, a.limit))
    w = None
    for r in a.ratios:
        d, s = pools(a.device, a.swa, r)
        for name in a.policies.split(","):
            key, _, argument = name.partition(":")
            settings = None
            if argument:
                if key == "slru":
                    settings = dict(protected_threshold=int(argument))
                elif key == "tlru":
                    assert int(argument) % PAGE == 0
                    settings = dict(threshold=int(argument) // PAGE * WIDTH)
                else:
                    raise ValueError(name)
            for mode in a.plans.split(","):
                print("arm", r, d, s, mode, name, file=sys.stderr, flush=True)
                row = run(
                    data,
                    *[x // PAGE * WIDTH for x in (d, s, a.host, a.window_host)],
                    a.copy,
                    mode,
                    key,
                    settings,
                )
                row = dict(denom=r, full_capacity=d, swa_capacity=s, policy=name, **row)
                if w is None:
                    w = csv.DictWriter(
                        sys.stdout, fieldnames=list(row), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(row)
                sys.stdout.flush()
                gc.collect()


if __name__ == "__main__":
    main()
