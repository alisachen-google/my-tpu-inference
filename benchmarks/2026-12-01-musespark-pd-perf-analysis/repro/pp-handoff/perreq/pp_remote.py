"""Serial uniprocess replay of local FULL/SWA pressure plus observed D offers.

PP request order and visible offers are fixed. No modeling of rank skew, HBM timing,
actual timing, network transfer failure or rescheduling of D. The fake CPU
controller uses deterministic page labels. Keep OUT_ROWS local and private.
"""

import csv
import os
import sys
from array import array
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from pp_touch_replay import (
    PAGE,
    WIDTH,
    Refresh,
    arrange,
    h,
    paths,
    pools,
    trace,
    verify,
)
from sglang.srt.environ import envs
from sglang_tpu.disaggregation.decode_dram_offload import radix_host_ops as ro

import pp_dual_replay as dual


def host_shares(frac):
    assert 0 < frac <= 30
    budget = 64.0 * frac / 100.0

    def count(gb, width):
        return (int(gb * 1e9 // width) // PAGE + 1) * PAGE

    d, w = count(64 - budget, 4096), count(budget, 12288)
    if frac == 30:
        assert (d, w) == (10937600, 1562624)
    return d, w


class Remote(Refresh):
    def __init__(self, sets, keep, phase, data, offers, variant):
        super().__init__(sets, keep, "lru", phase, True)
        self.variant = variant
        self.stride = int(os.environ.get("STRIDE", 131072))
        self.extra = int(os.environ.get("EXTRA_PAGES", 0))
        self.minimum = int(os.environ.get("MIN_PROMPT", 0))
        assert self.minimum >= 0 and self.extra >= 0
        self.totals = Counter()
        self.offers = {id(r[0]): v for r, v in zip(keep, offers, strict=True)}
        self.data = data
        self.seq = -1
        self.early = variant.startswith("ready")
        self.reuse = "reuse" in variant
        self.entered = {}
        self.visited = set()
        self.entries = {}
        self.ix = {id(x[0]): j for j, x in enumerate(keep)}
        assert len(self.ix) == len(keep)
        self.sizes = np.zeros((len(keep), 12), dtype=np.int64)
        self.pins = {}
        self.last = 0

    def after_match(self, seq, n, resident, total, counts, full_depth):
        ids, profile, _ = self.data[seq]
        if not profile:
            return
        j = self.ix[id(ids)]
        assert self.sizes[j, 0] == 0 and n > 0
        offered, kind, valid, d, h_, start, end = self.offers[id(ids)]
        rd = counts["full_read"] - self.last
        self.last = counts["full_read"]
        assert 0 <= resident <= total <= full_depth <= n
        self.sizes[j] = [
            n,
            resident,
            total,
            rd,
            valid,
            d,
            h_,
            kind,
            offered,
            seq - self.entered.get(j, seq),
            self.entries.get(j, 0),
            full_depth,
        ]

    def extra_end(self, n):
        return self.extra * WIDTH if n // WIDTH * PAGE >= self.minimum else 0

    def checkpoints(self, start, end, branch, full):
        stops = {end}
        if branch is not None and branch > start:
            assert branch == full
            stops.add(branch)
            self.totals["branch"] += 1
        # When PP does not publish an interior chunk it can still preserve
        # a crossed branch in advance_unpublished_req.
        stride = int(os.environ.get("STRIDE", 131072))
        assert stride > 0 and stride % PAGE == 0
        step = int(os.environ.get("CHUNK", 8192))
        assert step > 0 and step % PAGE == 0
        stride = stride // PAGE * WIDTH
        step = step // PAGE * WIDTH
        for edge in range(start + step, end, step):
            if edge // stride > (edge - step) // stride:
                if branch is not None and edge - step < branch <= edge:
                    continue
                stops.add(edge)
                self.totals["mid"] += 1
        return sorted(stops)

    def evaluate(self, ids, pages, cache):
        a = self.totals
        c = cache.cache_controller
        a["seen"] += 1
        amount = pages * WIDTH
        assert pages <= len(ids)
        # The longest possible match must be tested before the offered prefix.
        key = h.RadixKey(array("q", (v for v in ids for _ in range(WIDTH))))

        def lookup(k):
            return cache.match_prefix(h.MatchPrefixParams(key=k))

        m = lookup(key)
        if m.device_prefix_len + m.host_hit_length >= amount:
            a["covered"] += 1
            return
        key = key[:amount]
        m = lookup(key)
        node, have, parts = ro.host_backed_prefix(cache, key, amount, WIDTH)
        if m.device_prefix_len + m.host_hit_length >= amount:
            a["held"] += 1
            return
        if have >= amount:
            a["redundant"] += pages
            node, have, parts = cache.tree_core.root_node, 0, []
        if not self.reuse:
            node, have, parts = cache.tree_core.root_node, 0, []
        locks = ro.lock_host_path(cache, node) if self.reuse else []
        count = amount - have
        window = min(dual.WINDOW, amount)
        try:
            for pool, need, kind in [
                (c.host, count, dual.FULL),
                (c.swa_host, window, dual.SWA),
            ]:
                short = need - pool.available_size()
                if short > 0:
                    freed = cache.evict_host(short, kind)
                    if self.reuse and kind == dual.FULL and freed < short:
                        ro.reclaim_full_host_duplicates(cache, short - freed)
            if c.host.available_size() < count or c.swa_host.available_size() < window:
                a["no_room"] += 1
                return
            new = c.host.alloc(count)
            swa = c.swa_host.alloc(window)
            assert new is not None and swa is not None
            values = torch.tensor(key.token_ids, dtype=torch.long)
            assert len(values) == amount
            c.labels[0][new] = values[have:]
            c.labels[1][swa] = values[-window:]
            indices = torch.cat([*parts, new])
            assert len(indices) == amount and torch.equal(c.labels[0][indices], values)
            self.entries[self.ix[id(ids)]] = count // WIDTH
            a["pulled"] += count // WIDTH
            a["remote_win"] += window // WIDTH
            got, _ = ro.insert_host_prefix(
                cache, key, indices, WIDTH, swa_indices=swa, reused_tokens=have, stats=a
            )
            if got is None:
                a["dropped"] += 1
            else:
                a["ok"] += 1
                if self.early:
                    assert id(ids) not in self.pins
                    self.pins[id(ids)] = (
                        got,
                        cache.inc_host_lock_ref(got).to_dec_params(),
                    )
        finally:
            ro.unlock_host_path(cache, locks)

    def maybe_pull(self, ids, cache):
        j = self.ix[id(ids)]
        if j in self.visited:
            return
        self.visited.add(j)
        pages, kind, *_ = self.offers[id(ids)]
        if pages and ("settled" not in self.variant or kind == 1):
            self.entered[j] = self.seq
            self.evaluate(ids, int(pages), cache)

    def __call__(self, seq, cache):
        if seq == 0:
            c = cache.cache_controller
            # Keep the real test controller's non-shared-domain sentinel.
            anchor = c.mem_pool_host.anchor_entry.host_pool
            assert anchor.shared_allocation_domain is None
            anchor.free = c.host.free
            anchor.alloc = c.host.alloc
            anchor.available_size = c.host.available_size
            assert cache.supports_swa()
            assert cache.tree_core.swa_skip_superseded_backup == (
                "skip" in self.variant
            )
            assert (
                cache.tree_core.swa_host_keep_chained
                and cache.tree_core.swa_backup_backed_nodes
                and cache.tree_core.swa_resume_stride == 256
            )
        self.seq = seq
        ids, profile, _ = self.data[seq]
        if self.early:
            for w, _ in self.sets.get(seq, ()):
                for j in w:
                    self.maybe_pull(self.keys[j].ids, cache)
        super().__call__(seq, cache)
        if profile and not self.early:
            self.maybe_pull(ids, cache)
        if id(ids) in self.pins:
            cache.dec_host_lock_ref(*self.pins.pop(id(ids)))

    def check(self, sizes, mode):
        with envs.SGLANG_HICACHE_SWA_SKIP_SUPERSEDED_BACKUP.override(
            "skip" in self.variant
        ):
            r = self.simulate(self.data, sizes, mode)
        assert not self.pins
        assert self.totals["seen"] == sum(
            1
            for pages, kind, *_ in self.offers.values()
            if pages and ("settled" not in self.variant or kind == 1)
        )
        assert np.all(self.sizes[:, 0] > 0)
        for i, k in enumerate(("prompt", "device", "hit", "full_read")):
            assert self.sizes[:, i].sum() == r[k]
        assert self.sizes[:, 10].sum() == self.totals["pulled"]
        return dict(
            **r,
            **{
                k: self.totals[k]
                for k in "seen covered held ok dropped no_room pulled remote_win adopted_backup_tokens redundant branch mid".split()
            },
        )


def main():
    torch.set_num_threads(1)
    h.copy_ahead_module.install(cache_cls=h.UnifiedRadixCache)
    source, stages, mass, clients, root = map(Path, sys.argv[1:6])
    y, t, s = trace(stages, mass, clients, source.stem)
    verify(source, y)
    source_kind = os.environ.get("PATH_MODEL", "scaled")
    if source_kind in ("scaled", "raw"):
        raw = list(paths(source, "arrival", source=source_kind))
    else:
        from pp_bound_paths import aligned

        raw = list(
            aligned(
                source,
                Path(os.environ["PRIORS"]),
                np.load(root / (source.stem + ".offers.npy")),
                source_kind,
            )
        )
    data, keep, sets = arrange(raw, y, t, s, "route")
    offers = np.load(root / (source.stem + ".offers.npy"))
    device = int(sys.argv[6])
    writer = None
    for option in sys.argv[7:]:
        variant, ratio, frac, mode, phase = option.split(",")
        assert variant in (
            "ready",
            "late",
            "readyreuse",
            "latereuse",
            "readyskip",
            "readysettled",
            "latesettled",
        )
        d, w = pools(device, 419840, int(ratio))
        fd, wd = host_shares(int(frac))
        caps = tuple(k // PAGE * WIDTH for k in (d, w, fd, wd))
        sim = Remote(sets, keep, int(phase), data, offers, variant)
        r = sim.check(caps, mode)
        if os.environ.get("OUT_ROWS"):
            np.save(
                os.environ["OUT_ROWS"] + "-" + option + ".npy",
                sim.sizes,
                allow_pickle=False,
            )
        row = dict(
            name=source.stem,
            source_kind=source_kind,
            stride=sim.stride,
            extra_end=sim.extra,
            minimum=sim.minimum,
            fd=fd,
            wd=wd,
            variant=variant,
            ratio=ratio,
            share=frac,
            phase=phase,
            **r,
        )
        if writer is None:
            writer = csv.DictWriter(
                sys.stdout, fieldnames=list(row), lineterminator="\n"
            )
            writer.writeheader()
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
