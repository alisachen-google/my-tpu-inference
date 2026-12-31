"""Replay a trace through the paged CPU D prefix tree. Run prep98.py first.

One integer labels each source page (sharing proxy from segment66). Page
boundaries are exact, generated suffixes private. Time of the prompt insert
is approximated by client first token, output pages by linear progress. No
TPU, transfer timing, scheduler feedback or benchmark accuracy is simulated.
"""

import argparse
import json
import time
from array import array
from collections import Counter
from itertools import accumulate
from pathlib import Path
from unittest.mock import patch

import torch

import lineage84 as unit
from lineage84 import cp, fixture, pd

SW = cp.ComponentType.SWA
REAL = 256
WIN = 2047


def events(rows):
    for i, (start, first, end, p, o, actual, path) in enumerate(rows):
        yield start, i, 0, 0
        yield first, i, 1, p
        last = p + o - 1
        # Reserve two q8 verify windows and advance by page, including the
        # extra page a reservation may touch at the end of a decode.
        for pos in range(((p + 16 + 255) // 256) * 256 - 15, last + 1, 256):
            assert pos > p
            yield first + (end - first) * (pos - p) / (o - 1), i, 2, pos
        # The allocation frontier advances 16 positions ahead of the
        # retained cursor. Move the latter when a full old page expires.
        for pos in range((p // 256 + 9) * 256, last + 1, 256):
            yield first + (end - first) * (pos - p) / (o - 1), i, 2, pos
        yield end, i, 3, last


def replay(group, full, window, collapse, ps, limit, check, *, placement=None):
    if full % REAL or window % (REAL * 8) or min(full, window, ps) < 1:
        raise ValueError("expected aligned positive pools and page size")
    sizes, rows = group
    rows = rows[:limit] if limit else rows
    unit.PAGE = ps
    unit.WINDOW = 8 * ps - 1
    cache, _ = unit.make_cache()
    alloc = cache.token_to_kv_pool_allocator
    storage = cache.kv_storage()
    storage.tree_sub_pool.return_value = "swa"
    cache._window_slot_sub_pools = {SW: "swa"}
    starts = list(accumulate(sizes, initial=1))
    if placement is not None:
        placement.bind(cache, full // REAL, ps)
    stats = Counter()
    page_cap = full // REAL
    win_cap = window // REAL
    live = {}
    costs = []

    # One distinct id per logical page, repeated within it. These replace
    # tokens, not physical locations. Use separate ids for each allocation.
    def key_for(ids, n):
        out = array("q")
        for part in ids:
            first = starts[part]
            for page in range(first, first + sizes[part]):
                out.extend(array("q", [page]) * ps)
                if len(out) == n * ps:
                    return out
        assert n == 0 or len(out) == n * ps
        return out if n else array("q")

    def full_count():
        return (cache.full_evictable_size() + cache.full_protected_size()) // ps

    def win_count():
        return (
            cache.window_evictable_size("swa") + cache.window_protected_size("swa")
        ) // ps

    def trim():
        active_full = sum(x["full"] for x in live.values())
        active_win = sum(x["win"] for x in live.values())
        full_short = active_full + full_count() - page_cap
        if full_short > 0:
            before = full_count()
            cache.evict(cp.EvictParams(num_tokens=full_short * ps))
            stats["full_evict"] += before - full_count()
            stats["full_calls"] += 1
        win_short = active_win + win_count() - win_cap
        if win_short > 0:
            before = full_count()
            cache.evict(cp.EvictParams(window_num_tokens={"swa": win_short * ps}))
            stats["collateral"] += before - full_count()
            stats["win_calls"] += 1
        for pool, used, cap in [
            ("f", active_full + full_count(), page_cap),
            ("w", active_win + win_count(), win_cap),
        ]:
            if used > cap:
                stats[pool + "_blocked"] += 1
                stats[pool + "_excess"] = max(stats[pool + "_excess"], used - cap)
        non = active_win + cache.window_protected_size("swa") // ps
        stats["w_peak"] = max(stats["w_peak"], non)
        stats["f_peak"] = max(
            stats["f_peak"], active_full + cache.full_protected_size() // ps
        )
        stats["live_peak"] = max(stats["live_peak"], len(live))

    def insert(x, n, cursor, prev, finished):
        if n == 0:
            return
        key = cp.RadixKey(x["key"][: n * ps])
        params = cp.InsertParams(
            key=key,
            value=x["slots"][: n * ps].clone(),
            prev_prefix_len=prev * ps,
            inserted_len=(prev if finished else 0) * ps,
            component_evicted_seqlens={SW: cursor * ps},
        )
        result = cache.insert(params)
        if placement is not None or not finished:
            kept = cache.path_device_indices(result.last_device_node)
            if placement is not None:
                placement.adopt(x, kept, prev)
        if not finished:
            assert len(kept) == n * ps and len(kept) >= prev * ps
            x["slots"][: n * ps] = kept
            cache.unlock(x["lock"])
            x["lock"] = cache.lock(result.last_device_node)

    def reserve(x, pos, a):
        nxt = (pos + 16 + 255) // 256
        x["full"] = nxt - a
        x["win"] = nxt - max(a, pos // 256 - 8)

    evict_start = pd.SWAComponent.evict_device_start

    def start(comp, n, **kwargs):
        if collapse is False:
            kwargs["collapse_leaves"] = False
        return evict_start(comp, n, **kwargs)

    original = pd.SWAComponent.create_match_validator

    def validator(comp, *a, **kw):
        return pd._create_swa_match_validator(original, comp, *a, **kw)

    next_slot = ps
    with (
        cp.hooked_eviction(),
        patch.object(pd.SWAComponent, "evict_device_start", start),
        patch.object(pd.SWAComponent, "create_match_validator", validator),
    ):
        for t, i, kind, pos in sorted(events(rows)):
            s, f, e, p, o, actual, path = rows[i]
            if placement is not None:
                placement.begin(t, kind, p, o)
            a = p // 256
            lim = max(0, (p - WIN) // 256)
            total = (p + 255) // 256
            written = p + o - 1
            final = written // 256
            if kind == 0:
                key = key_for(path, final) if final else array("q")
                match = cache.match_prefix(
                    cp.MatchPrefixParams(key=cp.RadixKey(key[: lim * ps]))
                )
                held = match.device_prefix_len // ps
                assert held <= lim and match.device_prefix_len == held * ps
                lock = cache.lock(match.last_device_node)
                if held:
                    cache.release_swa(lock)
                if placement is not None:
                    slots = torch.zeros((final + 2) * ps, dtype=torch.int64)
                else:
                    slots = torch.arange(
                        next_slot, next_slot + final * ps, dtype=torch.int64
                    )
                    next_slot += len(slots) + ps
                if held:
                    slots[: held * ps] = cache.path_device_indices(
                        match.last_device_node
                    )
                live[i] = dict(
                    key=key,
                    lock=lock,
                    slots=slots,
                    hit=held,
                    full=total - held,
                    win=total - lim,
                )
                got = total - held
                stats.update(
                    requests=1,
                    actual=actual,
                    incoming=got,
                    abs_err=abs(got - actual),
                    large=int(got >= 256),
                    actual_large=int(actual >= 256),
                    exact=int(actual == got),
                )
                costs.append((i, got))
            elif kind == 1:
                x = live[i]
                insert(x, a, lim, x["hit"], False)
                reserve(x, pos, a)
            elif kind == 2:
                reserve(live[i], pos, a)
            else:
                x = live.pop(i)
                cursor = max(a, final - 8)
                if placement is not None:
                    final = placement.retained(final)
                insert(x, final, min(final, cursor), a, True)
                cache.unlock(x["lock"])
            if placement is not None and kind == 3:
                placement.release(x, final)
            trim()
            if placement is not None:
                if kind != 3:
                    x = live[i]
                    placement.extend(x, total if kind == 0 else a + x["full"])
                if kind == 1:
                    placement.visit(i, x, p, o)
                placement.assert_occupancy(
                    full_count() + sum(x["full"] for x in live.values())
                )
            if kind == 3 and stats["requests"] % 128 == 0:
                # Release CPU test-double call records, never serving data.
                storage.reset_mock()
                alloc.reset_mock()
                if check:
                    assert cp.host_is_untouched(cache)
        assert not live and cp.host_is_untouched(cache)
        assert cache.full_protected_size() == cache.window_protected_size("swa") == 0
        cache.evict(cp.EvictParams(num_tokens=full_count() * ps + ps))
        assert not cp.tree_nodes(cache) and win_count() == full_count() == 0
        if placement is not None:
            placement.assert_occupancy(0)
        assert cp.host_is_untouched(cache)
    if collapse is False:
        assert stats["collateral"] == 0
    return dict(stats), costs


def one(path, idx, full, window, collapse, ps, limit, check):
    t = time.monotonic()
    group = json.loads(Path(path).read_bytes())[idx]
    stats, costs = replay(group, full, window, collapse, ps, limit, check)
    print(
        json.dumps(
            dict(
                group=idx,
                full=full,
                window=window,
                collapse=collapse,
                ps=ps,
                elapsed=round(time.monotonic() - t, 2),
                stats=stats,
            )
        ),
        flush=True,
    )
    return stats, costs


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("path")
    a.add_argument("--group", type=int, default=0)
    a.add_argument("--full", type=int, default=7637760)
    a.add_argument("--window", type=int, default=118784)
    a.add_argument("--ps", type=int, default=4)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--keep", action="store_true")
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    torch.set_num_threads(1)
    fixture.set_global_server_args_for_scheduler(
        fixture.ServerArgs(model_path="dummy", page_size=args.ps)
    )
    one(
        args.path,
        args.group,
        args.full,
        args.window,
        not args.keep,
        args.ps,
        args.limit,
        args.check,
    )
