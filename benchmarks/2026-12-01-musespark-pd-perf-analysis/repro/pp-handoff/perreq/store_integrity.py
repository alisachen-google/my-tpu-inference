"""Check slot contents in a store replay, including overlap with readers.

Use the BASE, TRACES and TREE settings from storesize.py. Call with a run name.
Set HOST_SIZE=1 for the shared host budget on a PP8 decode.
Page payloads are unique path labels from the projected trace. Hold every
offered match for another eight events in the stress run and cancel every
nineteenth new write after filling the slots but before publishing it.
This checks ids and ordering in the host index, not the TPU copy itself.
"""

import collections
import os
import sys

import storesize as sim


def verify(run, calls, mod, gb, ratio, hold):
    host = os.environ.get('HOST_SIZE') == '1'
    ranks, window_mib = (8, 28) if host else (1, 7)
    pages, windows = mod.size_store(
        budget_bytes=ranks * gb * 2**30, page_bytes=ranks * 2**20,
        window_page_bytes=window_mib * 2**20,
        window_pages=sim.WIN, pages_per_window_page=ratio,
    )
    store = mod.StageLayoutStore(
        page_size=sim.PAGE, pages=pages, window_pages=sim.WIN, windows=windows,
        resume_stride_pages=sim.STRIDE,
    )
    full = [None] * pages
    swa = [None] * (windows * sim.WIN)
    readers = collections.deque()
    stats = collections.Counter()

    def release(index):
        while readers and readers[0][0] <= index:
            _, match, labels = readers.popleft()
            n = len(labels)
            assert len(match.pages) == n and len(match.window) == min(n, sim.WIN)
            assert all(0 <= i < pages for i in match.pages)
            assert all(0 <= i < len(swa) for i in match.window)
            assert [full[i] for i in match.pages] == labels
            assert [swa[i] for i in match.window] == labels[-sim.WIN:]
            store.unpin(match)
            stats['matched'] += 1
            stats['checked_full'] += n
            stats['checked_swa'] += len(match.window)

    for index, call in enumerate(calls):
        release(index)
        if call[0] == 'push':
            labels = call[1]
            toks = sim.Tokens(labels)
            if store.retain('', toks, with_window=True):
                continue
            landing = store.reserve('', toks, with_window=True, window_ends=call[2])
            if landing is None:
                stats['declined'] += 1
                continue
            stats['writes'] += 1
            assert landing.first_new_page + len(landing.new_pages) == len(labels)
            for pos, slot in enumerate(landing.new_pages, start=landing.first_new_page):
                assert 0 <= slot < pages
                full[slot] = labels[pos]
            for pos, slot in landing.window_reads:
                assert 0 <= slot < len(swa)
                swa[slot] = labels[pos]
            if hold and stats['writes'] % 19 == 0:
                store.abort(landing)
                stats['aborted'] += 1
            else:
                store.commit(landing)
        elif 'req' in run.rooms.get(call[1], {}):
            labels = run.requests[run.rooms[call[1]]['req']]['d']
            match = store.match('', sim.Tokens(labels))
            if match is not None:
                store.pin(match)
                readers.append((index + hold + 1, match, labels[:match.num_pages]))
    release(len(calls) + hold + 1)
    assert not readers and not store.has_pins()
    stats['evicted'] = store.stats['evicted_pages']
    store.clear()
    assert store.used_windows == store.used_pages == 0
    return stats


if __name__ == '__main__':
    if not __debug__:
        sys.exit('This check needs assertions enabled')
    sim_run = sim.Run(sys.argv[1])
    module = sim.load_store(os.environ['TREE'])
    sizes = ((72, 12), (75, 12)) if os.environ.get('HOST_SIZE') == '1' else ((72, 16), (92, 12))
    for size, ratio in sizes:
        for delay in (0, 8):
            total = collections.Counter()
            for stream in sim_run.calls:
                total.update(verify(sim_run, stream, module, size, ratio, delay))
            assert total['matched'] and total['checked_swa'] and total['evicted']
            if delay:
                assert total['aborted']
            print(size, ratio, delay, dict(total), flush=True)
