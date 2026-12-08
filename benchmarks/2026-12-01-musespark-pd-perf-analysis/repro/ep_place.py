#!/usr/bin/env python3
"""ep_place.py <ROUTEHIST log or log.gz> [--tp 8] [--min-live 4000] [--source TEXT] [-o table.json]

Builds a fixed expert placement for the SP + EP prefill from measured routing (the ROUTEHIST lines
of a serving run under SGLANG_TPU_MUSE_ROUTE_HIST, see route_hist.py).

Per layer: experts sorted by pooled pair count, hottest first, each to the least-loaded rank that
still has a free slot (n_experts / tp per rank). Within a rank the i-th hottest expert takes local
slot (i * 11 + 3) % (n_experts / tp), which spreads the hot experts over the kernel's expert chunks
(the same spreading the microbench probe MUSE_BENCH_EP_PLACE=snake used).

Output: {"version": 1, "tp", "n_experts", "n_layers", "source", "slot_of": [layer][expert]} with
slot_of = rank * (n_experts / tp) + local slot. The serving tree reads it through
SGLANG_TPU_MUSE_EP_PLACE_FILE (loader: which experts a rank stacks and in which order; program:
router expert id -> slot_of).

Printed: the busiest rank's load over the mean rank's, per batch, for the contiguous blocks, for
this table, and for a table built from the first half of the batches and scored on the second half
(does the placement carry over to traffic it was not built from).
"""
import json
import sys

import route_hist as rh


def lpt_place(pop, tp):
    """expert -> rank: hottest first to the least-loaded rank with a free slot."""
    cap = len(pop) // tp
    load, cnt, rank = [0] * tp, [0] * tp, [0] * len(pop)
    for e in sorted(range(len(pop)), key=lambda e: (-pop[e], e)):
        r = min((r for r in range(tp) if cnt[r] < cap), key=lambda r: (load[r], r))
        rank[e] = r
        load[r] += pop[e]
        cnt[r] += 1
    return rank


def slots(pop, rank, tp):
    """expert -> rank * el + local slot, the i-th hottest of a rank at slot (i * 11 + 3) % el."""
    el = len(pop) // tp
    assert el % 11 != 0 and el % 2 == 0, "the slot spreading needs 11 coprime to el"
    out, seen = [0] * len(pop), [0] * tp
    for e in sorted(range(len(pop)), key=lambda e: (-pop[e], e)):
        r = rank[e]
        out[e] = r * el + (seen[r] * 11 + 3) % el
        seen[r] += 1
    assert sorted(out) == list(range(len(pop)))
    return out


def pooled(rows, n_e):
    p = [0] * n_e
    for _, _, c in rows:
        for e, x in enumerate(c):
            p[e] += x
    return p


def step_ratio(data, place, idx, tp):
    """Sum over layers of the busiest rank's pairs over the sum of the mean rank's, one batch."""
    num = den = 0.0
    for layer in data:
        c = data[layer][idx][2]
        load = [0] * tp
        for e, x in enumerate(c):
            load[place[layer][e]] += x
        num += max(load)
        den += sum(load) / tp
    return num / max(den, 1e-9)


def main():
    args = [a for a in sys.argv[1:]]
    opt = {"--tp": "8", "--min-live": "4000", "--source": "", "-o": ""}
    pos = []
    i = 0
    while i < len(args):
        if args[i] in opt:
            opt[args[i]] = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    if not pos:
        sys.exit(__doc__)
    tp, min_live = int(opt["--tp"]), int(opt["--min-live"])
    raw, bad = rh.read(pos[0])
    data = {l: [r for r in rows if r[1] >= min_live] for l, rows in raw.items()}
    data = {l: rows for l, rows in sorted(data.items()) if rows}
    if not data:
        sys.exit("no ROUTEHIST lines with enough live rows")
    nb = min(len(v) for v in data.values())
    n_e = len(next(iter(data.values()))[0][2])
    layers = sorted(data)
    if layers != list(range(len(layers))):
        sys.exit(f"layers are not 0..n-1: {layers[:4]}..{layers[-4:]}")
    contig = {l: [e * tp // n_e for e in range(n_e)] for l in layers}
    rank_all = {l: lpt_place(pooled(data[l], n_e), tp) for l in layers}
    rank_half = {l: lpt_place(pooled(data[l][: nb // 2], n_e), tp) for l in layers}

    def stat(place, idxs):
        xs = sorted(step_ratio(data, place, i, tp) for i in idxs)
        return sum(xs) / len(xs), xs[min(len(xs) - 1, int(0.9 * len(xs)))], xs[-1]

    print(
        f"{pos[0]}: {len(layers)} layers, {nb} batches with at least {min_live} live rows, "
        f"{n_e} experts, tp {tp}, lines failing the sum check: {bad}"
    )
    print("busiest rank / mean rank, pairs summed over layers, per batch:   mean   p90   max")
    for name, place, idxs in (
        ("contiguous blocks", contig, range(nb)),
        ("this table", rank_all, range(nb)),
        ("table from first half, on second half", rank_half, range(nb // 2, nb)),
    ):
        m, p90, mx = stat(place, idxs)
        print(f"  {name:40s} {m:6.3f} {p90:5.3f} {mx:5.3f}")
    if opt["-o"]:
        slot_of = [slots(pooled(data[l], n_e), rank_all[l], tp) for l in layers]
        table = {
            "version": 1,
            "tp": tp,
            "n_experts": n_e,
            "n_layers": len(layers),
            "source": opt["--source"],
            "slot_of": slot_of,
        }
        with open(opt["-o"], "w") as f:
            json.dump(table, f, separators=(",", ":"))
        print(f"wrote {opt['-o']}")


if __name__ == "__main__":
    main()
