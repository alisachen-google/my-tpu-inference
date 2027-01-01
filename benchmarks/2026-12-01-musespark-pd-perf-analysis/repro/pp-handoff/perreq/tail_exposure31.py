"""Count potential shallow global tail visits. Only aggregate statistics are printed.

For the cached prompt P and O returned tokens, use each logical position
[P, P+O) once. This counts token positions, not the unknown starts of actual
verification steps. It does not assume a constant acceptance length or
estimate step time. Short or untiled steps may take a different kernel.
"""

from collections import Counter
from pathlib import Path
import json

from target_mix import extract, p90


def residual(pos, *, query=8):
    """For a [128,4096] probability buffer and two KV heads.

    The eight-bank, six-chunk loop requires at least twice the number
    of query rows across all heads. With eight queries the buffer holds
    four banks. The shared and single paths both drain four-chunk groups.
    """
    if query not in (4, 8) or pos < 0:
        raise ValueError("Expected non-negative cache length with width 4 or 8")

    chunks = (pos + 1023) // 1024
    after = max(chunks - 2, 0)
    g15 = after - (max(pos // 1024 - 2, 0) // 6) * 6
    single = after - (max(chunks - 3, 0) // 4) * 4
    if query == 8:
        g15 = single
    assert 0 <= g15 <= 6 and 0 <= single <= 4
    return chunks, g15, single


def spans(lo, hi, *, query=8):
    while lo < hi:
        # The last position on a chunk boundary may also enter the main loop.
        nearest = ((lo + 1023) // 1024) * 1024
        end = min(hi, nearest if lo < nearest else lo + 1)
        yield residual(lo, query=query), end - lo
        lo = end


def report(name, *, query=8):
    turns, skipped = extract(Path("perreq", name + ".jsonl"))
    meta = json.loads(Path("stall", name + ".digest.json").read_text())
    assert not skipped and len(turns) == meta["good"] and not meta["output_error"]
    threshold = p90(list(turns.values()))
    assert abs(threshold - meta["p90"]) < 0.011
    for label, subset in [
        ("all", list(turns.values())),
        ("slow", [v for v in turns.values() if 0 < v.rate <= threshold]),
    ]:
        counts = Counter()
        for req in subset:
            for key, size in spans(int(req.prompt), int(req.total), query=query):
                counts[key] += size
        n = sum(counts.values())
        assert n == sum(req.output for req in subset)
        dist = Counter()
        for (_, g, _), w in counts.items():
            dist[g] += w
        covered = sum(w for (_, g, _), w in counts.items() if g >= 2)
        whole = sum(16 * c * w for (c, _, _), w in counts.items())
        tail = sum((15 * g + one) * w for (_, g, one), w in counts.items())
        pairs = sum((15 * (g // 2) + one // 2) * w for (_, g, one), w in counts.items())
        print(
            name,
            label,
            len(subset),
            round(threshold, 2),
            n,
            "eligible%",
            round(100 * covered / n, 2),
            "pairable/tail%",
            round(200 * pairs / tail, 2),
            "pairable/chunks%",
            round(200 * pairs / whole, 3),
            "G15 residue%",
            [round(100 * dist[j] / n, 2) for j in range(7)],
        )


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--query", choices=[4, 8], type=int, default=8)
    cli.add_argument("values", nargs="+")
    options = cli.parse_args()
    for value in options.values:
        report(value, query=options.query)
