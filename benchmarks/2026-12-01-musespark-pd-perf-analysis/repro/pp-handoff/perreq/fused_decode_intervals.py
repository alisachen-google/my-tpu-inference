"""Compare completed TPU decode work on two fused Muse runs.

Run from the archived experiment directory, with perreq on PYTHONPATH.
Use a single core per decoder. Attributes elapsed PJRT time to the next
completion and separates periods with no queued executable. Program
intervals include dependencies. Equal weights on common one-second
load bins are descriptive. Idle periods with no samples are excluded.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import re
import statistics
import sys

from decoder_gaps import BATCH, EXE, sec

FULL = re.compile(rb"#full token: (\d+)")
CATEGORIES = ("target", "draft", "verify", "index", "as_strided", "other", "empty")


def collect(pair):
    name, role = pair
    low, high = map(
        sec, Path("stall", name + ".collect.txt").read_text().split()[2:5:2]
    )
    loads = defaultdict(list)
    bins = defaultdict(Counter)
    last = None
    with gzip.open(Path("stall", name + "." + role + ".gz"), "rb") as src:
        for line in src:
            if (
                b"Decode batch" in line
                and b" TP0 " in line[:48]
                and line.startswith(b"[20")
            ):
                batch, full = BATCH.search(line), FULL.search(line)
                if batch and full:
                    loads[sec(line[12:20])].append(
                        (int(batch[1]), int(batch[2]), int(full[1]))
                    )
                continue
            if b"0x0x0_TC0)Executables" not in line:
                continue
            m = EXE.match(line)
            if not m:
                continue
            s = sec(m[1])
            if not low <= s < high:
                continue
            at = s * 1000000 + int(m[2])
            c = bins[s]
            if m[3] == b"Start":
                if int(m[5]) != 1:
                    continue
                part = "empty"
            else:
                label = m[4] or b""
                if label.startswith(b"unquant_") and label.endswith(b"_fwd"):
                    part = "target"
                    c["targets"] += 1
                elif label.startswith(b"dflash_draft_worker_") and label.endswith(
                    b"_fwd"
                ):
                    part = "draft"
                    c["drafts"] += 1
                elif label.startswith(b"block_spec_worker_") and label.endswith(
                    b"_fwd"
                ):
                    part = "verify"
                    c["steps"] += 1
                elif label.startswith(b"tt_jit_index_copy"):
                    part = "index"
                elif b"as_strided" in label:
                    part = "as_strided"
                else:
                    part = "other"
            if last is not None and at >= last:
                if at - last <= 1000000:
                    c[part] += (at - last) / 1000
                else:
                    c["cross_second_gaps"] += 1
            last = at
    samples = []
    for s in bins.keys() & loads.keys():
        c = bins[s]
        if not low + 90 <= s < high - 60 or c["steps"] < 15:
            continue
        r, x, kv = map(statistics.mean, zip(*loads[s]))
        c.update(rows=r, transfers=x, kv=kv, seconds=1)
        samples.append(c)
    summary = Counter()
    for c in samples:
        summary.update(c)
    if not summary["steps"] or any(
        abs(summary[k] / summary["steps"] - 1) > 0.05 for k in ("targets", "drafts")
    ):
        raise ValueError((name, role, summary))
    return name, role, samples


def row(counts):
    t = counts["steps"]
    s = counts["seconds"]
    values = [counts[k] / s for k in ("rows", "transfers", "kv")]
    timing = [counts[k] / t for k in CATEGORIES]
    return [
        round(t),
        round(s),
        *(round(x, 2) for x in values),
        *(round(x, 3) for x in [*timing, sum(timing)]),
    ]


def compare(names):
    arms = {k: [] for k in names}
    if len(arms) != 2:
        raise ValueError("Pass two different runs")
    print(
        "run type steps sample_seconds rows transfers full_tokens",
        *CATEGORIES,
        "total_ms",
    )
    roles = ("decode", "decode2", "decode3")
    pairs = [
        (n, r)
        for n in arms
        for r in roles
        if Path("stall", n + "." + r + ".gz").exists()
    ]
    with ProcessPoolExecutor(3) as pool:
        for n, r, samples in pool.map(collect, pairs):
            arms[n].extend(samples)
            total = Counter()
            for c in samples:
                total.update(c)
            print(n, r, *row(total), flush=True)
    for label, key in [
        ("rows", lambda c: (round(c["rows"]),)),
        ("rows_kv", lambda c: (round(c["rows"]), int(c["kv"] // 262144))),
        (
            "rows_kv_transfers",
            lambda c: (
                round(c["rows"]),
                int(c["kv"] // 262144),
                int(c["transfers"] // 4),
            ),
        ),
        (
            "saturated",
            lambda c: (
                round(c["rows"]),
                int(c["kv"] // 262144),
                int(c["transfers"] // 4),
            ),
        ),
    ]:
        table = {k: defaultdict(Counter) for k in arms}
        for n, source in arms.items():
            for c in source:
                if label == "saturated" and c["rows"] < 12:
                    continue
                table[n][key(c)].update(c)
        a, b = table.values()
        weights = {
            k: min(a[k]["steps"], b[k]["steps"])
            for k in a.keys() & b.keys()
            if min(a[k]["seconds"], b[k]["seconds"]) >= 5
        }
        if not weights:
            continue
        for n, t in table.items():
            total = Counter()
            for k, w in weights.items():
                total.update(
                    {field: v * w / t[k]["steps"] for field, v in t[k].items()}
                )
            print(n, label, *row(total), flush=True)


if __name__ == "__main__":
    compare(sys.argv[1:])
