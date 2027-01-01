"""Count PP0 bootstrap and completed recall lengths in timed server windows.

Read numeric fields only. The private shape file contains no request ids.
Late and failed transfers are excluded. Split windows use server seconds.
"""

import argparse
import gzip
import json
import re
from collections import Counter
from pathlib import Path


def clock(stamp):
    h, m, s = map(int, stamp.split(":"))
    return h * 3600 + m * 60 + s


def lengths(stall, clocks, root, n):
    stamp = (stall / (n + ".collect.txt")).read_text().splitlines()[0]
    a, b = re.fullmatch(r"timed window (\S+) to (\S+) UTC agentx", stamp).groups()
    start, stop = clock(a), clock(b)

    def inside(t):
        return (t - start) % 86400 < (stop - start) % 86400

    done = {}
    boots = {}
    for record in (clocks / (n + ".cri")).read_text().splitlines():
        r, k, _, t, v = json.loads(record)
        if k not in ("bootstrap", "recall_done") or not inside(int(t) % 86400):
            continue
        d = done if k == "recall_done" else boots
        assert r not in d
        d[r] = v
    storage = Counter()
    seen = {}
    with gzip.open(stall / (n + ".prefill.gz"), "rb") as log:
        for line in log:
            if b"hicache_storage_backend" in line or b"external_cache_linker" in line:
                for field, val in re.findall(
                    rb"\b(hicache_storage_backend|[a-z_]*external_cache_linker|enable_hicache)=([A-Za-z]+)",
                    line,
                ):
                    if val in (b"None", b"False", b"True"):
                        storage[field.decode() + "=" + val.decode()] += 1
            if (
                b"ev=recall_done " not in line
                or b" PP0 " not in line
                or not line.startswith(b"[20")
            ):
                continue
            if not inside(clock(line[12:20].decode())):
                continue
            z = dict(re.findall(rb"(room|pages|pulled)=(\d+)", line))
            r = z[b"room"].decode()
            if r == "0":
                continue
            assert r not in seen
            seen[r] = (int(z[b"pages"]), int(z[b"pulled"]))
    assert set(done) == set(seen), (n, len(done), len(seen), len(set(done) ^ set(seen)))
    for r, z in done.items():
        assert int(z["pages"]) == seen[r][0]
    seq = [v[0] * 256 for v in seen.values() if v[1]]
    prompts = [int(v["prompt"]) for v in boots.values() if v["device"] != "-"]
    boot_recall = [r for r, v in boots.items() if v["recalled"] == "1"]
    supported = [r for r in boot_recall if r in seen and seen[r][1]]
    assert all(int(boots[r]["prompt"]) >= seen[r][0] * 256 for r in supported)
    (root / (n + ".sizes.json")).write_text(
        json.dumps(dict(prompt=prompts, recall=[seen[r][0] * 256 for r in supported]))
    )
    print(
        n,
        "boots",
        len(prompts),
        "tokens",
        sum(prompts),
        "recalls",
        len(seq),
        "tokens",
        sum(seq),
        "bootstrap recalls",
        len(boot_recall),
        "paired",
        len(supported),
        "paired_tokens",
        sum(seen[r][0] * 256 for r in supported),
        "config",
        dict(storage),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("stall", "clocks", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("names", nargs="+")
    a = p.parse_args()
    for n in a.names:
        lengths(a.stall, a.clocks, a.root, n)
