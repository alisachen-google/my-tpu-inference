"""Build a CSV of static counters from complete per-variant reports.

Each report is tp_bundles109.py's stdout and the corresponding compiler
log is tp_aot109.py's stdout. Names of the files in the working directory
are supplied in a manifest. The script only reads files listed there.
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path


def row(root, rec):
    log = (root / rec["log"]).read_text()
    q, n = map(int, (rec["q"], rec["requests"]))
    (c,) = [s.split() for s in log.splitlines() if s.startswith("CONFIG ")]
    shape, cap, inputs = map(int, (c[3], c[6], c[7]))
    assert (int(c[1]), int(c[2]), int(c[4]), cap, inputs) == (q, n, 62, 62, 99)
    assert f"RUNTIME {shape} {q} {n} (1, 16, 30, 44, 59) 4098 " in log
    assert "MESH TPU7x" in log and "TIME compiled" in log
    assert re.search(r"^CUSTOM \d+ 1$", log, re.M)
    (code,) = re.findall(
        r"generated_code_size_in_bytes=(\d+)",
        log.split("host_generated_code_size_in_bytes")[0],
    )
    report = json.loads((root / rec["report"]).read_text())
    body = report["full"]
    meta = dict(
        variant=rec["variant"], query=q, requests=n, rows=shape, code_bytes=int(code)
    )
    yield dict(**meta, scope="all", index="", **body)
    for loop in report["loops"]:
        index = loop["index"]
        b = loop["body"]
        if (b["mat"], b["prep"], b["exp"], b["dma"], b["branches"]) == (
            192,
            1728,
            0,
            32,
            1,
        ):
            yield dict(**meta, scope="expert", index=index, **b)
        if (b["mat"], b["prep"], b["exp"], b["waits"]) in [
            (768, 1152, 1536, 12),
            (512, 772, 512, 8),
        ]:
            yield dict(**meta, scope="attention", index=index, **b)
            if b["branches"] > 1:
                yield dict(
                    **meta, scope="attention_prefix", index=index, **loop["prefix"]
                )


def run(manifest):
    root = manifest.parent
    records = json.loads(manifest.read_text())
    ids = {(r["variant"], r["q"], r["requests"]) for r in records}
    assert len(ids) == len(records)
    rows = [r for rec in records for r in row(root, rec)]
    csvout = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    csvout.writeheader()
    csvout.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    run(parser.parse_args().manifest)
