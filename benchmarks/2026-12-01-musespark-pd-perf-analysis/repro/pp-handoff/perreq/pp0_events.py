"""Extract the first prefill program on each of eight Perfetto tracks.
Input is the CDK flat array of scalar JSON events. Accept matched records only.
"""

import csv
import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path


def batches(src):
    carry = b""
    with gzip.open(src, "rb") as stream:
        while block := stream.read(4 << 20):
            events = (carry + block).split(b"},{")
            carry = events.pop()
            for row in events:
                if (
                    b"server-0-0-" not in row
                    or b"unquant_" not in row
                    or b"Compile:" in row
                ):
                    continue
                d = json.loads(b"{" + row.lstrip(b"[{") + b"}")
                if d["ph"] != "X" or not re.fullmatch(
                    r"unquant_L\d+_split\d+_fwd", d["name"]
                ):
                    continue
                yield d
        if (
            b"server-0-0-" in carry
            and b"unquant_" in carry
            and b"Compile:" not in carry
        ):
            d = json.loads(b"{" + carry.rstrip(b"}]\n ") + b"}")
            if d["ph"] == "X" and re.fullmatch(r"unquant_L\d+_split\d+_fwd", d["name"]):
                yield d


if __name__ == "__main__":
    name = sys.argv[1]
    counts = Counter()
    writer = csv.writer(sys.stdout)
    writer.writerow(("track", "at", "ms"))
    for e in batches(Path("stall", name + ".trace.json.gz")):
        counts[e["tid"]] += 1
        writer.writerow(
            (e["tid"], (int(e["ts"]) % 86400000000) / 1e6, int(e["dur"]) / 1e3)
        )
    print(counts, file=sys.stderr)
