"""Check matched CPU Pallas reports without comparing nondeterministic log lines."""

import argparse
import csv
from pathlib import Path
import re
import sys
from ast import literal_eval

DENSE = re.compile(
    r"^dense (\d+) min_cos=([\d.e+\-]+) max_relative=([\d.e+\-]+) cos=(.+)$", re.M
)
OUTPUT = re.compile(r"^(\d+) (\[[\d, ]+\]) (\(\d+, 1024\)) ([0-9a-f]{64})$", re.M)


def read(path, n):
    text = path.read_text()
    dense = DENSE.findall(text)
    out = OUTPUT.findall(text)
    if len(dense) != n or len(out) != n:
        raise ValueError(f"Incomplete reference comparisons in {path}")
    for idx, (d, o) in enumerate(zip(dense, out, strict=True)):
        if int(d[0]) != idx or int(o[0]) != idx:
            raise ValueError("Unmatched dense reference")
    return dense, out


def compare(name, q, batch, n, parent, candidate):
    left = read(parent, n)
    right = read(candidate, n)
    if left != right:
        raise ValueError(f"Mismatch between {parent} and {candidate}")
    dense, out = left
    for i, (d, o) in enumerate(zip(dense, out, strict=True)):
        live = batch if i < 6 else max(1, batch - (i - 5))
        if literal_eval(o[2]) != (q * live, 1024) or len(d[3].split(",")) != live:
            raise ValueError("Wrong live count")
        if not (0.999 <= float(d[1]) <= 1.00001 and 0 <= float(d[2]) <= 0.05):
            raise ValueError(
                "Dense reference comparison outside the diagnostic tolerance"
            )
    return dict(
        test=name,
        q=q,
        requests=batch,
        cases=n,
        live_rows=sum(literal_eval(o[2])[0] for o in out),
        min_cos=min(float(d[1]) for d in dense),
        max_relative=max(float(d[2]) for d in dense),
        matching_digests=n,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", nargs="+", help="label,q,batch,count,parent,candidate")
    data = []
    seen = set()
    for value in parser.parse_args().spec:
        tag, q, n, count, parent, candidate = value.split(",")
        if tag in seen or Path(parent).samefile(Path(candidate)):
            parser.error(f"Duplicate or self comparison {tag}")
        seen.add(tag)
        data.append(
            compare(tag, int(q), int(n), int(count), Path(parent), Path(candidate))
        )
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)


if __name__ == "__main__":
    main()
