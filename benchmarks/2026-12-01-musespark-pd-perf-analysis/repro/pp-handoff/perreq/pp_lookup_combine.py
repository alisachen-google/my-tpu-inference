import csv
import statistics as st
import sys
from pathlib import Path


def combine(source):
    data = {}
    for n in range(3):
        file = source if source.is_file() else source / f"measure{n}.csv"
        with file.open() as f:
            rows = [r for r in csv.DictReader(f) if r.get("series", str(n)) == str(n)]
            assert len(rows) == 48
            for row in rows:
                key = row["tokens"], row["share"], row["match"], row["arm"]
                data.setdefault(key, []).append(row)
    assert len(data) == 48 and all(len(v) == 3 for v in data.values())
    for k, rows in data.items():
        times = [float(r["median_us"]) for r in rows]
        peaks = [int(r["peak"]) for r in rows]
        yield dict(
            tokens=k[0],
            share=k[1],
            match=k[2],
            arm=k[3],
            best_us=min(times),
            median_us=st.median(times),
            worst_us=max(times),
            peak_bytes=st.median(peaks),
        )


if __name__ == "__main__":
    rows = list(combine(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
