"""Filter the levers sweep before publishing timing aggregates."""

import csv
import sys
from pathlib import Path

STYLES = ("naive", "lane", "mobile", "tight", "early")


def view(root):
    def read(file):
        with file.open() as f:
            return list(csv.DictReader(f))

    def select(r, ref):
        same = (
            r["name"] == ref["name"]
            and r["style"] == ref["style"]
            and r["mode"] == ref["mode"]
        )
        assert same
        keys = (
            ("p90", "total", "output", "mid_total", "mid_p90")
            if "saved" in r
            else ("p90_by_horizon", "by_horizon", "output_by_horizon")
        )
        out = {
            f"delta_{k}": round(100 * (float(r[k]) / float(ref[k]) - 1), 6)
            for k in keys
        }
        return {**r, **out}

    for n in (76, 84, 70, 62):
        a = read(root / f"admit{n}.csv")
        assert len(a) == 60
        for r in a:
            if r["mode"] == "barrier":
                (v,) = [
                    p
                    for p in a
                    if p["style"] == r["style"]
                    and p["mode"] == r["mode"]
                    and p["budget"] == "0"
                ]
                yield "admit", select(r, v)
        for style in STYLES:
            rows = read(root / f"{style}{n}.csv")
            modes = sorted({r["mode"] for r in rows})
            assert len(modes) == (3 if style in ("lane", "mobile") else 1)
            for m in modes:
                part = [r for r in rows if r["mode"] == m]
                start = part[0]
                assert len(part) == 71 + int(start["cap"]) * 2
                assert float(start["saved"]) == float(start["earlier"]) == 0
                for r in part:
                    speed, shift = float(r["saved"]), float(r["earlier"])
                    measured = r["only_row"] in ("0", r["cap"])
                    if not measured:
                        continue
                    if (
                        r["stage"] == "target"
                        and r["only_row"] == "0"
                        and r["part"] == "all"
                        and shift == 0
                        and speed in (0, 0.001, 0.05, 0.1, 0.15)
                    ):
                        yield "component", select(r, start)
                    elif style in ("lane", "mobile") and speed == 0.1 and shift == 0:
                        yield "component", select(r, start)
                    elif (
                        style in ("lane", "mobile")
                        and m == "barrier"
                        and shift == 0.1
                        and speed in (0, 0.1)
                    ):
                        yield "component", select(r, start)


def main():
    root = Path(sys.argv[1])
    item = sys.argv[2]
    assert item in ("admit", "component")
    writer = None
    for t, r in view(root):
        if t != item:
            continue
        if writer is None:
            writer = csv.DictWriter(sys.stdout, list(r), lineterminator="\n")
            writer.writeheader()
        writer.writerow(r)


if __name__ == "__main__":
    main()
