"""Audit overlapping completion and admission windows on local AgentX exports."""
import argparse
import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path


def events(path):
    rows = []
    with path.open("rb") as f:
        for line in f:
            a = json.loads(line)
            z = a["metadata"]
            if z["benchmark_phase"] != "profiling" or z["was_cancelled"]:
                continue
            assert not a.get("error")
            metrics = a["metrics"]
            i, o, t = [metrics[key]["value"] for key in
                       ("input_sequence_length", "output_sequence_length", "time_to_first_token")]
            itl = metrics.get("inter_token_latency", {}).get("value", 0)
            rows.append((z["request_start_ns"], z["request_end_ns"], i, o, t, itl))
    return rows


def stats(rows, seconds, chips):
    itls = sorted(x[5] for x in rows if x[5] > 0)
    assert itls and seconds > 0
    q = .9*(len(itls)-1)
    k = int(q)
    p90 = 1000/(itls[k]*(1-(q-k)) + itls[math.ceil(q)]*(q-k))
    return dict(n=len(rows), total=sum(x[2]+x[3] for x in rows)/seconds/chips,
                output=sum(x[3] for x in rows)/seconds/chips, p90=p90,
                ttft_ms=statistics.mean(x[4] for x in rows))


def main(profiles, base, out):
    rows = []
    with (base / "PP8_PROFILE_JAN02.csv").open() as f:
        meta = {i["name"]: i for i in csv.DictReader(f)}
    for cohort in (("bz76", "mz76"), ("ar38", "nr76", "cr114")):
        names = ["ex31-pp"+tag+"-1" for tag in cohort]
        data = {n: events(profiles / (n+".jsonl")) for n in names}
        times = [min(t[0] for t in z) for z in data.values()]
        lo = max(times)
        hi = min(times) + 1200*10**9
        for name, z in data.items():
            m = meta[name]
            chips = int(m["active"])
            a = stats(z, float(m["seconds"]), chips)
            assert a["n"] == int(m["success"]) and int(m["errors"]) == 0
            for field in ("total", "output", "p90", "ttft_ms"):
                assert abs(a[field]-float(m[field])) < .02, (name, field)
            for ix, clock in ((1, "complete"), (0, "start")):
                part = [x for x in z if lo <= x[ix] < hi]
                s = (hi-lo)/1e9
                row = {"name": name, "clock": clock, "seconds": round(s, 6)}
                for key, ts in (("from",lo),("until",hi)):
                    row[key] = datetime.fromtimestamp(ts/1e9, timezone.utc).isoformat()
                row.update({k: round(v, 6) for k, v in stats(part, s, chips).items()})
                rows.append(row)
    with out.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profiles", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.profiles, Path(__file__).resolve().parents[3], a.out)
