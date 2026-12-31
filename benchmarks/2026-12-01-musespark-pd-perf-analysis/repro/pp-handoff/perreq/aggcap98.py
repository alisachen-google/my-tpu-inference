import statistics as st
import sys

r = [line.split() for line in open(sys.argv[1]) if line.startswith("COST")]
for c in ("4", "5"):
    for m in ["default", "release", "cap"]:
        rows = [x for x in r if x[1] == c and int(x[2]) >= 2 and x[3] == m]
        assert len(rows) == 12
        print(
            c,
            m,
            *[round(st.median([float(x[i]) for x in rows]), 2) for i in range(4, 10)],
        )
