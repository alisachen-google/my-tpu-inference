import json
import sys
from collections import Counter, defaultdict

groups = defaultdict(list)
for f in sys.argv[1:]:
    for line in open(f):
        if line.startswith('{"run"'):
            d = json.loads(line)
            groups[(d["run"], d["ratio"], d["ps"])].append(d)
print(
    "run ratio ps incoming actual % err exact n heavy actual w_peak full_peak f_excess w_excess collat keep -keep% less more"
)
for key, g in sorted(groups.items()):
    if len(g) != 2:
        continue
    d1, d2 = g
    assert d1["group"] != d2["group"]
    a = Counter(d1["a"]) + Counter(d2["a"])
    b = Counter(d1["b"]) + Counter(d2["b"])
    print(
        key[0],
        *key[1:],
        a["incoming"],
        a["actual"],
        round(100 * (a["incoming"] / a["actual"] - 1), 2),
        a["abs_err"],
        a["exact"],
        a["requests"],
        a["large"],
        a["actual_large"],
        max(x["a"]["w_peak"] for x in g),
        max(x["a"]["f_peak"] for x in g),
        a["f_excess"],
        a["w_excess"],
        a["collateral"],
        b["incoming"],
        round(100 * (1 - b["incoming"] / a["incoming"]), 3),
        sum(x["benefit"][0] for x in g),
        sum(x["cost"][0] for x in g),
    )
