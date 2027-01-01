import csv
import sys
from collections import defaultdict


def at_speed(lines, goal, field):
    points = [(i["p90"], i[field]) for i in lines]
    values = [v for a, v in points if a >= goal]
    values.extend(
        v + (w - v) * (goal - a) / (b - a)
        for a, v in points
        for b, w in points
        if a < goal < b
    )
    if (
        not values
        or goal < min(x for x, y in points)
        or goal > max(x for x, y in points)
    ):
        return None
    return max(values)


def evaluate(path):
    groups = defaultdict(list)
    for r in csv.DictReader(open(path)):
        keys = ("name", "model", "fit", "limit")
        k = tuple(r[x] for x in keys)
        row = {x: float(y) for x, y in r.items() if x not in keys and y != ""}
        row["rate"] = 1 / row["elapsed"]
        groups[k].append(row)
    for (n, m, fit, limit), lines in groups.items():
        (y,) = [i for i in lines if i["budget"] and i["target"]]
        before = [x for x in lines if not (x["budget"] and x["target"])]
        (ctl,) = [i for i in before if i["budget"] == y["budget"]]
        (four,) = [i for i in before if i["cap"] == 4 and i["target"] == y["target"]]
        (ref,) = [
            i for i in before if i["cap"] == 5 and not i["budget"] and not i["target"]
        ]

        def gain(key):
            v = at_speed(before, y["p90"], key)
            return (100 * (y[key] / v - 1)) if v else None

        yield dict(
            name=n,
            model=m,
            fit=fit,
            limit=limit,
            n=int(y["n"]),
            missing=int(y["missing"]),
            base_p90=ref["p90"],
            budget_p90=ctl["p90"],
            floor_p90=y["p90"],
            delta_p90=y["p90"] - ctl["p90"],
            relative_budget=100 * (ctl["elapsed"] / y["elapsed"] - 1),
            relative_four=100 * (four["elapsed"] / y["elapsed"] - 1),
            outside=y["outside"],
            under=y["under"],
            hull_wall=gain("rate"),
            hull_busy=gain("per_busy"),
            diff_wait99=y.get("wait99", 0) - ctl.get("wait99", 0)
            if "wait99" in y
            else None,
        )


if __name__ == "__main__":
    out = None
    for file in sys.argv[1:]:
        for y in evaluate(file):
            if out is None:
                out = csv.DictWriter(
                    sys.stdout, fieldnames=list(y), lineterminator="\n"
                )
                out.writeheader()
            out.writerow(
                {k: round(v, 4) if isinstance(v, float) else v for k, v in y.items()}
            )
