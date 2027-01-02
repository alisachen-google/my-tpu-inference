"""Verify the SP+EP secondary list against the full dashboard snapshot."""

from decimal import Decimal
from pp8_curve_top2 import rows, winners


def check():
    source = list(rows("SPEP_SHEET_JAN02.csv"))
    selected = list(rows("SPEP_CURVE_STACKS_JAN02.csv"))
    for (lb, rank, count, job), actual in zip(winners(source), selected, strict=True):
        expected = dict(
            job,
            lower=str(lb),
            upper=str(lb + 50),
            rank=str(rank),
            candidates=str(count),
        )
        for field, value in expected.items():
            if actual[field] != value:
                raise ValueError(f"{job['job']} mismatch in {field}")
        if int(actual["active"]) != 4 * (int(actual["P"]) + int(actual["D"])):
            raise ValueError("Wrong active chip count")
        if int(actual["reserved"]) < int(actual["active"]):
            raise ValueError("Actual allocation below active chips")
        if actual["transfer_cap"] == "0" and int(actual["pr3157_split_slots"]):
            raise ValueError("Split slots attributed to an unlimited transfer pool")
        if actual["policy"] != "lpf" and int(actual["pr3156_bounded_lpf"]):
            raise ValueError("LPF attribution without LPF")
    print(
        len(source),
        "jobs",
        sum(
            Decimal(r["seconds"]) >= 3599 and int(r["error_drops"]) == 0 for r in source
        ),
        "eligible",
        len(selected),
        "selected",
    )
    for key in list(selected[0])[list(selected[0]).index("pr3116_table") :]:
        print(key, sum(int(r[key]) for r in selected))


if __name__ == "__main__":
    check()
