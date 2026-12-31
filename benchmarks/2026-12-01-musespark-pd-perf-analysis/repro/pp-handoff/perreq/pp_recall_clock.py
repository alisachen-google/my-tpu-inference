"""PP0 recall phase times from timestamped serving logs for the selected pod.

Point the script at a single final serving pod's log directory. Supply
--window HH:MM:SS HH:MM:SS in UTC to restrict by admission time. Times must be UTC to a whole second. The end is inclusive for that second.
If omitted the summary spans every strictly matched pull in the log. Output is aggregate.
The container log clock includes stdout buffering. The local timer overlaps
decision-to-landing. Neither clock measures isolated link time.
"""

import argparse
import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, time
from pathlib import Path
from statistics import mean, median

EVENTS = (
    "recall_offer",
    "recall_eval",
    "recall_decision",
    "recall_landed",
    "recall_done",
    "bootstrap",
    "admit",
)
LABELS = (
    "offer_to_eval",
    "eval_to_decision",
    "decision_to_land",
    "land_to_agreement",
    "agreement_to_bootstrap",
    "bootstrap_to_admit",
)


def records(folder):
    by_room = defaultdict(lambda: defaultdict(list))
    paths = sorted(folder.glob("sglang-server.0.*gz"))
    if not paths:
        raise FileNotFoundError("Expected a serving pod with rank-zero log chunks")
    for path in paths:
        with gzip.open(path, "rb") as stream:
            for line in stream:
                if b"[dram-offload-trace]" not in line or b" PP0 " not in line[:120]:
                    continue
                fields = dict(re.findall(r"(\w+)=(\S+)", line.decode(errors="ignore")))
                if "room" not in fields or "ev" not in fields:
                    continue
                when = datetime.fromisoformat(line.split(maxsplit=1)[0].decode())
                if when.tzinfo is None:
                    raise ValueError("A timezone is required in container timestamps")
                event = fields["ev"]
                if event == "recall_decision" and fields.get("decision") != "pull":
                    continue
                by_room[fields["room"]][event].append((when.timestamp(), fields))
    return by_room


def seconds(value):
    if not re.fullmatch(r"\d{2}:\d{2}:\d{2}", value):
        raise ValueError("Use HH:MM:SS in UTC")
    stamp = time.fromisoformat(value)
    return stamp.hour * 3600 + stamp.minute * 60 + stamp.second


def in_window(t, window):
    if not window:
        return True
    a, b = window
    return (t - a) % 86400 < (b - a) % 86400 + 1


def samples(by_room, window):
    for v in by_room.values():
        if any(len(v[key]) != 1 for key in EVENTS):
            continue
        if v["recall_done"][0][1].get("pulled") != "1":
            continue
        timestamps = [v[k][0][0] for k in EVENTS]
        if not in_window(timestamps[-1], window):
            continue
        gaps = [b - a for a, b in zip(timestamps, timestamps[1:])]
        if min(gaps) < 0:
            continue
        adm = v["admit"][0][1]
        old = v["recall_eval"][0][1]
        decision = v["recall_decision"][0][1]
        saved = 0
        mode = "full"
        if sum(len(v[k]) for k in ("recall_window_landed", "recall_suffix_landed")) > 1:
            continue
        if v.get("recall_window_landed"):
            mode = "window"
            saved = int(v["recall_window_landed"][0][1]["saved_full_pages"])
        elif v.get("recall_suffix_landed"):
            mode = "suffix"
            saved = int(v["recall_suffix_landed"][0][1]["skipped_pages"])
        yield dict(
            **dict(zip(LABELS, gaps)),
            received_to_bootstrap=timestamps[-2] - timestamps[0],
            ask_to_land=float(v["recall_landed"][0][1]["took"]),
            offer_eval_admit_gain=int(adm["device"])
            + int(adm["host"])
            - int(old["device"])
            - int(old["host"]),
            available_before=int(old["device"]) + int(old["host"]),
            cache_at_admit=int(adm["device"]) + int(adm["host"]),
            offered_pages=int(decision["pages"]),
            saved_full_pages=saved,
            kind=mode,
        )


def report(folder, window):
    if window is not None:
        if len(window) != 2:
            raise ValueError("Expected two UTC bounds")
        window = tuple(map(seconds, window))
    cases = records(folder)
    rows = list(samples(cases, window))
    result = {
        "matched": len(rows),
        "done_in_entire_pod": sum(
            1
            for r in cases.values()
            for _, f in r.get("recall_done", [])
            if f.get("pulled") == "1"
        ),
    }
    result["no_prefix_at_eval"] = sum(1 for r in rows if r["available_before"] == 0)
    result["by_offer_page_count"] = dict(
        below_512=sum(r["offered_pages"] < 512 for r in rows),
        at_least_512=sum(r["offered_pages"] >= 512 for r in rows),
    )
    for mode in ("all", "full", "suffix", "window"):
        subset = [r for r in rows if mode == "all" or mode == r["kind"]]
        if not subset:
            continue
        stats = {"n": len(subset)}
        for label in subset[0]:
            if label == "kind":
                continue
            x = sorted(r[label] for r in subset)
            stats[label] = [
                round(a, 4) for a in (mean(x), median(x), x[(len(x) * 9 - 1) // 10])
            ]
        result[mode] = stats
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--window", nargs=2)
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.window), indent=2))
