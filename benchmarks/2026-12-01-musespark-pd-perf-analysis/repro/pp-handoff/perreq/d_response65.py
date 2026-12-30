"""Length limits for reuse of a previous response in TPU decode KV.

Inputs are private. Rows here are request-page opportunities, not distinct
pages or proof of residency. D may have computed fewer tokens than billed
(unfinished last token, speculative rejection, bigram shift). A full page
aligned at the end of the visible sequence is an optimistic upper bound.
Require an explicit D prefix log as evidence for any positive hit.
"""

import argparse
from collections import Counter
import json
import re
from pathlib import Path

from reload53 import analyze


def boundary(prompt, out, next_prompt, held, page, window):
    """Ask which prompt/response boundaries are even reachable on this turn."""
    assert min(prompt, out, next_prompt, held, window) >= 0 and page > 0
    assert held % page == 0 and held <= next_prompt
    before = prompt // page
    after = -(-prompt // page)
    stop = (prompt + out) // page
    limit = max(0, next_prompt - window) // page
    hit = held // page
    return Counter(
        pairs=1,
        positive=int(held > 0),
        prompt=prompt,
        output=out,
        prefix=held,
        input_pages=before,
        mixed_pages=int(before < after <= stop),
        response_pages=max(stop - after, 0),
        response_turns=int(stop > after),
        headroom=int(limit > before),
        exposed_turns=int(min(stop, limit) > after),
        exposed_pages=max(0, min(stop, limit) - after),
        mixed_or_response=int(hit > before),
        cross_tokens=min(out, max(0, held - prompt)),
        held_response_turns=int(min(stop, hit) > after),
        held_response_pages=max(0, min(stop, hit) - after),
        beyond_response=int(held > prompt + out),
        above_limit=int(hit > limit),
        above_limit_if_one_more=int(held > max(0, next_prompt - window - 1)),
    )


def pp_admit(folder):
    """Use stage-zero admission, separate from the client metric max(P, D)."""
    rx = re.compile(r"ev=admit room=(\d+) sid=\S+ prompt=(\d+) device=(\d+) host=(\d+)")
    found = {}
    for f in folder.glob("*-prefill-*.part"):
        with f.open(errors="replace") as fp:
            for text in fp:
                if "ev=admit " not in text:
                    continue
                m = rx.search(text)
                if not m:
                    continue
                room = m[1]
                found[room] = (
                    (int(m[2]), int(m[3]), int(m[4])) if room not in found else None
                )
    return found


def totals(rows, holds, decisions, page=256, window=2047, admissions=None):
    out = Counter()
    dest = {}
    seen = set()
    prev = {}
    for row in sorted(rows, key=lambda x: x["metadata"]["request_start_ns"]):
        d = row["metadata"]
        if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
            continue
        out["scored"] += 1
        s = d["request_start_ns"]
        r = decisions.get(s / 1e9)
        cid = d["x_correlation_id"]
        if not r:
            out["no_route"] += 1
            prev.pop(cid, None)
            continue
        k = str(r["room"])
        assert k not in seen
        seen.add(k)
        m = row["metrics"]
        p = int(m["usage_prompt_tokens"]["value"])
        o = int(m["usage_completion_tokens"]["value"])
        assert p == m["input_sequence_length"]["value"]
        assert o == m["output_sequence_length"]["value"]
        x = r["decision"]
        held = 0
        if k in holds:
            i, _, held, pages = holds[k]
            assert held > 0 and held % page == 0
            assert dest.setdefault(x, i) == i
            out["logged"] += 1
            out["size_ok"] += int(p <= held + pages * page < p + page)
        old = prev.get(cid)
        same = bool(old and old[0] <= s and old[1] == x)
        client_hit = int(
            (m.get("usage_prompt_cache_read_tokens") or {}).get("value") or 0
        )
        assert 0 <= client_hit <= p
        pp = (admissions or {}).get(k)
        p_hit = None
        if pp and pp[0] == p:
            p_hit = sum(pp[1:])
            assert 0 <= p_hit <= p
            out["admit"] += int(held > 0)
            out["matched"] += 1
            out["total_p"] += p
            out["p_hit"] += p_hit
            out["d_hit"] += held
            out["both"] += min(p_hit, held)
            out["neither"] += p - max(p_hit, held)
            out["d_beats_p"] += int(held > p_hit)
            out["d_extra"] += max(0, held - p_hit)
            out["p_extra"] += max(0, p_hit - held)
            out["client_is_max"] += int(client_hit == max(p_hit, held))
            end = max(0, p - window) // page * page
            spare = max(0, min(end, p_hit) - held)
            out["p_before_window"] += spare
            out["p_no_hold"] += spare * int(not held)
            out["p_same"] += spare * int(same)
            out["p_same_zero"] += spare * int(same and not held)
            out["p_prev"] += (
                max(0, min(end, p_hit, old[2] // page * page) - held) if same else 0
            )
            out["p_same_big"] += spare * int(same and p - held >= 65536)
            out["p_switch"] += spare * int(bool(old and old[0] <= s and old[1] != x))
            out["p_big"] += spare * int(p - held >= 65536)
            out["p_both"] += int(p_hit == held)
            out["d_only_prompt_work"] += (
                min(max(0, held - p_hit), max(0, old[2] - p_hit)) if same else 0
            )
        elif not pp:
            out["no_admit"] += 1
        else:
            out["misaligned"] += 1
        if old and old[0] <= s:
            if old[1] == x:
                bound = boundary(*old[2:], p, held, page, window)
                if bound["mixed_or_response"]:
                    out["cross_admit"] += int(p_hit is not None)
                    out["also_at_p"] += int(p_hit is not None and p_hit >= held)
                    out["one_more"] += int(held == old[2] + 1)
                    if bound["held_response_pages"]:
                        out["response_also_at_p"] += int(
                            p_hit is not None and p_hit >= held
                        )
                out.update(bound)
            else:
                out["moved"] += 1
        prev[cid] = (d["request_end_ns"], x, p, o)
    assert len(set(dest.values())) == len(dest)
    return out


def run(name, args):
    _, client, holds, decisions = analyze(name, args.scratch, args.events)
    with client.open() as f:
        return totals(
            map(json.loads, f),
            holds,
            decisions,
            args.page,
            args.window,
            pp_admit(args.events / name),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--events", type=Path, required=True)
    ap.add_argument("--page", type=int, default=256)
    ap.add_argument("--window", type=int, default=2047)
    args = ap.parse_args()
    for n in args.names:
        print(n, json.dumps(run(n, args), sort_keys=True), flush=True)
