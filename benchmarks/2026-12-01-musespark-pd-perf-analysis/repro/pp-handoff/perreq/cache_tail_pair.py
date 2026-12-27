"""Compare cache misses in AgentX on common turns. All output is aggregate.
Use from the benchmark folder with reference and candidate names. Account for
input length variation explicitly. Equal lengths need not imply equal content.
"""
import json
from pathlib import Path
from statistics import mean
import sys

from streamcheck import percentile


def read(name):
    rows = {}
    with Path("perreq", name+".jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            d = row["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            key = tuple(d[k] for k in ("conversation_id", "turn_index", "source_trace_id",
                                        "source_outer_idx", "agent_depth"))
            assert key not in rows
            m = row["metrics"]
            values = [(m.get(k) or {}).get("value") for k in
                      ("input_sequence_length", "usage_prompt_cache_read_tokens",
                       "time_to_first_token", "output_sequence_length")]
            if None in values:
                continue
            size, cached, ttft, output = values
            assert 0 <= cached <= size
            rows[key] = size, size - cached, ttft / 1000, output
    return rows


def compare(a, b):
    common = [(a[k], b[k]) for k in a.keys() & b.keys() if a[k][3] == b[k][3]]
    for floor in (0, 400000):
        rows = [(x, y) for x, y in common if x[0] >= floor]
        if not rows:
            continue
        print('minimum reference tokens',floor,'pairs',len(rows))
        print('subset n mean_miss_ref mean_miss_pp net_extra_tokens ttft_ref_s ttft_pp_s')
        def group(name, group_rows):
            if group_rows:
                x, y = zip(*group_rows)
                print(name, len(x), *(round(mean(r[1] for r in v)) for v in (x,y)),
                      sum(v[1]-u[1] for u,v in group_rows),
                      *(round(mean(r[2] for r in v), 3) for v in (x,y)))
        group('all', rows)
        group('same_length', [(x,y) for x,y in rows if x[0] == y[0]])
        group('within_64', [(x,y) for x,y in rows if abs(x[0]-y[0]) <= 64])
        group('both_at_most_4K', [(x,y) for x,y in rows if max(x[1],y[1]) <= 4096])
        for lo,hi in ((-float('inf'),-65536),(-65536,-4096),(-4096,4097),
                      (4097,65537),(65537,float('inf'))):
            group(f'delta[{lo},{hi})', [(x,y) for x,y in rows if lo <= y[1]-x[1] < hi])
        gains = sorted([y[1]-x[1] for x,y in rows if y[1]>x[1]],reverse=True)
        print('positive delta n, sum, top10, top20, p50, p95', len(gains), sum(gains),
              sum(gains[:10]),sum(gains[:20]),percentile(gains,50),percentile(gains,95))


if __name__ == "__main__":
    compare(*map(read,sys.argv[1:]))
