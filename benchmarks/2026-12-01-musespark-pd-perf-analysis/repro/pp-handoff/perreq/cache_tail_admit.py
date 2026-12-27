"""For a matched-turn miss regression, examine the candidate prefill admission.
Join by prompt length, client time window and final cache counts. Keep only a
unique admission for a turn. All output is aggregate, including unmatched counts.
"""
import collections
import gzip
import json
import re
import sys
from pathlib import Path
from cache_tail_pair import read


def first_admissions(run):
    rows = collections.defaultdict(list)
    seen = set()
    expr = re.compile(r'\[(?:\d+-){2}\d+ (\d+):(\d+):(\d+) PP0 [^\]]*\] Recompute diag: rid=(\S+)')
    with gzip.open(Path("stall",run+".prefill.gz"),"rt",errors="replace") as f:
        for line in f:
            if "Recompute diag:" not in line:
                continue
            m = expr.match(line)
            if not m or m[4] in seen:
                continue
            seen.add(m[4])
            d = {k:int(v) for k,v in re.findall(r'(\w+)=(\d+)(?=\s|$)',line)}
            d['clock'] = 3600*int(m[1])+60*int(m[2])+int(m[3])
            rows[d['isl']].append(d)
    return rows


def check(ref, pp):
    x, y = read(ref), read(pp)
    target = {k for k in x.keys() & y.keys() if x[k][3]==y[k][3] and y[k][1]-x[k][1]>65536}
    admissions = first_admissions(pp)
    print("PP first admissions",sum(map(len,admissions.values())))
    picked = []
    with Path("perreq",pp+".jsonl").open() as f:
        for line in f:
            obj = json.loads(line)
            d = obj["metadata"]
            if d['benchmark_phase']!='profiling' or d.get('was_cancelled'):
                continue
            k = tuple(d[z] for z in ("conversation_id","turn_index","source_trace_id","source_outer_idx","agent_depth"))
            if k not in target:
                continue
            size = obj['metrics']['usage_prompt_tokens']['value']
            start = d['request_start_ns']/1e9 % 86400
            rows = [r for r in admissions.get(size,[])
                    if start-2<=r["clock"]<=start+y[k][2]+2 and abs(r["uncached"]-y[k][1])<=64]
            if len(rows)==1:
                picked.append((k,rows[0]))
    for floor in (0,400000):
        keys = [k for k in target if x[k][0]>=floor]
        rows = [(k,r) for k,r in picked if x[k][0]>=floor]
        print("floor",floor,"candidates",len(keys),"matched",len(rows))
        totals = collections.Counter()
        for k,r in rows:
            cached = y[k][0]-y[k][1]
            gap = y[k][1]-x[k][1]
            diff = min(gap,max(0,r["full_kv_hit"]-cached))
            totals["net_miss_tokens"] += gap
            totals["full_present_but_unused"] += diff
            totals["full_unavailable"] += gap-diff
            totals["full_present_gt64k"] += int(diff>65536)
            totals["less_than_1k_full"] += int(r["full_kv_hit"]<1024)
            totals["promise_gt_loaded"] += int(r["host_promised"]>r["host_loaded"])
        print(dict(totals))


if __name__=="__main__":
    check(*sys.argv[1:])
