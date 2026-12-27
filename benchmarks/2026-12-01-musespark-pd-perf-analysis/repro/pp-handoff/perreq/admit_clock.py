"""Approximate first-token paths from PP0 diagnostics and row holds.

Use SP and PP run names in that order. Times from admission logs have 1 s
granularity. Describe group means only, with a half-second midpoint correction
and common-clock assumption. Row hold can extend past first token delivery.
Use only uniquely matched client/engine records, including disambiguation in
the reverse direction. Exclude later chunks. Print no request identifiers.
"""
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
import re
import sys
from statistics import mean
from cache_tail_pair import read


def events(n):
    admissions = defaultdict(list)
    releases = {}
    seen = set()
    diag = re.compile(r"Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s .*?host_loaded=(\d+) prefix=(\d+) uncached=(\d+)")
    release = re.compile(r"row released rid=(\S+) ok: launch->result ([\d.]+) ms, result->release ([\d.]+) ms")
    with gzip.open(Path("stall", n + ".prefill.gz"), "rt", errors="replace") as f:
        for line in f:
            if " PP0 " not in line[:50]:
                continue
            if "Recompute diag:" in line and (m := diag.search(line)) and m[1] not in seen:
                h, mi, s = map(int, line[12:20].split(":"))
                clock = h * 3600 + mi * 60 + s + .5
                admissions[int(m[2])].append((clock, m[1], float(m[3]), int(m[4]), int(m[6])))
                seen.add(m[1])
            if "row released" in line and (m := release.search(line)):
                releases[m[1]] = float(m[2])/1e3, float(m[3])/1e3
    return admissions, releases


def join(a,b):
    x,y = read(a), read(b)
    common = {k for k in x.keys() & y.keys() if x[k][3] == y[k][3]}
    admissions, releases = events(b)
    edges = defaultdict(list)
    counts = Counter()
    with Path("perreq", b+".jsonl").open() as f:
        for line in f:
            o = json.loads(line)
            d = o["metadata"]
            if d["benchmark_phase"] != "profiling" or d.get("was_cancelled"):
                continue
            k = tuple(d[z] for z in ("conversation_id","turn_index","source_trace_id","source_outer_idx","agent_depth"))
            if k not in common:
                continue
            t = d["request_start_ns"] / 1e9 % 86400
            for u, rid, wait, host, new in admissions[o["metrics"]["usage_prompt_tokens"]["value"]]:
                before = (u - t + 43200) % 86400 - 43200
                if -.65 <= before <= y[k][2]+.65 and abs(new-y[k][1]) <= 64:
                    edges[k].append((rid, before, wait, host, new))
                    counts[rid] += 1
    rows = []
    for k,candidates in edges.items():
        if len(candidates) != 1:
            continue
        rid,before,wait,host,new = candidates[0]
        if counts[rid] != 1 or rid not in releases:
            continue
        compute, after = releases[rid]
        rows.append((x[k][0],x[k][1],new,host,x[k][2],y[k][2],y[k][2]-x[k][2],before,wait,compute,after,y[k][2]-before-compute))
    print(b, "common",len(common),"PP0 first admissions",sum(map(len,admissions.values())),"matched",len(rows))
    return rows


def summarize(rows):
    print("group n isl newSP newPP hostPP ttftSP ttftPP diff to_admit incl_wait launch_result result_release ttft_minus_to_admit_minus_launch_result")
    def show(label, subset):
        if subset:
            print(label,len(subset),*[round(mean(c),3) for c in zip(*subset)])
    show("all",rows)
    for a,b in ((0,1024),(1024,4096),(4096,16384),(16384,2000000)):
        show("new"+str(a),[r for r in rows if a<=r[2]<b])
    for size in (0,128000,256000,400000):
        upper = {0:128000,128000:256000,256000:400000,400000:2000000}[size]
        for host in (False,True):
            show(("load" if host else "device")+str(size),[r for r in rows if size<=r[0]<upper and (r[3]>0)==host and max(r[1],r[2])<=4096])


if __name__=="__main__":
    summarize(join(*sys.argv[1:]))
