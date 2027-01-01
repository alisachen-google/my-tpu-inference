"""Extract static instruction counts from a TP8 target compilation.

Read only the main megakernel's final schedule. A region is the interval
from a loop header to the instruction that branches back to that header.
A region includes all paths and nested regions, so do not add the rows
together. The prefix ends before the first branch. Neither statistic is
an elapsed time, a number of executed instructions or a cycle count.
"""

import argparse
import json
import re
from pathlib import Path

PC = re.compile(r"^\s*(0x[0-9a-f]+|0)\s+([A-Z]+)?: (>*)(?: |$)")
START = re.compile(r"Start region (\d+)")
TARGET = re.compile(r"target = \$region(\d+)")
VM = re.compile(r"vmem:\[#allocation[0-9]+_spill")
SM = re.compile(r"smem:\[#allocation[0-9]+_spill")
DMA = re.compile(r"dma.hbm_to_vmem [^;]*?size_in_granules=\*/(\d+)")
STRIDED = re.compile(r"= vld \[vmem:[^;]*?ss:\$2 sm:")


def read(path, pattern="*muse_megakernel*-final_bundles.txt"):
    files = [
        p
        for p in path.glob(pattern)
        if "schedule-analysis" not in p.name
    ]
    if len(files) != 1:
        raise ValueError(f"Expected one final schedule in {path}, found {len(files)}")
    data = []
    for line in files[0].read_text().splitlines():
        m = PC.match(line)
        if not m:
            continue
        if int(m[1], 0) != len(data):
            raise ValueError("Nonconsecutive program counters")
        data.append((m[2] or "", line))
    if not data:
        raise ValueError("No bundles")
    return data


def loops(data):
    labels = {}
    links = []
    headers = set()
    for pc, (kind, line) in enumerate(data):
        if kind == "LB":
            headers.add(pc)
        for label in START.findall(line):
            if label in labels:
                raise ValueError("Duplicate region")
            labels[label] = pc
        for target in TARGET.findall(line):
            b = labels.get(target)
            if b is not None and b < pc:
                if b not in headers:
                    raise ValueError("Unexpected back edge")
                links.append((b, pc + 1))
    if headers != {r[0] for r in links} or len(links) != len(headers):
        raise ValueError("Loop header / back edge mismatch")
    return sorted(links)


def metrics(data):
    s = "\n".join(line for _, line in data)
    starts = s.count("= dma.hbm_to_vmem")
    sizes = DMA.findall(s)
    return dict(
        bundles=len(data),
        mat=s.count("= vmatmul"),
        prep=s.count("= vmatprep"),
        exp=s.count("= vexp"),
        dma=starts,
        dma_granules=sum(map(int, sizes)) if len(sizes) == starts else None,
        waits=s.count("= dma.done.wait"),
        branches=s.count("sbr."),
        vmem_spill_refs=len(VM.findall(s)),
        smem_spill_refs=len(SM.findall(s)),
        rotate=s.count("= vrot.slane"),
        combine=s.count("= vcombine."),
        stride2=len(STRIDED.findall(s)),
    )


def summarize(folder):
    data = read(folder)
    rows = []
    for i, (b, e) in enumerate(loops(data)):
        body = data[b:e]
        first = next((j for j, (_, x) in enumerate(body) if "sbr." in x), len(body))
        rows.append(
            dict(
                index=i,
                begin=b,
                end=e,
                body=metrics(body),
                prefix=metrics(body[:first]),
            )
        )
    return dict(full=metrics(data), loops=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.schedule_dir)))
