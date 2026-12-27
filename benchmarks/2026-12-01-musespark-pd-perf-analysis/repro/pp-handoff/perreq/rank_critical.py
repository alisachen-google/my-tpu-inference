"""Locate inter-core timing skew in decode PJRT logs.

Usage from ubench-muse: python rank_critical.py CAP NAME [NAME ...].
The last dflash2 completion aligns cores. Strict matches also require the
prior dflash2 within 3 ms. Limit the anchor to full TP0 batch samples and
the modal pair of unquant executables. Issue time is inferred from the
per-core FIFO count. Completion logs include callback and logging delay.
"""
import bisect
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import gzip
from pathlib import Path
import re
from statistics import median
import sys

from decoder_gaps import BATCH, EXE, sec

ALL = re.compile(EXE.pattern.replace(b'0x0x0_TC0', rb'(\dx\dx\d_TC\d)'))
CHRONO = (b'unquant_', b'spec_ops_L839', b'dflash_L1386', b'spec_ops_L267',
          b'tt_jit_execute_force', b'unquant_', b'dflash2_')
LABELS = ('target', 'reorg', 'spec', 'index', 'stride', 'draft', 'next')


def read_cores(args, transfers=None):
    name, role, cap, a, b = args
    prev, ends = {}, {}
    ops, steps = defaultdict(list), defaultdict(list)
    batches, raw = defaultdict(list), Counter()
    queued = defaultdict(deque)
    with gzip.open('stall/'+name+'.'+role+'.gz') as src:
        for line in src:
            if b'Decode batch' in line and b' TP0 ' in line[:55] and line.startswith(b'[20'):
                if m := BATCH.search(line):
                    batches[sec(line[12:20])].append(int(m[1]))
                    if transfers is not None:
                        transfers[sec(line[12:20])].append(int(m[2]))
                continue
            if b')Executables' not in line or not (m := ALL.match(line)):
                continue
            s = sec(m[1])
            if not a-1 <= s < b+1:
                continue
            t = s+int(m[2])*1e-6
            d = m[3]
            fifo = queued[d]
            start = m[4] == b'Start'
            before = int(m[6]) + (-1 if start else 1)
            if len(fifo) != before:
                fifo.clear()
                fifo.extend([None]*before)
            if start:
                fifo.append(t)
                continue
            issue = fifo.popleft()
            label = m[5] or b''
            ops[d].append((label, issue, t, prev.get(d, t)))
            if label.startswith(b'dflash2_'):
                uq = [op for op in ops[d] if op[0].startswith(b'unquant_')]
                if d in ends and len(uq) == 2:
                    steps[d].append((t, ends[d], (uq[0][0], uq[1][0]), ops[d]))
                raw[d,s] += 1
                ends[d] = t
                ops[d] = []
            prev[d] = t
    assert len(steps) == 8
    return steps, batches, raw


def read(args):
    name, role, cap, a, b = args
    steps, batches, raw = read_cores(args)
    order = sorted(steps)
    anchor = order[0]
    times = {k: [r[0] for r in v] for k,v in steps.items()}

    def match(d,t):
        xs = times[d]
        j,k = bisect.bisect_left(xs,t-.003), bisect.bisect_right(xs,t+.003)
        if k == j+1:
            return steps[d][j]

    sel = [r for r in steps[anchor] if a<=r[0]<b and raw[anchor,int(r[0])]>=15
           and batches[int(r[0])] and all(u==cap for u in batches[int(r[0])])]
    if not sel:
        return []
    signature = Counter(r[2] for r in sel).most_common(1)[0][0]
    # Split numbers are local to each process. Match each core to its own mode.
    full = {int(r[0]) for r in sel}
    modes = {d: Counter(v[2] for v in steps[d] if int(v[0]) in full).most_common(1)[0][0] for d in order}
    counts, last, first = Counter(), Counter(), Counter()
    samples = defaultdict(list)
    span = lambda xs: 1000*(max(xs)-min(xs))
    for t,start,sig,ops in sel:
        if sig != signature:
            continue
        u = next(r for r in reversed(ops) if r[0].startswith(b'unquant_'))
        slow = (u[2]-max(u[1] or 0, u[3])) > .005
        counts[slow,'anchors'] += 1
        row = [match(d,t) for d in order]
        if None in row:
            continue
        counts[slow,'end'] += 1
        strict = all(abs(r[1]-start)<=.003 for r in row)
        counts[slow,'strict'] += strict
        if not all(r[2]==modes[d] and len(r[3])==len(CHRONO)
                   and all(op[0].startswith(prefix) and op[1] is not None and op[1]<=op[2]
                           for op,prefix in zip(r[3],CHRONO)) for d,r in zip(order,row)):
            continue
        counts[slow,'complete'] += 1
        first_skew = 'prior' if span([r[1] for r in row])>4 else None
        for key,landmarks in zip(LABELS,zip(*(r[3] for r in row))):
            _, issue, end, prior = zip(*landmarks)
            service = [(y-max(x,z))*1000 for x,y,z in zip(issue,end,prior)]
            samples[slow,strict,key].append((span(issue),span(end),min(service),max(service),
                                            1000*(max(issue)-min(prior))))
            if slow and not first_skew and span(end)>4:
                first_skew = key
            if slow and key=='stride':
                last[strict,tuple(order[i].decode() for i,v in enumerate(end) if v>=max(end)-.001)] += 1
        if slow:
            first[strict,first_skew] += 1
    lines = [str(dict(counts)), 'first completion skew >4 ms '+str(dict(first)),
             'stride last ms '+str(last.most_common(8))]
    for slow in (False,True):
        for strict in (True,False):
            for key in LABELS:
                v = samples.get((slow,strict,key))
                if v:
                    lines.append(' '.join(map(str,(int(slow),int(strict),len(v),key,
                                 *[round(median(col),3) for col in zip(*v)]))))
    return [name+' '+role+' '+x for x in lines]


if __name__ == '__main__':
    cap = int(sys.argv[1])
    names = sys.argv[2:]
    bounds = [tuple(map(sec, Path('stall',n+'.collect.txt').read_text().split()[2:5:2])) for n in names]
    duration = 3600 if min(end-start for start,end in bounds)>=3600 else 900
    a,b = max(x for x,y in bounds)+180, min(x for x,y in bounds)+duration
    assert b>a
    print('name role slow strict n landmark issue_skew_ms end_skew_ms min_interval_ms max_interval_ms last_issue_minus_first_prior_ms')
    with ProcessPoolExecutor(4) as pool:
        for result in pool.map(read,[(n,r,cap,a,b) for n in names for r in ('decode','decode2')]):
            print(*result,sep='\n',flush=True)
