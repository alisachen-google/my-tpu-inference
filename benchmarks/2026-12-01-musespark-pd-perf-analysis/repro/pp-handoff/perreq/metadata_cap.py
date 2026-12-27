"""Estimate the overlap of a full metadata pool and a preallocation backlog.
Count only observed engine seconds. A full queue need not be the sole limit.
"""
from collections import Counter,defaultdict
import concurrent.futures as cf
from pathlib import Path
import statistics as st
import subprocess as sp
import os
import re
import sys

def sec(t):
    return int(t[:2])*3600+int(t[3:5])*60+int(t[6:8])

def role_data(path):
    rows=defaultdict(list)
    pat=re.compile(rb'#running-req: (\d+),.*?full token usage: ([\d.]+),.*?#prealloc-req: (\d+), #transfer-req: (\d+).*?#queue-req: (\d+)')
    with sp.Popen(['gzip','-dc',path],stdout=sp.PIPE) as z:
        with sp.Popen(['grep','-aF','Decode batch,'],stdin=z.stdout,stdout=sp.PIPE,env={**os.environ,'LC_ALL':'C'}) as g:
            z.stdout.close()
            for line in g.stdout:
                if not line.startswith(b'[20') or b' TP0 ' not in line[:55]:
                    continue
                match=pat.search(line)
                assert match
                rows[sec(line[12:20])].append(tuple(map(float,match.groups())))
            assert not g.wait() and not z.wait()
    return rows

def analyze(n,cap):
    a,b=map(sec,Path('stall',n+'.collect.txt').read_text().split()[2:5:2])
    assert a < b
    files=[Path('stall',n+'.'+role+'.gz') for role in ('decode','decode2')]
    with cf.ThreadPoolExecutor(2) as ex:
        samples=list(ex.map(role_data,[f for f in files if f.exists()]))
    totals=Counter()
    peaks=Counter()
    for observations in samples:
        for second, group in observations.items():
            if not a<=second<min(b,a+3600):
                continue
            for running,full,waiting,sending,ready in group:
                w=1/len(group)
                totals['seconds']+=w
                totals['waiting_req_s']+=waiting*w
                peaks[int(sending)]+=w
                if waiting:
                    totals['waiting']+=w
                    if sending==2*cap:
                        totals['at_cap']+=w
                        totals['at_cap_req_s']+=waiting*w
                        free=3*cap-running-sending-ready
                        if free>0 and full<.9:
                            totals['headroom']+=w
                            totals['headroom_req_s']+=w*min(free,waiting)
                            if running<cap and ready==0:
                                totals['starved']+=w
                                totals['potential_seat_s']+=w*min(free,waiting,cap-running)
                    elif running+ready+sending>=3*cap:
                        totals['row_cap']+=w
                    elif full>=.9:
                        totals['full90']+=w
    print(n,'peak',max(peaks),'last four',[(i,round(peaks[i])) for i in range(max(peaks)-3,max(peaks)+1)],flush=True)
    print({k:round(v,1) for k,v in totals.items()},'share backlog %',round(100*totals['at_cap_req_s']/max(1,totals['waiting_req_s']),1),'possible seats %',round(100*totals['potential_seat_s']/(cap*totals['seconds']),2),flush=True)
if __name__=='__main__':
    for n in sys.argv[2:]:
        analyze(n,int(sys.argv[1]))
