"""How many TP0 seconds might a soft decode prefix reserve affect?

Use one sample-second per clock second with TP0 data. The usage is
rounded and omits reservation deductions. The waiting count includes
requests without input and there may already be other limits. This is
a pressure proxy without causal timing or admission feedback.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import gzip,re,sys
from collections import Counter
from metadata_cap import role_data,sec

def run(p):
    n,r,cap=p
    path=Path('stall',n+'.'+r+'.gz')
    if not path.exists():return
    s,e=map(sec, Path('stall',n+'.collect.txt').read_text().split()[2:5:2])
    pool=context=None
    for line in gzip.open(path):
        if b'max_total_num_tokens=' in line and (m:=re.search(rb'max_total_num_tokens=(\d+),.*?context_len=(\d+)',line)):
            pool,context=map(int,m.groups())
            break
    assert pool and context
    t=Counter()
    for i,rows in role_data(path).items():
        if not s<=i<min(s+3600,e):continue
        for running,used,pre,moving,ready in rows:
            wt=1/len(rows)
            t['observed']+=wt
            if used*pool < pool-context or moving<cap:continue
            t['exposed']+=wt
            if pre:
                t['queued']+=wt
                t['count']+=wt*pre
                if running==cap:t['full']+=wt
                if moving<2*cap and running+moving+ready<cap*3:t['space']+=wt
                if running<cap//2:t['starved']+=wt
    return (n,r,pool,context,*(round(t[k],1) for k in ['observed','exposed','queued','count','full','space','starved']))

if __name__=='__main__':
    print('name role pool context observed pressure waiting queued_req_s full spare_rows under_half')
    cases=[(x.split(':')[1],r,int(x.split(':')[0]))for x in sys.argv[1:]for r in ('decode','decode2')]
    with ProcessPoolExecutor(4)as pool:
        for row in pool.map(run,cases):
            if row:print(*row,flush=True)
