"""Attribute long-context PP latency without emitting request data. PP0 batch logs have second resolution.
The joined client and server samples can differ. The row subset requires a Recompute diagnostic (at least 4096 uncached tokens) and a release with the same server request identifier. Bootstrap to first checkpoint includes prefill work.
"""
import afteradmit as aa
from pathlib import Path
import json,re,gzip,statistics as st,sys

def show(name,lo=300,hi=675):
    t0=aa.sec(json.loads(Path('stall',name+'.digest.json').read_text())['time'].split()[1])
    c,_,total=aa.rows(name)
    stamp={};rows=[]
    for line in gzip.open(Path('stall',name+'.prefill.gz'),'rt',errors='ignore'):
        if ' PP0 ' not in line[:50] or not line.startswith('[20'):continue
        t=aa.sec(line[12:20])-t0
        if m:=re.search(r'Recompute diag: rid=(\S+) isl=(\d+) waited=([.\d]+)s .*?host_loaded=(\d+) .*?uncached=(\d+)',line):
            stamp.setdefault(m[1],(int(m[2]),t,float(m[3]),int(m[4]),int(m[5])))
        if m:=re.search(r'row released rid=(\S+) ok: launch->result ([\d.]+) ms, result->release ([\d.]+) ms, hold ([\d.]+)',line):
            if m[1] in stamp: rows.append(stamp.pop(m[1])+tuple(float(v)*.001 for v in m.groups()[1:]))
    print(name,'checkpoint matches',len(c),'of',total,'PP0 rows matched',len(rows))
    print('Input lower bound | N | to end bootstrap / to first checkpoint / after (s), mean host tokens | N rows | waited, host, new, launch-result s, result-release s, hold s, prompt length times hold, share (%) in this subset')
    measured=[v for v in rows if lo<=v[1]<hi]
    pool=sum(v[0]*v[-1]for v in measured)
    for a,b in ((0,64000),(64000,128000),(128000,256000),(256000,400000),(400000,1e8)):
        group=[v for v in c if lo<=v['s']-t0<hi and a<=v['isl']<b]
        other=[v for v in measured if a<=v[0]<b]
        if group and other:
            print(a,len(group),*[round(st.mean(r[k] for r in group),2)for k in ('boot','queue','after','host')],'|',len(other),*[round(st.mean(r[i]for r in other),2) for i in range(2,8)],round(100*sum(v[0]*v[-1] for v in other)/pool,1))
if __name__=='__main__':
    for n in sys.argv[1:]:show(n)
