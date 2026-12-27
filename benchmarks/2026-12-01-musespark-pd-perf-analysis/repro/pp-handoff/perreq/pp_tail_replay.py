"""Decompose PP0 blocking on Perfetto-aligned, depth-eight traffic.

From the benchmark directory run
python3 perreq/pp_tail_replay.py STEP_DIR RUN [RUN ...]
STEP_DIR/RUN.steps.tsv comes from ppstep_parse.py then ppstep_join.py.
Check bucket matches on every stage before use. Read stall/RUN.trace.json.gz.
The queue is the snapshot at batch formation, not a continuous measurement.
Stage service can include waiting inside a device program.
 Only use on a strict depth-eight loop.
Replay the measured forwards, stage launch delays and residual gaps unchanged
except for the named intervention. Timing sensitivity only: no new admissions,
KV pressure, response times, network or client feedback are modeled.
"""
import bisect, collections, gzip, orjson, re, statistics as st, sys
from pathlib import Path

ORDER = ['0x0x0_TC0','0x0x0_TC1','0x1x0_TC0','0x1x0_TC1','1x1x0_TC0','1x1x0_TC1','1x0x0_TC0','1x0x0_TC1']
def extract(name):
    events=orjson.loads(gzip.decompress(Path('stall',name+'.trace.json.gz').read_bytes()))
    tracks={(e['pid'],e['tid']):e['args']['name'].split(':')[-1] for e in events if e['name']=='thread_name'}
    d=collections.defaultdict(list)
    for e in events:
        if e['ph']!='X' or 'server-0-0-' not in e['pid']:continue
        if not re.fullmatch(r'(?:muse_spark|unquant)_L\d+_split\d+_fwd',e['name']):continue
        t=e['ts']/1e6%86400
        d[tracks[e['pid'],e['tid']]].append((t,t+e['dur']/1e6))
    assert set(d)==set(ORDER) and len(set(map(len,d.values())))==1
    tracks=[sorted(d[k]) for k in ORDER]
    return tracks

def load(name, stepdir):
    ident=Path('stall',name+'.trace.json.gz').stat()
    path=stepdir/(name+f'.{ident.st_size}-{ident.st_mtime_ns}.pairs')
    if path.exists():
        tracks=orjson.loads(path.read_bytes())
    else:
        tracks=extract(name)
        path.write_bytes(orjson.dumps(tracks))
    steps=[l.split() for l in (stepdir/(name+'.steps.tsv')).read_text().splitlines()]
    a=bisect.bisect_left([v[0] for v in tracks[0]],float(steps[0][0])+float(steps[0][20])/1000-.001)
    assert a>9
    samples=[]
    for index,fields in enumerate(steps):
        i=index+a
        assert abs(float(fields[0])+float(fields[20])/1000-tracks[0][i][0])<.001,(i,float(fields[0]),fields[20],tracks[0][i][0])
        svc=[]; lag=[]; ends=[]
        for j,track in enumerate(tracks):
            begin,end=track[i]
            p=track[i-1][1]
            inp=tracks[j-1][i if j else i-8][1]
            gate=max(inp,p)
            assert end>=gate-.0001,(j,i,end,gate)
            lag.append(max(0.,begin-gate))
            svc.append(max(0.,end-max(gate,begin)))
            ends.append(end)
        assert tracks[0][i][0]>=tracks[-1][i-8][1]-.001,(name,i,'overlap')
        samples.append((ends,svc,lag,int(fields[5]),int(fields[9]),int(fields[2])))
    return samples

def replay(samples,depth=8,do=None):
    state=[x[0] for x in samples[:12]]
    times=[t[0] for t in state]
    for k in range(12,len(samples)):
        _,svc,lag,*_=samples[k]
        if do:svc,lag=do(samples,k)
        x=[max(state[-1][0],state[-depth][7])+lag[0]+svc[0]]
        for j in range(1,8):x.append(max(x[-1],state[-1][j])+lag[j]+svc[j])
        state.append(x);times.append(x[0])
    return times

def summarize(samples):
    q=[r[3] for r in samples]
    T=[x[0][0] for x in samples]
    start=next(i for i,t in enumerate(T) if t-T[0]>=330)
    base=replay(samples)
    measured=T[-1]-T[start]
    assert max(abs(t-v) for t,v in zip(T,base))<.005
    print('rows',len(T),'max error ms',round(1000*max(abs(t-v) for t,v in zip(T,base)),3),'steady seconds',round(measured,1))
    tail=collections.defaultdict(list)
    for k in range(start,len(T)):
        spent=samples[k-8][0][-1]-T[k-1]
        if spent<=0:continue
        j=k-8
        lag=0.; count=[0]*8
        # Walk backward along the path delaying the oldest result.
        for stage in range(7,0,-1):
            while j>0:
                row=samples[j]
                block=max(0.,row[0][stage]-max(T[k-1],row[0][stage]-row[1][stage]-row[2][stage]))
                if block==0:break
                count[stage]+=max(0.,min(block,row[1][stage]))
                lag+=max(0.,block-row[1][stage])
                if row[0][stage-1]>=samples[j-1][0][stage]:break
                j-=1
        assert abs(spent-lag-sum(count)) < .001
        key=(q[k]>=5,samples[k-8][4]>=7168)
        tail[key].append([spent,lag,sum(count),*count[1:]])
    for k,g in sorted(tail.items()):
        print('queued>=5',k[0],'tail>=7K',k[1],'n',len(g),'wait, launch, service, stages 1-7',[round(sum(b),2) for b in zip(*g)])
    print('previous queue snapshot, up to +900s. Seconds, PP0 service, oldest tail, other gap, K new tokens')
    part=collections.defaultdict(list)
    for k in range(start,len(T)):
        if T[k]-T[0]>900:break
        wall=T[k]-T[k-1]
        service=samples[k][1][0]
        other=samples[k][2][0]
        oldest=max(0.,samples[k-8][0][7]-T[k-1])
        assert abs(wall-service-other-oldest)<.0001
        key='5+' if q[k-1]>=5 else ('1-4' if q[k-1] else '0')
        part[key].append([wall,service,oldest,other,samples[k][5]/1000])
    for key,g in sorted(part.items()):
        print(key,len(g),[round(sum(b),2) for b in zip(*g)])
    def smooth(window):
        def adjust(s,k):
            left=max(12,k//window*window)
            right=min(len(s),k//window*window+window)
            return [sum(s[j][1][i] for j in range(left,right))/(right-left) for i in range(8)],s[k][2]
        return adjust
    for label,dep,fn in [
        ('one extra slot',9,None),('two extra slots',10,None),
        ('remove follower delays',8,lambda s,k:(s[k][1],s[k][2][:1]+7*[0.])),
        ('equal stages per batch',8,lambda s,k:([st.mean(s[k][1])]*8,s[k][2])),
        ('equal work every two batches',8,smooth(2)),('equal work every eight batches',8,smooth(8)),
        ('halve PP0 residuals under load',8,lambda s,k:(s[k][1],[s[k][2][0]*(.5 if s[k][3]>=5 else 1)]+s[k][2][1:])),
    ]:
        t=replay(samples,dep,fn)
        print(label,'delta seconds',round(t[-1]-t[start]-measured,2))
if __name__=='__main__':
    for name in sys.argv[2:]:
        print(name,flush=True)
        summarize(load(name,Path(sys.argv[1])))
