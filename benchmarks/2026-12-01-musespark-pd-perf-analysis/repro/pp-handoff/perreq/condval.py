"""condval.py <run>: how often the decode still holds a returning turn's prefix (LRU by conversation, chip pool and
host pool), checked against the decode's own load-back counter, and how many new tokens follow-up turns bring."""
import json,sys,collections
H='/mnt/disks/scratch/alisachen/ubench-muse/perreq/'
def load(n):
    R=[]
    for l in open(H+n+'.jsonl'):
        r=json.loads(l); m=r['metadata']; x=r['metrics']; g=lambda k:(x.get(k) or {}).get('value') or 0
        p=int(g('usage_prompt_tokens') or g('input_sequence_length'))
        if p: R.append(dict(s=m['request_start_ns']/1e9,e=m['request_end_ns']/1e9,conv=m['x_correlation_id'],root=m['root_correlation_id'],turn=m['turn_index'],depth=m['agent_depth'],p=p,o=int(g('output_sequence_length')),ttft=g('time_to_first_token')/1e3,timed=m['benchmark_phase']=='profiling'))
    R.sort(key=lambda r:r['s']); return R
if __name__=='__main__':
    n=sys.argv[1]; CD=float(sys.argv[2])*1e6 if len(sys.argv)>2 else 6.6e6; CH=float(sys.argv[3])*1e6 if len(sys.argv)>3 else 17.4e6
    R=load(n); T=[r for r in R if r['timed']]; print('requests',len(R),'timed',len(T),'conversations',len({r['conv'] for r in T}),'first turns in timed',sum(r['turn']==0 for r in T))
    last={}; new=[]
    for r in R:
        q=last.get(r['conv']); r['new']=r['p']-q['p'] if q else r['p']; r['prev']=q; last[r['conv']]=r
    F=[r for r in T if r['prev']]; pos=[r for r in F if r['new']>=0]
    print('follow-ups',len(F),'shrunk',len(F)-len(pos),'sum new M',sum(r['new'] for r in pos)/1e6,'cold M',sum(r['p'] for r in T if not r['prev'])/1e6)
    v=sorted(r['new'] for r in pos); print('new p10/25/50/75/90',[v[int(len(v)*x)] for x in (.1,.25,.5,.75,.9)])
    for X in (1000,2000,4000,8000): a=[x for x in v if x<=X]; print('new<=%d: %.0f%% of requests, %.1f%% of follow-up new tokens'%(X,100*len(a)/len(T),100*sum(a)/sum(v)))
    # LRU by conversation: touched at start and end; chips CD, host CH inclusive of chips' overflow
    ev=sorted([(r['s'],0,i) for i,r in enumerate(R)]+[(r['e'],1,i) for i,r in enumerate(R)]); L=collections.OrderedDict(); run=set(); c=collections.Counter()
    for t,k,i in ev:
        r=R[i]
        if k==0:
            if r['prev'] and r['new']>=0:
                acc=0; where='gone'
                for cv in reversed(L):
                    if cv==r['conv']: where='chips' if acc+L[cv]<=CD else 'host' if acc+L[cv]<=CD+CH else 'gone'; break
                    acc+=L[cv]
                r['where']=where
                if r['timed']: c[where]+=1; c[where+'_tok']+=r['prev']['p']
                    
        L.pop(r['conv'],None); L[r['conv']]=r['p']+(r['o'] if k else 0)
    print('prefix held',{w:'%.0f%% of follow-ups, %.0fM tokens'%(100*c[w]/len(F),c[w+'_tok']/1e6) for w in ('chips','host','gone')})
