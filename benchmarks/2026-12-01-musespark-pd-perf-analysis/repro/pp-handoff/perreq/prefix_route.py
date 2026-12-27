"""Sensitivity of long-interval recomputes to routing keys in 1P:2D replays.

Use the admission and block matching conventions of kvcauses.py. Attribute
an old missing prefix to a repeated key if *any* prior completed request
matching the prefix to within 512 tokens shares the correlation ID.
The IDs are routing hints. Actual decoder selections are not observable.
"""
from collections import defaultdict, Counter
import json,sys
from kvcauses import admissions, export, value, Trace, shared


def histories(run, trace):
    requests=[]
    for line in export(run):
        r=json.loads(line)
        m=r['metadata']
        if m['was_cancelled']:continue
        p=int(value(r,'usage_prompt_tokens'))
        e=trace.entry(m)
        if not p or e is None or 'h' not in e:continue
        s=m['request_start_ns']/1e9
        requests.append(dict(s=s,f=s+value(r,'time_to_first_token')/1e3,e=m['request_end_ns']/1e9,
            p=p,c=int(value(r,'usage_prompt_cache_read_tokens')),h=e['h'],tr=m['source_trace_id'],
            key=m.get('x_correlation_id'),scale=p/e['in'],timed=m['benchmark_phase']=='profiling'))
    by=admissions(run)
    family=defaultdict(list)
    requests.sort(key=lambda r:r['s'])
    for r in requests:
        day=r['s']%86400
        candidates=[x for x in by.get(r['p'],[]) if day-2<=x[0]<=r['f']%86400+2]
        d=min(candidates,key=lambda x:abs(x[0]-day)) if candidates else None
        r['unique']=len(candidates)==1
        r['found']=min(d[1],r['p']) if d else 0
        r['a']=r['s']+max(0,d[0]+.99-day) if d else r['s']
        family[r['tr']].append(r)
    return requests, family


def old_prefixes(requests, family):
    for r in requests:
        if not r['timed']:continue
        flying=done=0
        last=None
        same=0
        for q in family[r['tr']]:
            if q is r or (q['a'],q['s'])>(r['a'],r['s']):continue
            n=min(int(shared(r['h'],q['h'])*64*r['scale']),r['p'])
            if q['f']>r['a']:
                flying=max(flying,n)
            else:
                if q['key'] and q['key']==r['key']:same=max(same,n)
                if n>done+512:done,last=n,q['e']
                elif n>done-512 and last is not None:last=max(last,q['e'])
        held=max(r['c'],r['found'])
        residual=done-held
        if done<=1024 or last is None:continue
        lag=r['a']-last
        if lag<120:continue
        key='same' if same>=done-512 else 'other'
        yield r, key, lag, last, residual, done, same, held


def summarize(run, trace):
    totals=Counter()
    for r, key, lag, last, residual, done, same, held in old_prefixes(*histories(run, trace)):
        if residual<=1024:continue
        for cat in ['overall',key,'unique-'+key if r['unique'] else 'uncertain-'+key,
                    'longlag-'+key if lag>=600 else 'recent-'+key]:
            totals[cat,'count']+=1
            totals[cat,'tokens']+=residual
            totals[cat,'zero']+=residual*(held<=1024)
            totals[cat,'shared']+=max(0,min(same,done)-held)
    for cat in sorted({k for k,i in totals}):
        print(run,cat,*[totals[cat,i] for i in ('count','tokens','zero','shared')],flush=True)


if __name__=='__main__':
    trace=Trace()
    print('name class requests missing_tokens nearly_empty_tokens prior_same_key_tokens')
    for name in sys.argv[1:]:summarize(name,trace)
