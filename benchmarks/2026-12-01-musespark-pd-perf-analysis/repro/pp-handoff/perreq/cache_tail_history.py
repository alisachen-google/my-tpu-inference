"""Cross-check the big cache-miss differences against replay blocks and store events.

Run with SP+EP name then PP name. BASE and TRACES are as in kvcauses.py. The
client export is read relative to the working directory. Only aggregate output.
A session ID names the first 1,024 tokens, not an exact branch. Blocks come
from the source replay and may differ from the actual tokens sent.
"""
import collections
import gzip
import json
from pathlib import Path
import re
import sys

from cache_tail_pair import read
from kvcauses import Trace, shared


def events(run, role):
    with gzip.open(Path('stall',run+'.'+role+'.gz'),'rt',errors='replace') as src:
        for line in src:
            if 'ev=' not in line or not line.startswith('[20'):
                continue
            if role=='prefill' and ' PP0 ' not in line[:54]:
                continue
            fields = dict(re.findall(r'\b(\w+)=(\S+)', line))
            if 'ev' not in fields:
                continue
            h,m,s = map(int,line[12:20].split(':'))
            yield dict(t=h*3600+m*60+s, **fields)


def stores(pp):
    offers = {}
    sessions = collections.defaultdict(set)
    for role in ('decode','decode2'):
        evictions, writes = {}, {}
        first, pages = None, 0
        for r in events(pp,role):
            if r['ev']=='store_push':
                if r['result']=='stored':
                    writes[r['sid']] = r['t']
                for entry in r.get('evicted','-').split(','):
                    if ':' in entry:
                        sid,p = entry.split(':')
                        evictions[sid] = r['t']
                        pages += int(p)
                        first = first or r['t']
            elif r['ev']=='store_offer':
                sid = r['sid']
                sessions[sid].add(role)
                t = writes.get(sid)
                flag = t is not None and evictions.get(sid,-1)>=t
                offers.setdefault(r['room'], (sid,r['reason'],flag,r['t']))
        print(role,'first eviction UTC seconds',first,'pages',pages)
    return offers,sessions


def check(ref,pp):
    x,y = read(ref),read(pp)
    target = {k for k in x.keys()&y.keys() if x[k][3]==y[k][3] and y[k][1]-x[k][1]>65536}
    offers,sessions = stores(pp)
    hosts, by = collections.defaultdict(list),collections.defaultdict(list)
    for u in events(pp,'prefill'):
        if u['ev']=='host_evict':
            hosts[u['sid']].append(u['t'])
        if u['ev']=='admit':
            by[int(u['prompt'])].append(u)
    trace = Trace()
    groups = collections.defaultdict(list)
    rows = []
    with open('perreq/'+pp+'.jsonl') as src:
        for line in src:
            obj = json.loads(line)
            d = obj['metadata']
            if d.get('was_cancelled'):
                continue
            e = trace.entry(d)
            start = d['request_start_ns']/1e9
            end = d['request_end_ns']/1e9
            if e and 'h' in e:
                groups[d['source_trace_id']].append((end,e['h']))
            if d['benchmark_phase']!='profiling':
                continue
            k = tuple(d[z] for z in ('conversation_id','turn_index','source_trace_id','source_outer_idx','agent_depth'))
            if k not in target:
                continue
            size = obj['metrics']['usage_prompt_tokens']['value']
            a = start%86400
            matches = [r for r in by[size] if a-2<=r['t']<=a+y[k][2]+2]
            if len(matches)==1 and matches[0]['room'] in offers:
                rows.append((k,start,size,matches[0],e))
    print('candidate turns',len(target),'unique length/time + room joins',len(rows))
    for floor in (0,400000):
        c = collections.Counter()
        for k,start,size,r,e in rows:
            if x[k][0]<floor:
                continue
            sid,reason,flag,t = offers[r['room']]
            assert sid==r['sid']
            gap = y[k][1]-x[k][1]
            def add(label):
                c[label]+=1
                c[label+'_tokens']+=gap
            add('matched')
            c['offer_'+reason]+=1
            if flag:
                add('evicted_since_last_store')
                if any(z<=t for z in hosts[sid]):
                    c['both_evict_events']+=1
                if len(sessions[sid])==1:
                    c['single_decode']+=1
            if not e or 'h' not in e:
                continue
            coverage = x[k][0]-x[k][1]
            # Allow for final partial blocks and a page boundary. Consider only
            # turns that had completed before the current client request began.
            ends = [end for end,h in groups[k[2]] if end<start and
                    shared(e['h'],h)*64*size/e['in'] >= coverage-512]
            if not ends:
                continue
            add('previously_completed')
            if flag:
                add('completed_and_evicted')
            age = start-max(ends)
            for sec in (60,120,240,480):
                if age>=sec:
                    add('age_ge_'+str(sec))
        print('reference length >=',floor,dict(c))


if __name__=='__main__':
    check(*sys.argv[1:])
