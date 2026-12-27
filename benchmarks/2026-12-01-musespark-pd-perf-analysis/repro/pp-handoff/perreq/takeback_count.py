"""Aggregate same-session bootstrap vs push races and nonzero counters.

The sid identifies a token prefix. Timing overlap is an upper bound on
same-branch take-back, which requires the boot's match to reach the leaf.
"""
import re, gzip, collections, sys
from pathlib import Path

fields=re.compile(rb'(\w+)=([^,\s]+)')

def run(name):
    paths=[Path('stall', name+'.prefill.gz'),Path('stall',name+'.prefill.latest.gz')]
    path=next(p for p in reversed(paths) if p.is_file())
    opened={}
    c=collections.Counter()
    counts=collections.defaultdict(collections.Counter)
    sessions=set()
    with gzip.open(path) as f:
        for line in f:
            if b'dram-offload' not in line:continue
            m=re.search(rb' PP(\d+) ',line[:60])
            if not m:continue
            stage=int(m[1])
            if b'[dram-offload] stage' in line:
                counts[stage]['reports']+=1
                for k,v in fields.findall(line):
                    if k in [b'push_stored_taken_back',b'push_stored_tokens',b'push_started',b'push_registered'] and v.isdigit():
                        counts[stage][k.decode()]=max(counts[stage][k.decode()],int(v))
            if stage or b'ev=' not in line:continue
            fs={k.decode():v.decode() for k,v in fields.findall(line)}
            ev=fs.get('ev')
            if ev not in ('bootstrap','push_begun','push_done'):continue
            c[ev]+=1
            sid=fs.get('sid')
            if ev=='push_begun':
                opened[fs['seq']]=[sid,int(fs['len']),False,False]
            elif ev=='bootstrap':
                if int(fs.get('prompt','0'))>=120000:
                    sessions.add(sid)
                for state in opened.values():
                    if state[0]==sid:
                        state[2]=True
                        if all(fs[k].isdigit() for k in ('device','host')) and (int(fs['host'])+int(fs['device']))>=state[1]:
                            state[3]=True
            elif ev=='push_done':
                seq=fs['seq']
                if seq not in opened:
                    c['start_missing']+=1
                    continue
                old,length,overlap,covered=opened.pop(seq)
                assert old==sid
                if fs.get('stored') in ('1','True','true'):
                    c['stored']+=1
                    c['overlap']+=int(overlap)
                    c['covered']+=int(covered)
    print(name,'PP0',dict(c),'long prefix ids',len(sessions),'finish missing',len(opened))
    print('stage, reporting intervals, stored tokens, takebacks')
    for k,t in sorted(counts.items()):
        print(k,t['reports'],t['push_stored_tokens'],t['push_stored_taken_back'])
if __name__=='__main__':
    for n in sys.argv[1:]:run(n)
