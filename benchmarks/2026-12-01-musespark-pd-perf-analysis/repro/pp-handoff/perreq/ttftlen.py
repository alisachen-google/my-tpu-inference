"""ttftlen.py <off runs, comma> <on runs, comma>: time to first token by prompt length, runs of an arm pooled, from the client records perreq/<name>.jsonl.
Shows who pays for a change of the admission order. The last lines give the longest prompts run by run: about 90 a run, so their p90 rests on 9 requests. Run from ubench-muse."""
import json,sys,statistics as st
def load(n):
    R=[]
    for l in open(f'perreq/{n}.jsonl'):
        r=json.loads(l)
        if r['metadata']['benchmark_phase']!='profiling' or r.get('error'): continue
        g=lambda k:(r['metrics'].get(k) or {}).get('value') or 0
        R.append((g('input_sequence_length'),g('time_to_first_token')/1e3))
    return R
q=lambda v,p: sorted(v)[min(len(v)-1,int(len(v)*p))]
A,B=[a.split(',') for a in sys.argv[1:3]]; D={n:load(n) for n in A+B}
print('| prompt tokens | requests off, on | mean off | on | change | p90 off | on | change |\n|---|---|---|---|---|---|---|---|')
for a,b in ((0,50e3),(50e3,150e3),(150e3,300e3),(300e3,500e3),(500e3,1e9)):
    x,y=[[t for n in N for i,t in D[n] if a<=i<b] for N in (A,B)]
    if len(x)<5 or len(y)<5: continue
    print(f'| {a/1e3:.0f}K {"and more" if b>1e8 else f"to {b/1e3:.0f}K"} | {len(x)}, {len(y)} | {st.mean(x):.1f} | {st.mean(y):.1f} | {100*(st.mean(y)/st.mean(x)-1):+.0f}% | {q(x,.9):.1f} | {q(y,.9):.1f} | {100*(q(y,.9)/q(x,.9)-1):+.0f}% |')
for n in A+B:
    x=[t for i,t in D[n] if i>=500e3]; print(f'{n}: 500K and more: {len(x)} requests, mean {st.mean(x):.1f}, p90 {q(x,.9):.1f} s')
