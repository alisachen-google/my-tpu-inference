"""reusepat.py <name> ...: the reuse pattern of a run from the client's per-request export. A turn can reuse at most the
longest earlier prompt of its conversation (generated text is not in the next prompt of a replay). Splits the timed phase's
uncached tokens into first-time tokens and tokens computed before; reuse gaps; how much of the stock is never used again."""
import json,sys,collections,statistics as st
v=lambda d,k:(lambda x:x.get('value') if isinstance(x,dict) else x)(d['metrics'].get(k))
def load(n):
    R=[]
    for l in open(f'perreq/{n}.jsonl'):
        try: d=json.loads(l)
        except Exception: continue
        m=d['metadata']; i=v(d,'usage_prompt_tokens') or v(d,'input_sequence_length')
        if not i: continue
        R.append(dict(t=m['request_start_ns']/1e9,e=m['request_end_ns']/1e9,c=(m['x_correlation_id'],m['conversation_id']),root=m.get('root_correlation_id'),k=m['turn_index'],dep=m.get('agent_depth',0),L=int(i),h=int(v(d,'usage_prompt_cache_read_tokens') or 0),ph=m['benchmark_phase']))
    R.sort(key=lambda r:r['t']); return R
if __name__=='__main__':
  q=lambda a,p:sorted(a)[min(len(a)-1,int(p*len(a)))]
  for n in sys.argv[1:]:
    R=load(n); best={}; last={}; A=collections.Counter(); gaps=[]; short=0; N=0; big=[]
    for r in R:
        p=min(best.get(r['c'],0),r['L']); r['ideal']=p; r['first']=r['c'] not in best
        if r['ph']=='profiling':
            N+=1; A['in']+=r['L']; A['unc']+=r['L']-r['h']; new=r['L']-p; lost=max(0,r['L']-r['h']-new)
            A['firstturn' if r['first'] else 'newturn']+=min(new,r['L']-r['h']); A['lost']+=lost; A['beyond']+=max(0,r['h']-p)
            if lost>4096: big.append((lost,r['t']-last.get(r['c'],r['t']),r['dep'],r['L']))
            if not r['first']: gaps.append((r['t']-last[r['c']],p,r['dep']))
            if not r['first'] and r['L']<best[r['c']]: short+=1
        best[r['c']]=max(best.get(r['c'],0),r['L']); last[r['c']]=r['e']
    u=A['unc']; print(f"== {n}: {N} timed requests, input {A['in']/1e6:.0f}M, uncached {u/1e6:.1f}M ({100*u/A['in']:.2f}%)")
    print(f"  uncached = first turns {100*A['firstturn']/u:.0f}% + new tokens of later turns {100*A['newturn']/u:.0f}% + computed before and lost {100*A['lost']/u:.0f}% ({A['lost']/1e6:.2f}M); hit beyond own history {A['beyond']/1e6:.1f}M")
    print(f"  losses over 4K: {len(big)} requests, {sum(b[0] for b in big)/1e6:.2f}M; their idle gap median {st.median([b[1] for b in big]) if big else 0:.0f}s; subagents {sum(b[2]>0 for b in big)}")
    g=[x[0] for x in gaps]; w=sum(x[1] for x in gaps); print('  idle gap before reuse (s) p50 %.0f p90 %.0f p99 %.0f; share of reused tokens with gap over 300s %.1f%%, 900s %.1f%%'%(q(g,.5),q(g,.9),q(g,.99),100*sum(p for x,p,_ in gaps if x>300)/w,100*sum(p for x,p,_ in gaps if x>900)/w))
    c=collections.Counter(r['c'] for r in R); one=sum(1 for x in c.values() if x==1); d=[r for r in R if r['dep']>0]
    print(f"  conversations {len(c)}, single-turn {one}, turns p50 {st.median(c.values())}; subagent requests {len(d)} ({100*len(d)/len(R):.0f}%); shorter prompt than before {short}; stock written {sum(best.values())/1e6:.1f}M")
