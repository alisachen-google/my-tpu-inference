"""pfreq.py <prefill-batches.tsv> <client.tsv>: per-request prefill time decomposition.
client.tsv: request_start_ns, ttft_ms, latency_ms, usage_prompt_tokens, ... (profiling records).
Chunks of one request are chained in the batch trace (entry prefix == previous entry end); a chain is joined to the client
record with the same prompt token count whose [start, start+TTFT] contains the chain's last result time.
Trace lines are written when rank 0 processes a batch result; a batch is formed DEPTH results earlier (pipeline of 8 + 1)."""
import sys,collections,statistics as st,bisect
DEPTH=int(sys.argv[3]) if len(sys.argv)>3 else 8
rows=[]
for l in open(sys.argv[1]):
    r=l.rstrip('\n').split('\t')
    if len(r)<3 or not r[2].strip(): continue
    rows.append((float(r[0])/1e3,[tuple(int(x) for x in q.split(':')) for q in r[2].split()]))
T=[t for t,_ in rows]
# The writer reads each request's extend range when the result is processed, by which time later chunks of the same
# request have been formed: a line shows the request's then-latest chunk (end, start), not the chunk whose result it is.
# So a request is found from its final end (= prompt tokens) and walked backwards: the previous line's entry of the same
# request has the same (end, start) or an end equal to the current start (one chunk is formed per tick).
cli=[]
for l in open(sys.argv[2]):
    f=l.split('\t'); cli.append((int(f[0])/1e9,float(f[1])/1e3,int(f[3])))
J=[]
for s,ttft,E in cli:
    a=bisect.bisect_left(T,s); b=bisect.bisect_right(T,s+ttft+0.5)
    kl=None
    for k in range(b-1,a-1,-1):
        hit=[(e,p) for e,_,p in rows[k][1] if e==E]
        if hit: kl=k; cur=hit[0]; break
    if kl is None: continue
    ks=[kl]; k=kl-1; first_state=cur
    while k>=a and ks[-1]-k<=24:
        m=[(e,p) for e,_,p in rows[k][1] if (e,p)==cur or (e==cur[1] and p<e)]
        if m:
            m.sort(key=lambda x:-x[0]); cur=m[0]; ks.append(k); first_state=cur
        k-=1
    J.append(dict(first=ks[-1],last=kl,chunks=[(x,0) for x in ks],cli=(s,ttft),end=E,p0=first_state[1],tok=(E-first_state[1])))
ncli=len(cli)
print(f'client records {ncli}, found in the trace {len(J)} ({100*len(J)/ncli:.1f}%)')
def q(v,f): v=sorted(v); return v[int(f*(len(v)-1))]
def comp(name,sel):
    if not sel: return
    R=collections.defaultdict(list)
    for ch in sel:
        s,ttft=ch['cli']; kf,kl=ch['first'],ch['last']
        tform=T[max(kf-DEPTH,0)]
        R['new tokens (exact for 1 chunk, lower bound otherwise)'].append(ch['tok']); R['cached prefix (upper bound if chunked)'].append(ch['p0']); R['chunks'].append(len(ch['chunks']))
        R['1 arrival to first batch formed (bootstrap, vote, queue) s'].append(tform-s)
        R['2 chunks: first to last chunk s'].append(T[kl]-T[kf]); R['2b ticks first to last chunk'].append(kl-kf)
        R['3 pipeline depth (%d ticks) of the last chunk s'%DEPTH].append(T[kl]-T[max(kl-DEPTH,0)])
        R['4 last result to first token at the client s'].append(s+ttft-T[kl])
        R['TTFT s'].append(ttft)
    print(f'-- {name}: n={len(sel)}')
    for k in sorted(R,key=lambda x:(x[0].isalpha(),x)):
        v=R[k]; print(f'   {k:62s} mean {st.mean(v):9.2f}  p50 {q(v,.5):9.2f}  p90 {q(v,.9):9.2f}')
    tt=st.mean(R['TTFT s'])
    print('   share of mean TTFT: '+', '.join(f'{k[:1]}: {100*st.mean(R[k])/tt:.0f}%' for k in sorted(R) if k[0] in '134' or k.startswith('2 ')))
nch=lambda ch: len(ch['chunks'])
G=(('one chunk',[c for c in J if nch(c)==1]),('2 to 4 chunks',[c for c in J if 2<=nch(c)<=4]),('5 or more chunks',[c for c in J if nch(c)>=5]))
comp('all',J)
for name,sel in G: comp(name,sel)
tt=sum(c['cli'][1] for c in J)
for name,sel in G:
    print(f'{name}: {100*len(sel)/len(J):.0f}% of requests, {100*sum(nch(c) for c in sel)/sum(nch(c) for c in J):.0f}% of chunks, {100*sum(c["cli"][1] for c in sel)/tt:.0f}% of summed TTFT')
one=G[0][1]
for lab,a,b in (('1-256',1,256),('257-512',257,512),('513-1024',513,1024),('1025-2048',1025,2048),('2049-4096',2049,4096)):
    v=[c for c in one if a<=c['tok']<=b]
    if v: print(f'  one-chunk requests with {lab} new tokens: n={len(v)} ({100*len(v)/len(J):.0f}% of requests), TTFT mean {st.mean(c["cli"][1] for c in v):.2f} s, arrival to batch formed mean {st.mean(T[max(c["first"]-DEPTH,0)]-c["cli"][0] for c in v):.2f} s')
