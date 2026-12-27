"""kvcopied.py <name> [...]: second reading of a recall check (KVVAL lines in stall/<name>.bench.log). kvfast_score.py counts six asked values a prompt,
so an answer that lists the document in order and runs into the token limit scores "not stated" although its KV is fine. This counts every
"item<n>=<value>" the answer states, asked or not, and compares it with the document. Damaged KV shows as wrong values, a cut answer does not.
Run from ubench-muse. 24 prompts of 21,900 values unless PAIRS and N are set."""
import re,sys,json,random,os
PAIRS=int(os.environ.get('PAIRS',21900)); N=int(os.environ.get('N',24))
V=[]
for i in range(N):
    r=random.Random(1000+i); V.append([r.randrange(100000) for _ in range(PAIRS)])
print('| Run | Values stated in rounds 2 to 6 | Right | Round 2 | Round 3 | Round 4 | Round 5 | Round 6 | Answers that state 20 or more values | of these under 90% right |\n|---|---|---|---|---|---|---|---|---|---|')
for n in sys.argv[1:]:
    T={r:[0,0] for r in range(1,7)}; long=bad=0
    for l in open(f'stall/{n}.bench.log',errors='replace'):
        m=re.search(r'KVVAL round(\d) (\d+) prompt_tokens=\S+ cached=\S+ secs=[0-9.]+ out=(.*)$',l.strip())
        if not m or int(m[2])>=N: continue
        try: t=json.loads(m[3])
        except Exception: t=m[3]
        t=t.rsplit('||',1)[0]; r,i=int(m[1]),int(m[2])
        s=[(int(a),int(b)) for a,b in re.findall(r'\bitem(\d+)=(\d+)(?=[\s,;.)])',t) if int(a)<PAIRS]
        ok=sum(V[i][a]==b for a,b in s); T[r][0]+=ok; T[r][1]+=len(s)
        if r>1 and len(s)>=20: long+=1; bad+=ok<.9*len(s)
    f=lambda x:f'{100*x[0]/x[1]:.1f}% of {x[1]}' if x[1] else 'none'
    P=[sum(T[r][k] for r in range(2,7)) for k in (0,1)]
    print(f'| {n} | {P[1]} | {100*P[0]/max(P[1],1):.1f}% | '+' | '.join(f(T[r]) for r in range(2,7))+f' | {long} | {bad} |')
