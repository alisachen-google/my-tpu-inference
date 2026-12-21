# kvpair.py <control> <run>...: right answers by prompt, paired against the control (all rounds)
import re,json,random,math,sys
P=21900; ASK=[7,P//6,P//3,P//2,2*P//3,P-3]
def tr(i):
    g=random.Random(1000+i); v=[g.randrange(100000) for _ in range(P)]; return {k:v[k] for k in ASK}
T={i:tr(i) for i in range(24)}; R={}
for n in sys.argv[1:]:
    per={}; C=[0,0,0]; r1=[0,0,0]
    for l in open(f'stall/{n}.bench.log',errors='replace'):
        m=re.search(r'^KVVAL (round\d) (\d+) prompt_tokens=(\d+).*out=(.*)$',l.strip())
        if not m or int(m[3])<129000 or int(m[2])>23: continue
        try: t=json.loads(m[4])
        except Exception: t=m[4]
        g={int(a):int(b) for a,b in re.findall(r'item(\d+)\s*=\s*(\d+)',t)}; i=int(m[2]); ok=0
        for k in ASK:
            s=0 if g.get(k)==T[i][k] else 1 if k in g else 2; C[s]+=1; ok+=s==0
            if m[1]=='round1': r1[s]+=1
        per.setdefault(i,[]).append(ok)
    R[n]={i:sum(v)/len(v) for i,v in per.items()}; N=max(1,sum(C)); print(f'{n:10s} answers {N//6:3d} right {100*C[0]/N:.1f}% wrong of stated {100*C[1]/max(1,C[0]+C[1]):.1f}% not stated {100*C[2]/N:.1f}% | round 1 right {r1[0]} of {sum(r1)}')
b=R[sys.argv[1]]
for n in sys.argv[2:]:
    d=[R[n][i]-b[i] for i in b if i in R[n]]
    if len(d)>2: m=sum(d)/len(d); se=math.sqrt(sum((x-m)**2 for x in d)/(len(d)-1)/len(d)); print(f'{n} - {sys.argv[1]}: {m:+.2f} of 6, t {m/se if se else 0:+.1f}, prompts worse/better {sum(x<0 for x in d)}/{sum(x>0 for x in d)}')
