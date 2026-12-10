import re,random,json,sys
PAIRS=6000; ASK=[7, PAIRS//6, PAIRS//3, PAIRS//2, 2*PAIRS//3, PAIRS-3]
def truth(i):
    rng=random.Random(1000+i); v=[rng.randrange(100000) for _ in range(PAIRS)]
    return {k:v[k] for k in ASK}
def load(path):
    rows={}
    for l in open(path, errors='replace'):
        m=re.match(r'KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$', l.strip())
        if m:
            try: text=json.loads(m.group(6))
            except Exception: text=m.group(6)
            rows[(m.group(1), int(m.group(2)))]=(m.group(3), m.group(4), float(m.group(5)), text)
    return rows
def score(text, t):
    # the final answer is after the reasoning separator; take the last statement of each asked item
    ans=text.split(' || ')[-1]
    got={}
    for m in re.finditer(r'item(\d+)\s*=\s*(\d+)', ans): got[int(m.group(1))]=int(m.group(2))
    right=sum(1 for k in ASK if got.get(k)==t[k]); wrong=sum(1 for k in ASK if k in got and got[k]!=t[k]); missing=sum(1 for k in ASK if k not in got)
    return right, wrong, missing, got
def report(label, rows):
    out={}
    for rnd in ('round1','round2'):
        R=W=M=n=0; cached=[]; bad=[]
        for i in range(24):
            r=rows.get((rnd,i))
            if not r: continue
            t=truth(i); a,b,c,got=score(r[3], t); R+=a; W+=b; M+=c; n+=1
            cached.append(int(r[1]) if r[1].isdigit() else 0)
            if b: bad.append((i, {k:(got[k], t[k]) for k in ASK if k in got and got[k]!=t[k]}))
        out[rnd]=(R,W,M)
        print('%-4s %s: prompts %d | values right %d, wrong %d, not answered %d (of %d) | cached tokens %d..%d' % (label, rnd, n, R, W, M, 6*n, min(cached or [0]), max(cached or [0])))
        for b in bad[:6]: print('       wrong in prompt %d: {item: (answered, true)} %s' % b)
    return out
if __name__=='__main__':
    data={}
    for arg in sys.argv[1:]:
        label,path=arg.split('=',1); data[label]=load(path); report(label, data[label])
    if len(data)==2:
        (la,a),(lb,b)=data.items()
        for rnd in ('round1','round2'):
            same=sum(1 for i in range(24) if (rnd,i) in a and (rnd,i) in b and a[(rnd,i)][3].split(' || ')[-1]==b[(rnd,i)][3].split(' || ')[-1])
            print('%s: final answers identical in %s and %s: %d of 24' % (rnd, la, lb, same))
