import re,random,json,sys
PAIRS=6000
def truth(i):
    rng=random.Random(1000+i); v=[rng.randrange(100000) for _ in range(PAIRS)]
    return v[7], v[PAIRS-3]
def load(path):
    rows={}
    for l in open(path, errors='replace'):
        m=re.match(r'KVVAL (round\d) (\d+) prompt_tokens=(\S+) cached=(\S+) secs=([0-9.]+) out=(.*)$', l.strip())
        if m:
            try: text=json.loads(m.group(6))
            except Exception: text=m.group(6)
            rows[(m.group(1), int(m.group(2)))]=(m.group(3), m.group(4), float(m.group(5)), text)
    return rows
def report(label, rows):
    for rnd in ('round1','round2'):
        a7=al=n=0; cached=[]; secs=[]
        for i in range(24):
            r=rows.get((rnd,i))
            if not r: continue
            t7,tl=truth(i); n+=1; a7+=str(t7) in r[3]; al+=str(tl) in r[3]
            cached.append(int(r[1]) if r[1].isdigit() else 0); secs.append(r[2])
        print('%-11s %s: prompts %d | states the true item7 %d | the true item5997 %d | cached tokens min %d max %d | mean %.1f s' % (label, rnd, n, a7, al, min(cached or [0]), max(cached or [0]), sum(secs)/max(len(secs),1)))
    pref=[]
    for i in range(24):
        if ('round1',i) in rows and ('round2',i) in rows:
            a=rows[('round1',i)][3]; b=rows[('round2',i)][3]; k=0
            while k<min(len(a),len(b)) and a[k]==b[k]: k+=1
            pref.append(k)
    print('%-11s common prefix of the two rounds, chars (of 300 printed): %s' % (label, sorted(pref)))
if __name__=='__main__':
    data={}
    for arg in sys.argv[1:]:
        label,path=arg.split('=',1); data[label]=load(path); report(label, data[label])
    if len(data)==2:
        (la,a),(lb,b)=data.items()
        for rnd in ('round1','round2'):
            same=sum(1 for i in range(24) if (rnd,i) in a and (rnd,i) in b and a[(rnd,i)][3]==b[(rnd,i)][3])
            print('%s: identical text in %s and %s: %d of 24' % (rnd, la, lb, same))
