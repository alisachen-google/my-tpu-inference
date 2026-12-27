"""acceptlen.py <name> [...]: draft acceptance over the timed phase, from the decode batch lines of every decode log in stall/ (weighted by running requests).
Compare the arms of one wave with it: a KV hand-over that is too early would lower it first. Run from ubench-muse."""
import re,sys,gzip,glob
rx=re.compile(r'^\[\S+ (\d\d:\d\d:\d\d) TP0.*#running-req: (\d+).*accept len: ([\d.]+), accept rate: ([\d.]+)')
print('| run | decode lines | accepted tokens a step | accept rate | requests running a decode |\n|---|---|---|---|---|')
for n in sys.argv[1:]:
    t=open(f'stall/{n}.collect.txt').read(); a,b=re.search(r'timed (?:window|phase) ([\d:]+) to ([\d:]+)',t).groups(); R=[]
    for f in sorted(glob.glob(f'stall/{n}.decode*.gz')):
        for l in gzip.open(f,'rt',errors='ignore'):
            if 'Decode batch' in l:
                m=rx.match(l)
                if m and a<=m[1]<=b and int(m[2])>0: R.append((int(m[2]),float(m[3]),float(m[4])))
    w=sum(r[0] for r in R)
    print(f'| {n} | {len(R)} | {sum(r[0]*r[1] for r in R)/w:.3f} | {sum(r[0]*r[2] for r in R)/w:.3f} | {w/len(R):.2f} |')
