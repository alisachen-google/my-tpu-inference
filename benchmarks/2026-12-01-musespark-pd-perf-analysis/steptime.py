import re,sys,collections
rx=re.compile(r"#running-req: (\d+), #full token: (\d+).*?accept len: ([\d.]+).*?pre-allocated usage: ([\d.]+).*?gen throughput \(token/s\): ([\d.]+)")
rows=[]
for l in open(sys.argv[1],errors='ignore'):
    m=rx.search(l)
    if not m: continue
    r,ft,al,pa,g=int(m[1]),int(m[2]),float(m[3]),float(m[4]),float(m[5])
    if r<1 or g<=0: continue
    rows.append((r,ft,al,g, r*al/g*1000))   # ms per verify step (if every running req advances al tokens per step)
print("lines",len(rows))
b=collections.defaultdict(list)
for r,ft,al,g,st in rows: b[r].append((st,g,al,ft))
med=lambda x: sorted(x)[len(x)//2]
print("running n  step_ms(med)  ms/req  tot_tok/s(med) accept")
for r in sorted(b):
    if len(b[r])<30: continue
    st=med([x[0] for x in b[r]]); print(f"{r:3d} {len(b[r]):6d} {st:8.1f} {st/r:7.2f} {med([x[1] for x in b[r]]):9.0f} {med([x[2] for x in b[r]]):.2f}")
# least squares step = a + b*running
import statistics as s
xs=[r for r,*_ in rows]; ys=[x[4] for x in rows]
mx,my=s.mean(xs),s.mean(ys); bb=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
print(f"fit: step_ms = {my-bb*mx:.1f} + {bb:.2f} * running")
