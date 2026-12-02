import sys, pickle, re
d = pickle.load(open(sys.argv[1], 'rb')); h = d['/host:CPU']; t0,t1=float(sys.argv[2]),float(sys.argv[3])
ev = sorted((ts / 1e6 + o / 1e9, du / 1e9, n) for (ln, i), (ts, evs) in h.items() for n, o, du in evs)
out=[]; burst=None
def flush():
    global burst
    if burst: out.append((burst[0], f"   {burst[3]} x{burst[2]} until {burst[1]:.1f} (span {burst[1]-burst[0]:.1f} ms)")); burst=None
for a,du,n in ev:
    if not (t0<=a<t1): continue
    if n in ('tpu::System::TransferFromDevice','tpu::System::TransferToDevice'):
        k='D2H' if 'From' in n else 'H2D'
        if burst and burst[3]==k and a-burst[1]<5: burst[1]=a+du; burst[2]+=1
        else: flush(); burst=[a,a+du,1,k]
        continue
    m=re.search(r'Execute \((.*)\)',n)
    if m and n.startswith('CommonPjRtLoadedExecutable::Execute ('): flush(); out.append((a,f"EXEC {m.group(1)}"))
    elif n=='CopyTpuToCpu': flush(); out.append((a,f"  CopyTpuToCpu dur={du:.1f} ms -> ends {a+du:.1f}"))
flush()
for a,s in sorted(out): print(f"{a:9.1f} {s}")
