import sys,re,statistics as st
f,tmin=sys.argv[1],sys.argv[2]
rows=[];seen=set()
for l in open(f,errors='replace'):
    if 'Recompute diag' not in l or ' PP0]' not in l: continue
    ts=l[1:20]
    if ts<tmin: continue
    d=dict(re.findall(r'(\w+)=([^\s]+)',l))
    if d['rid'] in seen: continue
    seen.add(d['rid'])
    try: rows.append((int(d['isl']),int(d['prefix']),int(d['uncached']),float(d['waited'].rstrip('s')),int(d['queue']),int(d['full_kv_hit']),int(d.get('host_promised',0)),int(d.get('host_loaded',0))))
    except Exception as e: pass
n=len(rows); 
if not n: print('none'); sys.exit()
tot_isl=sum(r[0] for r in rows); tot_un=sum(r[2] for r in rows)
full=[r for r in rows if r[1]==0 and r[0]>8192]
part=[r for r in rows if r[1]>0 and r[2]>8192]
short=lambda rs:(len(rs),sum(r[2] for r in rs)/1e6)
q=lambda v,p:sorted(v)[int(p*(len(v)-1))]
w=[r[3] for r in rows]; qq=[r[4] for r in rows]
print('logged reqs %d  isl %.0fM uncached %.1fM (%.1f%%)'%(n,tot_isl/1e6,tot_un/1e6,100*tot_un/tot_isl))
print('  full miss (prefix=0, isl>8K): %d reqs, %.1fM tok'%short(full))
print('  partial miss (prefix>0, uncached>8K): %d reqs, %.1fM tok'%short(part))
print('  rest: %d reqs, %.1fM tok'%(n-len(full)-len(part),(tot_un-sum(r[2] for r in full)-sum(r[2] for r in part))/1e6))
print('  waited s: mean %.1f p50 %.1f p90 %.1f max %.0f ; queue: mean %.1f p50 %d p90 %d'%(st.mean(w),q(w,.5),q(w,.9),max(w),st.mean(qq),q(qq,.5),q(qq,.9)))
hp=sum(r[6] for r in rows); hl=sum(r[7] for r in rows)
print('  host_promised %.0fM host_loaded %.0fM'%(hp/1e6,hl/1e6))
