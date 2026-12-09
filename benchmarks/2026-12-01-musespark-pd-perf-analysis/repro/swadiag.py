# swadiag.py: reads /dev/shm/tools/swadiag.txt (the "Recompute diag", "SWA drop diag" and rank-0 "Prefill batch" lines of a prefill diag file)
# and prints where window slices were freed and which drop broke each request that could not use cached full KV.
import re,collections,sys
drops=[]; rec=[]
for l in open('/dev/shm/tools/swadiag.txt',errors='ignore'):
    if 'SWA drop diag' in l and 'TP0' in l:
        m=re.search(r"(\d+):(\d+):(\d+) TP0.*node=(\d+) key_len=(\d+) children=(\d+) full=(\S*) freed_dev=(\d+) freed_host=(\d+) backuped=(\d) lock=(\d+) pass_gt_end=(\d) via=(\S+)",l)
        if m: drops.append(dict(t=int(m[1])*3600+int(m[2])*60+int(m[3]),node=int(m[4]),klen=int(m[5]),kids=int(m[6]),full=m[7],fd=int(m[8]),fh=int(m[9]),backed=int(m[10]),lock=int(m[11]),passed=int(m[12]),via=m[13]))
    elif 'Recompute diag' in l and 'TP0' in l:
        m=re.search(r"(\d+):(\d+):(\d+) TP0.*isl=(\d+) waited=(\S+)s full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+) running=\d+ queue=\d+ (.*)$",l)
        if m: rec.append(dict(t=int(m[1])*3600+int(m[2])*60+int(m[3]),isl=int(m[4]),full=int(m[6]),hp=int(m[8]),hl=int(m[9]),pre=int(m[10]),unc=int(m[11]),tail=m[12].strip()))
if not drops and not rec: sys.exit()
t0=min([d['t'] for d in drops]+[r['t'] for r in rec]); t1=max([d['t'] for d in drops]+[r['t'] for r in rec])
print('span %.1f min; drop lines (rank 0) %d; recompute lines %d'%((t1-t0)/60, len(drops), len(rec)))
c=collections.Counter(); ct=collections.Counter()
for d in drops:
    v=d['via'].split('<'); k=('dev' if d['fd'] else 'host', 'leaf' if d['kids']==0 else 'internal', 'backed' if d['backed'] else 'unbacked', 'full='+d['full'], '<'.join(v[:3]))
    c[k]+=1; ct[k]+=d['fd']+d['fh']
for k,v in c.most_common(12): print('  drops', v, 'tokens', ct[k], k)
dropped={d['node']:d for d in drops}
w=[r for r in rec if r['full']-r['pre']>=4096 and not r['hp']>r['hl']]
print('window-class rows', len(w), 'lost M', round(sum(r['full']-r['pre'] for r in w)/1e6,2))
cls=collections.Counter(); clst=collections.Counter()
for r in w:
    m=re.search(r"tail=(\S+) split=(\d+) best=(\S+)", r['tail'])
    if not m: cls['no tail']+=1; continue
    parts=m[1].split('|'); split=int(m[2])
    def P(x):
        mm=re.match(r"(\d+):(\d+):(\d+):([DH-]+):([DH-]+)\((\d+)\)",x); return None if not mm else dict(id=int(mm[1]),klen=int(mm[2]),kids=int(mm[3]),full=mm[4],swa=mm[5],swalen=int(mm[6]))
    n=[P(x) for x in parts]
    t=n[0]
    if t is None: k='tail=root'
    else:
        par=n[1] if len(n)>1 else None
        k=('split' if split else 'nosplit', 'tail_swa='+t['swa'], 'tail_short' if t['klen']<2048 else 'tail_long', 'parent_swa='+(par['swa'] if par else 'root'), 'parent_dropped_before' if (par and par['id'] in dropped) else ('tail_dropped_before' if t['id'] in dropped else 'no_drop_line'))
    cls[k]+=1; clst[k]+=r['full']-r['pre']
for k,v in cls.most_common(): print('  window rows', v, 'lost M', round(clst[k]/1e6,2), k)
for r in w[:10]: print('    isl=%d full=%d prefix=%d %s'%(r['isl'],r['full'],r['pre'],r['tail']))
print('--- per window row: which drop broke it')
site=collections.Counter(); sitet=collections.Counter()
alld=collections.defaultdict(list)
for d in drops: alld[d['node']].append(d)
for r in w:
    m=re.search(r"tail=(\S+) split=(\d+) best=(\S+)", r['tail'])
    if not m: continue
    n=[]
    for x in m[1].split('|'):
        mm=re.match(r"(\d+):(\d+):(\d+):([DH-]+):([DH-]+)\((\d+)\)",x)
        if mm: n.append(dict(id=int(mm[1]),klen=int(mm[2]),kids=int(mm[3]),full=mm[4],swa=mm[5]))
    found=None
    # the first node from the tail upward whose window is missing and that has a drop line
    acc=0
    for lvl,x in enumerate(n):
        if x['swa']=='-' and x['id'] in alld:
            d=[y for y in alld[x['id']] if y['t']<=r['t']]
            if d:
                d=d[-1]; found=('lvl%d'%lvl, 'dev' if d['fd'] else 'host', 'was_leaf' if d['kids']==0 else 'was_internal', 'full_at_drop='+d['full'], d['via'].split('<')[1], 'age_s=%d'%(r['t']-d['t']))
                break
    k=found[:5] if found else ('no drop line for tail/parent/grandparent',)
    site[k]+=1; sitet[k]+=r['full']-r['pre']
for k,v in site.most_common(): print('  rows', v, 'lost M', round(sitet[k]/1e6,2), k)
