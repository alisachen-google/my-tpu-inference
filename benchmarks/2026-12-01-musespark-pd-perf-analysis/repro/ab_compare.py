import re,json,sys
def sec(t):
    h,m,s=t.split(':'); return int(h)*3600+int(m)*60+float(s)
WIN=int(sys.argv[3]) if len(sys.argv)>3 else 1200
out={}
for j,label in ((sys.argv[1],'switch off'),(sys.argv[2],'switch on')):
    T='/mnt/disks/scratch/alisachen/tmp/ab.%s'%j
    res=json.loads(open(T+'.res').read())['metrics']
    pb=[]; tm=[]; fence=[]; past=[]
    for l in open(T+'.pb', errors='replace'):
        m=re.search(r' (\d\d:\d\d:\d\d) TP0.*#new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+).*#queue-req: (\d+)', l)
        if m: pb.append((sec(m.group(1)),)+tuple(int(x) for x in m.groups()[1:])); continue
        m=re.search(r' (\d\d:\d\d:\d\d) TP0.*Cache wait diag over (\d+)s: (.*)$', l.strip())
        if m:
            body=m.group(3); parts=body.split('; tokens: '); cs=parts[0]; rest=parts[1] if len(parts)>1 else ''
            tk,_,stg=rest.partition('; stages ms: ')
            d={'t':sec(m.group(1)),'span':int(m.group(2)),'c':{},'tok':{},'st':{}}
            for name,c,ms in re.findall(r'(\w+) (\d+) / (\d+) ms', cs): d['c'][name]=(int(c),int(ms))
            for name,n in re.findall(r'(\w+) (\d+)', tk): d['tok'][name]=int(n)
            for name,n in re.findall(r'(\w+) (\d+)', stg): d['st'][name]=int(n)
            tm.append(d); continue
        m=re.search(r' (\d\d:\d\d:\d\d) TP0.*device syncs (\d+) \(([0-9.]+) per allocation, ([0-9.]+) ms\)(.*)', l)
        if m:
            fence.append((sec(m.group(1)), int(m.group(2)), float(m.group(4))))
            mm=re.search(r'past write horizon (\d+)\s*$', m.group(5))
            past.append((sec(m.group(1)), int(mm.group(1)) if mm else 0))
    ev=[]
    for l in open(T+'.exe', errors='replace'):
        p=l.split()
        if len(p)>=2 and p[1] in ('Start','Complete'): ev.append((sec(p[0]), p[1], p[2] if len(p)>2 else ''))
    last=max(p[0] for p in pb if p[2]>1); t1=last-15; t0=t1-WIN
    w=[p for p in pb if t0<=p[0]<=t1 and p[2]>1]
    new=sum(p[2] for p in w); cached=sum(p[3] for p in w); hbm=sum(p[4] for p in w); host=sum(p[5] for p in w)
    busy=0.0; start=None; n=0
    for t,k,name in ev:
        if k=='Start': start=t
        elif start is not None:
            if 'fwd' in name:
                a=max(start,t0); c=min(t,t1)
                if c>a: busy+=c-a; n+=1
            start=None
    rs=[r for r in tm if t0<=r['t']<=t1+30]; span=sum(r['span'] for r in rs) or 1
    def share(name): return 100*sum(r['c'].get(name,(0,0))[1] for r in rs)/1e3/span
    def calls(name): return sum(r['c'].get(name,(0,0))[0] for r in rs)
    def percall(name): return sum(r['c'].get(name,(0,0))[1] for r in rs)/max(calls(name),1)
    st={}
    for r in rs:
        for k,v in r['st'].items(): st[k]=st.get(k,0)+v
    stt=sum(st.values()) or 1
    fs=[f for f in fence if t0<=f[0]<=t1+30]
    out[label]=dict(tput=res['token_throughput_per_chip'], p90=res['p90_interactivity_tok_s'], med=res.get('median_interactivity_tok_s',0), ttft=res['mean_ttft_ms']/1e3, p90ttft=res['p90_ttft_ms']/1e3, reqs=res['num_requests_successful'],
        busy=100*busy/WIN, fwd_per_s=n/WIN, hit=100*cached/max(cached+new,1), host=100*host/max(host+hbm,1), newtok=new/WIN,
        evict=share('evict_for_alloc'), ack=share('ack_wait'), sync_ms=percall('sync_wait'), sync_calls=calls('sync_wait'), bwb=share('backup_for_write_back'), bwb_ms=percall('backup_for_write_back'),
        load=share('init_load_back'), load_ms=percall('init_load_back'), fence_syncs=sum(f[1] for f in fs), fence_s=sum(f[2] for f in fs)/1e3, past=sum(p[1] for p in past if t0<=p[0]<=t1+30),
        gnb=100*st.get('get_next_batch_to_run',0)/stt, pbr=100*st.get('process_batch_result',0)/stt)
a,b=out['switch off'],out['switch on']
rows=[('tok/s per chip','tput','%.0f','r'),('p90 interactivity','p90','%.1f','r'),('median interactivity','med','%.1f','r'),('mean TTFT, s','ttft','%.2f','r'),('p90 TTFT, s','p90ttft','%.2f','r'),('requests completed','reqs','%d','r'),
 ('prefill device running a forward, %','busy','%.1f','p'),('prefill forwards per s','fwd_per_s','%.2f','r'),('new tokens per s','newtok','%.0f','r'),('prefix hit rate, %','hit','%.2f','p'),('share of hits from host, %','host','%.1f','p'),
 ('scheduler in get_next_batch_to_run, %','gnb','%.1f','p'),('evict_for_alloc, % of wall','evict','%.1f','p'),('blocked on device-to-host copies, % of wall','ack','%.1f','p'),('sync backup waits (calls)','sync_calls','%d','r'),('ms per sync backup wait','sync_ms','%.1f','r'),
 ('internal-node backups, % of wall','bwb','%.1f','p'),('ms per internal-node backup','bwb_ms','%.1f','r'),('host load-back, % of wall','load','%.1f','p'),('ms per load-back','load_ms','%.0f','r'),('fence device syncs','fence_syncs','%d','r'),('fence device sync seconds','fence_s','%.0f','r'),('backups issued past write horizon','past','%d','r')]
print('%-46s %12s %12s %12s' % ('timed %d s' % WIN,'switch off','switch on','change'))
for name,k,fmt,kind in rows:
    x,y=a[k],b[k]
    ch = ('%+.2f pts' % (y-x)) if kind=='p' else (('%+.1f%%' % (100*(y-x)/x)) if x else '-')
    print('%-46s %12s %12s %12s' % (name, fmt%x, fmt%y, ch))
