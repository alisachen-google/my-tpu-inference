"""kvflow.py < prefill diag lines of rank 0: KV token flows and waits of the prefill cache over the run."""
import sys,re,collections
T=collections.Counter(); n=collections.Counter(); ms=collections.Counter(); secs=0; fence=collections.Counter(); off={}
new=cached=hbm=host=batches=hostb=0
for l in sys.stdin:
    if 'Cache wait diag over' in l:
        secs+=int(re.search(r'over (\d+)s',l)[1]); a=l.split('s: ',1)[1]
        for name,c,t in re.findall(r'(\w+) (\d+) / (\d+) ms',a.split('; tokens:')[0]): n[name]+=int(c); ms[name]+=int(t)
        m=re.search(r'tokens: ([^;]*)',a)
        if m:
            for name,t in re.findall(r'(\w+) (\d+)',m[1]): T[name]+=int(t)
        m=re.search(r'sync backups: (.*)$',a)
        if m:
            for name,c,t in re.findall(r'(\w+) (\d+) / (\d+) tok',m[1]): n['sync_'+name]+=int(c); T['sync_'+name]+=int(t)
    elif 'KV free fence over' in l:
        for k,pat in (('held',r'pages held (\d+)'),('freed_idle',r'freed idle (\d+)'),('past_horizon',r'freed past write horizon (\d+)'),('borrowed',r'borrowed (\d+)'),('allocs',r'non-forward pool allocations (\d+)'),('syncs',r'device syncs (\d+)'),('dma_deferred',r'DMA reads deferred (\d+)'),('dma_immediate',r'immediate (\d+)')):
            m=re.search(pat,l)
            if m: fence[k]+=int(m[1])
        m=re.search(r'device syncs \d+ \([\d.]+ per allocation, ([\d.]+) ms\)',l)
        if m: fence['sync_ms']+=float(m[1])
    elif 'Prefill batch' in l:
        m=re.search(r'#new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+)',l)
        if m: batches+=1; new+=int(m[1]); cached+=int(m[2]); hbm+=int(m[3]); host+=int(m[4]); hostb+= int(m[4])>0
    elif 'dram-offload]' in l:
        kind='push' if '] push' in l else 'recall'
        for k,v in re.findall(r'(\w+)=(\d+)',l): off[kind+'.'+k]=int(v)
M=1e6
print('window %d s, %d batches (%d with a host load)'%(secs,batches,hostb))
print('prompt tokens: new %.1fM, from device %.1fM, from host %.1fM (hit rate %.3f)'%(new/M,hbm/M,host/M,cached/max(cached+new,1)))
print('device -> host backups: ahead %.1fM tok in %d copies; at eviction (synchronous) %.1fM tok in %d copies'%(T['backup_async']/M,n['backup_async'],T['backup_sync']/M,n['backup_sync']))
print('   synchronous by reason:',{k:(n[k],round(T[k]/M,1)) for k in T if k.startswith('sync_')})
print('host -> device loads: %.1fM tok in %d loads'%(T['init_load_back']/M,n['init_load_back']))
print('host evictions (pages dropped from host): %d calls'%n['evict_host'])
print('copy traffic in all: %.1fM tok = %.2f x the prompt tokens computed new'%((T['backup_async']+T['backup_sync']+T['init_load_back'])/M,(T['backup_async']+T['backup_sync']+T['init_load_back'])/max(new,1)))
for k in ('evict_for_alloc','ack_wait','sync_wait','backup_for_write_back','init_load_back'):
    print('  wait %-22s n=%6d %6.0f s = %4.1f%%  %5.0f ms each'%(k,n[k],ms[k]/1e3,100*ms[k]/1e3/max(secs,1),ms[k]/max(n[k],1)))
print('fence:',dict((k,round(v)) for k,v in fence.items()))
if off: print('offload:',off)
