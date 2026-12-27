"""Build a labeled, prefill-only Perfetto event stream for standalone JobSets from PJRT FIFO pairs.
Clip launch to previous completion on the same core, preserving enqueue time. These are not XProf hardware samples. Do not combine with CPU reports.
"""
from pathlib import Path
import hashlib,collections,sys,json,os,re,gzip
os.umask(0o077)
rx=re.compile(rb'I\d{4} (\d\d):(\d\d):(\d\d)\.(\d{6})\s+\d+ tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def events(src):
 queues=collections.defaultdict(collections.deque)
 pid='sglang-server-0-0-pjrt'
 counts=collections.Counter()
 last=collections.Counter()
 for line in gzip.open(src,'rb'):
  if b'Executables' not in line:continue
  m=rx.search(line)
  if not m:continue
  h,mi,s,u,t,op,f=m.groups();t=t.decode()
  now=((int(h)*60+int(mi))*60+int(s))*1000000+int(u)
  if t not in queues:yield dict(pid=pid,tid=t,ph='M',name='thread_name',args=dict(name='PJRT:'+t))
  if op==b'Start':queues[t].append(now)
  elif queues[t]:
   launch=queues[t].popleft()
   a=max(launch,last[t])
   last[t]=now
   assert now>=a
   if f and b'fwd' in f:
    counts[t]+=1
    yield dict(pid=pid,tid=t,ph='X',ts=a,dur=max(0,now-a-1),args=dict(queued_us=a-launch),cat='PJRT log',name=f.decode('ascii'))
  else:raise ValueError(('missing start',t,now))
 assert len(counts)==8 and min(counts.values())>0,counts
def make(n,check=False):
 src=Path('stall',n+'.prefill.gz')
 dst=Path('stall',n+'.trace.json.gz')
 meta=Path('stall',n+'.pjrt-origin.json')
 if check:
  import orjson
  native=orjson.loads(gzip.decompress(dst.read_bytes()))
  tags={(e['pid'],e['tid']):e['args']['name'].split(':')[-1] for e in native if e['name']=='thread_name'}
  def group(stream,tag):
   z=collections.defaultdict(list)
   for e in stream:
    if e['ph']=='X' and 'server-0-0-' in e['pid'] and re.fullmatch(r'(muse_spark|unquant)_L\d+_split\d+_fwd',e['name']):
     t=round(e['ts'])%86400000000
     z[tag(e),e['name']].append((t,t+round(e['dur'])))
   return z
  a=group(native,lambda e:tags[e['pid'],e['tid']]);b=group(events(src),lambda e:e['tid'])
  assert {k:len(v) for k,v in a.items()}=={k:len(v) for k,v in b.items()}
  starts=[];ends=[]
  for k in a:
   for (u,v),(x,y) in zip(sorted(a[k]),sorted(b[k])):
    starts.append(abs(x-u));ends.append(abs(y-v))
  def stats(z):return [sorted(z)[int((len(z)-1)*p)] for p in [.5,.95,.99,1.]]
  print(n,'matched',len(starts),'abs diff p50/95/99/max microseconds start/end',stats(starts),stats(ends))
  return
 assert not dst.exists() or meta.exists(), 'do not overwrite archive'
 buf=list(events(src))
 tmp=dst.with_suffix('.tmp')
 with gzip.open(tmp,'wt',compresslevel=2,encoding='utf-8') as f:json.dump(buf,f,separators=(',',':'))
 tmp.replace(dst)
 doc=dict(origin='PJRT prefill log, forward intervals only',input_sha256=sha(src),trace_sha256=sha(dst),events=len(buf)-8)
 meta.write_text(json.dumps(doc))
 print(n,'PJRT log forward intervals',doc['events'],flush=True)
if __name__=='__main__':
 for n in sys.argv[2:]:make(n,check=sys.argv[1]=='check')
