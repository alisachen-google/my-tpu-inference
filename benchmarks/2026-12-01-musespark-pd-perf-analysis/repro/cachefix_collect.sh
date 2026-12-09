#!/usr/bin/env bash
# cachefix_collect.sh <job> : result, stage breakdown, device busy, recompute classes, fence, idle attribution.
# The prefill diag file is streamed once; only the iteration log is kept on disk (scratch, removed at the end).
j=$1; R=~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro; PY=/mnt/disks/scratch/alisachen/venv-ws1/bin/python
T=/mnt/disks/scratch/alisachen/tmp; IT=$T/iter.$j.txt
bash $R/collect_gcs.sh $j 3600 2>&1 | grep -a -v "SANITY\|print(" | grep -a -E "RESULT|PREFILL TP0|new tokens|cached|get_next_batch|process_batch_result|process_queue|DECODE TP0|device busy|unquant_L466" | cut -c1-200
f=$(gsutil ls -l "gs://cloud-devkit/jobs/$j/outputs/$j-sglang-server-0/*/sglang-server/diag-prefill.txt.gz" | grep -v TOTAL | sort -k2 | tail -1 | awk '{print $3}')
gsutil cat "$f" | zcat | grep -a -E "Recompute diag|SWA sync backup diag|TP0[^]]*\] KV free fence|TP0[^]]*\] Prefill batch|TP0[^]]*\] SCHEDITER" | tee >(grep -a "SCHEDITER" > $IT) | grep -a -v "SCHEDITER" | $PY -c '
import re,sys,collections,os
WIN=int(os.environ.get("CWIN","3600"))
c=collections.Counter(); tok=collections.Counter(); keep=[]; tmax=0
def ts(l):
    m=re.match(r"\[\d+-\d+-(\d+) (\d+):(\d+):(\d+)",l); return int(m[1])*86400+int(m[2])*3600+int(m[3])*60+int(m[4]) if m else None
for l in sys.stdin:
    t=ts(l)
    if t is None: continue
    if "Prefill batch" in l:
        if t>tmax: tmax=t
    else: keep.append((t,l))
tend=tmax-30; fs=0; fn=0; al=0; nrd=0; nf=0; un=0; unt=0; un0=0
for t,l in keep:
    if not (tend-WIN<=t<=tend): continue
    if "Recompute diag" in l:
        m=re.search(r"isl=(\d+) .*full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)",l)
        if not m: continue
        isl,full,swa,hp,hl,pre,unc=int(m[1]),int(m[2]),m[3],int(m[4]),int(m[5]),int(m[6]),int(m[7])
        if full-pre>=4096 and not hp>hl:
            un+=1; unt+=full-pre; un0+= (pre==0)
        if unc<8192: continue
        nrd+=1
        k="no full-KV hit" if full<4096 else "load-back refused" if hp>hl else "window missing" if full-pre>=4096 else "full KV ends at prefix"
        c[k]+=1; tok[k]+=unc
    elif "KV free fence" in l:
        m=re.search(r"non-forward pool allocations (\d+), device syncs (\d+) \(([\d.]+) per allocation, ([\d.]+) ms\)",l)
        if m: nf+=1; al+=int(m[1]); fn+=int(m[2]); fs+=float(m[4])/1e3
print("  recompute classes, 8,192+ uncached (requests / uncached M tokens):", {k:(c[k], round(tok[k]/1e6,2)) for k in sorted(c)}, "matched lines", nrd)
print(f"  cached full KV not used (4,096+ beyond the prefix): {un} requests, {unt/1e6:.2f} M tokens, {un0} of them from prefix 0")
print(f"  fence: allocations {al}, device syncs {fn}, {fs:.0f} s (matched lines {nf})")'
/bin/sleep 2; n=$(wc -l < $IT)
[ "$n" -gt 100 ] && $PY $R/dev_gaps.py /dev/shm/tools/exe/$j.txt $IT 3600 2>&1 | head -34 | cut -c1-170
rm -f $IT
