#!/bin/bash
# wave_a.sh: balanced P/D layouts (2026-12-13 23:38 UTC, warm-up after midnight) and three aggregated references.
set -u; export PATH="$HOME/bin:$PATH"; L=/mnt/disks/scratch/alisachen/tmp/lad; U=/mnt/disks/scratch/alisachen/ubench-muse
cd $U && LATE_OK=1 bash ratio_gsc.sh "3:5:228:16 3:6:240:12 3:7:230:8 2:5:160:8 3:9:224:4" > $L/wA.out 2>&1
cd $U && LATE_OK=1 bash hi_intv_gsc.sh "76:4:3 88:5:3 84:16:2" >> $L/wA.out 2>&1
python3 - <<'PY'
import re
out=[]
for l in open('/mnt/disks/scratch/alisachen/tmp/lad/wA.out'):
    m=re.search(r'(j-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4})', l)
    if not m: continue
    d=re.search(r'\| (lanes \d+ cap \d+ decodes (\d+) verify \d+ policy \w+)', l); r=re.search(r'\| (prefills .* chips \d+)', l)
    if r: out.append(f"{m.group(1)} | {r.group(1)}")
    elif d: out.append(f"{m.group(1)} | {d.group(1)} chips {4*(1+int(d.group(2)))}")
open('/mnt/disks/scratch/alisachen/tmp/lad/wA.ids','w').write('\n'.join(out)+'\n'); print(len(out),'P/D ids')
PY
export KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc; cd ~/cloud-devkit; : > $L/wAagg.ids
sub() { conc=$1; prof=$2; name=$3; i=$(echo "$prof" | cut -d, -f3)
  J=$(cdkx job create muse-agg-agentx-alisachen -t agent-jobs,alisachen,ws3,muse-agg-best-curve,conc-$conc,alisachen-muse-tpu7x-agg-i$i-agentx --pending-timeout-seconds 3600 --log-mode k8s-sync-log CONC=$conc DIAG=1 DURATION=3600 PROF=$prof NO_ADAPTIVE=1 BENCH_NAME=$name MODEL_STORAGE_SIZE=704Gi 2>&1 | grep -o "j-[0-9a-f]\{8\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}" | head -1)
  echo "$J | aggregated $conc lanes profile $prof ($name) chips 4" | tee -a $L/wAagg.ids; }
sub 32 16,4,64,None muse-agg-i64-c32-r16; sub 32 16,4,32,None muse-agg-i32-c32-r16; sub 32 20,4,32,None muse-agg-i32-c32-r20
cat $L/wA.ids; date -u +"%H:%M:%S UTC submitted"
