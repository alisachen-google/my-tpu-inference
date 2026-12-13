#!/bin/bash
# after_midnight.sh: the runs planned on 2026-12-13 for the first minutes of 2026-12-14 UTC (one-hour phases).
#  1. P/D 1P:3D with cap 4 at 72, 84, 96 and 120 lanes, and 96 lanes with cap 5 (user: "add more lanes").
#  2. Aggregated, capped batch, the parts of the curve not yet measured (user: "apply this to other points").
set -u; export PATH="$HOME/bin:$PATH"
H=$(date -u +%H); [ "$H" -lt 20 ] || { echo "not after midnight UTC ($H h): not submitting"; exit 1; }
L=/mnt/disks/scratch/alisachen/tmp/lad; U=/mnt/disks/scratch/alisachen/ubench-muse
cd $U && bash hi_intv_gsc.sh "72:4:3 84:4:3 96:4:3 120:4:3 96:5:3" > $L/w16.out 2>&1
python3 - <<'PY'
import re
out=[]
for l in open('/mnt/disks/scratch/alisachen/tmp/lad/w16.out'):
    m=re.search(r'(j-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4})', l); d=re.search(r'\| (lanes \d+ cap \d+ decodes (\d+) verify \d+ policy \w+)', l)
    if m and d: out.append(f"{m.group(1)} | {d.group(1)} chips {4*(1+int(d.group(2)))}")
open('/mnt/disks/scratch/alisachen/tmp/lad/w16.ids','w').write('\n'.join(out)+'\n'); print(len(out),'P/D ids')
PY
export KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc; cd ~/cloud-devkit; : > $L/w17.ids
sub() { conc=$1; prof=$2; name=$3; i=$(echo "$prof" | cut -d, -f3)
  J=$(cdkx job create muse-agg-agentx-alisachen -t agent-jobs,alisachen,ws3,muse-agg-best-curve,conc-$conc,alisachen-muse-tpu7x-agg-i$i-agentx --pending-timeout-seconds 3600 --log-mode k8s-sync-log CONC=$conc DIAG=1 DURATION=3600 PROF=$prof NO_ADAPTIVE=1 BENCH_NAME=$name MODEL_STORAGE_SIZE=704Gi 2>&1 | grep -o "j-[0-9a-f]\{8\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}-[0-9a-f]\{4\}" | head -1)
  echo "$J | aggregated $conc lanes profile $prof ($name) chips 4" | tee -a $L/w17.ids; }
# high-throughput end
sub 32 16,4,64,None muse-agg-i64-c32-r16; sub 32 16,4,32,None muse-agg-i32-c32-r16; sub 32 20,4,32,None muse-agg-i32-c32-r20
# gaps between measured points
sub 32 12,4,96,None muse-agg-i96-c32-r12; sub 32 10,4,128,None muse-agg-i128-c32-r10; sub 32 12,4,192,None muse-agg-i192-c32-r12; sub 32 10,4,256,None muse-agg-i256-c32-r10
# fewer lanes, so that fewer requests wait
sub 16 8,4,256,None muse-agg-i256-c16-r8; sub 16 5,4,256,None muse-agg-i256-c16-r5; sub 22 6,4,256,None muse-agg-i256-c22-r6; sub 26 6,4,256,None muse-agg-i256-c26-r6
# repeats of single runs on the line
sub 32 12,4,64,None muse-agg-i64-c32-r12-b; sub 32 12,4,128,None muse-agg-i128-c32-r12-b; sub 32 6,4,256,None muse-agg-i256-c32-r6-b
date -u +"%H:%M:%S UTC submitted"
