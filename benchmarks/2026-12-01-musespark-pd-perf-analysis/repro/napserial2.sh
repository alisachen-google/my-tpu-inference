#!/usr/bin/env bash
# napserial.sh: one nap run at a time (the queue has no quota of its own tonight and my workloads can preempt
# borrowed cdk jobs). Waits for the run in flight to end, then submits the next. Fused bf16 draft, commit-16 kernel.
H=/mnt/disks/scratch/alisachen/ubench-muse; T=/mnt/disks/scratch/alisachen/tmp; cd $H; export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit; unset RUNNER DC_RX DC_DRY
K="--kubeconfig $HOME/.config/cdk/kubeconfig-nap"; K="$K --context $(kubectl $K config current-context) -n ubench-regression-tests"
F="SGLANG_TPU_DFLASH_FP8_DRAFT=0"
done_p() { local s; s=$(timeout 30 kubectl $K get jobset $1 -o jsonpath='{range .status.conditions[?(@.status=="True")]}{.type} {end}' 2>&1) || { echo "$s" | grep -q NotFound && return 0; return 1; }; echo "$s" | grep -q 'Completed\|Failed'; }
waitfor() { local end=$(( $(date +%s)+18000 )); while [ $(date +%s) -lt $end ]; do done_p $1 && return 0; sleep 120; done; return 1; }
run() { local r; r=$(VERQ=4 PEAX=SGLANG_TPU_DFLASH_FP8_DRAFT=0 DAXX='\"hicache_size\":84' TREE=$T/wt-pd-draftbf16 bash nap_1p1d_lpf.sh "$1 $2 $3 2700 $4 $F$G" 2>&1 </dev/null | tail -1); echo "$(date -u +%H:%M:%S) $1 ${r:0:110}"; }
prev=n32l64
for spec in "n32g3 64 32 12" "n32c2 64 32 12" "n32g3b 64 32 12"; do set -- $spec; G=; case $1 in n32g3*) G=",SGLANG_DECODE_MAX_LONG_TRANSFER_REQS=3";; esac
  waitfor $prev || { echo "$(date -u +%H:%M) $prev did not end in 5 h: stopping"; exit 1; }
  [ "$(date -u +%H)" -ge 19 ] && { echo "past 19:00 UTC: stopping"; exit 0; }
  echo "$(date -u +%H:%M) $prev ended"; run $1 $2 $3 $4; prev=$1
done
echo "serial chain submitted its last run"
