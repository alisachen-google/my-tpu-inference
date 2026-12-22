#!/usr/bin/env bash
# after1p2d.sh: when the two 1P:2D runs on us-west8 have ended, submit the cap-8 point there (its run on the default
# cluster was preempted by Kueue at 03:18 UTC after 56 minutes). Keeps my chips on that cluster at 64 or under.
H=/mnt/disks/scratch/alisachen/ubench-muse; cd $H; export PATH=$HOME/bin:$PATH CDK_ROOT_DIR=$HOME/cloud-devkit
st() { KUBECONFIG=$HOME/.config/cdk/kubeconfig timeout 90 cdkx job list -n 300 -o json 2>/dev/null | python3 -c "
import json,sys
try: d=json.load(sys.stdin)
except Exception: sys.exit(1)
print(sum(1 for j in d if j['id'] in ('j-a6004413-ebed-4137-8a17','j-7623f97a-087f-4e71-adff') and j['job_status'] in ('Running','Pending','InQueue')))"; }
end=$(( $(date +%s)+14400 )); while [ $(date +%s) -lt $end ]; do n=$(st) && [ "$n" = 0 ] && break; sleep 180; done
[ "$(date -u +%H)" -ge 19 ] && { echo "past 19:00 UTC: not submitting"; exit 0; }
echo "12 w8fd8 72 8 4 wt-pd-draftbf16" > w8.plan5
DD="SGLANG_TPU_DFLASH_FP8_DRAFT=0" bash w8wave.sh w8e w8.plan5 2>&1 | tail -2
awk '{print $1,$2,"w8"}' gscwave.w8e.ids >> jobs22.txt
