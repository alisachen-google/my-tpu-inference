#!/bin/bash
# kvget.sh <job>: KVVAL lines of the last bench pod that has any -> kv.<job>.txt
export PATH="$HOME/bin:$PATH" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
J=$1; cd /mnt/disks/scratch/alisachen/tmp/lad; : > kv.$J.txt
for P in $(cdkx job log $J --no-color < /dev/null 2>&1 | grep -o "\-p [^ ]*bench[^ ]* -c bench" | awk '{print $2}'); do cdkx job log $J -p $P -c bench --no-color < /dev/null 2>/dev/null | grep -a "^KVVAL" > kv.tmp.$J; [ -s kv.tmp.$J ] && cp kv.tmp.$J kv.$J.txt; done; rm -f kv.tmp.$J; wc -l < kv.$J.txt
