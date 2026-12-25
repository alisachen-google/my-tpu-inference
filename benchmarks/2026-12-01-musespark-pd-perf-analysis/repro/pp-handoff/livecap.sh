#!/usr/bin/env bash
# livecap.sh <nap jobset name>: while the run serves, append the offload lines of its prefill and decode pods to
# stall/<name>.{p,d}.live.txt every 40 s (the diag file's tail is lost when a short run's pods are torn down).
n=$1; cd /mnt/disks/scratch/alisachen/ubench-muse; K="--kubeconfig $HOME/.config/cdk/kubeconfig-nap"; ctx=$(kubectl $K config current-context); KN="kubectl $K --context $ctx -n ubench-regression-tests"
: > stall/$n.p.live.txt; : > stall/$n.d.live.txt; end=$(( $(date +%s)+7200 ))
while [ $(date +%s) -lt $end ]; do
  P=$(timeout 25 $KN get pods --no-headers 2>/dev/null | grep "^$n-"); b=$(echo "$P" | grep -- '-bench-' | awk '{print $1"="$3}')
  [ -z "$P" ] && { sleep 30; continue; }
  echo "$b" | grep -q 'Completed\|Error' && break
  up=$(timeout 30 $KN logs ${b%%=*} -c bench --tail=3000 2>/dev/null | grep -a -c 'health is up')
  if [ "${up:-0}" -gt 0 ]; then
    for x in "0-0 p" "0-1 d"; do set -- $x; p=$(echo "$P" | grep -- "-sglang-server-$1" | awk '{print $1}'); [ -n "$p" ] && timeout 35 $KN logs $p -c sglang-server --since=50s 2>/dev/null | grep -a '\[dram-offload\]\|dram-offload-trace\|declines push\|hit an exception' >> stall/$n.$2.live.txt; done
  else sleep 20; fi
  sleep 5
done; sort -u -o stall/$n.p.live.txt stall/$n.p.live.txt; sort -u -o stall/$n.d.live.txt stall/$n.d.live.txt; echo "$n captured: $(wc -l < stall/$n.p.live.txt) prefill, $(wc -l < stall/$n.d.live.txt) decode lines"
