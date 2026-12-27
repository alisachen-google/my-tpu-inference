#!/bin/bash
# bypcount.sh <nap run> [...]: while the runs live, keep the queue bypass's counter lines of the first prefill stage in stall/<run>.byp.txt.
# Reads pod logs only. Needed for runs whose recipe does not keep "prefill_hol_bypass" lines in the saved engine log.
cd /mnt/disks/scratch/alisachen/ubench-muse
NK="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-nap -n ubench-regression-tests"; end=$((SECONDS+7200)); w=300; none=0
while [ $SECONDS -lt $end ]; do
  pods=$($NK get pods --no-headers 2>/dev/null); alive=0
  for n in "$@"; do
    p=$(echo "$pods" | awk -v n="$n-sglang-server-0-0-" 'index($1,n)==1 && $3=="Running"{print $1; exit}'); [ -z "$p" ] && continue
    alive=1; timeout 90 $NK logs $p -c sglang-server --since=${w}s 2>/dev/null | grep -a 'prefill_hol_bypass:' | grep -a 'PP0 ' >> stall/$n.byp.txt; sort -u -o stall/$n.byp.txt stall/$n.byp.txt
  done
  [ $alive = 0 ] && { none=$((none+1)); [ $none -ge 3 ] && break; }
  sleep 120
done
for n in "$@"; do echo "$n: $(wc -l < stall/$n.byp.txt 2>/dev/null) counter lines; last: $(tail -1 stall/$n.byp.txt 2>/dev/null | cut -c1-220)"; done
