#!/usr/bin/env bash
# ppsec.sh <job-id> <minutes>: samples PPSEC lines (all ranks) from the prefill pod every 12 s; kubelet rotates the log, so coverage is partial.
id=$1; export KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc; N=cloud-devkit-jobs; out=/dev/shm/gsclog/bub/$id.ppsec.txt
p=$(kubectl -n $N get pods -o name 2>/dev/null | grep "$id-sglang-server-0-0" | head -1)
end=$(( $(date +%s) + 60*$2 ))
while [ $(date +%s) -lt $end ]; do
  kubectl -n $N logs $p -c sglang-server --since=16s 2>/dev/null | grep -a "PPSEC" >> $out
  /bin/sleep 12
done
sort -u $out -o $out; echo "$id $(wc -l < $out) PPSEC lines, pod $p"
