#!/usr/bin/env bash
# gsc_fasttail.sh <job-id>: like gsc_logtail.sh but polls every 12 s. The server pods log so much (TPU VLOG) that the
# kubelet rotates the container log every minute or two and `kubectl logs` only reads the current file; a slow poll
# loses most scheduler lines. Appends to the same /dev/shm/gsclog/<id>/{p,d}.txt; sort -u before counting.
id=$1; N=cloud-devkit-jobs; D=/dev/shm/gsclog/$id; mkdir -p $D
export KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
PAT='transfer failed|megakernel built|transfer deadline|staging slot|layout_fingerprint|RaidenKVManager rank[0-9]* Raiden|Radix sessions|Prefill batch|Decode batch|ecompute|Auto profiling|Traceback|Error:|Allocating .* host pool|KV Cache is allocated|max_total_num_tokens='
miss=0
while [ $miss -lt 400 ]; do
  pods=$(kubectl get pods -n $N -o name 2>/dev/null | grep "${id:2:8}" | grep server | sed 's#pod/##')
  [ -z "$pods" ] && miss=$((miss+1)) || miss=0
  for p in $pods; do r=p; case $p in *server-0-1-*) r=d;; esac
    kubectl logs -n $N $p -c sglang-server --since=20s 2>/dev/null | grep -a -E "$PAT" | grep -a -v '^+' >> $D/$r.txt &
  done; wait
  /bin/sleep 12
done
