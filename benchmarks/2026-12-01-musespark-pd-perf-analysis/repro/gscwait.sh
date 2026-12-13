#!/bin/bash
# gscwait.sh <ids file> [max polls=60] [seconds between polls=180]: wait until every gsc job of the file is terminal,
# then print each job's result. Lines of the ids file: "<job id> | <description> chips <n>".
# A job missing from the listing counts as not finished (a listing that is too short must not look like "done").
set -u; export PATH="$HOME/bin:$PATH" KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
F=$1; N=${2:-60}; S=${3:-180}; cd ~/cloud-devkit
for i in $(seq 1 "$N"); do
  R=$(timeout 150 cdkx job list -n 400 -o json 2>/dev/null | python3 -c "
import sys, json, collections
ids = [l.split()[0] for l in open('$F') if l.strip()]
d = {j['id']: j.get('job_status', '?') for j in json.load(sys.stdin)}
st = [d.get(i, 'missing') for i in ids]
print(dict(collections.Counter(st)), 'DONE' if all(s in ('Succeeded', 'Failed', 'Deleted') for s in st) else '')
" 2>/dev/null)
  echo "$(date -u +%H:%M) status: $R"
  case "$R" in *DONE*) break ;; esac
  /bin/sleep "$S"
done
while read -r J REST; do
  [ -n "$J" ] || continue
  CH=$(echo "$REST" | grep -o "chips [0-9]*" | awk '{print $2}')
  echo "$(echo "$REST" | sed 's/^| //') => $(bash /mnt/disks/scratch/alisachen/ubench-muse/gscres.sh "$J" "$CH" 2>&1 | sed 's/RESULT //' | cut -c1-230)"
done < "$F"
