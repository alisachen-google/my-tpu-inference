#!/bin/bash
# dcearly.sh <cdk job id> [pattern='\[dram-offload\] stock']: an early look at a running job on the default cdk
# cluster without kubectl: the server pods' rolled logs in gs://cloud-devkit/jobs/<id>/logs/ (the decode pod rolls
# about every nine minutes during a run; the prefill pod's log mostly arrives at the end). Prints, per server pod,
# the first and the last two lines of rank TP0 that match the pattern, from the oldest and the newest rolled file.
set -u; id=$1; pat=${2:-'\[dram-offload\] stock'}
T=$(mktemp -d /mnt/disks/scratch/alisachen/tmp/dcearly.XXXXXX); trap 'rm -rf "$T"' EXIT
files=$(timeout 120 gsutil ls "gs://cloud-devkit/jobs/$id/logs/**" 2>/dev/null | grep 'sglang-server\.0\.[0-9-]*\.gz$')
[ -z "$files" ] && { echo "no rolled server logs yet for $id"; exit 1; }
for pod in $(echo "$files" | awk -F/ '{print $(NF-1)}' | sort -u); do
  mine=$(echo "$files" | grep "/$pod/" | sort); n=$(echo "$mine" | wc -l)
  first=$(echo "$mine" | head -1); last=$(echo "$mine" | tail -1)
  echo "== $pod: $n rolled files, $(basename $first) .. $(basename $last)"
  timeout 600 gsutil -q cp "$first" $T/a.gz && zcat $T/a.gz | grep -a ' TP0 ' | grep -a -m1 "$pat" | cut -c1-420
  if [ "$last" != "$first" ]; then timeout 600 gsutil -q cp "$last" $T/b.gz; else cp $T/a.gz $T/b.gz; fi
  zcat $T/b.gz | grep -a ' TP0 ' | grep -a "$pat" | tail -2 | cut -c1-420
done
