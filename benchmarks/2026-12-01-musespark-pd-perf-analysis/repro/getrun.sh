#!/usr/bin/env bash
# getrun.sh <run>...: copy per-request exports from the bucket to perreq/<run>.jsonl
cd /mnt/disks/scratch/alisachen/ubench-muse
for n in "$@"; do ( [ -s perreq/$n.jsonl ] && exit; f=$(timeout 30 gsutil ls "gs://ubench-logs/alisachen-tpu7x/muse-pd/$n/outputs/**" 2>/dev/null | grep 'profile_export.jsonl' | tail -1); [ -n "$f" ] && timeout 60 gsutil -q cp "$f" perreq/$n.jsonl && echo "got $n" ) & done; wait
