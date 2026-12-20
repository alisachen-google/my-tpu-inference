#!/bin/bash
# dcstocklive.sh <name> <cdk job id> <timed start HH:MM:SS> <timed end HH:MM:SS>: the stock analysis of a run that
# is still going, from the diagnostic files the job refreshes in GCS every four minutes (no kubectl needed).
# Writes stall/<name>live.* and runs perreq/stockdiag.py on them.
set -u; n=$1; id=$2; a=$3; b=$4; U=/mnt/disks/scratch/alisachen/ubench-muse; cd $U
files=$(timeout 120 gsutil ls "gs://cloud-devkit/jobs/$id/outputs/**" 2>/dev/null)
for r in prefill decode; do f=$(echo "$files" | grep "diag-$r.txt.gz" | tail -1); [ -z "$f" ] && { echo "no diag-$r yet"; exit 1; }; timeout 600 gsutil -q cp "$f" stall/${n}live.$r.gz; done
echo "timed window $a to $b UTC (live)" > stall/${n}live.collect.txt
echo "== $n $id, files read at $(date -u +%H:%M:%S)"; python3 perreq/stockdiag.py ${n}live
