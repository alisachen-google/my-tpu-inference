#!/bin/bash
# kvcollect.sh <name> <cdk job id>: collect a static KV check (kvfast.sh / kvstress_def.sh) run on the default cdk
# cluster: engine logs to stall/<name>.{prefill,decode}.gz, the client's KVVAL lines to stall/<name>.bench.log.
# Then: python3 repro/kvfast_score.py 21900 24 <label>=stall/<name>.bench.log, and kvxfer.py <name> for the
# offload's counters and transfer times.
set -u; n=$1; id=$2; export PATH="$HOME/bin:$PATH" KUBECONFIG="$HOME/.config/cdk/kubeconfig"
U=/mnt/disks/scratch/alisachen/ubench-muse; S=$U/stall; B=gs://cloud-devkit/jobs/$id
files=$(timeout 300 gsutil ls "$B/outputs/**" "$B/logs/**" 2>/dev/null)
for r in prefill decode; do f=$(echo "$files" | grep "diag-$r.txt.gz" | tail -1); [ -n "$f" ] && timeout 600 gsutil -q cp "$f" $S/$n.$r.gz && echo "$r log: $(du -h $S/$n.$r.gz | cut -f1)"; done
# The client's log: every archived log that carries KVVAL lines (the pod and container names differ by layout).
: > $S/$n.bench.log
for f in $(echo "$files" | grep '/logs/' | grep -v '_markers'); do
  case "$f" in *.gz) timeout 300 gsutil cat "$f" 2>/dev/null | zcat 2>/dev/null | grep -a 'KVVAL' >> $S/$n.bench.log;; *) timeout 300 gsutil cat "$f" 2>/dev/null | grep -a 'KVVAL' >> $S/$n.bench.log;; esac
done
if [ ! -s $S/$n.bench.log ]; then
  # Not archived yet: read the live log of the container that prints them.
  pair=$(cdkx job log $id --no-color < /dev/null 2>&1 | grep -- '-p .* -c ' | grep -i 'bench\|client' | head -1)
  [ -n "$pair" ] && cdkx job log $id $pair --no-color < /dev/null 2>/dev/null | grep -a 'KVVAL' > $S/$n.bench.log
fi
echo "KVVAL lines: $(wc -l < $S/$n.bench.log) (errors: $(grep -c 'ERROR' $S/$n.bench.log))"
