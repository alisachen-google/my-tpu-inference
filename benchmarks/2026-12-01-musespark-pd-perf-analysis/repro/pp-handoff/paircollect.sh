#!/bin/bash
# paircollect.sh <name> [<name> ...]: collect finished AgentX runs into the files the paired readings need. Reads buckets only, submits nothing.
#   stall/<name>.collect.txt  result line and engine tables (napcollect.sh for nap runs, dccollect.sh for cdk jobs)
#   stall/<name>.prefill.gz   the prefill's log; stall/<name>.boot.txt: where requests wait before admission (boottime.py)
#   perreq/<name>.jsonl       the client's record of every request
#   stall/<name>.accept.txt   the draft's acceptance (acceptlen.py), read from the decode logs
# Cluster and job id come from jobs22.txt, where matched.sh writes them (ub:<name> = nap). L=<lanes> C=<cap> CH=<counted chips> for other
# layouts than 80 lanes, cap 16, 12 chips. Then: python3 perreq/pairsum.py <off prefix> <on prefix> 1,2,3,4 and perreq/waitsplit.py, rowhold.py,
# acceptlen.py <names>, perreq/ttftlen.py <off names> <on names>. The decode logs (stall/<name>.decode*.gz, 60 MB each) stay: delete them when read.
set -u; cd /mnt/disks/scratch/alisachen/ubench-muse || exit 1; L=${L:-80}; C=${C:-16}; CH=${CH:-12}
for n in "$@"; do
  id=$(awk -v n="$n" '$1==n{x=$2} END{print x}' jobs22.txt)
  case "$id" in
    ub:*) bash napcollect.sh $n $C $CH > stall/$n.collect.txt 2>&1
          f=$(gsutil ls "gs://ubench-logs/alisachen-tpu7x/muse-pd/$n/outputs/**/profile_export.jsonl" 2>/dev/null | tail -1); [ -n "$f" ] && gsutil -q cp "$f" perreq/$n.jsonl;;
    j-*)  CH=$CH bash dccollect.sh $n $id $L $C > stall/$n.collect.txt 2>&1;;
    *)    echo "$n: not in jobs22.txt"; continue;;
  esac
  w=$(grep -aoE 'timed (window|phase) [0-9:]{8} to [0-9:]{8}' stall/$n.collect.txt | head -1 | grep -oE '[0-9:]{8}' | tr '\n' ' ')
  [ -n "$w" ] && [ -s stall/$n.prefill.gz ] && [ -s perreq/$n.jsonl ] || { echo "$n: outputs incomplete, see stall/$n.collect.txt"; continue; }
  python3 perreq/boottime.py stall/$n.prefill.gz $w > stall/$n.boot.txt; python3 perreq/acceptlen.py $n | tail -1 > stall/$n.accept.txt
  grep -a '^RESULT' stall/$n.collect.txt | head -1 | cut -c1-220
done
