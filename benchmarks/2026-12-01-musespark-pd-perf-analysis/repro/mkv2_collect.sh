#!/usr/bin/env bash
# collect.sh <ids-file>: waits until every job in the file is terminal, prints MK_BENCH lines, deletes the jobs.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
F=$1; W=$(awk '{print $2}' $F | tr '\n' ' ')
for k in $(seq 1 60); do /bin/sleep 120
S=$(cdkx job list -o json 2>/dev/null | /mnt/disks/scratch/alisachen/venv-ws1/bin/python -c '
import json,sys
want=sys.argv[1].split()
st={j["id"]:j.get("job_status") for j in json.load(sys.stdin)}
print(" ".join(str(st.get(w)) for w in want))' "$W" 2>/dev/null)
case "$S" in *Running*|*Pending*|*InQueue*|*None*|"") ;; *) break;; esac; done
echo "$(date -u +%H:%M) $S"
while read tag j; do echo "== $tag $j"; cdkx job log $j --no-color </dev/null 2>/dev/null > /dev/shm/mkv2/$j.log; grep -a "MK_BENCH \|MK_BENCH_FAIL\|Error" /dev/shm/mkv2/$j.log | grep -v "^+" | /mnt/disks/scratch/alisachen/venv-ws1/bin/python -c '
import sys,json
for l in sys.stdin:
    if "MK_BENCH {" in l:
        d=json.JSONDecoder().raw_decode(l[l.index("{"):])[0]; print(" ",d["case"],d["rows"],"med",d["step_ms_median"],"min",d["step_ms_min"],"p90",d["step_ms_p90"],"q4",d.get("q4_tuned"),d.get("overrides"))
    else: print(" ",l.strip()[:300])'; done < $F
[ "${KEEP:-0}" = 1 ] || while read tag j; do cdkx job delete $j 2>&1 | tail -1; done < $F
