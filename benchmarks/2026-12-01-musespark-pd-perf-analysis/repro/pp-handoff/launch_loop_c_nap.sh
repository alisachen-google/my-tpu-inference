#!/bin/bash
# launch_loop_c_nap.sh (was cnap.sh; finished on 2026-12-25, kept as a record): STARTING THIS SCRIPT SUBMITS JOBS, whatever arguments it gets.
# Batch 2 of the covered-offer pairs. Launch pairs 11..15 on nap, one pair at a time, only while >= 32 chips of the queue's own quota are free
# (none after 20:30 UTC: no timed phase may cross 00:00). Then wait for every batch-2 run; return early on a failure.
cd /mnt/disks/scratch/alisachen/ubench-muse; export PATH=$HOME/bin:$PATH KUBECONFIG=$HOME/.config/cdk/kubeconfig CDK_ROOT_DIR=$HOME/cloud-devkit
NK="--kubeconfig $HOME/.config/cdk/kubeconfig-nap -n ubench-regression-tests"; todo=(11 12 13 14 15); up=0; last=; end=$((SECONDS+28800))
while [ $SECONDS -lt $end ]; do
  f=$(bash napfree.sh 2>/dev/null | awk '{print $1}')
  if [ ${#todo[@]} -gt 0 ] && [ "$(date -u +%H%M)" -lt 2030 ] && [ "${f:-0}" -ge 32 ]; then
    i=${todo[0]}; todo=("${todo[@]:1}"); bash wave1225c3.sh 0 "$i" 2>&1 | grep 'ub:' ; up=$((up+1)); echo "$(date -u +%H:%M) launched pair $i (free was $f)"; sleep 45; continue; fi
  [ "$(date -u +%H%M)" -ge 2030 ] && todo=()
  a=$(cdkx job list -n 200 -o json 2>/dev/null | python3 -c '
import json,sys,re
w={l.split()[1]:l.split()[0] for l in open("jobs22.txt") if re.match(r"c-(ctl|cov)(8|9|10) j-",l)}
print(" ".join(sorted(w[r["id"]]+"="+str(r["job_status"]) for r in json.load(sys.stdin) if r["id"] in w)))' 2>/dev/null)
  b=$(kubectl $NK get jobset -o json 2>/dev/null | python3 -c '
import json,sys,re
for i in sorted(json.load(sys.stdin)["items"],key=lambda i:i["metadata"]["name"]):
    n=i["metadata"]["name"]
    if re.fullmatch(r"c-(ctl|cov)1[1-5]",n):
        s=i.get("status",{}); print(n+"="+(s.get("terminalState") or ("Suspended" if i["spec"].get("suspend") else "Active")),end=" ")' 2>/dev/null)
  s="$a | $b| to launch: ${todo[*]:-none}"; [ -n "$a" ] && [ "$s" != "$last" ] && { echo "$(date -u +%H:%M:%S) free $f: $s"; last=$s; }
  case "$s" in *Failed*|*Deleted*) echo "a run failed"; exit 0;; esac
  [ ${#todo[@]} = 0 ] && [ "$(echo "$s" | grep -o 'Succeeded\|Completed' | wc -l)" = $((6+2*up)) ] && { echo done; exit 0; }
  sleep 60
done; echo "timeout: $last"
