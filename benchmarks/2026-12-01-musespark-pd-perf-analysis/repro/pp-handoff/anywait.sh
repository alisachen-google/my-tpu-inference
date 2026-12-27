#!/bin/bash
# anywait.sh "<cdk names>" "<nap names>" [secs]: wait for the named runs (from jobs22.txt; nap = JobSet names). Returns when ANY of them ends
# (Succeeded/Completed/Failed/Deleted), printing the state of all. Give the list without the ended ones to wait for the next.
cd /mnt/disks/scratch/alisachen/ubench-muse; export PATH=$HOME/bin:$PATH KUBECONFIG=$HOME/.config/cdk/kubeconfig CDK_ROOT_DIR=$HOME/cloud-devkit
NK="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-nap -n ubench-regression-tests"; end=$((SECONDS+${3:-14400})); last=; bad=0
while [ $SECONDS -lt $end ]; do
  a=; b=
  [ -n "$1" ] && a=$(cdkx job list -n 300 -o json 2>/dev/null | python3 -c '
import json,sys
want=set(sys.argv[1].split()); w={}
for l in open("jobs22.txt"):
    p=l.split()
    if len(p)>1 and p[0] in want and p[1].startswith("j-"): w[p[1]]=p[0]
print(" ".join(sorted(w[r["id"]]+"="+str(r["job_status"]) for r in json.load(sys.stdin) if r["id"] in w)))' "$1" 2>/dev/null)
  [ -n "$2" ] && b=$($NK get jobset -o json 2>/dev/null | python3 -c '
import json,sys
want=set(sys.argv[1].split()); out=[]
for i in json.load(sys.stdin)["items"]:
    n=i["metadata"]["name"]
    if n in want:
        s=i.get("status",{}); r=s.get("restarts",0); out.append(n+"="+(s.get("terminalState") or ("Suspended" if i["spec"].get("suspend") else "Active"))+("(restarts %d)"%r if r else ""))
print(" ".join(sorted(out)))' "$2" 2>/dev/null)
  s="$a $b"
  if { [ -n "$1" ] && [ -z "$a" ]; } || { [ -n "$2" ] && [ -z "$b" ]; }; then bad=$((bad+1)); [ $bad -ge 15 ] && { echo "$(date -u +%H:%M:%S) no answer from the cluster for 15 polls (login expired?)"; exit 1; }
  else bad=0; [ "$s" != "$last" ] && { echo "$(date -u +%H:%M:%S) $s"; last=$s; }
    case "$s" in *Succeeded*|*Completed*|*Failed*|*Deleted*) echo "ended: $(echo "$s" | tr ' ' '\n' | grep -E 'Succeeded|Completed|Failed|Deleted' | tr '\n' ' ')"; exit 0;; esac; fi
  sleep 60
done; echo "timeout: $last"
