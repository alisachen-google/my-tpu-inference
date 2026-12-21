#!/usr/bin/env bash
# stat.sh: phase of every live run on phx ($1 = namespace) and nap; logs to stall/<run>.bench.log
cd /mnt/disks/scratch/alisachen/ubench-muse; NS=${1:-r-28c5f}
P="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-gscphx -n $NS"; K="--kubeconfig $HOME/.config/cdk/kubeconfig-nap"; ctx=$(kubectl $K config current-context); KN="kubectl $K --context $ctx -n ubench-regression-tests"
st() { local k="$1"; for p in $($k get pods --no-headers 2>/dev/null | grep -- '-bench-' | grep "$2" | awk '{print $1"="$3}'); do ( n=${p%%-bench*}; timeout 40 $k logs ${p%%=*} -c bench > stall/$n.bench.log 2>/dev/null; echo "$n ${p##*=} | $(grep -a -v '^+' stall/$n.bench.log | grep -a -o 'Phase [a-z]* progress | [a-z]*=[0-9/,]*.*elapsed=[0-9.]*\|^KVVAL_ROUND round[0-9][^c]*\|^GSM8K n=.*\|AgentX sweeps completed.*' | tail -1 | cut -c1-130) $(grep -a -v '^+' stall/$n.bench.log | grep -a -i 'Traceback\|aborting run' | tail -1 | cut -c1-140)" ) & done; wait; }
st "$P" '^w' | sort; echo -- nap; st "$KN" '^h2\|^nhostkv\|^nfork\|^nkv\|^nppoff' | sort
