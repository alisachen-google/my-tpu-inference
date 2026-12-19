#!/bin/bash
# dashrows.sh <sheet tag | job id ...>: what a cdk dash would plot for these jobs: the published result's
# tok/s per chip, p90 interactivity, lanes, first-token wait. A tag lists every job carrying it (mine and others').
export PATH="$HOME/bin:$PATH" KUBECONFIG="$HOME/.config/cdk/kubeconfig" CDK_ROOT_DIR="$HOME/cloud-devkit"
if [[ "$1" == j-* ]]; then ids="$*"; else ids=$(cdkx job list -a -t "$1" -n 400 -o json 2>/dev/null | python3 -c 'import json,sys; print(" ".join(j["id"] for j in json.load(sys.stdin)))'); fi
one() {
  cdkx job desc "$1" 2>/dev/null | python3 -c '
import sys, yaml
d = yaml.safe_load(sys.stdin) or {}
kv = lambda l: {e["key"]: e["value"] for e in (l or []) if isinstance(e, dict) and "key" in e}
r = kv(d.get("result")); m = kv(r.get("metrics")) if isinstance(r.get("metrics"), list) else (r.get("metrics") or {})
f = lambda k, n=0: ("%.*f" % (n, m[k])) if isinstance(m.get(k), (int, float)) else "-"
print("%s | %s | %s | %s | %s | %s | %s | %s | %s" % (d.get("id"), str(d.get("create_time") or "")[:16], d.get("job_status"), r.get("bench", "-"), f("token_throughput_per_chip"), f("p90_interactivity_tok_s", 1), f("max_concurrency"), f("mean_ttft_ms"), f("benchmark_duration_s")))'
}
export -f one
echo "job | created | status | bench | tok/s per chip | p90 interactivity | lanes | mean TTFT ms | duration s"
printf '%s\n' $ids | xargs -P 6 -I{} bash -c 'one {}' | sort -t'|' -k2
