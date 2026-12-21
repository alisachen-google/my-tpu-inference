#!/usr/bin/env bash
# ubench_submit.sh <name> <tree-dir> <recipe K=V ...>
# Renders musespark-pd-agentx-alisachen with the given K=V, ports it to ubench-regression-tests (ubench_port.py),
# stages the tree tarball under gs://ubench-logs/alisachen-tpu7x/muse-pd/<name>/mapped-dirs/, and creates the
# <name>-launcher ConfigMap and the JobSet owned by it. DRY=1 stops after writing <name>.yaml.
set -euo pipefail
NAME=$1; TREE=$2; shift 2
HERE=$(cd "$(dirname "$0")" && pwd)
CTX=gke_cloud-tpu-shared-capacity_us-central1_bodaborg-tpu7x-nap; NS=${UB_NS:-ubench-regression-tests}  # UB_NS=<reservation namespace r-xxxxx> sends the run to a booked queue
K="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-nap -n $NS"
# UB_CLUSTER=phx: bodaborg-tpu7x-gsc-phx (booked namespaces since 2026-12-19); slices are cut to the annotated topology.
[ "${UB_CLUSTER:-nap}" = phx ] && { export ALLOW_SPOT=1; K="kubectl --kubeconfig $HOME/.config/cdk/kubeconfig-gscphx -n $NS"; }
export PATH="$HOME/bin:$PATH"
( export KUBECONFIG="$HOME/.config/cdk/kubeconfig"; cd "$HOME/cloud-devkit" && cdkx recipe render musespark-pd-agentx-alisachen "$@" --no-color ) > "$HERE/$NAME.rendered.yaml"
python3 "$HERE/ubench_port.py" "$HERE/$NAME.rendered.yaml" "$NAME" > "$HERE/$NAME.yaml"
python3 "$HERE/chkbench.py" "$HERE/$NAME.yaml" || { echo "script check failed: $NAME not submitted"; exit 1; }
echo "$*" > "$HERE/$NAME.args"
[ "${DRY:-0}" = 1 ] && { echo "dry: $HERE/$NAME.yaml"; exit 0; }
tar --exclude=.git -czf "$HERE/$NAME.tree.tar.gz" -C "$TREE" .
TOK=$(gcloud auth application-default print-access-token)
OBJ="alisachen-tpu7x/muse-pd/$NAME/mapped-dirs/tree.tar.gz"
curl -sf -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/gzip" --data-binary @"$HERE/$NAME.tree.tar.gz" \
  "https://storage.googleapis.com/upload/storage/v1/b/ubench-logs/o?uploadType=media&name=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1],safe=""))' "$OBJ")" \
  | python3 -c 'import json,sys; o=json.load(sys.stdin); print("staged", o["name"], o["size"])'
rm -f "$HERE/$NAME.tree.tar.gz"
# UB_DTREE=<dir>: a second tree for the decode pods, staged as tree-dec.tar.gz (the recipe reads it through DECODE_CODE).
if [ -n "${UB_DTREE:-}" ]; then
  tar --exclude=.git -czf "$HERE/$NAME.tree.tar.gz" -C "$UB_DTREE" .
  curl -sf -X POST -H "Authorization: Bearer $TOK" -H "Content-Type: application/gzip" --data-binary @"$HERE/$NAME.tree.tar.gz" \
    "https://storage.googleapis.com/upload/storage/v1/b/ubench-logs/o?uploadType=media&name=$(python3 -c 'import sys,urllib.parse;print(urllib.parse.quote(sys.argv[1],safe=""))' "${OBJ%tree.tar.gz}tree-dec.tar.gz")" \
    | python3 -c 'import json,sys; o=json.load(sys.stdin); print("staged", o["name"], o["size"])'
  rm -f "$HERE/$NAME.tree.tar.gz"
fi
python3 - "$HERE/$NAME.yaml" <<'PY' > "$HERE/$NAME.cm.yaml"
import sys
print(open(sys.argv[1]).read().split("\n---\n")[0])
PY
$K apply -f "$HERE/$NAME.cm.yaml"
UID_=$($K get configmap "$NAME-launcher" -o jsonpath='{.metadata.uid}')
python3 - "$HERE/$NAME.yaml" "$NAME" "$UID_" <<'PY' > "$HERE/$NAME.js.yaml"
import sys, yaml
d = yaml.safe_load(open(sys.argv[1]).read().split("\n---\n", 1)[1])
d["metadata"]["ownerReferences"] = [{"apiVersion": "v1", "kind": "ConfigMap", "name": sys.argv[2] + "-launcher", "uid": sys.argv[3]}]
print(yaml.safe_dump(d, sort_keys=False, width=10**6))
PY
$K create -f "$HERE/$NAME.js.yaml"
$K get jobset "$NAME" -o json | python3 -c "
import json,sys; j=json.load(sys.stdin); print('replicatedJobs:', [(rj['name'], len(rj['template']['spec'].get('template',{}).get('spec',{}).get('containers',[]))) for rj in j['spec']['replicatedJobs']])"
