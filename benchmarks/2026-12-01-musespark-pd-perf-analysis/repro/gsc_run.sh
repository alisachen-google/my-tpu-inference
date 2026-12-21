#!/usr/bin/env bash
# gsc_run.sh <name> <repro submit script> <its args...>: like dc_run.sh, but sends the run to bodaborg-tpu7x-gsc (a cdk
# booking r-xxxxx takes the owner's jobs during its window; a job that still runs when the window ends is killed).
# DC_RX="K=V K=V" adds recipe arguments (COMPILE_CACHE_FROM=<job id>, COMPILE_CACHE_SAVE=true). DC_DRY=1 renders only.
export DC_NAME=$1 DC_HERE=$(cd "$(dirname "$0")" && pwd); S=$2; shift 2
cdkx() {
  local real="$HOME/bin/cdkx"; export CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG="$HOME/.config/cdk/kubeconfig-gsc" CDK_ROOT_DIR="$HOME/cloud-devkit"
  if [ "$1" != job ] || [ "$2" != create ]; then "$real" "$@"; return; fi
  local recipe=$3; shift 3; local a=() kv=()
  while [ $# -gt 0 ]; do case "$1" in
    --log-mode) shift 2;;
    -t|--pending-timeout-seconds|--map-dir) a+=("$1" "$2"); shift 2;;
    MODEL_STORAGE_CLASS=*|MODEL_STORAGE_SIZE=*|EPHEMERAL_STORAGE=*|TPU_TOPOLOGY=*) shift;;
    *) kv+=("$1"); shift;; esac; done
  kv+=(TPU_TOPOLOGY=2x2x2 EPHEMERAL_STORAGE=none MODEL_STORAGE_CLASS=dynamic-rwo MODEL_STORAGE_SIZE=704Gi ${DC_RX:-})
  if [ -n "${DC_DRY:-}" ]; then "$real" recipe render "$recipe" "${kv[@]}" --no-color > "$DC_HERE/$DC_NAME.gsc.rendered.yaml" 2>&1; echo "dry: $DC_NAME $(wc -l < "$DC_HERE/$DC_NAME.gsc.rendered.yaml")"; return; fi
  "$real" job create "$recipe" "${a[@]}" --log-mode k8s-sync-log "${kv[@]}"
}
export -f cdkx
bash "$S" "$@"
