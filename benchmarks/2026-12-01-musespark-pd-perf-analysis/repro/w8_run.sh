#!/usr/bin/env bash
# dc_run.sh <name> <repro submit script> <its args...>: like ub_run.sh, but sends the run to the default cdk cluster
# (cloud-devkit-gke) as a cdk job: the gsc-only recipe arguments of the submit script are dropped and the cluster
# selection is reset. DC_TOPOLOGY picks the nodes: 2x2x1 (default: two single-host 4-chip nodes, the tpu7x-singlehost-*
# pools) or 2x2x2 (one two-host slice of a tpu7x-multihost-spot-* pool, one engine per host).
# DC_STORAGE=<class>[:<size>] sets the model volume (default since 2026-12-20: dynamic-rwo:640Gi; an empty DC_STORAGE gives
# the recipe's premium-rwo, 1024Gi, which twice left pods pending on "VolumeBinding ... context deadline exceeded"). premium-rwo counts
# against the region's SSD quota, which runs full; dynamic-rwo gives a Hyperdisk, which does not, but fills slower.
# The weights are 497 GiB. DC_DRY=1 renders the recipe to <name>.dc.rendered.yaml and submits nothing.
# DC_RX="K=V K=V" adds recipe arguments (e.g. COMPILE_CACHE_SAVE=true, COMPILE_CACHE_FROM=<job id>).
export DC_NAME=$1 DC_HERE=$(cd "$(dirname "$0")" && pwd); S=$2; shift 2
cdkx() {
  local real="$HOME/bin/cdkx"
  if [ "$1" != job ] || [ "$2" != create ]; then env CDK_CLUSTER=cloud-tpu-shared-capacity-cdk KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" "$real" "$@"; return; fi
  local recipe=$3; shift 3
  local a=() kv=()
  while [ $# -gt 0 ]; do
    case "$1" in
      --log-mode) shift 2;;
      -t|--pending-timeout-seconds|--map-dir) a+=("$1" "$2"); shift 2;;
      MODEL_STORAGE_CLASS=*|EPHEMERAL_STORAGE=*) shift;;
      TPU_TOPOLOGY=*) kv+=("TPU_TOPOLOGY=${DC_TOPOLOGY:-2x2x1}"); shift;;
      *) kv+=("$1"); shift;;
    esac
  done
  local DC_STORAGE=${DC_STORAGE-dynamic-rwo:640Gi}
  if [ -n "${DC_STORAGE:-}" ]; then
    kv+=("MODEL_STORAGE_CLASS=${DC_STORAGE%%:*}")
    case "$DC_STORAGE" in *:*) kv+=("MODEL_STORAGE_SIZE=${DC_STORAGE#*:}");; esac
  fi
  for x in ${DC_RX:-}; do kv+=("$x"); done
  if [ "${DC_DRY:-0}" = 1 ]; then
    env CDK_CLUSTER=cloud-tpu-shared-capacity-cdk KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" "$real" recipe render "$recipe" "${kv[@]}" --no-color > "$DC_HERE/$DC_NAME.dc.rendered.yaml" 2> "$DC_HERE/$DC_NAME.dc.render.err"
    echo "dry: $DC_HERE/$DC_NAME.dc.rendered.yaml ($(wc -l < "$DC_HERE/$DC_NAME.dc.rendered.yaml") lines)" 1>&2; echo "dry:$DC_NAME"; return
  fi
  env CDK_CLUSTER=cloud-tpu-shared-capacity-cdk KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" "$real" job create "$recipe" "${a[@]}" "${kv[@]}"
}
export -f cdkx
bash "$S" "$@"
