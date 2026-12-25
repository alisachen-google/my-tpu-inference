#!/usr/bin/env bash
# ub_run.sh <name<=20> <repro submit script> <its args...>: like pd/pd_run.sh, but sends the run to
# ubench-regression-tests on bodaborg-tpu7x-nap through ubench_submit.sh (one tree). 120-minute limit there:
# use a timed phase of 2700 s or less. UB_RX="COMPILE_CACHE_SAVE=true" archives the compile cache to the run's outputs;
# UB_CC_FROM=<that run's name> starts a later run of the same tree from it (ubench_port.py).
export UB_NAME=$1 UB_HERE=$(cd "$(dirname "$0")" && pwd); S=$2; shift 2
cdkx() {
  if [ "$1" != job ] || [ "$2" != create ]; then command cdkx "$@"; return; fi
  shift 3
  local trees=() kv=()
  while [ $# -gt 0 ]; do
    case "$1" in
      -t|--pending-timeout-seconds|--log-mode) shift 2;;
      --map-dir) trees+=("${2%%:*}"); shift 2;;
      *) kv+=("$1"); shift;;
    esac
  done
  for x in ${UB_RX:-}; do kv+=("$x"); done   # UB_RX="K=V K=V": more recipe arguments, e.g. COMPILE_CACHE_SAVE=true
  local f=()
  for x in "${kv[@]}"; do case "$x" in MODEL_STORAGE_CLASS=*|EPHEMERAL_STORAGE=*|TPU_TOPOLOGY=*) ;; *) f+=("$x");; esac; done
  UB_DTREE="${trees[1]:-}" bash "$UB_HERE/ubench_submit.sh" "$UB_NAME" "${trees[0]}" "${f[@]}" 1>&2 && echo "ub:$UB_NAME"
}
export -f cdkx
bash "$S" "$@"
