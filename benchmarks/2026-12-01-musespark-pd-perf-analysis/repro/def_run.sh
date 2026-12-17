#!/usr/bin/env bash
# def_run.sh <repro submit script> <its args...>: run a gsc submit script (submkep.sh, kvfast.sh) on the default
# cdk cluster instead: same recipe on two tpu7x 2x2x1 hosts, without the gsc-only recipe arguments.
S=$1; shift
cdkx() {
  if [ "$1" != job ] || [ "$2" != create ]; then command cdkx "$@"; return; fi
  local a=()
  for x in "$@"; do case "$x" in MODEL_STORAGE_CLASS=*|EPHEMERAL_STORAGE=*|TPU_TOPOLOGY=*) ;; *) a+=("$x");; esac; done
  ( unset CDK_CLUSTER; export KUBECONFIG=$HOME/.config/cdk/kubeconfig; command cdkx "${a[@]}" )
}
export -f cdkx
bash "$S" "$@"
