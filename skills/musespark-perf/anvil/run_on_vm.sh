#!/bin/bash
# Run on a machine that can SSH to the VM inside the Anvil controller's VPC.
# Copies this directory to the VM, runs one of its scripts there, and keeps the output in a log.
#
#   export ANVIL_VM=<ssh host alias of the VM>     # an entry of ~/.ssh/config
#   export ANVIL_URL=http://<controller>:50070     # address: HANDOFF.md section 3
#   export ANVIL_USER=<you>@<domain>
#   bash run_on_vm.sh vm_status.sh
#   bash run_on_vm.sh vm_submit.sh base=muse_prefill_rpa_anvil.py \
#     "k512=muse_prefill_rpa_anvil.py --env SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:512:2"
#
# The log goes to $MUSE_ANVIL_OUT/vm_logs/ (default ~/.cache/muse-anvil/vm_logs/); read_round.py
# takes it as its argument.
#
# Every vm_submit.sh run creates new sweeps, and a dropped connection does not mean the submit
# failed. Run vm_status.sh before submitting a round again.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${ANVIL_VM:?set ANVIL_VM to the ssh host alias of the VM}"
: "${ANVIL_URL:?set ANVIL_URL to the http gateway of the Anvil controller}"
: "${ANVIL_USER:?set ANVIL_USER to the name sweeps are filed under}"
if [ $# -lt 1 ]; then
  echo "usage: run_on_vm.sh <script in this directory> [arguments for it]" >&2
  exit 2
fi
SCRIPT="$1"
shift
case "$SCRIPT" in
  */*) echo "the script must be a file name in $HERE, not a path: $SCRIPT" >&2; exit 2 ;;
esac
if [ ! -f "$HERE/$SCRIPT" ]; then
  echo "no such script: $HERE/$SCRIPT" >&2
  exit 2
fi

OUT="${MUSE_ANVIL_OUT:-$HOME/.cache/muse-anvil}/vm_logs"
mkdir -p "$OUT"
LOG="$OUT/$(date +%Y%m%d-%H%M%S)-${SCRIPT%.sh}-$$.log"

# Quote every value for the remote shell.
REMOTE="ANVIL_URL=$(printf '%q' "$ANVIL_URL") ANVIL_USER=$(printf '%q' "$ANVIL_USER") bash ~/anvil_cases/$(printf '%q' "$SCRIPT")"
for a in "$@"; do
  REMOTE+=" $(printf '%q' "$a")"
done

tar -C "$HERE" --exclude='__pycache__' -cf - . \
  | ssh -o ConnectTimeout=30 -o ServerAliveInterval=30 "$ANVIL_VM" \
      "mkdir -p ~/anvil_cases && tar -C ~/anvil_cases -xf - && $REMOTE" 2>&1 \
  | tee "$LOG"
rc=${PIPESTATUS[1]}
echo "log: $LOG"
exit "$rc"
