#!/bin/bash
# Runs ON the VM inside the Anvil controller's VPC (run_on_vm.sh sends it there).
# Checks the controller, installs the Anvil CLI if it is missing, and submits one detached sweep
# per argument.
#
#   vm_submit.sh <label>=<recipe.py>[ <anvil sweep create arguments>] ...
#
# One argument is one sweep: a label, "=", the recipe file, then extra arguments separated by
# spaces, for example
#   base=muse_prefill_rpa_anvil.py
#   "k512=muse_prefill_rpa_anvil.py --env SGLANG_TPU_FORCE_RPA_PREFILL_BLOCKS=256:32:512:2"
#   "probe=my_probe_anvil.py --compile-only --llo all"
#   "dense=muse_prefill_dense_anvil.py --bucket-timeout 120"
# New kernel shapes: --compile-only first. Timed sweeps: give a --bucket-timeout. A kernel that
# hangs takes a shared runner with it.
#
# Prints "<label> sweeps/<id>" lines after "=== submitted ===": read_round.py parses them.
# Every run submits new sweeps. Check vm_status.sh before repeating a round.
set -u
: "${ANVIL_URL:?set ANVIL_URL to the http gateway of the Anvil controller}"
: "${ANVIL_USER:?set ANVIL_USER to the name sweeps are filed under}"
export ANVIL_URL ANVIL_USER
export PATH="$HOME/.local/bin:$PATH"
cd "$(dirname "$0")" || exit 1
say() { echo; echo "=== $* ==="; }

if [ $# -lt 1 ]; then
  echo "usage: vm_submit.sh <label>=<recipe.py>[ <anvil sweep create arguments>] ..."
  exit 2
fi
# Validate every argument before anything is submitted.
for spec in "$@"; do
  label="${spec%%=*}"
  rest="${spec#*=}"
  if [ "$label" = "$spec" ] || [ -z "$label" ] || [ -z "$rest" ]; then
    echo "STOP: bad argument '$spec' (want <label>=<recipe.py>[ arguments])"
    exit 2
  fi
  read -r -a words <<< "$rest"
  if [ ! -f "${words[0]}" ]; then
    echo "STOP: no recipe file '${words[0]}' in $(pwd)"
    exit 2
  fi
done

say "controller health"
code=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$ANVIL_URL/healthz")
echo "healthz http=$code"
if [ "$code" != "200" ]; then
  echo "STOP: the Anvil controller does not answer from this machine"
  exit 10
fi

say "anvil CLI"
if ! command -v anvil >/dev/null 2>&1; then
  if ! python3 -c 'import ensurepip' 2>/dev/null; then
    echo "STOP: python3-venv is missing. Install it (sudo apt-get install -y python3-venv) and run again"
    exit 11
  fi
  curl -fsSL "$ANVIL_URL/v1/sdk/install.sh" | sh || { echo "STOP: the anvil SDK install failed"; exit 12; }
fi
if ! anvil --help >/dev/null 2>&1; then
  echo "STOP: the anvil CLI does not run"
  exit 13
fi
echo "anvil ok: $(command -v anvil)"

say "fleet"
anvil fleet status 2>&1 | grep -v "^  compiler" | head -n 12

say "submit (detached)"
IDS=()
for spec in "$@"; do
  label="${spec%%=*}"
  rest="${spec#*=}"
  read -r -a words <<< "$rest"
  echo "--- $label: $rest ---"
  # --roots python,. : the import roots of the sglang tree (sglang under python/, sglang_tpu at
  # the root). The recipe's SOURCE pins the fork, branch and commit.
  out=$(anvil sweep create --script "${words[0]}" --roots python,. "${words[@]:1}" --detach 2>&1)
  echo "$out" | tail -n 6
  IDS+=("$label $(echo "$out" | grep -o -E 'sweeps/[0-9]{8}-[0-9]{6}-[0-9a-f]+' | tail -n 1)")
done

say "submitted"
printf '%s\n' "${IDS[@]}"
echo "SUBMIT_DONE"
