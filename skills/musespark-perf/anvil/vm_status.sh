#!/bin/bash
# Runs ON the VM inside the Anvil controller's VPC (run_on_vm.sh sends it there).
# Read-only: the fleet and the caller's recent sweeps.
set -u
: "${ANVIL_URL:?set ANVIL_URL to the http gateway of the Anvil controller}"
: "${ANVIL_USER:?set ANVIL_USER to the name sweeps are filed under}"
export ANVIL_URL ANVIL_USER
export PATH="$HOME/.local/bin:$PATH"
if ! command -v anvil >/dev/null 2>&1; then
  echo "STOP: the anvil CLI is not installed here; vm_submit.sh installs it"
  exit 13
fi
echo "=== fleet ==="
anvil fleet status 2>&1 | grep -v "^  compiler" | head -n 30
echo
echo "=== recent sweeps ==="
anvil sweep list 2>&1 | head -n 20
echo "STATUS_DONE"
