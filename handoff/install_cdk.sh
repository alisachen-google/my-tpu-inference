#!/usr/bin/env bash
# install_cdk.sh: install the team's cdk client for the current user on a Linux x86-64 machine. Submits nothing.
#   bash install_cdk.sh           install what is missing, then check. Safe to run again: it never replaces what is there.
#   bash install_cdk.sh --check   only check
# The owner logs in first, twice: gcloud auth login; gcloud auth application-default login. Guide: cdk-install.md.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${CDK_ROOT_DIR:-$HOME/cloud-devkit}; DATA=${CDK_DATA_DIR:-$HOME/cloud-devkit-data}; CONF=$HOME/.config/cdk
WRAPPER=$HERE/../benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/pp-handoff/cdkx
PROGRAM=gs://cloud-devkit/cdk-vm-bootstrap/bin/cdk
# cluster file, cdk's name for the cluster (- is the default), cluster, project, region, extra flag
CLUSTERS="kubeconfig - cloud-devkit-gke cloud-tpu-inference-test us-central1
kubeconfig-cdkw8 cloud-tpu-shared-capacity-cdk bodaborg-tpu7x-cdk cloud-tpu-shared-capacity us-west8 --dns-endpoint"
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$ROOT CDK_DATA_DIR=$DATA; miss=0
ok() { echo "  ok       $*"; }; no() { echo "  MISSING  $*"; miss=$((miss + 1)); }
last() { tail -1 | cut -c1-160; }

echo "== tools"
[ "$(uname -sm)" = "Linux x86_64" ] && ok "Linux x86_64" || no "this cdk program is for Linux x86_64, not $(uname -sm)"
for c in gcloud git python3 gke-gcloud-auth-plugin git-credential-gcloud.sh; do command -v $c >/dev/null && ok $c || no "$c"; done

echo "== logins"
who=$(gcloud config get-value account 2>/dev/null)
e=$(gcloud storage ls "$PROGRAM" 2>&1 >/dev/null) && ok "gcloud reads the team bucket as ${who:-?}" \
  || no "gcloud (account ${who:-none}) cannot read the team bucket; run: gcloud auth login. $(echo "$e" | last)"
# Without the file, a cloud VM falls back to its own service account, which cdk cannot use.
adc=${GOOGLE_APPLICATION_CREDENTIALS:-${CLOUDSDK_CONFIG:-$HOME/.config/gcloud}/application_default_credentials.json}
e="no login file"; [ -s "$adc" ] && e=$(gcloud auth application-default print-access-token 2>&1 >/dev/null) && ok "application default login" \
  || no "run: gcloud auth application-default login. $(echo "$e" | last)"

if [ "${1:-}" != --check ]; then
  [ $miss = 0 ] || { echo; echo "Fix the $miss item(s) above, then run this again. Nothing was installed."; exit 1; }
  mkdir -p "$HOME/bin" "$CONF" "$DATA" || exit 1

  echo "== install"
  if [ -x "$HOME/bin/cdk" ]; then ok "~/bin/cdk is there (it updates itself)"
  elif e=$(gcloud storage cp "$PROGRAM" "$HOME/bin/cdk.new" 2>&1) && chmod 755 "$HOME/bin/cdk.new" && mv "$HOME/bin/cdk.new" "$HOME/bin/cdk"; then ok "installed ~/bin/cdk"
  else no "download of $PROGRAM: $(echo "$e" | last)"; fi

  if [ -e "$HOME/bin/cdkx" ]; then ok "~/bin/cdkx is there"
  elif install -m 755 "$WRAPPER" "$HOME/bin/cdkx"; then ok "installed ~/bin/cdkx"; else no "~/bin/cdkx"; fi

  # The owner's login finds and reads the repository; no key is needed. The helper is stored in this clone only.
  e=
  if [ -f "$ROOT/recipes.yml" ]; then ok "recipes in $ROOT are there ($(git -C "$ROOT" log -1 --format='%h %cs' 2>/dev/null))"
  elif url=$(gcloud source-manager repos describe cloud-devkit-recipes --region us-central1 --project cloud-tpu-inference-test --format='value(uris.gitHttps)' 2>&1) \
    && e=$(GIT_TERMINAL_PROMPT=0 git clone -q -c credential."https://*.*.sourcemanager.dev".helper=gcloud.sh "$url" "$ROOT" 2>&1); then
    ok "cloned the recipes to $ROOT ($(git -C "$ROOT" log -1 --format='%h %cs'))"
  else no "recipes repository, not readable as ${who:-?} (a VM's own service account is not enough: gcloud auth login). $(printf '%s\n' "$url" "$e" | grep -v '^$' | last)"; fi

  while read -r f _ cluster project region extra; do
    [ -s "$CONF/$f" ] && { ok "$CONF/$f is there"; continue; }
    e=$(KUBECONFIG=$CONF/$f gcloud container clusters get-credentials "$cluster" --project "$project" --region "$region" $extra 2>&1) \
      && ok "wrote $CONF/$f" || no "$CONF/$f: $(echo "$e" | last)"
  done <<< "$CLUSTERS"

  # The team's skills, for Claude Code only.
  if [ -d "$HOME/.claude" ] && [ -d "$ROOT/skills/cdk" ]; then
    mkdir -p "$HOME/.claude/skills"
    [ -e "$HOME/.claude/skills/cdk" ] || ln -s "$ROOT/skills/cdk" "$HOME/.claude/skills/cdk"
    grep -qxF '@~/.claude/skills/cdk/CDK.md' "$HOME/.claude/CLAUDE.md" 2>/dev/null || printf '\n@~/.claude/skills/cdk/CDK.md\n' >> "$HOME/.claude/CLAUDE.md"
    ok "cdk skills linked into ~/.claude"
  fi

  for line in 'export PATH="$HOME/bin:$PATH"' 'export KUBECONFIG="$HOME/.config/cdk/kubeconfig"' "export CDK_ROOT_DIR=\"$ROOT\"" "export CDK_DATA_DIR=\"$DATA\""; do
    grep -qxF "$line" "$HOME/.bashrc" 2>/dev/null || echo "$line" >> "$HOME/.bashrc"
  done
  ok "settings in ~/.bashrc (open a new shell, or: source ~/.bashrc)"
fi

echo "== does it work (read-only)"
rows() { python3 -c 'import json,sys; print(len(json.load(sys.stdin)))' 2>/dev/null; }
if [ -x "$HOME/bin/cdk" ] && [ -x "$HOME/bin/cdkx" ]; then
  n=$(KUBECONFIG=$CONF/kubeconfig timeout 90 cdkx recipe list -o json 2>/dev/null | rows) && ok "$n recipes" || no "cdkx recipe list"
  n=$(KUBECONFIG=$CONF/kubeconfig timeout 90 cdkx job list -a -n 5 -o json 2>/dev/null | rows) && ok "job database answers" || no "cdkx job list"
  while read -r f name cluster _; do
    [ "$name" = - ] && name=
    n=$(env ${name:+CDK_CLUSTER=$name} KUBECONFIG="$CONF/$f" timeout 90 cdkx usage -o json 2>/dev/null | rows) && ok "$cluster: $n nodes" || no "$cluster: cdkx usage failed with $CONF/$f"
  done <<< "$CLUSTERS"
else no "~/bin/cdk or ~/bin/cdkx: run this script without --check"; fi
echo; [ $miss = 0 ] && echo "CDK READY" || { echo "$miss item(s) missing"; exit 1; }
