#!/usr/bin/env bash
# install_cdk.sh: install the team's cdk client for the current user on a Linux x86-64 machine. Submits nothing.
#   bash install_cdk.sh           install what is missing, then check. Safe to run again: it never replaces what is there.
#   bash install_cdk.sh --check   only check
# Needs one login file, made by the owner: gcloud auth application-default login. Guide: cdk-install.md.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${CDK_ROOT_DIR:-$HOME/cloud-devkit}; DATA=${CDK_DATA_DIR:-$HOME/cloud-devkit-data}; CONF=$HOME/.config/cdk
WRAPPER=$HERE/../benchmarks/2026-12-01-musespark-pd-perf-analysis/repro/pp-handoff/cdkx
PROGRAM=gs://cloud-devkit/cdk-vm-bootstrap/bin/cdk
# access file, cdk's name for the cluster (default: none needed; -: not a cdk cluster), cluster, project, region
CLUSTERS="kubeconfig default cloud-devkit-gke cloud-tpu-inference-test us-central1
kubeconfig-cdkw8 cloud-tpu-shared-capacity-cdk bodaborg-tpu7x-cdk cloud-tpu-shared-capacity us-west8
kubeconfig-nap - bodaborg-tpu7x-nap cloud-tpu-shared-capacity us-west8
kubeconfig-gscphx - bodaborg-tpu7x-gsc-phx cloud-tpu-shared-capacity us-west8"
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$ROOT CDK_DATA_DIR=$DATA; miss=0
ok() { echo "  ok       $*"; }; no() { echo "  MISSING  $*"; miss=$((miss + 1)); }
last() { grep -v '^$' | tail -1 | cut -c1-160; }

# access_file <path> <cluster> <project> <region>: write a kubeconfig that logs in with the application default login.
access_file() {
  python3 - "$@" <<'PY'
import json, os, shutil, sys, urllib.error, urllib.request
path, cluster, project, region = sys.argv[1:]
url = f"https://container.googleapis.com/v1/projects/{project}/locations/{region}/clusters/{cluster}"
request = urllib.request.Request(url, headers={"Authorization": "Bearer " + os.environ["CLOUDSDK_AUTH_ACCESS_TOKEN"]})
try:
    d = json.load(urllib.request.urlopen(request, timeout=60))
except urllib.error.HTTPError as e:
    sys.exit(f"HTTP {e.code} from the GKE API")
dns = d.get("controlPlaneEndpointsConfig", {}).get("dnsEndpointConfig", {})
if dns.get("endpoint") and dns.get("allowExternalTraffic"):
    server = {"server": "https://" + dns["endpoint"]}
else:
    server = {"server": "https://" + d["endpoint"], "certificate-authority-data": d["masterAuth"]["clusterCaCertificate"]}
name = f"gke_{project}_{region}_{cluster}"  # the name gcloud would give it; cdk looks for it
plugin = {"apiVersion": "client.authentication.k8s.io/v1beta1", "command": shutil.which("gke-gcloud-auth-plugin"),
          "args": ["--use_application_default_credentials"], "provideClusterInfo": True, "interactiveMode": "Never"}
config = {"apiVersion": "v1", "kind": "Config", "preferences": {}, "current-context": name,
          "clusters": [{"name": name, "cluster": server}], "users": [{"name": name, "user": {"exec": plugin}}],
          "contexts": [{"name": name, "context": {"cluster": name, "user": name}}]}
with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
    json.dump(config, f, indent=1)
PY
}

echo "== tools"
[ "$(uname -sm)" = "Linux x86_64" ] && ok "Linux x86_64" || no "this cdk program is for Linux x86_64, not $(uname -sm)"
for c in gcloud git python3 gke-gcloud-auth-plugin git-credential-gcloud.sh; do command -v $c >/dev/null && ok $c || no "$c"; done

echo "== login"
# Without the file, a cloud VM falls back to its own service account, which cdk cannot use.
adc=${GOOGLE_APPLICATION_CREDENTIALS:-${CLOUDSDK_CONFIG:-$HOME/.config/gcloud}/application_default_credentials.json}
if [ ! -s "$adc" ]; then no "no login file at $adc (cdk-install.md, section 2)"
elif ! token=$(gcloud auth application-default print-access-token 2>&1); then no "the login has expired or is not valid (cdk-install.md, section 2). $(echo "$token" | last)"
else
  export CLOUDSDK_AUTH_ACCESS_TOKEN=$token  # gcloud and git below use this login, whatever account gcloud itself has
  e=$(gcloud storage ls "$PROGRAM" 2>&1 >/dev/null) && ok "the login works and reads the team bucket" || no "this login cannot read the team bucket. $(echo "$e" | last)"
fi

if [ "${1:-}" != --check ]; then
  [ $miss = 0 ] || { echo; echo "Fix the $miss item(s) above, then run this again. Nothing was installed."; exit 1; }
  mkdir -p "$HOME/bin" "$CONF" "$DATA" || exit 1

  echo "== install"
  if [ -x "$HOME/bin/cdk" ]; then ok "~/bin/cdk is there (it updates itself)"
  elif e=$(gcloud storage cp "$PROGRAM" "$HOME/bin/cdk.new" 2>&1) && chmod 755 "$HOME/bin/cdk.new" && mv "$HOME/bin/cdk.new" "$HOME/bin/cdk"; then ok "installed ~/bin/cdk"
  else no "download of $PROGRAM: $(echo "$e" | last)"; fi

  if [ -e "$HOME/bin/cdkx" ]; then ok "~/bin/cdkx is there"
  elif install -m 755 "$WRAPPER" "$HOME/bin/cdkx"; then ok "installed ~/bin/cdkx"; else no "~/bin/cdkx"; fi

  e=  # no key is needed: the login finds and reads the repository. The helper is stored in this clone only.
  if [ -f "$ROOT/recipes.yml" ]; then ok "recipes in $ROOT are there ($(git -C "$ROOT" log -1 --format='%h %cs' 2>/dev/null))"
  elif url=$(gcloud source-manager repos describe cloud-devkit-recipes --region us-central1 --project cloud-tpu-inference-test --format='value(uris.gitHttps)' 2>&1) \
    && e=$(GIT_TERMINAL_PROMPT=0 git clone -q -c credential."https://*.*.sourcemanager.dev".helper=gcloud.sh "$url" "$ROOT" 2>&1); then
    ok "cloned the recipes to $ROOT ($(git -C "$ROOT" log -1 --format='%h %cs'))"
  else no "this login cannot read the recipes repository. $(printf '%s\n' "$url" "$e" | last)"; fi

  while read -r f _ cluster project region; do
    if [ -s "$CONF/$f" ]; then ok "~/.config/cdk/$f is there"
    elif e=$(access_file "$CONF/$f" "$cluster" "$project" "$region" 2>&1); then ok "wrote ~/.config/cdk/$f"
    else no "~/.config/cdk/$f ($cluster): $(echo "$e" | last)"; fi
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
    [ "$name" = - ] && continue
    [ "$name" = default ] && name=
    n=$(env ${name:+CDK_CLUSTER=$name} KUBECONFIG="$CONF/$f" timeout 90 cdkx usage -o json 2>/dev/null | rows) && ok "$cluster: $n nodes" || no "$cluster: cdkx usage failed with ~/.config/cdk/$f"
  done <<< "$CLUSTERS"
else no "~/bin/cdk or ~/bin/cdkx: run this script without --check"; fi
echo; [ $miss = 0 ] && echo "CDK READY" || { echo "$miss item(s) missing"; exit 1; }
