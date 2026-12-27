#!/usr/bin/env bash
# setup_new_vm.sh: rebuild the Muse Spark P/D workspace on a new Linux VM. Safe to run again. Launches nothing.
#   DATA_DIR=<dir with 15 GB free> bash setup_new_vm.sh      set up what can be set up, then report what is missing
#   bash setup_new_vm.sh --check                             only check logins, clusters and a dry render
# The helper scripts use fixed paths, so this creates /mnt/disks/scratch/alisachen as a link to DATA_DIR (needs sudo once).
# TREES="<dir>:<branch>[@<commit>] ..." limits the code trees; the first one is the pinned tree of BEST_TREE. SKIP_VENV=1 skips the unit-test environment.
set -uo pipefail
BASE=/mnt/disks/scratch/alisachen; H=$BASE/ubench-muse; T=$BASE/tmp
DATA_DIR=${DATA_DIR:-$HOME/muse-data}; NOTES=$HOME/my-tpu-inference; CDKR=${CDK_ROOT_DIR:-$HOME/cloud-devkit}
R=$NOTES/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro; P=$R/pp-handoff; RCP=recipes/experimental/alisachen/musespark-pd-agentx.jsonnet
TREES=${TREES:-wt-pd-pprtcov:muse-main-pd-pp-rt-cov@ded96a5168 wt-pd-ppnext:muse-main-pd-pp-next wt-pd-ppmem:muse-main-pd-pp-mem wt-pd-ppev:muse-main-pd-pp-early-vote wt-pd-pprelay:muse-main-pd-pp-relay wt-pd-ppla:muse-main-pd-pp-load-ahead wt-pd-ppfd:muse-main-pd-pp-formdiag}
export PATH="$HOME/bin:$PATH"; miss=0
ok() { echo "  ok       $*"; }; no() { echo "  MISSING  $*"; miss=$((miss + 1)); }

if [ "${1:-}" != --check ]; then
  echo "== folders"
  if [ ! -e "$BASE" ]; then
    mkdir -p "$DATA_DIR"
    if [ -w /mnt/disks/scratch ]; then ln -s "$DATA_DIR" "$BASE"; else sudo mkdir -p /mnt/disks/scratch && sudo ln -s "$DATA_DIR" "$BASE"; fi || exit 1
  fi
  mkdir -p "$H/perreq" "$H/stall" "$T" "$HOME/bin" "$HOME/.config/cdk" || exit 1
  touch "$H/jobs22.txt"; ok "$BASE -> $(readlink -f "$BASE")"

  echo "== notes repo and scripts"
  [ -d "$NOTES/.git" ] || git clone -q https://github.com/alisachen-google/my-tpu-inference.git "$NOTES" || exit 1
  cp -u "$P"/*.sh "$P"/*.py "$P/BEST_TREE" "$H/" && cp -u "$P"/perreq/*.py "$H/perreq/" && cp -u "$P/ppoff_submit_x.sh" "$P/ut.sh" "$T/" || exit 1
  [ -e "$HOME/bin/cdkx" ] || install -m 755 "$P/cdkx" "$HOME/bin/cdkx"
  ok "scripts in $H"

  echo "== code trees"
  [ -d "$BASE/sglang-torchtpu/.git" ] || git clone -q --filter=blob:none https://github.com/alisachen-google/sglang-torchtpu.git "$BASE/sglang-torchtpu" || exit 1
  G="git -C $BASE/sglang-torchtpu"
  $G remote get-url upstream >/dev/null 2>&1 || $G remote add upstream https://github.com/sgl-project/sglang-torchtpu.git
  $G fetch -q origin
  for x in $TREES; do
    d=$T/${x%%:*}; b=${x#*:}; c=origin/$b; [[ $b = *@* ]] && { c=${b#*@}; b=${b%@*}; }
    [ -e "$d" ] || $G worktree add -q -b "$b" "$d" "$c" 2>/dev/null || $G worktree add -q "$d" "$b" || { no "tree $d ($b)"; continue; }
    ok "$d $b @ $(git -C "$d" rev-parse --short=10 HEAD)"
  done

  echo "== job recipe"
  if [ -f "$CDKR/recipes.yml" ]; then
    mkdir -p "$CDKR/$(dirname $RCP)"; cp -u "$R/musespark-pd-agentx.jsonnet" "$CDKR/$RCP"
    grep -q '^- name: musespark-pd-agentx-alisachen$' "$CDKR/recipes.yml" || cat >> "$CDKR/recipes.yml" <<'YML'

- name: musespark-pd-agentx-alisachen
  owner: alisachen_google_com
  description: "AgentX replay of Muse Spark Open on sglang-torchtpu, P/D over Raiden, tree via --map-dir"
  k8s_file: recipes/experimental/alisachen/musespark-pd-agentx.jsonnet
  require_gcs_mount: true
YML
    ok "recipe in $CDKR"
  fi

  echo "== unit-test environment"
  if [ "${SKIP_VENV:-0}" != 1 ] && command -v uv >/dev/null && [ ! -x "$BASE/venv-ws1/bin/python" ]; then
    uv venv -q --managed-python --python 3.12 "$BASE/venv-ws1" && uv pip install -q -p "$BASE/venv-ws1/bin/python" --index-strategy unsafe-best-match \
      --extra-index-url https://download.pytorch.org/whl/cpu -r "$P/ut-requirements.txt" || no "unit-test packages (rerun after fixing the error above)"
  fi
  [ -x "$BASE/venv-ws1/bin/python" ] && ok "$BASE/venv-ws1"
fi

echo "== tools"
for c in git gh docker kubectl gcloud gsutil gke-gcloud-auth-plugin uv python3 curl; do command -v $c >/dev/null && ok $c || no "$c"; done
python3 -c 'import yaml' 2>/dev/null && ok "python3 yaml" || no "python3 yaml (pip install pyyaml)"
[ -x "$HOME/bin/cdk" ] && ok "~/bin/cdk" || no "~/bin/cdk: the team's cdk tool: run install_cdk.sh (section 3.1, step 3)"
[ -f "$CDKR/recipes.yml" ] && ok "$CDKR" || no "$CDKR: the team's recipes repository: run install_cdk.sh (section 3.1, step 3)"

echo "== logins"
gcloud auth application-default print-access-token >/dev/null 2>&1 && ok "application default credentials" || no "run: gcloud auth application-default login"
gsutil ls gs://cloud-devkit/tools/ >/dev/null 2>&1 && ok "gs://cloud-devkit readable" || no "gs://cloud-devkit not readable by the active gcloud account (gcloud auth login)"
for x in kubeconfig-cdkw8:cloud-devkit-jobs kubeconfig:cloud-devkit-jobs kubeconfig-nap:ubench-regression-tests; do
  f=$HOME/.config/cdk/${x%%:*}
  if e=$(timeout 40 kubectl --kubeconfig "$f" get localqueue -n "${x#*:}" -o name 2>&1 >/dev/null); then ok "$f"; else no "$f: run install_cdk.sh (section 3.1, step 3): $(echo "$e" | tail -1 | cut -c1-140)"; fi
done

echo "== dry render (submits nothing)"
if [ -x "$HOME/bin/cdk" ] && [ -f "$CDKR/recipes.yml" ]; then
  MRUN=$H/w8_run.sh M_ND=2 CCFROM=j-62adb991-8b8d-49b2-8fbc DRY=1 bash $H/matched.sh pp setup-check 80 16 900 > "$H/setup-check.log" 2>&1
  python3 $H/checkrender.py $H/setup-check.dc.rendered.yaml 2>/dev/null | grep "chips 16 .*bad 0" && ok "launcher renders" || no "dry render: see $H/setup-check.log"
fi
echo; [ $miss = 0 ] && echo "READY: nothing missing" || { echo "$miss item(s) missing"; exit 1; }
