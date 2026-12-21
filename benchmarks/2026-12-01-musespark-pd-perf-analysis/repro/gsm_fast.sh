#!/bin/bash
# kvfast.sh <tree> <128k|256k> <suffix>: fast accuracy check of a KV cache change, before any AgentX run.
# Two rounds of long synthetic prompts with known answers (itemN=value pairs), one at a time, temperature 0, real
# acceptance; the prefill device pool is capped below one round so round 2 is served from the host cache.
# No replay (KV_VALIDATE_ONLY). Extra prefill env/args and decode env through PX, PEX, PAX, DEX as in submkep.sh.
# Score: kvfast_score.py <pairs> <prompts> control=<bench log> change=<bench log>. Run the control first.
set -e; tree=$1; size=$2; sfx=$3; here=$HOME/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis/repro
case "$size" in 128k) pairs=21900; n=8; pool=524288;; 256k) pairs=43800; n=6; pool=786432;; *) echo "size 128k or 256k"; exit 2;; esac
n=${KVN:-$n}; pool=${KVPOOL:-$pool}
# Stress mode (KVCONC > 1): KVROUNDS rounds, KVCONC requests at a time, KVFRESH short never-seen prompts mixed
# into every round, so a long prompt that has to load its prefix from host queues next to requests that need no load.
extra=""; [ -n "${KVCONC:-}" ] && extra=",\"KVVAL_CONC\":\"$KVCONC\",\"KVVAL_ROUNDS\":\"${KVROUNDS:-3}\",\"KVVAL_FRESH\":\"${KVFRESH:-0}\",\"KVVAL_FRESH_PAIRS\":\"${KVFRESHPAIRS:-1500}\",\"KVVAL_GROW_PAIRS\":\"${KVGROW:-0}\",\"KVVAL_TAIL_SLEEP\":\"75\""
# RXPRE=<recipe K=V words> is put in front of the recipe arguments (e.g. MODEL_STORAGE_SIZE=704Gi).
export RX="${RXPRE:+$RXPRE }KV_VALIDATE=true KV_VALIDATE_ONLY=true CLIENT_ENV={\"KVVAL_GSM8K\":\"${GSMN:-1319}\",\"KVVAL_PAIRS\":\"${FULLPAIRS:-$pairs}\",\"KVVAL_PROMPTS\":\"$n\",\"KVVAL_MAX_TOKENS\":\"${FULLTOK:-500}\"$extra}"
export PAX="${PAX:+$PAX,}"'\"max_total_tokens\":'"$pool"
export DEX="${DEX:+$DEX,}"'\"SGLANG_SIMULATE_ACC_LEN\":\"-1\"'
# KVCAP=<n>: the decode running cap (default 16).
MKTREE=$tree ${KVRUN:-bash} "$here/submkep.sh" ${KVCONC:-8} ${KVCAP:-16} 900 "kv$size-$sfx"
echo "pairs=$pairs prompts=$n pool=$pool"
