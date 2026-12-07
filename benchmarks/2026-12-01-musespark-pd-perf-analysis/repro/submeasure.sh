#!/usr/bin/env bash
# submeasure.sh: the six measurement runs of journal 74 (concurrency 48, cap 16, 1 h, 76 GB), all with the complete
# diagnostic log (MUSE_DIAG_LOG: device launch log + PPTICK on the prefill, SCHEDITER/SCHEDSTAGE on the decode, copied
# to the job outputs as diag-prefill.txt.gz / diag-decode.txt.gz). Two baselines, two prefill tick delays, two decode
# step delays. Prints one line per job.
cd "$(dirname "$0")/.."
P='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_PP_TICK_LOG\":\"1\"'
D='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_ITER_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\"'
run() { PEX="$2" DEX="$3" bash repro/submix_fill.sh 48 16 3600 "$1" 76 2>&1 | tail -1; }
run m-base-a "$P" "$D"
run m-base-b "$P" "$D"
run m-pf25 "$P,"'\"SGLANG_PP_TICK_DELAY_MS\":\"25\"' "$D"
run m-pf50 "$P,"'\"SGLANG_PP_TICK_DELAY_MS\":\"50\"' "$D"
run m-dec4 "$P" "$D,"'\"SGLANG_DECODE_STEP_DELAY_MS\":\"4\"'
run m-dec8 "$P" "$D,"'\"SGLANG_DECODE_STEP_DELAY_MS\":\"8\"'
