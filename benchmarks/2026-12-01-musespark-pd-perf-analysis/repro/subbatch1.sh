#!/usr/bin/env bash
# subbatch1.sh: the runs of the 2026-12-07 plan that are not in submeasure.sh. 1 h each, 76 GB prefill pool.
#   decode without its host cache (48 and 52 lanes); decode with guard-eval skipped and batch sizes 13..15 compiled;
#   SP + TP prefill 1P:1D with a 76 GB pool at 24 running, without and with the decode's limit on requests in transfer.
cd "$(dirname "$0")/.."
D='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_SCHED_ITER_LOG\":\"1\",\"SGLANG_SCHED_STAGE_LOG\":\"1\"'
P='\"MUSE_DIAG_LOG\":\"1\",\"SGLANG_PP_TICK_LOG\":\"1\"'
ALLBS='\"tpu_compile_bs\":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]'
PEX="$P" DEX="$D" DAX='\"enable_hierarchical_cache\":false' bash repro/submix_fill.sh 48 16 3600 dec-nohc 76 | tail -1
PEX="$P" DEX="$D" DAX='\"enable_hierarchical_cache\":false' bash repro/submix_fill.sh 52 16 3600 dec-nohc 76 | tail -1
PEX="$P" DEX="$D,"'\"SGLANG_TPU_DECODE_SKIP_GUARD_EVAL\":\"1\"' DAX="$ALLBS" bash repro/submix_fill.sh 48 16 3600 dec-guard-bs 76 | tail -1
DIAG=1 HC=76 SC=24 DEX="$D" bash repro/submktp.sh 48 16 3600 sptp-hc76-sc24 | tail -1
DIAG=1 HC=76 SC=32 DEX="$D,"'\"SGLANG_DECODE_MAX_TRANSFER_REQS\":\"12\"' bash repro/submktp.sh 48 16 3600 sptp-hc76-xfer12 | tail -1
