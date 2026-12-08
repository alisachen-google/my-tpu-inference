#!/usr/bin/env bash
# collect_gcs.sh <job-id> [duration_s]: result line and trace breakdown of a finished cdk P/D run, read from the job's GCS
# outputs (no tailer needed). The diag logs are streamed through grep: the decode log is over 1 GB unpacked.
id=$1; dur=${2:-3600}; D=/dev/shm/gsclog/$id; mkdir -p $D; R=$(dirname "$0"); PY=/mnt/disks/scratch/alisachen/venv-ws1/bin/python
B=gs://cloud-devkit/jobs/$id
gsutil cat "$B/logs/*bench-0/*/bench.log.gz" 2>/dev/null | zcat | grep -a -E "^Publishing|result-updater '|SANITY_OUT|^RESULT" > $D/bench.txt
grep -a -o "{\"exit_code.*}" $D/bench.txt | tail -1 | $PY -c "
import json,sys
for l in sys.stdin:
    m=json.loads(l)['metrics']
    print('RESULT', {k:m.get(k) for k in ('conc','token_throughput_per_chip','p90_interactivity_tok_s','median_interactivity_tok_s','mean_ttft_ms','p90_ttft_ms','num_requests_successful','records_error_dropped','benchmark_duration_s','output_throughput','request_throughput')})"
gsutil cat "$B/outputs/$id-sglang-server-0/*-0-0-*/sglang-server/diag-prefill.txt.gz" 2>/dev/null | zcat | grep -a -E "Prefill batch|SCHEDSTAGE|SCHEDITER|Recompute diag" > $D/p.txt
gsutil cat "$B/outputs/$id-sglang-server-0/*-0-1-*/sglang-server/diag-decode.txt.gz" 2>/dev/null | zcat | grep -a -E "Decode batch|SCHEDSTAGE" > $D/d.txt
ls -la $D | awk '{print $5, $9}' | tail -3 | tr '\n' ' '; echo
$PY $R/pd_trace.py $D/p.txt $D/d.txt $dur
grep -a SANITY_OUT $D/bench.txt | cut -c1-260
