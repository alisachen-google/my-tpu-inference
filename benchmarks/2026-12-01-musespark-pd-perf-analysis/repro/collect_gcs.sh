#!/usr/bin/env bash
# collect_gcs.sh <job-id> [duration_s]: result line and trace breakdown of a finished (or running) cdk P/D run, read from
# the job's GCS outputs (no tailer needed). A job that was evicted and re-queued has one diag file per attempt: the
# newest one per role is read. The diag logs are streamed through grep (the decode log is over 1 GB unpacked); the
# per-iteration SCHEDITER lines are dropped (1.7 GB in one run), read them separately when a sub-span is needed.
id=$1; dur=${2:-3600}; D=/dev/shm/gsclog/$id; mkdir -p $D /dev/shm/tools/exe; R=$(dirname "$0"); PY=/mnt/disks/scratch/alisachen/venv-ws1/bin/python
B=gs://cloud-devkit/jobs/$id
newest() { gsutil ls -l "$B/outputs/$id-sglang-server-0/*/sglang-server/$1" 2>/dev/null | grep -v TOTAL | sort -k2 | tail -1 | awk '{print $3}'; }
gsutil cat "$B/logs/*bench-0/*/bench.log.gz" 2>/dev/null | zcat | grep -a -E "^Publishing|result-updater '|SANITY_OUT|^RESULT" > $D/bench.txt
grep -a -o "{\"exit_code.*}" $D/bench.txt | tail -1 | $PY -c "
import json,sys
for l in sys.stdin:
    m=json.loads(l)['metrics']
    print('RESULT', {k:m.get(k) for k in ('conc','token_throughput_per_chip','p90_interactivity_tok_s','median_interactivity_tok_s','mean_ttft_ms','p90_ttft_ms','num_requests_successful','records_error_dropped','benchmark_duration_s','output_throughput','request_throughput')})"
SED='s/^I[0-9]+ ([0-9:.]+) +[0-9]+ [^ ]+ \(0x0x0_TC0\)Executables(Start|Complete)(\(([^)]*)\))?.*/\1 \2 \4/'
gsutil cat "$(newest diag-prefill.txt.gz)" 2>/dev/null | zcat | tee >(grep -a "(0x0x0_TC0)Executables" | sed -E "$SED" > /dev/shm/tools/exe/$id.txt) | grep -a -E "Prefill batch|SCHEDSTAGE|Recompute diag|KV free fence|copy-ahead|Blocking on a KV" > $D/p.txt
gsutil cat "$(newest diag-decode.txt.gz)" 2>/dev/null | zcat | tee >(grep -a "(0x0x0_TC0)Executables" | sed -E "$SED" > /dev/shm/tools/exe/$id.dec.txt) | grep -a -E "Decode batch|SCHEDSTAGE" > $D/d.txt
sleep 1 2>/dev/null || /bin/sleep 1
$PY $R/pd_trace.py $D/p.txt $D/d.txt $dur
echo "PREFILL device 0:"; WIN=$dur $PY $R/dev_busy.py /dev/shm/tools/exe/$id.txt | grep -a -E "device busy|idle gaps|unquant_"
echo "DECODE device 0:"; WIN=$dur $PY $R/dev_busy.py /dev/shm/tools/exe/$id.dec.txt 2>/dev/null | grep -a -E "device busy|idle gaps"
grep -a "copy-ahead" $D/p.txt | head -1 | cut -c1-160
grep -a SANITY_OUT $D/bench.txt | cut -c1-260
