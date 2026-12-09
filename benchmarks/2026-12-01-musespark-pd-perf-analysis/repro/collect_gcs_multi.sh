#!/usr/bin/env bash
# collect_gcs_multi.sh <job-id> [duration_s]: collect_gcs.sh for a run with several pods per role (NP or ND above 1).
# One block per server pod: the stage breakdown (pd_trace.py) and the busy share of device 0 (dev_busy.py), read from
# the newest diag file of that pod (an evicted and re-queued job leaves one file per attempt). Logs are streamed
# through grep; nothing large is kept. ROLE_ONLY=prefill (or decode) reads only that role.
id=$1; dur=${2:-3600}; D=/dev/shm/gsclog/$id; mkdir -p $D /dev/shm/tools/exe; R=$(dirname "$0"); PY=/mnt/disks/scratch/alisachen/venv-ws1/bin/python
B=gs://cloud-devkit/jobs/$id
gsutil cat "$B/logs/*bench-0/*/bench.log.gz" 2>/dev/null | zcat | grep -a -o "{\"exit_code.*}" | tail -1 | $PY -c "
import json,sys
for l in sys.stdin:
    m=json.loads(l)['metrics']
    print('RESULT', {k:m.get(k) for k in ('conc','token_throughput_per_chip','p90_interactivity_tok_s','median_interactivity_tok_s','mean_ttft_ms','p90_ttft_ms','num_requests_successful','records_error_dropped','benchmark_duration_s','output_throughput')})"
SED='s/^I[0-9]+ ([0-9:.]+) +[0-9]+ [^ ]+ \(0x0x0_TC0\)Executables(Start|Complete)(\(([^)]*)\))?.*/\1 \2 \4/'
: > $D/empty.txt
# newest file per (child job, pod index, role)
gsutil ls -l "$B/outputs/$id-sglang-server-*/*/sglang-server/diag-*.txt.gz" 2>/dev/null | grep -v TOTAL | sort -k2 | $PY -c "
import re,sys
last={}
for l in sys.stdin:
    p=l.split()[2]
    m=re.search(r'sglang-server-(\d+)/[^/]*-sglang-server-\d+-(\d+)-[^/]+/sglang-server/diag-(prefill|decode)', p)
    if m: last[(int(m.group(1)),int(m.group(2)),m.group(3))]=p
for k in sorted(last): print(k[0],k[1],k[2],last[k])" > $D/pods.txt
while read s i role f; do [ -n "${ROLE_ONLY:-}" ] && [ "$role" != "$ROLE_ONLY" ] && continue
  t=s${s}p${i}
  echo "=== pod sglang-server-$s-$i ($role)"
  if [ "$role" = prefill ]; then
    gsutil cat "$f" 2>/dev/null | zcat | tee >(grep -a "(0x0x0_TC0)Executables" | sed -E "$SED" > /dev/shm/tools/exe/$id.$t.txt) | grep -a -E "Prefill batch|SCHEDSTAGE|KV free fence" > $D/p.$t.txt
    /bin/sleep 1; $PY $R/pd_trace.py $D/p.$t.txt $D/empty.txt $dur 2>/dev/null | grep -a -v "^DECODE" | head -14
    WIN=$dur $PY $R/dev_busy.py /dev/shm/tools/exe/$id.$t.txt | grep -a -E "device busy|unquant_"
    rm -f /dev/shm/tools/exe/$id.$t.txt
  else
    gsutil cat "$f" 2>/dev/null | zcat | tee >(grep -a "(0x0x0_TC0)Executables" | sed -E "$SED" > /dev/shm/tools/exe/$id.$t.txt) | grep -a -E "Decode batch|SCHEDSTAGE" > $D/d.$t.txt
    /bin/sleep 1; $PY $R/pd_trace.py $D/empty.txt $D/d.$t.txt $dur 2>/dev/null | grep -a "^DECODE"
    WIN=$dur $PY $R/dev_busy.py /dev/shm/tools/exe/$id.$t.txt 2>/dev/null | grep -a -E "device busy"
    rm -f /dev/shm/tools/exe/$id.$t.txt
  fi
done < $D/pods.txt
