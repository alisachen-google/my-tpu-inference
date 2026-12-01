#!/usr/bin/env bash
# fin.sh <job-id>: after a gsc P/D run ends: publish the result, print the headline, save server logs to the repo, delete the job.
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
D=~/my-tpu-inference/benchmarks/2026-12-01-musespark-pd-perf-analysis; S=/tmp/claude-731364623/-home-alisachen-google-com/56a82281-be80-48e3-ae72-bffe0e08182f/scratchpad
id=$1; echo "== $id $(grep $id /dev/shm/gsclog/q4.ids | cut -d' ' -f2-)"
bash /mnt/disks/scratch/alisachen/tmp/gsc_publish.sh $id 2>&1 | tail -2
gsutil cat "gs://cloud-devkit/jobs/$id/logs/*bench-0/*/bench.log.gz" | zcat > /dev/shm/tools/$id.bench.log
grep -aE "^RESULT|Theoretical Prefix|Overall Usage Prompt Cache Read" /dev/shm/tools/$id.bench.log | cut -c1-110
grep -a "^Publishing" /dev/shm/tools/$id.bench.log | sed 's/^[^{]*//' | python3 -c "
import json,sys
for l in sys.stdin:
    try: m=json.loads(l)
    except Exception: continue
    print({k:m.get(k) for k in ('token_throughput_per_chip','p90_interactivity_tok_s','mean_ttft_ms','num_requests_successful','p50_interactivity_tok_s')})"
for r in p d; do sort -u /dev/shm/gsclog/$id/$r.txt | gzip > $D/logs/$id.$r.txt.gz; done
zcat $D/logs/$id.d.txt.gz > /dev/shm/tools/d.tmp; python3 $S/steptime.py /dev/shm/tools/d.tmp | tail -20
cdkx job delete $id 2>&1 | tail -1
