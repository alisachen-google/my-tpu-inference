#!/bin/bash
# ubpub.sh <ubench run> <chips> <sheet tag> [label]: put a nap ubench run on a cdk dash. ubench runs are not cdk
# jobs, so a small carrier job is created (it only prints where the data is), and the run's result file is
# published into that job's record from this VM with the dash's key names. One carrier per run.
set -euo pipefail
N=$1; CH=$2; SHEET=$3; LABEL=${4:-$N}
export PATH="$HOME/bin:$PATH" KUBECONFIG=$HOME/.config/cdk/kubeconfig; unset CDK_CLUSTER || true
RU=$HOME/bin/result-updater; [ -x $RU ] || { gsutil -q cp gs://cloud-devkit/tools/result-updater $RU; chmod +x $RU; }
RES=$(gsutil ls "gs://ubench-logs/alisachen-tpu7x/muse-pd/$N/outputs/**" 2>/dev/null | grep "muse_spark_tpu_v7x_sglang_pd_ix_conc_.*json" | tail -1)
[ -n "$RES" ] || { echo "$N: no result file"; exit 1; }
P=$(gsutil cat $RES | python3 -c "
import json,sys
c=json.load(sys.stdin); r=c['request_metrics']; l=r['latency']; t=r['throughput']; ch=$CH
ms=lambda x: round(x*1000,2)
tot=t['total']['tokens_per_second']; inp=t.get('input',{}).get('tokens_per_second'); out=t.get('output',{}).get('tokens_per_second')
m={'conc':c['conc'],'max_concurrency':c['conc'],'num_requests_total':c['num_requests_total'],'num_requests_successful':c['num_requests_successful'],
 'records_error_dropped':c['request_accounting']['records_error_dropped'],
 'mean_ttft_ms':ms(l['ttft']['mean']),'median_ttft_ms':ms(l['ttft']['p50']),'p90_ttft_ms':ms(l['ttft']['p90']),'p95_ttft_ms':ms(l['ttft']['p95']),
 'mean_tpot_ms':ms(l['tpot']['mean']),'median_tpot_ms':ms(l['tpot']['p50']),'p90_tpot_ms':ms(l['tpot']['p90']),
 'mean_e2el_ms':ms(l['e2el']['mean']),'median_e2el_ms':ms(l['e2el']['p50']),'p90_e2el_ms':ms(l['e2el']['p90']),
 'mean_interactivity_tok_s':l['intvty']['mean'],'median_interactivity_tok_s':l['intvty']['p50'],'p90_interactivity_tok_s':l['intvty']['p90'],'p95_interactivity_tok_s':l['intvty']['p95'],
 'median_e2e_norm_interactivity_tok_s':l['e2e_norm_intvty']['p50'],'p90_e2e_norm_interactivity_tok_s':l['e2e_norm_intvty']['p90'],
 'total_token_throughput':tot,'benchmark_duration_s':t['duration_seconds'],'request_throughput':c['num_requests_successful']/t['duration_seconds'],
 'num_chips':ch,'token_throughput_per_chip':round(tot/ch,4),'interactivity':l['intvty']['p50'],'source':'nap ubench run $N'}
if inp is not None: m['input_throughput']=inp
if out is not None: m['output_throughput']=out; m['output_throughput_per_chip']=round(out/ch,4)
print(json.dumps({'exit_code':0,'bench':'$LABEL','metrics':m}))")
cd ~/cloud-devkit
J=$(cdkx job create simple-run-command -t "agent-jobs,alisachen,musespark,$SHEET,nap-ubench-carrier,$N" DOCKER_IMAGE="us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c" RUN_CMD="echo carrier record for nap ubench run $N: its result is published into this job from gs://ubench-logs/alisachen-tpu7x/muse-pd/$N" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1)
[ -n "$J" ] || { echo "$N: carrier job not created"; exit 1; }
CDK_JOB_ID=$J $RU "$P" 2>&1 | tail -1
python3 -c 'import json,sys; m=json.loads(sys.argv[1])["metrics"]; print(sys.argv[2], sys.argv[3], "chips", m["num_chips"], "lanes", m["conc"], "tok/s/chip %.0f"%m["token_throughput_per_chip"], "p90 intvty %.1f"%m["p90_interactivity_tok_s"])' "$P" "$J" "$N"
