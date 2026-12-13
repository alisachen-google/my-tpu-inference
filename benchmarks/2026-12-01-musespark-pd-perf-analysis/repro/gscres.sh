#!/bin/bash
# gscres.sh <job id> [chips=8]: result line of a P/D cdk job on gsc from gs://cloud-devkit/jobs/<id>/outputs/.
J=$1; CH=${2:-8}; RES=$(gsutil ls "gs://cloud-devkit/jobs/$J/outputs/**" 2>/dev/null | grep "muse_spark_tpu_v7x_sglang_pd_ix_conc_.*json" | tail -1)
[ -z "$RES" ] && { echo "$J no result"; exit 1; }
gsutil cat $RES | python3 -c "
import json,sys
c=json.load(sys.stdin); r=c['request_metrics']; l=r['latency']; ch=$CH
print('RESULT $J','chips=%d'%ch,'lanes=%s'%c.get('conc'),'ok=%d'%c['num_requests_successful'],'dur=%.0f'%r['throughput']['duration_seconds'],'tok/s/chip=%.0f'%(r['throughput']['total']['tokens_per_second']/ch),'rps=%.3f'%(c['num_requests_successful']/r['throughput']['duration_seconds']),'intvty p90/p50=%.1f/%.1f'%(l['intvty']['p90'],l['intvty']['p50']),'ttft mean/p90=%.1f/%.1f'%(l['ttft']['mean'],l['ttft']['p90']),'in=%.0f'%r['tokens']['input']['mean'],'out_tok/s=%.0f'%r['throughput'].get('output',{}).get('tokens_per_second',0),'errors=%s'%c['request_accounting'].get('records_error_dropped'))"
