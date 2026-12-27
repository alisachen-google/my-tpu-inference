#!/usr/bin/env python3
"""gpucurve.py <muse.json> [hardware ...]: the public InferenceX rows of a model as points (p90 interactivity, tok/s per GPU), checked and with the frontier marked.
Get the file with: curl -s 'https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open' -o muse.json
tok/s per GPU is metrics.tput_per_gpu and must equal total_tput_tps / (prefill + decode GPUs); input_tput_per_gpu and output_tput_per_gpu are per role, do not use them."""
import json,sys
rows=json.load(open(sys.argv[1])); want=sys.argv[2:] or sorted({r['hardware'] for r in rows})
for hw in want:
    pts=[]
    for r in rows:
        if r['hardware']!=hw: continue
        m=r['metrics']; g=(r.get('num_prefill_gpu') or 0)+(r.get('num_decode_gpu') or 0) if r['disagg'] else (r.get('num_decode_gpu') or r.get('num_prefill_gpu'))
        t=m.get('tput_per_gpu'); tot=m.get('total_tput_tps'); chk=None if not(tot and g and t) else tot/g/t
        pts.append((m.get('p90_intvty') or 0,t or 0,r['framework'],'disagg' if r['disagg'] else 'agg',r['conc'],r.get('num_prefill_gpu'),r.get('num_decode_gpu'),r['date'],m.get('mean_ttft') or m.get('avg_ttft'),m.get('p90_ttft'),chk,r.get('spec_method'),r.get('kv_offloading') or r.get('offload_mode'),r['id'],r))
    pts.sort(key=lambda p:p[0]); print(f'## {hw}: {len(pts)} rows'); print('| frontier | p90 interactivity | tok/s per GPU | framework | mode | conc | GPUs P+D | date | mean TTFT s | p90 TTFT s | total/GPUs over field | spec | KV offload |'); print('|'+'---|'*13)
    for i,p in enumerate(pts):
        f=all(q[1]<p[1] for q in pts[i+1:]); n=lambda x,k=1:'-' if x is None else f'{x:.{k}f}'
        print(f"| {'*' if f else ''} | {p[0]:.1f} | {p[1]:,.0f} | {p[2]} | {p[3]} | {p[4]} | {p[5]}+{p[6]} | {p[7]} | {n(p[8])} | {n(p[9])} | {n(p[10],3)} | {p[11]} | {p[12]} |")
