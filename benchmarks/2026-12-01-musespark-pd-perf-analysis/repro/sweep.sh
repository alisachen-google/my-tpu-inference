# sweep.sh <index>...: numerics at the serving shapes and step time for each kernel commit
D=sglang_tpu/megakernels/muse_megakernel; export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1; unset SGLANG_CACHE_DIR
bench() { torchrun --nproc_per_node=$WORLD_SIZE test/manual/tpu/bench_muse_megakernel_step.py --cases $2 --layers 8 --global-layers 1,5 --steps 40 --expert-group 15 2>&1 | tee $CDK_OUTPUT_DIR/b_$1.log | grep -a 'MK_BENCH {\|MK_BENCH_FAIL.*' | sed -E 's/.*"case": "bench_([0-9x]+)_.*"step_ms_median": ([0-9.]+), "step_ms_min": ([0-9.]+).*/\1 \2 \3/' | cut -c1-160 | sed "s/^/SW $1 STEP /"; }
for n in "$@"; do
 rm -rf $D; cp -r bis/$n/$D $D; cp bis/$n/sglang_tpu/envs.py sglang_tpu/envs.py; find . -name __pycache__ -path '*muse_megakernel*' -prune -exec rm -rf {} +
 o=$CDK_OUTPUT_DIR/n_$n.log
 SGLANG_TPU_MUSE_MK_DEV_ATTN_FP8_QK=0 torchrun --nproc_per_node=$WORLD_SIZE test/manual/tpu/test_muse_megakernel_numerics.py --cases salfp8_c16q4_s salfp8_c8q4_s salfp8_c2q8_l --layers 3 --global-layers 1 --qblock-ref > $o 2>&1
 python3 - $n $o <<'PY'
import sys,re
n,o=sys.argv[1:]; r={}
for l in open(o,errors='replace'):
    c=re.search(r'"case": "salfp8_(\w+?)_',l)
    if not c: continue
    x=r.setdefault(c[1],{})
    m=re.search(r'"layer": (\d).*?"max_row_rel": ([\d.e-]+)',l)
    if m: x['L'+m[1]]='%.3f'%float(m[2])
    m=re.search(r'"ranks_identical": (\w+)',l)
    if m: x['same']=m[1]
print('SW',n,'NUM',r or 'ERR '+[l for l in open(o,errors='replace') if 'Error' in l][-1:].__str__()[:200],flush=True)
PY
 bench $n "16x4@150000 12x4@150000 8x4@150000 6x4@150000 2x4@150000 1x8@150000"
done
case " $* " in *" 00 "*|*" 27 "*) export SGLANG_TPU_MUSE_MK_MAX_ROWS=128; bench q8_$n "16x8@150000 12x8@150000 8x8@150000 4x8@150000";; esac
echo MK_ALLDONE
