#!/usr/bin/env bash
# mkbench.sh <tree> <tag> "<bench args>" ["<bench args 2>" ...]: runs test/manual/tpu/bench_muse_megakernel_step.py on one
# gsc host through the recipe muse-mk-bench-alisachen; each argument string is one torchrun invocation. Prints the job id.
tree=$1; tag=$2; shift 2
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
runs=""
for a in "$@"; do runs="$runs torchrun --nproc_per_node=\$WORLD_SIZE test/manual/tpu/bench_muse_megakernel_step.py $a 2>&1 | grep --line-buffered -a -E \"MK_BENCH|Traceback|Error|error:|raise |File \" | tee -a \$CDK_OUTPUT_DIR/mk_bench.txt;"; done
CMD="cd /workspace/sglang && pip install -q --no-deps --no-build-isolation -e . && SGLANG_BUILD_RUST_EXTS=none pip install -q --no-deps --no-build-isolation -e python && export PYTHONPATH=/workspace/sglang/python:\$PYTHONPATH && set -a && . benchmark/tpu/recipe/muse_decode_serving.env && set +a && \${MK_EXTRA_ENV:-true} && eval \$(python3 -m torch.tpu.distributed) && export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE && mkdir -p \$CDK_OUTPUT_DIR; $runs"
cdkx job create muse-mk-bench-alisachen -t "agent-jobs,alisachen,ws3,muse-mk-bench,$tag" --pending-timeout-seconds 1800 --log-mode k8s-sync-log --map-dir "$tree:tpu-job:/workspace/sglang" RUN_CMD="$CMD" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1
