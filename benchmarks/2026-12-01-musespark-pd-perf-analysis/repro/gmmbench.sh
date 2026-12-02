#!/usr/bin/env bash
# gmmbench.sh <tag> "<env exports or true>" "<bench args>": runs test/manual/tpu/bench_muse_prefill_gmm.py from the MoE
# fork's tree copy on one gsc 4-chip host through the recipe muse-mk-bench-alisachen. One variant per job. Prints the job id.
tag=$1; envs=$2; a=$3; tree=${GMM_TREE:-/mnt/disks/scratch/alisachen/sglang-pf-moe}
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
CMD="cd /workspace/sglang && pip install -q --no-deps --no-build-isolation -e . && SGLANG_BUILD_RUST_EXTS=none pip install -q --no-deps --no-build-isolation -e python && export PYTHONPATH=/workspace/sglang:/workspace/sglang/python:\$PYTHONPATH && $envs && eval \$(python3 -m torch.tpu.distributed) && export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE && mkdir -p \$CDK_OUTPUT_DIR; torchrun --nproc_per_node=\$WORLD_SIZE test/manual/tpu/bench_muse_prefill_gmm.py $a 2>&1 | grep --line-buffered -a -E \"GMM_BENCH|Traceback|Error|error:|raise |File \" | tee -a \$CDK_OUTPUT_DIR/gmm_bench.txt"
cdkx job create muse-mk-bench-alisachen -t "agent-jobs,alisachen,ws3,muse-pf-gmm-bench,$tag" --pending-timeout-seconds 1800 --log-mode k8s-sync-log --map-dir "$tree:tpu-job:/workspace/sglang" RUN_CMD="$CMD" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1
