#!/usr/bin/env bash
# mainbench.sh <tag> "<env setup or true>" "<script under test/manual/tpu and its args>" ["<grep -E pattern>"]:
# one kernel-level check (numerics test or step-time bench) of a tree on one gsc host, through the recipe
# muse-mk-bench-alisachen. TREE=<checkout> (default: the combined main branch), IMAGE=<image> (default: the
# newest main image). Prints the job id. Matching output lines also land in $CDK_OUTPUT_DIR/bench.txt.
tag=$1; envs=$2; run=$3; pat=${4:-MK_|Traceback|Error|error:|raise |FAIL|PASS}
tree=${TREE:-/mnt/disks/scratch/alisachen/sglang-main-tip}
img=${IMAGE:-us-central1-docker.pkg.dev/cloud-tpu-inference-test/junyanxu-vllm-tpu/sglang-torchtpu:main-1f9d9f683c}
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR=$HOME/cloud-devkit KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc CDK_CLUSTER=cloud-tpu-shared-capacity-gsc
CMD="cd /workspace/sglang && pip install -q --no-deps --no-build-isolation -e . && SGLANG_BUILD_RUST_EXTS=none pip install -q --no-deps --no-build-isolation -e python && export PYTHONPATH=/workspace/sglang:/workspace/sglang/python:\$PYTHONPATH && $envs && eval \$(python3 -m torch.tpu.distributed) && export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE && mkdir -p \$CDK_OUTPUT_DIR; python3 -c \"import jax;print(\\\"MK_ENV jax\\\",jax.__version__)\"; torchrun --nproc_per_node=\$WORLD_SIZE test/manual/tpu/$run 2>&1 | tee \$CDK_OUTPUT_DIR/bench_full.log | grep --line-buffered -a -E \"$pat\" | tee -a \$CDK_OUTPUT_DIR/bench.txt | cut -c1-1500; echo MK_EXIT \${PIPESTATUS[0]}; echo MK_TAIL; tail -n 25 \$CDK_OUTPUT_DIR/bench_full.log | cut -c1-400"
cdkx job create muse-mk-bench-alisachen -t "agent-jobs,alisachen,ws3,muse-main-bench,$tag" --pending-timeout-seconds 1800 --log-mode k8s-sync-log --map-dir "$tree:tpu-job:/workspace/sglang" DOCKER_IMAGE="$img" RUN_CMD="$CMD" 2>&1 | grep -o "j-[0-9a-f-]*" | head -1
