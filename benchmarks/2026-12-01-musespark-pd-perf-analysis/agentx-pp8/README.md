# Muse Spark AgentX · TPU v7 PP8 P/D 提交候选

2027-01-02 UTC　·　[服务命令草稿](https://github.com/sgl-project/sglang-torchtpu/pull/3281)　·　[调度与部署实验](../PP8_SCALE_JAN02_ZH.md)　·　[已有性能证据](../PP8_PRODUCTION_JAN02_ZH.md)

**状态为等待合入和实机验证。** 这份候选把会话选择、负载采样、等待与超时放进随镜像发布的 MiniLB。CDK 只负责放置进程、提供地址、启动和收集数据。没有对外提交成绩。MiniLB 上游仍标记为调试用途，需要维护者确认能否作为正式前端。若要求使用另一种前端，应先评审同等的路由行为并用新前端重测。

[镜像和入口验证](../PP8_IMAGES_JAN02_ZH.md)已完成。工作镜像自带的路由包缺少会话亲和参数，实际部署需要使用单独构建的源码版 MiniLB 网关。[单主机注意力对照](../PP8_RPA_JAN02_ZH.md)只验证微基准。三机真模型验证和正式 eval 待完成。

## 需要评审的改动

| 仓库与 PR | 核对过的版本 | 责任和证据 |
|---|---|---|
| [sglang-torchtpu #3020](https://github.com/sgl-project/sglang-torchtpu/pull/3020) | `56a65c7891` | Junyan 的 PP8、TP8、Raiden 与 DRAM offload。采用其[公开配方](https://github.com/sgl-project/sglang-torchtpu/blob/56a65c7891de4c95ba8b2d4f61c1c319c8a1a9e8/benchmark/tpu/recipe/configs/muse_spark/pd_singlehost_pp8_agentx_dflash_offload.py)的分层、缓存和传输接口，调整并发、调度和草稿精度 |
| [sglang-torchtpu #3156](https://github.com/sgl-project/sglang-torchtpu/pull/3156) | `4f14a59815` | LPF 长提示优先，并限制短提示被超越的次数。单独的 #3020 不接受 `--schedule-policy lpf`。在 #3020 上仅合成此 PR 自身的两个提交做 CPU 验证，调度测试 66 项和 46 个子用例通过 |
| [sglang-torchtpu #3098](https://github.com/sgl-project/sglang-torchtpu/pull/3098) | `807e73f5a7` | Junyan 的会话亲和、D 驻留 KV 计分与过载改派。沿用已有 PR |
| [sglang-torchtpu #3280](https://github.com/sgl-project/sglang-torchtpu/pull/3280) | `2a4442ba20` | 显式打开 P 等待上限。单分支 140 项、与 #3098 组合 164 项 MiniLB 测试通过。早期原型仅在两次预热中放行 15 与 36 个请求，计分期 0 个，无独立吞吐收益证据 |
| [sglang-torchtpu #3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281) | `5f399e06a5` | [Muse 专用配方](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/README.md)，目标分支 `musespark_submission_v3`。默认和调优参数均通过对应的 CLI 解析，新镜像的 6 项命令测试与两项 CLI 检查通过。仅作配方，不计为独立性能优化 |

[此前的文档 PR #64113](https://github.com/sgl-project/sglang/pull/64113) 已关闭，未合并。仅保留本报告中的证据，部署文件统一在 Muse 专用目录评审。

上面两次合成检查各自覆盖一对组件。直接合并 #3020 与 #3156 的完整分支存在其他文件冲突。尚无证据表明四个上游 PR 已在同一镜像内集成通过。#3098 和 #3020 属于原作者，未更改其 PR 状态。自己的改动留在 draft。提交工作流见[项目技能](../../../skills/musespark-perf/SKILL.md#agentx-and-inferencex-submission-workflow)。

## 如何部署 1P2D

默认使用专用分支已有的 FCFS 和即时拒绝。调优镜像同时支持 #3156 和 #3280 后，在每条命令的 `run.sh` 后加入 `--tuned`，例如 `bash run.sh --tuned serve router`。两种模式同时改变调度和等待策略。独立归因时需拆开测。

同一集群同一物理区域中，P 占一台 8 逻辑设备的主机，两个 D 分别占同规格主机，合计 12 个物理芯片。P 用 PP8、TP1，D 用 PP1、TP8。P 的 8,192 token 分块、异步批次深度 5 与 D 的 4 个生成槽都是本候选的实参。不要把逻辑设备数当作芯片数。

1. 发布者将引擎和前端打入可追溯、经过确认的固定镜像。记录运行时实际镜像 digest、源码版本和模型版本。进入 [#3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281) 下的 `benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d` 目录运行评审后的命令。不要覆盖镜像里的任何模块或修改模型快照。
2. 各工作进程使用独立干净环境。设置 `MODEL_PATH` 指向 NVFP4 目标权重，`DRAFT_PATH` 指向已获确认的原始 DFlash2 权重及全滑窗描述，`SGLANG_HOST_IP` 为本机可达地址。[窗口声明工具](https://github.com/sgl-project/sglang-torchtpu/blob/56a65c7891de4c95ba8b2d4f61c1c319c8a1a9e8/benchmark/tpu/recipe/configs/muse_spark/windowed_draft.py)涉及配置元数据，须核实镜像原生支持及评审接受的准备方式。此处不改写任何 checkpoint。
3. 每台主机只运行一个角色。先用 `bash run.sh serve prefill` 和两次 `bash run.sh serve decode` 检查真实输出，两个 D 分别在各自主机上启动。P 监听 30001，bootstrap 8998，D 监听 30002。私网放通 Raiden 的 31000–31047，并按各 rank 的 HiCache 与主机 staging 预算核实内存。
4. 等三个进程健康后，在客户端所在主机设置 `PREFILL_URL`、`DECODE_A_URL`、`DECODE_B_URL` 为带端口的 HTTP origin。运行 `bash run.sh serve router`。客户端只访问 `http://127.0.0.1:30000/v1/chat/completions`。使用不同的 D 地址，服务端口只开放给受信任的内网。
5. 单独进行 AgentX 测速时，在同一镜像的独立实例上对 P 使用 `bash run.sh agentx prefill`，对每个 D 使用 `bash run.sh agentx decode`，路由命令保持不变。仅支持下表的固定测速身份，其他身份先核对对应 golden 曲线。这个脚本只启动服务，客户端由正式 InferenceX 流程驱动。

[公共参数](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/common.sh)　·　[P](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/prefill.sh)　·　[D](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/decode.sh)　·　[路由](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/router.sh)　·　[模式选择与检查](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/run.sh)　·　[无 TPU 的命令测试](https://github.com/sgl-project/sglang-torchtpu/blob/5f399e06a56676542b61040c0f6581693c22ba27/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d/test_recipe.py)

## 路由与精度边界

- 遵循 [AgentX 会话路由说明](https://github.com/SemiAnalysisAI/agentx-harness/blob/agentx-v1.0.15/docs/benchmark-modes/semianalysis-agentx-faq.md#9-multi-replica-serving-conversation-aware-routing-sglang-dynamo)。每个会话原样使用 `X-Correlation-ID`，独立子会话使用自己的 ID。不给基准额外生成优先级更高的 `X-Routing-Key`。不读取未来轮次、请求答案和回放计划。
- D 选择基于真实负载，每 0.5 秒采样。优先原 D，过载门槛使用 1.25 倍、最小负载 100 万和最小差 50 万的组合，改派冷却 60 秒。仅调优模式在所有 P 超过未命中 token 上限时等待。全池最多等 100 个请求，队列超时 1,200 秒，请求超时 1,800 秒。新采样唤醒后重新检查 P 和 D。#192 和 #193 均关闭。
- [草稿精度规则](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/CONTRIBUTING.md#draft-model-precision)与[模型身份](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/golden_al_distribution/identities.yaml#L326-L338)分别约束权重和 KV。原始 BF16 草稿，不把草稿权重再量化，不开启融合 FP8 DFlash2。目标 KV 为 FP8 E4M3，草稿 KV 沿用框架默认值，在核对的引擎上随目标 KV。保留真实加载日志，验证数值类型、算子、排除列表和检查点一致。
- `run.sh` 检查已知的继承配置风险，无法证明镜像、实际进程环境和有效精度。发布前仍需审核以下材料。

| 用途 | 流量与接受率 | 验收 |
|---|---|---|
| 生产命令与精度 | `serve` 关闭模拟，保留真实采样与验证 | 静态集逐条对齐，正式 eval 和输出正确性。未确认精度的内核保持关闭 |
| AgentX 性能 | 仅 Muse Spark NVFP4、DFlash2、thinking on、标准验证。宽度 8 含一个额外 token，查 [golden AL 的键 7](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/golden_al_distribution/muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default.yaml#L9-L18)，AL 为 4.05 | [提交检查表第 64–65 行](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md#L64-L65)。模拟设置仅用于基准，不能证明准确率 |

## 合入前还缺的证据

- [ ] 维护者确认前端支持范围、窗口声明、正式镜像来源和版本。若走上游分支例外，附审批、上游 PR、迁移计划及镜像构建来源。最终镜像原样运行，验证没有源码注入。按 SA 检查表，专用目录的 PR 本身未满足官方 Cookbook 合入要求。需另行确认可接受的文档途径或获得认可的例外，禁止自行重开通用主线 PR。[上游要求](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md#L70-L75)
- [ ] 用实际镜像验证三台主机完整启动、权重与缓存精度、同会话多轮、独立子会话、长上下文、流式取消、队列上限和故障恢复。运行静态精度和正式 eval，保留原始产物。
- [ ] 根据 [Muse 的 harness 约束](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/configs/agentx-harness-versions.yaml#L13)核对实际安装版本。通过正式工作流跑全量 sweep，记录每组实际芯片、完成数、错误、总吞吐、输出吞吐、P90、TTFT、Perfetto 和 KV 命中/搬运。把原始运行和 eval 链接放进提交 PR。
- [ ] 只在对应目标仓库添加经过核对的 InferenceX 硬件清单、版本和成绩。历史三组共 15,442 条成功请求属于实验集成树，存在运行时源码加载，且参数与 [FAST 配置](https://github.com/SemiAnalysisAI/InferenceX/blob/455bd6599eb85657cc5be5ae7502edfca42ada8d/inferencex-e2e/infx/bench/agentic/replay.py#L25-L65)一致。即使 [`submission_valid` 为真](https://github.com/SemiAnalysisAI/agentx-harness/blob/agentx-v1.0.15/docs/benchmark-modes/semianalysis-agentx-faq.md#L761)，也不作为此次提交成绩。

在 #3281 配方目录执行 `python3 -B -m unittest -v test_recipe.py` 可检查两种模式的实际命令行、队列配置和拒绝继承设置的行为。测试用本地替身记录命令，不连接 TPU，不改动发布镜像。
