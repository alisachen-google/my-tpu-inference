# InferenceX 上的 TPU PP prefill 曲线与 Muse 的 200–400 区间

2026-12-31 UTC 快照 ｜ AgentX 多轮 ｜ TPU v7 ｜ PP prefill + 分离式 decode

**先看结论。** 与 Muse 实现最接近的是 GLM‑5.3 Flash 的 SGLang PP8。要学的是按生成端负载调并发和推测长度，观察每个阶段的成本，再用缓存的实际驻留层级解释吞吐。GLM‑5.2 的右端展示了把排队前移的代价。Qwen3.8 展示了加一台 D 后的交互收益和吞吐成本。五个模型的绝对速度不能外推到 Muse。

**对 Muse 的判断。** 在已有的 CC66 对照里，PP8 落后主要体现为 D 上同时生成的请求较少，平均单流产出接近。把 P 的逻辑 HBM 命中拆出来看，差距比总命中率明显得多。更值得测试的是 P 的可驻留前缀、回载与计算重叠，以及 D 空位补充的时机。暂时没有证据说明现有配置已经最优，也没有证据支持简单把 PP 流水加深就会获胜。

![五个模型的独立曲线，浅橙色是 200 到 400](INFERENCEX_TPU_PP_DEC31.png)

[全部 30 个点，包括窗口外的高吞吐点和非前沿点](INFERENCEX_TPU_PP_DEC31.csv) · [官方 API](https://inferencex.semianalysis.com/api/openapi.json) · [AgentX 复现说明](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/docs/agentx-standalone.md#L78-L101)

## 数据如何筛选

* 遍历公开 API 当时枚举的 22 个模型，共 8,982 行，TPU v7 有 93 行，其中 84 行是 AgentX。限定 `hardware=tpuv7`、`benchmark_type=agentic_traces`、`disagg=true`、**`prefill_pp>1`**。顶层 `pp` 在这些分离任务中为 1，用它筛选会漏掉全部 30 行。历史接口返回的符合条件的 ID 集合相同。没有找到另一个公开的 Muse PP P/D 提交，[Muse 的 6 个 TPU 行](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open)均为聚合部署。这里覆盖公开 API 可见记录，未发布的实验不在范围内。
* 28 个 PP8、2 个 PP4。30 个点都报告 Raiden 作为 P→D 传输，offload 后端字段中 23 个 Raiden、7 个 HiCache。传输和分层缓存是两件事。报告的链路不一定覆盖所有缓存层。
* 横轴是公开 `p90_intvty`，单位为每用户生成 token/s，越大越快。纵轴为输入与输出之和除以全服务的物理芯片数与时间，和 API 的 `tput_per_gpu` 逐项交叉校验。下表另列纯输出吞吐和包含首 token 等待的 `p90_e2e_norm_intvty`。不把平均 TTFT 与 P90 TTFT 混用。前沿只在同一模型的这些 PP 点里求二维非支配集，连线仅引导阅读。
* 只有 13 点的详情同时具备服务级完整覆盖、已核验 token 和 profiling counter。12 点只返回 pooled 级信息，另 5 点详情不可用，CSV 留空。CPU 和 external 可能重合，不能相加。这里的服务计数也不能当作 Muse 的 P 单侧命中率。公开点可见不等于整个 workflow 成功或已通过精度验收。涉及模拟接受率的性能结果均须与真实验证分开。

## 目标区间的 12 个实测点

所有吞吐均为 token/s/物理芯片。CC 是总并发。P 和 D 是服务副本数，跨主机副本按全部芯片计。各行 ID 链接到公开点详情，官方摘要行可从下文各模型数据链接查看。† 表示在该模型 PP 集合中被另一点同时超越。

| 模型 | ID | PP | P/D | 芯片 | CC | P90 | 总吞吐 | 输出吞吐 | P90 TTFT 秒 | 含首字速度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GLM-5.2 | [449864](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449864)† | 8 | 1/2 | 12 | 24 | 205.34 | 14,888 | 89.0 | 1.59 | 84.51 |
| GLM-5.2 | [449870](https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.2) | 8 | 1/3 | 16 | 56 | 226.76 | 21,318 | 151.4 | 12.67 | 16.42 |
| GLM-5.2 | [449871](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449871) | 8 | 1/4 | 20 | 28 | 253.81 | 10,296 | 61.9 | 1.69 | 85.07 |
| GLM-5.2 | [449867](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449867) | 8 | 1/3 | 28 | 24 | 395.26 | 5,596 | 34.5 | 16.34 | 12.60 |
| GLM-5.3-Flash | [449670](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449670) | 8 | 1/3 | 16 | 48 | 242.13 | 21,846 | 142.7 | 2.08 | 68.81 |
| GLM-5.3-Flash | [449669](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449669) | 8 | 1/3 | 16 | 36 | 285.71 | 17,008 | 100.7 | 1.82 | 78.63 |
| GLM-5.3-Flash | [449668](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449668) | 8 | 1/3 | 16 | 24 | 310.56 | 11,677 | 69.4 | 1.60 | 89.71 |
| Kimi-K3.1-Pro | [448960](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=448960) | 4 | 1/3 | 64 | 48 | 248.76 | 5,524 | 35.8 | 1.91 | 69.89 |
| Qwen-3.5-397B-A17B | [447348](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Qwen-3.5-397B-A17B) | 8 | 3/5 | 32 | 368 | 219.30 | 53,837 | 517.0 | 6.63 | 27.76 |
| Qwen-3.5-397B-A17B | [447346](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Qwen-3.5-397B-A17B) | 8 | 2/4 | 24 | 224 | 328.95 | 45,409 | 428.3 | 8.58 | 22.30 |
| Qwen3.8-Flash-Next | [449612](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449612) | 8 | 1/2 | 12 | 200 | 268.82 | 86,842 | 792.6 | 3.00 | 47.49 |
| Qwen3.8-Flash-Next | [449611](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449611) | 8 | 1/2 | 12 | 176 | 277.78 | 76,476 | 689.7 | 2.33 | 58.26 |

## 五条曲线的实现差异

### 1. GLM‑5.3 Flash，最接近我们的 SGLang PP8

[7 个公开点](https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.3-Flash) · [12 月 16 日配方说明](https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-12-16&benchmarkType=agentic_traces)

* P 是 PP8，Raiden 传 KV，HiCache 采用写穿。D 是 TP8、EP1、DCP8，DSA 索引器和 draft KV 做了分片，D 自己保留前缀树。一个 P 用普通 P/D 路由，两个 P 时按会话将后续请求送回同一个 P，再由对应的子路由分发。这样可以在多轮中复用前缀。
* 同一组 1P3D、16 芯片、每 D 上限 16，采用动态 MTP（配置 `1:7,13:5`）。CC 24 → 36 → 48，P90 为 311 → 286 → 242，总吞吐 11,677 → 17,008 → 21,846，纯输出 69.4 → 100.7 → 142.7，P90 TTFT 1.60 → 1.82 → 2.08 秒。首尾总吞吐增 87%，交互速度降 22%。这三个点共享推测策略，不能从中单独估计动态 MTP 的收益。
* 到 CC120，用同样的 1P3D，但 D 上限 48，MTP 固定 3，总吞吐 43,055，P90 158。再向高吞吐端走，1P2D CC128 用 12 芯片达到 54,702，P90 111。2P3D CC210 用 20 芯片达到 57,357，P90 106。每个目标速度都要重新核算 P 和 D 的成本。
* [449669 的服务级计数](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449669)给出 chip 97.31%，external 约 0.09%。其余六点没有同质量的命中计数。不能把这一个数当作整条曲线的 P HBM 命中率。模型的稀疏注意力、KV 表示和 draft 与 Muse 不同，不采用未经同口径核算的 KV 倍率解释差距。

**可借鉴**　先控制每 D 的在跑数，固定一组合法 draft 规格扫 CC，再独立扫验证宽度。低负载时可能值得多提议，高负载时要看被接受的 token 是否补得上验证时间。GLM 是 MTP，Muse 是 DFlash，不能直接复用接受率表，也不改变 BF16 draft 权重。

### 2. GLM‑5.2，把入场上限放进路由器

[公开点](https://inferencex.semianalysis.com/api/v1/benchmarks?model=GLM-5.2) · [12 月 18 日配方说明](https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-12-18&benchmarkType=agentic_traces)

* vLLM‑TorchTPU + llm-d，P 为 PP8×TP1，层分配 9/10/10/10/10/10/10/9。P 用 MTP 1，延迟分配的 760 GiB 主机缓存。常规 D 是 TP8、DCP8、MoE EP2×TP4、MTP 3。路由器每 D 的运行上限与引擎 max-num-seqs 一致。11 个分离点有一个 P 采用 TP8/DCP8，已排除。
* 1P3D、16 芯片，CC54、cap8 得 23,356 @ 175，CC56、cap4 得 21,318 @ 227。P90 上升约 30%，总吞吐降约 9%，P90 TTFT 从 2.93 升到 12.67 秒。含首字速度从 52.30 降至 16.42。CC 也有微调，这是一对近邻观测。
* 1P3D CC24、cap1 的 395 点使用三个跨主机的 TP16/DCP16 D，8 个 PP 源要对应 16 个接收者，P 的缓存也改成 610 GiB。全服务多到 28 芯片。含首字速度仅 12.60。为了让 P90 好看而新增大量 D 会同时损失成本效率。
* 在相同 1P2D、cap6，CC24 → 48，总吞吐 14,888 → 24,444，P90 205 → 185，[chip 命中 92.99%](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449864) 降至 [76.41%](https://inferencex.semianalysis.com/api/v1/views/agentx-point?id=449865)，P90 TTFT 1.59 → 10.98 秒。升并发时要同时看外层缓存和排队。公开配方提到的一些 DSA、稀疏 MLA kernel 仅用于高负载配置，不归因到表中所有点。

**可借鉴**　限制实际运行的验证批量，把待送请求与运行中请求分开计数。仅在新 KV 可按时就绪且内存有余量时提前准备下一批。硬限流若同时阻止准备工作，会放大 PP 的空窗。不要照搬 760 GiB 或芯片时钟设置。

### 3. Qwen3.8 Flash Next，单 P 对比一台和两台 D

[5 个公开点](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Qwen3.8-Flash-Next) · [12 月 15 日 P/D 配方](https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-12-15&benchmarkType=agentic_traces)

P 为 PP8 加主机 KV，D 为 TP8、专家并行与 W0 megakernel，D 主机层使用 Mooncake。双 D 保持路由亲和。使用 MTP 3，性能回放的 golden AL 为 2.32。配方说明写 DCP4，部分摘要字段与它不一致，复现前应核实 worker 配置。

* 1P1D CC196 用 8 芯片，120,083 @ 197.6。到 CC238 有 137,338 @ 189.4。
* 1P2D CC200 用 12 芯片，86,842 @ 268.8。在相近并发下交互速度增加约 36%，单芯片总吞吐降 27.7%，全服务吞吐从约 961k 到 1,042k，只增加约 8.5%。这里还换了路由条件，不能归因给任一独立机制。

**可借鉴**　增配一个 4 芯片 D 时，Muse 的 1P2D → 1P3D 需要在相同交互速度下让服务总吞吐提高超过 33.3%，才能提高芯片效率。若 P 已接近供给上限，先改善供给或选择不同的 D 容量。

### 4. Qwen3.5 397B A17B，多个 P 和 D 分别扩容

[5 个公开点](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Qwen-3.5-397B-A17B) · [10 月 28 日配方](https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-10-28&benchmarkType=agentic_traces)

每个 P 为 PP8×TP1、前缀缓存、550 GB 主机层、MTP 1。D 用 MTP 3，保留 checkpoint 的 BF16 输出头，回放 AL 3.39。llm-d 做前置选路。中间四个点用 TP8/DCP4 D，高并发 4P3D 点改为注意力 DP4×TP2。

* 2P4D CC224 得 45,409 @ 329，3P5D CC368 得 53,837 @ 219。2P5D CC208 达到 625，但每芯片 35,702，P90 TTFT 11.95 秒，含首字速度仅 15.87。负载与资源比同时在变。
* 从 2P4D 到 2P5D，额外一台 D 带来的总吞吐不足以覆盖芯片增量。这给 400 以上点提供一个容量取舍案例。没有足够的逐点缓存证据来推断其前缀命中变化。

### 5. Kimi K3.1 Pro，跨主机的短流水

[3 个公开点](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Kimi-K3.1-Pro) · [12 月 4 日配方](https://inferencex.semianalysis.com/api/v1/workflow-info?date=2026-12-04&benchmarkType=agentic_traces)

公开说明在 CC48、60 使用 PP4×PCP8，D 为 TP32、DCP16、注意力 DP2，并复制热门专家，P 与 D 都有主机层。CC48 1P3D 共 64 芯片，5,524 @ 249。CC260 切为 32 芯片 PP8 加三个 D，17,331 @ 123。配方写 DSpark 7，细分并行和 draft 字段在部分汇总中不够完整。不能用这三个点估算单独的 PP4 对 PP8 收益。对 Muse 可参考的思路是长前缀拆分和热点负载测量，跨主机做法迁移优先级低。


## 实现和消融证据

[Google 的 GLM‑5.3 Flash 工程实验](https://developers.googleblog.com/en/disaggregated-serving-for-hybrid-moe-models-scaling-glm-53-flash-on-ironwood-tpu-with-sglang-torchtpu/)单列讨论。它使用的实验版本和上面 InferenceX ID 不完全相同。它可以支持机制判断，不能把文中的提升加到 Muse 的分数上。

| 改动 | 该工程实验的观测 | 放到 Muse 要检查什么 |
|---|---|---|
| 阻塞式交接改为有缓冲的点对点发送 | 未缓存 prefill 提高 4.1%–7.4%，P90 TTFT 降 13.9%–14.5%，每 rank 约多用 1.56 GB | Muse 已启用。需削减实际传输内容及其配套的 HBM，不能直接关掉预留 |
| 缓冲模式下异步深度 1 → 4 | 吞吐额外提高 1.9%，P90 TTFT 降 8.6% | Muse 在这个配方下深度已经是 5，先检查槽满的时间占比 |
| 让第一段多持有若干层以平衡层数 | KV 池增约 2.5%，未缓存吞吐降约 8%，P90 TTFT 增 34% | 对齐各段计算和内存代价，层数不是负载 |
| 4K → 8K chunk | 失去约 20% KV 池时，端到端总吞吐下降 44%，还有配置 OOM | KDA/DSA 特有的计算和内存压力。Muse 已有多个桶，应先用真实前缀测各桶增量 |
| 一台 P 增为两台 | 工程实验中 2P3D 平均每 P 约 443k，低于该实验约 460k 的成本平衡门槛 | 粘性只能减少重复前缀分散。还要看负载平衡与每个 P 的净吞吐 |

[vLLM‑TorchTPU 的文档](https://github.com/vllm-project/vllm-torchtpu/blob/d63cc2d7752e4f3a3706a4b7d63b37b5316418e9/docs/user_guide/parallelism.md#L115-L117)和[分块代价实现](https://github.com/vllm-project/vllm-torchtpu/blob/d63cc2d7752e4f3a3706a4b7d63b37b5316418e9/src/vllm_torchtpu/core/pp_chunks.py#L17-L54)有两个独立决策。轻载时把少量工作铺开，以免只有一块顺序走完八站；长前缀时按预测耗时切块，尽量使不同 microbatch 的最慢一段耗时相近。简化后的每段成本为

```text
T = linear(padded_bucket) + slope × Σ (chunk_i × prefix_i + chunk_i² / 2)
```

启动时按每段的实测桶成本标定。PP8 保持 12 个在途步。[Sarathi‑Serve](https://arxiv.org/abs/2403.02310)也强调分块消除流水线长短批差异。它的混合 P/D 调度不能直接搬到纯 P 主机。Muse 已有基于工作量的切块，且滑窗层、全局层的斜率和分桶代价不同。当前配方固定 300 ms 目标，并把无前缀满桶成本作为下限。减少目标时要观察实际桶分布。

[SGLang‑TorchTPU #2858](https://github.com/sgl-project/sglang-torchtpu/commit/5d5580e5c4efb5f493ebc570b2727b603f685431)进一步使用正在途的最慢步作参照，用完整粒度向上填充，跨过最慢步时还要有整轮吞吐收益。它晚于上述公开配方，不能当作公开点的成因。在旧版 Muse 的单请求简化回放里，三个样本中两个不变，另一个只影响约 0.022% 的输入。该回放没有打包多条请求、没有还原完整槽顺序，因此优先做真实打包回放，再决定是否需要整小时复测。

## Muse 的同场对照

[PP8 运行](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2e57e01e-02f5-4379-968e) 与 [SP+EP 运行](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-92c6ca9a-ebb2-4eaf-a545) 同在 West8，版本 `94cf4849a3`，1P2D、CC66、每 D cap4、七提议加一验证、原始 BF16 draft 权重、模拟 AL 4.05。每组用 12 有效芯片，分配了 16 颗。按分配芯片计费时两边都需乘 0.75，不能与上图按物理芯片统计的绝对值直接排名。两种 prefill 还伴随静态内存比例、host 布局、调度间隔等差异。这是两套部署组合的对照，不能单独归因给并行方式。

| 指标 | PP8 | SP+EP |
|---|---:|---:|
| 整场通过的请求数 | 8,687 | 9,186 |
| 整场总吞吐 / 有效芯片 | 31,074.99 | 33,719.61 |
| 整场 P90 | 340.36 | 345.24 |
| 同期 3,533.75 秒总吞吐 / 有效芯片 | 31,068.41 | 34,099.96 |
| 同期输出吞吐 / 有效芯片 | 208.83 | 222.64 |
| 同期 P90 | 341.26 | 344.75 |
| 同期平均 / P90 TTFT 秒 | 15.93 / 37.91 | 14.89 / 37.64 |
| 同期每 D 平均活跃生成流 | 3.172 | 3.383 |
| 同期输出 / 活跃流秒 | 395.05 | 394.85 |
| 同期总 token / 输出 token | 148.78 | 153.16 |
| 两头各去 300 秒，总吞吐 / P90 | 32,906 / 341.71 | 35,200 / 345.29 |
| P FULL 容量 token | 4,036,096 | 6,179,584 |
| P HBM / host / 新算占总 token | 32.57% / 64.26% / 3.17% | 59.10% / 37.80% / 3.10% |
| 每秒 host 命中 / 新算 token | 238,528 / 11,765 | 153,672 / 12,589 |
| 每个 prefill batch 的新 token | 2,425 | 5,766 |

12 月 30 日 14:33:37.754 至 15:32:31.501 UTC，客户端按完成请求计吞吐，活跃时间截到共同区间。P 端用整秒内 PP0 或 TP0 日志，三类 token 按 token 数加权。层级命中计数不等于实际 DMA 字节。P90 对应较慢端的生成速度。相同对话、轮次、来源和深度匹配到 7,573 条完整有速率的共同请求，平均 TTFT 16.29 → 14.61 秒，P90 340.81 → 345.78。匹配后输入长度均值仅差约 0.4 token。

**吞吐差分。** 每芯片总吞吐等于每 D 活跃流数 × 每秒每活跃流输出 × 总 token/输出 token × D 数/芯片数。两边相除为 1.06669 × 0.99950 × 1.02947 ≈ 1.0976。纯输出差距约 6.62%。对齐区间截断了边缘请求，流秒产出和逐请求 P90 是两种统计量。两端去 300 秒后，活跃流差距缩到 3.90%。这避免把输入组合与起止时刻差异全部计入引擎速度。

**Perfetto 与设备日志。** 对齐 TP0 的在跑数、队列状态和 FULL 占用区间，批量 4、两类队列条件、262,144 token 占用分桶下，共有 571 个加权秒的样本。PP / SP+EP 每步 10.854 / 10.766 ms，其中 target 9.892 / 9.771 ms、draft 0.763 / 0.722 ms、衔接 0.199 / 0.274 ms。该条件下步长差不足 1%，不足以解释整个 9.76% 差距。占用是分配估计，未逐条对齐上下文。整场 PP0 的 forward 覆盖 49.2%，SP+EP 首个计算核为 72.2%，两种并行方式单核工作不同。PP0 可关联的 launch 间隙合计 1,835.63 秒，深度到 12 时 101.13 秒，队列少于 5 条时 1,700.41 秒。这两组可以重叠，不能相加。间隙包括等待客户、D 侧回压、准备、传输等，不能当成全部可回收的 bubble。

**优先级。** 250–300 先做 P 端驻留和受控回载，保留 D 端可接受的验证批量。300–350 以 1P2D、cap4、宽度 8 为锚，保持同场 SP+EP 对照。350–400 单独测较小在跑上限和待传请求的提前准备，让待传的 KV 不挤占正在验证的带宽。每次同时看总吞吐、纯输出、P90、TTFT、错误、接受率和实测芯片数。若只是把等待转移到 TTFT，需看同速度每美元是否提高。尚未证明 200–400 全区间的最优解。

[缓存容量、配对请求与 GPU 实现的进一步分析](PP8_HBM_TIERS_DEC31_ZH.md) · [已有 VR200 对照](PP8_VR200_DEC30_ZH.md) · [实验日志](MAIN_PORT.md)

## 复现

在本目录执行。公开接口会更新，建议用全新缓存做新快照，保留 CSV 可离线重绘。绘图需 Matplotlib。

```bash
P="$PWD/repro/pp-handoff/perreq"
python3 "$P/ix_pp117.py" /tmp/ix-pp-local refreshed.csv --history
python3 "$P/ix_plot117.py" INFERENCEX_TPU_PP_DEC31.csv rerender.png
```

私有数据分析请在已有的工作目录中用本仓库脚本的绝对路径。需要两个 profile export 和两个 prefill 日志。仓库只发布统计量，不包含请求内容。

```bash
python3 "$P/overlap118.py" f29-pp66-8 f29-spep66-8
python3 "$P/tier119.py" f29-pp66-8 f29-spep66-8
```

[稳定 decode 分层](repro/pp-handoff/perreq/scheduler_match40.py) · [PP 供给与 D 空位](repro/pp-handoff/perreq/feed30.py) · [槽位回程](repro/pp-handoff/perreq/slot_pressure.py)
