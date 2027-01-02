# PP8 的时间花在哪里，哪些改动可以在一天内筛选

**1 月 2 日补充**　[四个 CC76 整小时与长前缀路由](PP8_CC76_JAN02_ZH.md)　·　[对照、外部经验与实验顺序](PP8_PRIORITIES_JAN02_ZH.md)。四组作为独立附表。PP 的 1/16 实测 32,137 @335.03，较同时 SP+EP 总量 +14.39%、输出 +19.61%、P90 −4.38%。

2027-01-02 UTC　·　[主报告](PP8_OPTIMIZATION_JAN02_ZH.md)　·　[PR 和配置清单](PP8_PRODUCTION_JAN02_ZH.md)　·　[按芯片时间复算](PP8_COSTS_JAN02.csv)

建议先验证两件事。**D 上按实际 KV 长度减少 target 时间，P 上减少繁忙时段最后几块的计算与回载。** 当前 297.57 和 340.30 两个点，单靠消除 D 执行空档都不足以追上 VR200 同速插值。整小时的 P 平均忙碌率低估了积压时 P 的压力。

## 1. 从 Perfetto 到每 token 的代价

以下 MU84 是 `j-7c5ec4c6-9d82-4f2f-a22a`，NC70 是 `j-d820cea8-c5a9-4b32-a47f`。Exos，同一 `fa35cc2074`，1P2D，12 颗芯片，P90 分别 297.57、340.30。两个点改变了 CC 与 D 并发上限，不是单因素 A/B。

从首个有效计分请求开始到最后一个结束，含排空，分别 3,628.54 与 3,624.83 秒。两个点合计处理 33,800,004 个设备事件。每台机器 4 颗芯片、8 条逻辑设备轨道，分别对事件区间取并集再平均。**忙碌表示设备轨道有程序执行**。它包含同步和等待，不能解释成矩阵单元利用率。没有记录的空档也不能都算可消除的气泡。[七场任务配置及命中](PP8_PROFILE_JAN02.csv) · [168 条设备轨道](PP8_DEVICE_RANKS_JAN02.csv) · [按秒分桶](PP8_DEVICE_QUEUE_JAN02.csv)

| 实际时间占各自设备窗口 | MU84 | NC70 |
|---|---:|---:|
| P 全部程序 | 69.80% | 69.47% |
| 其中 P forward | 58.37% | 58.47% |
| P 其他程序 | 11.43% | 11.00% |
| P 未记录程序 | 30.20% | 30.53% |
| D0 / D1 全部程序 | 94.16% / 94.34% | 92.31% / 91.91% |
| D 平均 target / draft | 85.28% / 7.77% | 82.66% / 8.16% |
| D 辅助及其他 / 空档 | 1.20% / 5.75% | 1.29% / 7.89% |
| P0 队列 0–4 时 P / D 忙碌 | 63.33% / 95.46% | 62.18% / 94.81% |
| P0 队列 ≥5 时 P / D 忙碌 | **97.55% / 88.99%** | **98.26% / 81.94%** |

按秒取 PP0 快照，最多沿用两秒。低队列 2,940 / 2,854 秒，高队列 685 / 751 秒，缺失 5 / 21 秒单列。高队列里 P 已满、D 反而更空。应单看 P 正在阻挡新请求进入 D 的时段。P 的 `tt_jit_mul` 约占 10.70% / 10.38%。在另一对 CC76 的接收依赖检查中，首次接收有约 94% 在上游完成前就开始。程序时长包含等上游的时间，不能直接当作传输成本。[接收依赖](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KV_MOVES_DEC31_ZH.md?plain=1#L505-L518)

### D 有空行时，P 到底在等什么

只取 D 有空行而 P 尚有相关任务的部分。按未占用行数对墙钟加权，单位是槽秒。两条空行同时等待一秒计两槽秒。最后一次设备计算只是与该等待相交，其中可能还有别的前置条件。[事件归类及口径](PP8_STAGES_JAN01_ZH.md) · [原表 terminal=1，mode=edge](PP8_STAGE_STEP_JAN01.csv)

| 归属 | MU84 | NC70 |
|---|---:|---:|
| D 空行的全部时间 | 2,006.69 | 1,686.77 |
| 其中 P 仍有工作 | 1,376.48 | 1,194.96 |
| ├ 更早的工作 | 222.57 | 211.34 |
| ├ 当前阶段仍在执行前序程序 | 291.99 | 236.67 |
| ├ 发起调用 | 20.21 | 15.45 |
| ├ 发起到执行的间隔 | 12.28 | 10.03 |
| └ 最后一次计算 | **829.44** | **721.46** |

最后一次计算覆盖上述 P 仍有工作时间的 60.26% / 60.38%，发起本身只有 1.47% / 1.29%。优先减少长前缀的全局注意力、批次填充与最后一批的临界耗时。单独压缩 Python 调用难以解决多数空行。

### 目标是每美元 token，同样的工作要省多少时间

用各角色忙碌占比乘以角色芯片占比，再除以每芯片总吞吐，得到每个总 token 的芯片微秒。把同步、辅助与设备外空档留在分母。模型假设每个 token 的工作量和请求分布不变。

| 每个总 token | MU84 | NC70 |
|---|---:|---:|
| 全部芯片微秒 | 29.667 | 31.496 |
| P forward / P 其他 / P 空档 | 5.772 / 1.131 / 2.987 | 6.139 / 1.155 / 3.205 |
| D target / draft | 16.866 / 1.537 | 17.355 / 1.714 |
| D 辅助和其他 / 空档 | 0.238 / 1.137 | 0.271 / 1.657 |
| 当前 / VR200 插值，百万 token/美元 | 117.81 / 131.32 | 110.97 / 122.51 |
| 追平所需 TPU 总吞吐 | 37,572 | 35,050 |
| 必须省的芯片微秒 | **3.051** | **2.965** |
| D 只提高占用的理想吞吐增幅 | 6.10% | 8.57% |
| 若 D 占用不变且只改 target，所需 target 降幅 | 11.37% | 10.49% |
| 若 D 完全填满仍只改 target，所需 target 降幅 | 5.32% | 1.84% |

设 B 为 D 忙碌占比，A 为 D target 占比，c 为当前吞吐除以目标吞吐。后三行依次是 `1/B−1`、`B×(1−c)/A` 和 `(B−c)/A`。这是 D 单侧的必要条件估计。P 能否跟上，填满是否改变 P90，需实测。不能把 P 与 D 的上界相加。

[InferenceX 的 Muse Spark Open 数据](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open)中使用[12 月 19 日 VR200 六点](VR200_DEC19.csv)，这一段在 137,176.46 @271.00 和 96,586.27 @467.29 之间内插。未获得这些 VR200 任务的逐请求、HBM 分层、设备或 KV 轨迹，**没有可验证的 VR200 命中率或 kernel 级差额**。成本按看板的每芯片时 1.03 与 3.61 美元计算。

## 2. 比较 AGG 与 GLM 时，分开解释不同模型和服务速度

Junyan 的四芯片 AGG `j-f3678411-667c-4393-a297` 是 51,970 @156.09。其 trace 只有客户端外层，所以用同配方有设备数据的 `j-b2de89f9-1503-44e2-88e9`，51,863 @155.35，输出 317.26，一条错误。AGG 用 SPTP prefill 和 FP8 draft。两个 PP 点用 BF16 draft，TP8 目标模型的代码树相同。按**每个输出 token**重算芯片时间，下面的绝对值不与上一表混用。[原始 AGG 设备拆分](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_12H_DEC29.md?plain=1#L78-L87) · [精度与配方差异](PP8_PD_VS_AGG_ZH.md)

| 芯片微秒/输出 token | AGG 复跑 | PP MU84 | PP NC70 |
|---|---:|---:|---:|
| P forward | 930.37 | 788.69 | 888.14 |
| D target | 1,797.66 | 2,304.78 | 2,510.84 |
| draft | 111.57 | 210.04 | 247.91 |
| 其他程序合计 | 38.19 | 186.95 | 219.40 |
| 无设备程序 | 274.18 | 563.45 | 703.43 |
| 总计 | 3,151.98 | 4,053.92 | 4,556.52 |

两点超出的时间中，最大的单项都是 target，其次是设备空档。PP 的 P forward 每输出 token 反而较低。此处有 P90 约两倍、实际活跃行数、上下文与草稿差异，不能把差值直接归因于分离服务或 FP8。暂保留原始 BF16 权重与计算，另核验 KV 类型。

[InferenceX GLM5.3 Flash](https://inferencex.semianalysis.com/api/v1/benchmarks?model=glm5.3flash) 的 TPUv7 PP8 公开样本中，12 月 16 日记录 449666 为 1P2D CC128、54,702 @111.48。449669 与 449668 为 1P3D，分别 17,008 @285.71、11,677 @310.56。该组没有 340–400 的匹配点。早期[内部模型对照](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/GLM_PD_COMPARISON.md?plain=1#L139-L188)中，GLM 的缓存约 15.9M，旧 Muse 为 2.78M。4,096 行的 GLM 约 67 ms 为排队时批间隔上界，旧 Muse 约 150 ms 为拟合值。可以借鉴按缓存容量选择并发，不能将 KV 大小、批间隔或跨模型吞吐比直接当作 Muse 加速目标。

## 3. PP kernel、KV 与 D 端的可操作项

### PP kernel 的两个方向

- **把每行的查询长度与 KV 长度放进批量成本。** 旧版八层 stage 的 18 份对照中，SWA 时间占比中位数约 8.71%，全局注意力约 39.52%。同样 1,024 行、前缀 65,536，512+512 → 513+511，整站 45.671 → 49.682 ms。仅挪一行，多出一个滑窗块并改变全局分组的填充。640+3,456 时全局就占 53.136 /107.306 ms。先回放同样的请求，比较按页对齐边界与现有出批顺序，要求不增加 forward 次数。[逐算子复核](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_EDGES_JAN02_ZH.md?plain=1#L32-L43)
- **单独定位奇数页的数值分歧。** 今天在 TPU7x 上补测了 [#190](https://github.com/alisachen-google/sglang-torchtpu/pull/190#issuecomment-8296487064)。八个形状、八个 rank，每臂 40 次交替测量，以每次最慢 rank 的中位数作墙钟。前缀 65,792、查询 4,096 时 105.902 → 102.146 ms，SWA −25.98%，整站墙钟 **−3.55%**。换成 65,536 前缀时墙钟反而 +0.41%。五个奇数页形状都出现分歧，首层 KV 哈希一致，后七层不一致。总计隐藏状态 24/64、KV 232/512 一致。哈希不同无法量化精度损失，也不足以确认错误源头。本次八层从 0 编号，全局层为 1 和 5。第 0 层先做滑窗。前缀 66,304 对 1,024 取余为 768，整块查询在 1,024 行全局路径无法命中新加的 −768、−512 两个偏移，但仍出现差异。优先单独关闭滑窗改写，逐行检查首层输出和有效 KV，再查全局路径。已停反序与 AgentX，未把局部加速纳入服务收益。[八个形状](PP8_PP_MICRO_JAN02.csv)

### KV 要按所在层级和方向计数

P 收到请求后，先查八站共同可恢复的 HBM 前缀。命中更深的 FULL 不代表对应的 SWA、草稿页都可用。能从主存补的部分先锁源页、分配目的页、发起回载，确认完成后再允许 forward。其余部分重新计算。交付 D 时，先扣除该 D 已经可恢复的前缀，只发送后缀。P 把前缀备份到 D 的主存、D 在 HBM 留住服务过的请求、D 发回 P 供后续使用是三种用途。单靠第一种不能保证 D 淘汰后可自行从主存恢复。

| P 端请求位置占比 | MU84 | NC70 |
|---|---:|---:|
| 可复用理论上限 | 97.15% | 97.29% |
| HBM | 33.18% | 45.69% |
| 主机补足 | 62.91% | 50.40% |
| 合计 | 96.09% | 96.09% |

边际机会主要在**用更少的搬运维持已有的命中**。历史 CC70 中，PP 的 FULL 池 4,036,096，SP+EP 为 6,179,584。每 rank 每 token 都约 4 KiB。PP0 多用的 8.18 GiB 约由加载常驻量 3.76、运行余量 2.84、交接预留 2.62、SWA 等少用 1.04 构成。即使把 PP0 增至中间站水平也只覆盖差距的 17.95%。优先减少权重副本与多余预留，独立页映射放到后续设计。[逐站容量](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KV_MOVES_DEC31_ZH.md?plain=1#L252-L263)

已有 FULL 时，先测试能否只补窗口。缺页、释放、跨站意见不一致或回载失败就退回共同有效长度。[#185](https://github.com/alisachen-google/sglang-torchtpu/pull/185) 在原比例日志回放中逻辑读入 −7.90%。[#189](https://github.com/alisachen-google/sglang-torchtpu/pull/189) 在另一项回放中 D→P FULL 页数 −16.2%。[#113](https://github.com/alisachen-google/sglang-torchtpu/pull/113) 已覆盖一部分机会，三个比例不能相加。测量提议、接受、传输完成和下次真实使用四个阶段，分别计 FULL、SWA 和 draft 字节。[入队刷新](PP8_REMOTE_JAN01_ZH.md) · [覆盖判定](PP8_COVERAGE_JAN01_ZH.md) · [实测整窗加载](PP8_WINDOW_MEASURE_JAN01.csv)

### D 的 kernel 与准入

固定验证宽度 8，第五条流加入时，查询从 32 行增加至 40 行，部分程序填充至 48 行。实测相邻窗口中 25 对有 22 对单位时间验证工作量增加，中位数 +10.63%，但每条流 −11.50%。因此在追求 P90 的工作点要给大 KV 行额外预算。只调高并发上限会损失交互速度。[相邻窗口](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_EXPERIMENTS_DEC31_ZH.md?plain=1#L1388-L1455)

新完成四个 TPU7x 对照，交换基线和候选的执行顺序。下表统一为候选相对基线，负数表示快。每序的 64 组输出、辅助结果和 KV 检查均一致。[所有形状、任务和时间](PP8_TP_MICRO_JAN02.csv)

| 候选 | 形状 | 正序墙钟 | 反序墙钟 | 核内变化，正 / 反 |
|---|---|---:|---:|---:|
| [#106](https://github.com/alisachen-google/sglang-torchtpu/pull/106) 配 [#110](https://github.com/alisachen-google/sglang-torchtpu/pull/110)，整页读入与直接取 lane | 4 行 Q8 × 524,288 | 3.515 → 3.460 ms | 3.551 → 3.524 ms | −0.82% / −0.78% |
| [#157](https://github.com/alisachen-google/sglang-torchtpu/pull/157)，相邻槽成对回填 | 8 行 Q4 × 131,071 | 2.808 → 2.797 ms | 2.828 → 2.833 ms | −0.43% / −0.42% |

第一组全形状核内中位变化 −0.27% / −0.27%，墙钟 −1.10% / +0.25%，实际涉及 128 和 256 两种宽度。第二组在常见的四行 Q8 有回退。即便长 KV 核提速 1%，这个核仅占 target 的一部分，对整组的贡献仍小于 1%。先做实际形状加权，优先减少第五条流的填充和 attention 读放大。

## 4. 新的配置结果，含只赢一个窗口的设置

**P 的 SWA 比例**。同为 `fa35cc2074`、CC76 cap4，只改变 P 的 SWA/FULL 从 1/16 到 1/32。[完整试跑](PP8_PROFILE_JAN02.csv)和[同一段时间](PP8_PILOT_WINDOWS_JAN02.csv)分别计算。

| 观察范围 | 总吞吐 | 输出吞吐 | P90 | TTFT 秒 | 候选总量 / P90 增幅 |
|---|---:|---:|---:|---:| ---: |
| 各自约 20 分钟，含结束排空 | 29,203 → 30,062 | 200.89 → 211.97 | 348.40 → 350.02 | 11.48 → 9.99 | +2.94% / +0.46% |
| 共同 912.75 秒，按完成 | 33,294 → 28,388 | 215.68 → 203.54 | 343.83 → 352.76 | 13.34 → 9.35 | −14.74% / +2.60% |
| 共同 912.75 秒，按开始 | 33,453 → 28,758 | 211.42 → 208.92 | 343.96 → 352.96 | 13.37 → 9.39 | −14.03% / +2.62% |
| 同一会话、轮次与来源，输入输出等长的 603 对 | 不推算 | 不推算 | 339.33 → 344.13 | 11.99 → 11.47 | 不推算 / **+1.42%** |

`j-7a42f790-ab34-417b-94da` 对 `j-0dd21fba-e621-49fb-bb50`。HBM 47.20% → 54.39%，主存 48.28% → 41.29%，合计 95.48% → 95.68%。D 忙碌 89.03% → 91.26%。完整短测的总吞吐 **+2.94%**、输出 **+5.52%** 是单点收益。开跑相差 287 秒，截取交集会比较两段不同回放位置。两种截法 P90 与 TTFT 方向一致，不能用整场或交集单独确定吞吐增益。按[同轮等长脚本](repro/pp-handoff/perreq/pp_match_cc76.py)再筛后的平均输入为 210,588，整组约 145k。[匹配结果](PP8_MATCH_CC76_JAN02.csv)反映这一子集，不代表所有请求。

**P:D 数量**。另一组 `2ea1dd78e7`，固定每台 D 对应 38 客户、cap4，同时改变全局 CC。每芯片按实际服务数归一。1P2D 在这组设置里最优。1P3D 在 509 秒交集的完成口径里有 P90 402.92 的局部现象，按开始降至 375.40，且完整试跑只有 339.63，不能作为小时曲线的 400 点。

| 形态与任务 | CC | P / D 忙碌 | 总量 / 输出 | P90 | TTFT 秒 | 509 秒共同完成口径总量 |
|---|---:|---:|---:|---:|---:|---:|
| 1P1D `j-c6fc27aa-f6eb-4558-b5ab` | 38 | 45.35% / 93.04% | 23,815 / 164.08 | 341.73 | 9.06 | 27,038 |
| 1P2D `j-bd52f731-0899-4d8c-872f` | 76 | 69.90% / 89.38% | 29,842 / 207.56 | 348.27 | 10.10 | 32,911 |
| 1P3D `j-f96b9cc6-4842-479f-b5e9` | 114 | 91.05% / 79.53% | 22,282 / 185.87 | 339.63 | 27.74 | 17,914 |

## 5. 可以直接借鉴的设计

| 外部资料 | 对本栈的意义 | 一天内可验证的最小实验 |
|---|---|---|
| [vLLM KV Connector 协议](https://docs.vllm.ai/en/stable/api/vllm/distributed/kv_transfer/kv_connector/v1/base/) 与 [TorchTPU 的 Raiden 分配后处理](https://github.com/vllm-project/vllm-torchtpu/blob/746e13957d2b3b57534ea4aabf12c80be0824de9/src/vllm_torchtpu/offload/raiden_connector.py#L305-L346) | 分开判断外部可命中长度和本机已分配的目的页，锁定失败需有回退。已有 [#27](https://github.com/alisachen-google/sglang-torchtpu/pull/27)、[#30](https://github.com/alisachen-google/sglang-torchtpu/pull/30) 的提前回载和重试能力 | 2–4 小时。只在八站可用页能覆盖下一批和窗口时提前一批回载。页面不足只重试一次。统计每次提前量、被取消字节、D draft 长尾与回退 |
| [Raiden 事件等待](https://github.com/vllm-project/vllm-torchtpu/blob/746e13957d2b3b57534ea4aabf12c80be0824de9/src/vllm_torchtpu/offload/raiden_connector.py#L978-L1007) 与 [跨布局字节段](https://github.com/vllm-project/vllm-torchtpu/blob/746e13957d2b3b57534ea4aabf12c80be0824de9/src/vllm_torchtpu/distributed/kv_transfer/raiden/byte_spans.py#L98-L122) | 异步请求发出和可安全复用目的页要分开。PCP 的分段映射不能直接提供任意 PP stage 的独立驻留 | 3–6 小时。构造 FULL 已在、只缺 SWA 的分支，验证 #113 与 #189 不重复计数。强制撤销、尾页缺失、源页失效，核对八站 KV |
| [Google Cloud 的 TPU Sync 设计](https://cloud.google.com/blog/topics/ai-infrastructure/introducing-tpu-sync-fast-kv-cache-and-weight-transfer-on-tpu?hl=en) | 异步拷贝与计算重叠，仍可能与活跃生成争带宽。已有拷贝预算，可先改设置 | 1–3 小时。固定 cap4、cap5 各测 24 和 16 MiB，按相同生成行数比较 target、draft 超过 4 ms 比例和输出吞吐。已有 CC70 结果见 [#21](https://github.com/alisachen-google/sglang-torchtpu/pull/21#issuecomment-8226950260) |
| [llm-d 的会话亲和与过载路由](https://llm-d.ai/blog/sticky-until-saturated-token-aware-routing) | MiniLB 已有亲和、驻留量与冷却。应在考虑迁移后新增 KV 搬运的基础上判断过载 | 1–3 小时。固定 60 秒冷却，先回放门槛 1.25、1.30、1.50，查两台 D 的行数和长前缀重发。[#167](https://github.com/alisachen-google/sglang-torchtpu/pull/167) 的另一种补位规则在 4,381 次仅改变 117 次，MU84 反向，优先级低。[本地证据](PP8_ROUTE_FEEDBACK_JAN01_ZH.md) |

上述时间是有现成环境时实现一次筛选所需的工程估计，未计排队和首次编译。建议先完成同栈的 P 比例与 SP+EP 对照，然后用 2–4 小时做 #106 配 #110 在 150k、524k 及混长 KV 的复验。PP 侧用 3–6 小时隔离 #190 的首个分歧。不要在一天内尝试替换八站共同页表。那需要独立映射、所有权、失效回滚、跨站就绪同步和重算验证。

## 6. 复算

公开表格只含汇总值。按[主报告中的命令](PP8_OPTIMIZATION_JAN02_ZH.md)可重建前沿、成本与图。若有原始授权归档，在其工作目录下使用[轨道解析器](repro/pp-handoff/perreq/pp_busy_ranks.py)和[短测窗口脚本](repro/pp-handoff/perreq/pp_pilot_windows.py)。前者需要 NumPy 和 orjson，读取 `stall/名称.trace.json.gz`、`stall/名称.prefill.gz`、`stall/名称.digest.json` 与 `perreq/名称.jsonl`。按 rank 检查轨道唯一、时间窗一致、并集不重计。后者只需标准库，对照完整窗口分数后再求 1,200 秒请求期的交集。原始请求、日志与访问凭证不在本仓库。
