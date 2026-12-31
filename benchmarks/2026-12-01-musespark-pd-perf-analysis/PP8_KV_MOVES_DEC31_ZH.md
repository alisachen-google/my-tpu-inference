# Muse PP8 的 KV 从哪里来，哪些搬运可以省

2026-12-31 UTC ｜ AgentX 多轮 ｜ TPU v7 ｜ 1P2D ｜ 12 颗有效芯片

**先减少 HBM 和主存之间的反复搬运，再决定是否多做远端备份。** 同一轮 CC64，PP 和 SP+EP 的 P90 都约 350，PP 每芯片总吞吐低 7.36%。PP 的命中 token 中 36.62% 在 P 的 HBM，SP+EP 是 68.60%。CC80 的另一个 PP 小时里，D 主存送回 P 的 FULL 有 4.24% 与本地可用命中重合。这个比例只适用于一条传输路径，不能当成端到端提速比例。

## 1. 先沿一条请求看五条路径

P 是处理输入的 prefill，D 是逐步生成输出的 decode。FULL 层需要完整历史，SWA 层只读末尾窗口。相同的 token 可以同时在两类池各占一页。下面用 P 主存和 D 主存区分数据所在地，HBM 专指芯片内存。

| 阶段 | KV 和数据流 | 什么时候可以省 | 对应代码 |
|---|---|---|---|
| ① 进入 P | Router 选择 P 和 D。P 依次查 HBM、P 主存。D 报告可回送的 PP 格式前缀，另行报告 D 的解码缓存命中。 | 本地已能恢复到相同或更深的位置就拒绝回送。不能只看 FULL 的最长长度。 | `stage_prefill_workers.py`，`StageRecallCore.votes` |
| ② D 主存 → P 主存 | 从上次备份补回 P 已丢失的前缀。所有 stage 对同一请求投票，P 为接收申请页，D 注册相应范围。SWA 和 draft 随自己的池读取。 | FULL 已完整就只补窗口。部分 FULL 已有连续、写完的主存副本时只读后缀。 | `stage_prefill_ops.py`，`StageRecallOps.start/commit` |
| ③ P 主存 ↔ P HBM | P 先为活跃前缀申请设备页，必要时回收冷页并写回。再把命中部分加载到设备，计算新段。八个 stage 各用自己的层。 | HBM 命中不用回载，干净的主存副本仍在时无须重写。候补加载必须先有目标页和队列所有权。 | `unified_radix_cache.py`，`init_load_back`、`_execute_and_commit_kv_backup`，`tpu_dma_hybrid_cache_controller.py` |
| ④ P → D 当前请求 | D 原有的 HBM 前缀保留，P 只交接 D 需要的内容。PP 各站按层送出，D 按 TP 布局落地，末尾窗口和 draft 也要就绪。D 再写入新生成 token 的 KV。 | D 直接命中部分可省。D 主存中的 PP 格式不能直接当成 D 的 TP 格式设备页。 | `raiden/pool_transfer.py`、`receiver.py`、`pipeline_final_chunks.py` |
| ⑤ P 主存 → D 主存 | P 在主存压力下选择可能被淘汰的前缀。D 专用的 PP 布局池存 FULL、可恢复位置的窗口和必要的 draft。完整回执到来后归还写出槽。 | 现有 D 实现已跳过自己保存的前缀和已有窗口页，整段已有也可直接回执。 | `decode_stage_branches.py` 的 `_admit/_start_reads`，`stage_layout_store.py` |

② 与 ⑤ 是同一份 **P 缓存**的两个方向。④ 是使 D 能继续生成的前台传输。③ 中八站之间的前向传递是激活和 draft 需要的中间状态。不要把这部分加进 KV 页数。D 生成的输出 KV 能留在自己的 radix 树，是否有额外的 D 侧备份须单独核验。详见[前缀来源测试](PP8_RELOAD_DEC30_ZH.md)和[按层容量](PP8_HBM_TIERS_DEC31_ZH.md)。

## 2. CC80 一小时的搬运账

[原始任务 j-ca4e4401-ff38-4940-9e1a](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-ca4e4401-ff38-4940-9e1a)，12 月 30 日 UTC 20:40:11–21:40:40，9,032 个完成请求，31,275.33 总 token/s/芯片，P90 325.61。下面事件按服务端日志计时，首条入批记录为 9,046 条，客户端完成数与入批事件的边界不同。1 页为 256 token。启动记录显示各站 FULL 一页 1 MiB，跨八站一组 8 MiB。以下 TiB 是逻辑 FULL 载荷换算，未计协议、重试、SWA 与草稿。

| 位置 | 记录或计算值 | 解释 |
|---|---:|---|
| P 入批 | 3.010 亿 HBM、9.963 亿主存命中 | 命中中 HBM 占 23.20%。这里按请求首次入批计数，能说明服务来源，无法当作 DMA 字节数。 |
| P 设备 → 主存 | 同步 993,695,488、异步 76,717,312 FULL token | 来自 PP0 60 行分钟统计。同步中 841,220,096 个来自大于 32,768 token 提前复制窗口的节点，另 152,475,392 个在窗口之外。 |
| P 主存 → D 主存 | 2,369 次提议，967,400 个 FULL 页位 | D 只新增 544,708 页，约 4.16 TiB。已有部分复用 407,098 页，另 13 个完整已有分支共 14,971 页，合计已省约 3.22 TiB。还有 1 次在途冲突。 |
| D 主存 → P 主存 | 697 次落地，536,390 页，约 4.09 TiB | 720 次直接过滤，43 次投票后发现已有，9 次判慢跳过。6 次超出等待时间仍然完成了读。每次落地时间 P50 / P90 / P99 为 348 / 658 / 1,164 ms。 |
| P → D 当前请求 | 两台 D 共 9,019 次请求落地、48,925 次分段，1,056,754 FULL 页，约 8.06 TiB | `_source_pages` 只计源 FULL，两个 decoder 的 rank 0 各取一次。两者的本地 H2D restore 计数均为零。 |
| P 主存失去最后一份本地副本 | 2,461 组 host_evict，路径缩短 166,880,256 token | 1,278,720 个在事件当时没有足长的已知 D 备份，其中 10,496 个在至少四次写出同时在途时发生。这里看不到主存与 HBM 并存副本的释放。 |

**为什么会反复写回。** 从 P 主存恢复一段后，树允许它同时驻留两层。主存有压力时，`_reclaim_full_host_duplicates` 会先找有设备副本且没有主存锁或未完成传输的节点。等设备也要淘汰它时，如果主存副本已被拿走，必须重新写一次，或丢失本地命中。上述同步写出量和唯一副本淘汰量相差很大，两者统计对象不同。要量出此循环占比，还要直接记录被回收的重复副本及其下一次使用。

**为什么不把所有副本锁住。** [已有长输入检查](PP8_STATIC_RESULTS.md#dec-29-duplicate-host-reclaim-setting-on-pp)中，全面跳过重复副本回收让重复轮总吞吐低 8.69%，准确字段为 618 → 616 / 720。它挤占了只有主存一份的其他会话。更有价值的方向是减少需要回载的请求、保住即将从 HBM 淘汰的少量干净副本，同时允许淘汰过程继续前进。

## 3. 回送时究竟有多少重叠

用 room 唯一关联 PP0 的 recall_eval、recall_offer 和 recall_landed。每次取 min(报价长度，P 设备命中 + 主存命中)。这个量是已看得见的可恢复重叠。旧日志没有单独的 FULL 最深命中，也看不出每一段主存是否已写完，不能据此推定 #113、#114 的触发次数。

| 本次 PP 任务 | 落地 | 有部分命中 | 落地 FULL token | 可用重叠 | 其中主存 | 重叠占比 |
|---|---:|---:|---:|---:|---:|---:|
| [CC64](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2afd9aea-57bf-4408-a61c) | 358 | 60 | 71,775,488 | 5,752,320 | 5,752,320 | 8.01% |
| [CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-ca4e4401-ff38-4940-9e1a) | 697 | 102 | 137,315,840 | 5,827,328 | 5,311,488 | 4.24% |
| [CC94](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-71ffa4d6-d9a8-418b-9be2) | 797 | 164 | 146,546,176 | 5,201,152 | 3,955,200 | 3.55% |

各行只描述本次运行，各有自己的时段与配方。CC80 含预热时为 702 次、103 次部分重叠和 5,964,544 token，不能混入上表。正式窗口的 5,827,328 token 等效约 178 GiB FULL。若 P 只在 HBM 有开头一段，不能把它冒充主存索引。若 FULL 足够但没有可用窗口，旧统计还可能低估单独保留 FULL 的价值。

## 4. 同时段的 PP 与 SP+EP

Exos 的 [PP8](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2afd9aea-57bf-4408-a61c) 与 [SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-02fc3c7a-69b0-45f3-9c5d) 使用同一 fefe1f2755、CC64、1P2D 和解码配置。客户端共同时间为 18:46:30.104–19:44:09.253，服务端秒级计数仅保留其中的完整秒。P 的计时器按分钟结束时刻归档，PP 57 行、SP+EP 58 行，最多有边界分钟误差。每台引擎只取 rank 0，避免把同一逻辑 token 重复乘八。

| 指标 | PP8 | SP+EP | PP 相对变化 |
|---|---:|---:|---:|
| 每芯片总 token/s | 26,228.74 | 28,311.63 | −7.36% |
| 每芯片输出 token/s | 172.95 | 181.24 | −4.58% |
| P90 交互速度 | 350.009 | 349.912 | +0.03% |
| 每台 D 平均处于生成期的请求 | 2.584 | 2.724 | −5.14% |
| 平均 TTFT，秒 | 17.132 | 17.634 | −2.85% |
| P 可放 FULL token | 4,036,096 | 6,179,584 | −34.69% |
| P 首次入批的 HBM 命中占已命中 token | 36.62% | 68.60% | −31.98 个百分点 |
| P 的 FULL 备份返回计数 | 714,013,696 | 354,123,008 | +101.63% |
| P 的 init_load_back 调用 | 3,654 | 2,282 | +60.12% |
| P 的 init_load_back 累计，秒 | 113.85 | 132.97 | −14.38% |
| P 的 ack_wait 累计，秒 | 70.56 | 129.08 | −45.34% |

去掉共同时间首尾各 300 秒，总吞吐差为 −8.02%，P90 为 349.19 对 351.09。**搬得更多也可能等待更少。** PP0 等待确认的秒数低于 SP+EP 的 TP0。计时器嵌套，回载会触发回收，回收又可能等待备份。不能把这些行相加，也不能用它们独立解释吞吐差。

两边各自完整的 Perfetto 采样中，P 的八条设备轨道平均活动占比 46.24% 对 68.15%，两台 D 分别为 92.09% / 91.01% 对 94.05% / 92.60%。活动包括计算与其他已跟踪操作。把余下的时间全部归给 KV 会夸大收益。结合[匹配换批时间](PP8_TURNOVER_DEC31_ZH.md)，下一步同时看设备活动空隙、P 每次加入的有效请求、D 上活跃生成请求数，以及数据是否在消费前完成。

## 5. 其他实现可以借鉴哪些部分

| 参考 | 真正可用的做法 | Muse 落点 |
|---|---|---|
| [vLLM NIXL pull](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py#L250-L273) | 根据接收方已有前缀裁剪读列表。全命中时仍完成对端通知。 | #113 和 #114 采用按需读并保留握手。PP 要额外处理全站一致、独立 SWA 和 draft。 |
| [vLLM CPU offload](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/cpu/manager.py#L520-L550) 和 [TorchTPU Raiden](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_store.py#L995-L1018) | 区分可用与尚在写入的页。锁定来源，目标块有归属再发起读取。 | 借用主存前缀前复核路径。#112 提前发起已有目的页的首个加载，保留消费前的完成栅栏。 |
| [Mooncake](https://madsys.cs.tsinghua.edu.cn/publication/mooncake-a-kvcache-centric-disaggregated-architecture-for-llm-serving/ToS2025-Qin.pdf) 与 [DistServe](https://www.usenix.org/system/files/osdi24-zhong-yinmin.pdf) | 让增量计算和交付并行，按互联带宽安排 P/D 放置。 | 已有分段传输。继续缩小每段之前要验证减少的尾部等待能抵消启动费用。 |
| [CacheSched](https://kyleshu.github.io/assets/pdf/atc26_CacheSched_paper.pdf) | 用正在计算的批次能覆盖的时长确定下一批可搬的数据量。 | 用实际已留出的时间、带宽和可用页控制回载。只在能恢复一致窗口的边界截断，不直接照搬 GPU 论文的重算策略。 |
| [SGLang HiCache](https://docs.sglang.io/docs/advanced_features/hicache_design) 和 [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/disaggregated-serving) | 分层记录前缀，路由同时看复用和负载。 | 一个 P 时改 P 路由空间很小。D 有两个候选，需同时考虑命中、排队与传输量。当前使用会话亲和。 |
| [InferenceX TPU PP 实例](PP8_INFERENCEX_DEC31_ZH.md) | 公开结果展示了不同并发、推测长度和 P/D 比例。 | 用于挑选待测配置。不同模型的 KV 体积与命中分布不同，不从跨模型点推算 Muse 收益。 |

## 6. 已实施与验证边界

* [#113 只补窗口](https://github.com/alisachen-google/sglang-torchtpu/pull/113#issuecomment-8247553079)。八站测试，FULL 四页全在时，省 32 次 stage 页读，保留 16 次窗口读和 2 次窗口 draft 读。对端需声明支持，并在提交前复核同一条路径。
* [#114 只读后缀](https://github.com/alisachen-google/sglang-torchtpu/pull/114#issuecomment-8247810498)。八站测试，四页 FULL 有三页已在主存，读数从 32 降到 8。八站长度不同时沿用完整回载。投票后发生淘汰或读失败时释放自有落地页，借来的页只解锁。
* [#112 已分配目标页后提前加载](https://github.com/alisachen-google/sglang-torchtpu/pull/112#issuecomment-8247534020)。传输量保持不变。多请求可能多一次提交，要看能否减少消费前等待。
* [#115 修正计量](https://github.com/alisachen-google/sglang-torchtpu/pull/115#issuecomment-8247950746)。原计时包装器对整数取长度后吞掉了异常，历史 `init_load_back` 次数和时间有效，token 栏缺失。增加两方向按池统计及含 sidecar 的逻辑载荷，排队时记录，完成时刻需查事件。

上述页数是 CPU 仿真传输验证。TPU 静态对照会分别检查触发、每个 stage 校验、输出长度、字段正确率和耗时。若路径没有执行，不据此归因。AgentX 只接受经过验证的改动。

## 7. CC70 复查，PP 的吞吐高了，交互还差一点

[PP8 加短查询分组](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2ff9311b-bd5b-4243-bc18) 和 [SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-24efe9e2-5157-457f-bde8) 在 Exos 同时运行。两边均 1P2D、12 颗芯片、70 个客户端、每台 D 最多生成 4 条、额外 16 个槽、24 MiB 搬运块、原始 BF16 草稿权重、继承 E4M3 KV、8 个位置、模拟接受长度 4.05。解码侧主存合计预算相同，PP 使用 6 GiB 本地和 60 GiB 的 stage 存储，SP+EP 使用 66 GiB 本地。PP 有流水传输及对应的窗口页映射。代码差异仅为 [#83](https://github.com/alisachen-google/sglang-torchtpu/pull/83#issuecomment-8248761271) 的 PP 短查询分组和测试。这是两套方案的对比。原版 PP 在启动期重新调度，不能据此估计 #83 单项的因果收益。

| 共同时间 07:04:48.578–08:03:14.567 UTC | PP8 | SP+EP |
|---|---:|---:|
| 完成请求 | 8,771 | 8,369 |
| 每芯片总 token/s | 31,594.40 | 31,008.97 |
| 每芯片输出 token/s | 218.62 | 210.61 |
| 解码 P90 | 339.16 | 346.57 |
| 平均 TTFT，秒 | 14.78 | 17.83 |
| 每台 D 平均处于生成期的请求 | 3.310 | 3.122 |
| P 设备命中 / 已命中 token | 31.60% | 63.41% |
| P 主存命中，百万 token | 869.43 | 453.52 |
| FULL 同步 / 异步备份，百万 token | 870.02 / 63.96 | 412.02 / 37.27 |
| 同步等待计时，秒 | 87.57 | 203.45 |

计数器限定在 07:04:49–08:03:13。每台引擎取 rank 0，双方各 58 个分钟汇总，边界分钟会有少量误差。两个客户端的完整小时分别为 31,339.45 / 338.96 和 30,399.04 / 346.73，零丢弃错误，已按整轮指标加入看板。共同窗口消除头尾各五分钟后，PP 的总吞吐仍高 2.71%，P90 低 2.20%。该结果不能与 CC64 相减推断一项改动的收益。

**搬运量的差距没有等比例变成等待时间。** PP 的 FULL 备份量约 2.08 倍，但同步等待总和更短。时间可能嵌套，不能相加当成端到端可节省秒数。PP 有 578 次 D → P 回送，共 442,837 组 FULL 页，约 3.38 TiB。其中 62 次可见重叠 3,406,336 token，约 104 GiB，占 3.00%。回送时长 P50 / P90 / P99 为 309 / 625 / 1,281 ms。SP+EP 使用另一条回送路径，不能以 PP 的事件名统计 SP+EP 的字节数。

**为什么 P90 还低。** PP 两台 D 平均承载的生成请求多约 6%。对双方 D 序号相同、批大小相同、相隔不超过 180 秒、输入长度总和及单行差距均不超过 32,768 的 648 对稳定片段，单步配对差值的中位数只有 +0.028 ms，主模型 +0.024、草稿 +0.004、切换 −0.006 ms。各列中位数不可相加。只看 349 对四行片段，单步配对差值为 +0.039 ms。匹配按输入长度近似，不保证实际 KV 相同，序号也不代表物理机器相同。PP 和 SP+EP 各排除 692 和 33 条路由有歧义的请求。另按批大小、每 131,072 个估算在用 token、预分配队列和在传请求数分层，重加权后 576 个匹配的解码器秒里，平均单步为 10.360 和 10.238 ms。不能把平均周期差直接折算成 P90 差。

PP 这一小时的严格对齐慢十分位中，目标模型、草稿和切换占 85.96%、7.41%、6.61%。对有覆盖的请求做静态回放，其他请求保持原时长。仅缩短目标阶段 5% 时全体 P90 从 338.96 到 350.26，仅缩短草稿 5% 到 339.85。这是敏感性分析。新的内核需要独立实测。

**下一轮怎样判断值不值得做。** [#117](https://github.com/alisachen-google/sglang-torchtpu/pull/117#issuecomment-8248698411) 只在同一节点、同一设备索引对象、相同长度的 FULL 写回成功提交后才计一次重复写。节点拆分可能漏计。真实树配模拟 DMA 的压力测试中回收 16 token、重写 8 token。PP 只应优先保护马上会重写的少量副本，不能因为 9.34 亿备份 token 就停止回收。先检查重写比例及延迟桶，再对照唯一前缀淘汰量、回送量、答案和吞吐。

## 复现

[聚合脚本](repro/pp-handoff/perreq/kvpaths31.py) 读取私有服务端事件和计数，输出无提示词、会话键和请求号的汇总。用 `--interval 18:46:31 19:44:08` 得到 CC64 同时段事件与分钟日志，省略参数则用每条任务的测量期。加 `--all-events` 只改变事件范围。客户端对齐用 [matched_runs30.py](repro/pp-handoff/perreq/matched_runs30.py)，每条请求只在完成时计一次产出，使用同一时段的正速率第 10 百分位表示 P90 交互速度。原始日志仅保留在受控环境。
