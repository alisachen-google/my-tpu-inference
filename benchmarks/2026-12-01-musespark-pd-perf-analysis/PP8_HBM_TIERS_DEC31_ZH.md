# Muse PP8 的前缀为何更多从主机回载

记录于 2026-12-31 UTC，配合 [InferenceX PP 曲线调查](PP8_INFERENCEX_DEC31_ZH.md) 阅读。

**物理 HBM 容量相同，作为 KV 池可用的容量不同。** 两边的 P 都使用 write-back 和 Raiden。两边都设置了提前复制与提前回收目标，但 PP8 运行时关闭了提前回收，West8 的 SP+EP 日志不足以确定这一项是否生效。[2027-01-01 运行时核对](PP8_CACHE_WRITES_JAN01_ZH.md)更正了最初的判断。West8 的 PP8 FULL 池比 SP+EP 小 34.7%。配对后，PP 常常要从主机补一段在 SP+EP 已经驻留的长前缀。另一组有完整启动日志的实验表明 PP0 的模型驻留、运行余量和流水发送缓冲共同挤占了 KV 预算。不能从两个部署直接分离容量、淘汰次序、批次打包各自贡献多少。

![启动内存和相同请求的分层命中](PP8_HBM_TIERS_DEC31.png)

## 1. 从客户端、调度器和同一批请求交叉核对

在 [PP8](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2e57e01e-02f5-4379-968e) 与 [SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-92c6ca9a-ebb2-4eaf-a545) 的同一 3,533.75 秒内，P 的 HBM 占全部调度 token 分别是 **32.57% 和 59.10%**，把主机命中也算进去是 **96.83% 和 96.90%**。PP 每秒多报告 84,856 个来自主机的 token。两边同时段每芯片纯输出差 6.62%，每条活跃流每秒平均都约 395 token。更详细的吞吐拆分见[同场对照](PP8_INFERENCEX_DEC31_ZH.md#muse-的同场对照)。

这里还有一个分母。只在缓存命中的 token 内比较，HBM 占比为 PP **33.64%**、SP+EP **60.99%**。把多请求批次剔除后分别为 35.06% 和 63.23%。两边的 P 分别有 6,659 和 5,624 个命中批次，所有批次的 HBM + host 都等于 cached。

* `schedule_policy.py::_account_prefill_cache_admission` 在准入时分层累计。`schedule_batch.py::materialized_host_hit_len` 取承诺长度与已加载长度的较小值，再按可用前缀裁剪。客户端的缓存读取量、实际 DMA 字节和 HBM 的物理读带宽不能互相替代。
* 在客户端时间区间内，用精确 cached 长度与秒级日志做双向唯一匹配，要求该批只有一条序列。再按对话、turn、来源、外层索引和 agent 深度配对。932 对中保留 cached 和输出长度相同、输入差不超过 8 token 的 916 对。这是可匹配子集，偏向单行、命中长度有区分度的请求。相同长度并不保证逐 token 相同。
* 两边各包含 1.971 亿个命中 token。PP 从 host 找回约 1.249 亿，SP+EP 约 0.655 亿，差约 5,944.5 万。195 对为 PP 全从 host 取、SP+EP 全在 HBM，反过来 10 对。前者平均 TTFT 是 11.21 对 6.18 秒，反过来是 4.40 对 17.72 秒。队列和路由也会影响 TTFT，不能把差值直接认作拷贝时间。
* 再用另一条带门槛的诊断日志验证。该日志只覆盖首次未缓存长度至少 4,096 的部分请求。与批次独立关联成功的 PP 509 条、SP+EP 360 条，按上述公式还原的 host token 数全部一致。相同条件配出 1,103 对，命中部分的 HBM 占比为 34.88% 和 59.95%。两份样本重叠，不相加。

| 已缓存前缀长度 | 配对数 | PP 命中部分在 HBM | SP+EP 命中部分在 HBM | PP 额外 host 命中量 |
|---|---:|---:|---:|---:|
| 小于 64K | 179 | 52.85% | 77.76% | 210 万 |
| 64K–128K | 241 | 59.57% | 83.13% | 552 万 |
| 128K–256K | 261 | 58.24% | 76.88% | 914 万 |
| 256K–512K | 132 | 30.15% | 67.32% | 1,750 万 |
| 512K 以上 | 103 | 15.91% | 52.35% | 2,519 万 |

K 为 1,024。最长两组贡献差量的 71.8%。这个结果支持优先验证长会话驻留。直接按长度保留最长前缀可能挤走更多会被复用的短前缀，应同时看复用距离、被保护页数、活跃分支和尾窗可恢复性。

## 2. 相同硬件，为什么可用 token 数不同

### West8 同场配置

| 比较项 | PP8 | SP+EP |
|---|---|---|
| P 模型切分 | 8 个 stage，层数 8/8/8/8/8/8/8/6 | TP8、EP8、SP |
| 静态内存比例 | 0.92 | 0.95 |
| FULL KV token 上限 | 4,036,096 | 6,179,584 |
| P 主机 FULL 容量 | 13,671,936 token | 13,671,936 token |
| P 本地 HiCache | 80 GiB/rank，30% 用于窗口 | 相同 |
| P 保存策略 | write_back，Raiden，SWA/FULL 1/16 | 相同 |
| 提前复制总额 / 提前留空目标（配置） | 32,768 / 262,144 token | 相同 |
| 提前复制 / 提前留空（实际） | 启用复制，8 个 rank 明确关闭提前留空 | 启用复制，缺少提前留空的运行时证据 |
| 保留链式窗口、已备份节点窗口、超过写出范围继续备份 | 开 | 开 |
| 对 D 的远端备份 | 分 stage 存储，D 每 rank 6 GiB 本机缓存 + 75 GiB stage store | D 每 rank 84 GiB，常规路径 |
| P 运行差异 | 有缓冲交接，异步深度 5，接收间隔 1 | 无 PP，接收间隔 8 |

两边都把主机层作为 HBM 释放后的后备。先备份并确认，再按可淘汰的叶节点释放，仍被锁或写入未完成的页不能直接回收。PP 额外的 `SGLANG_PD_OFFLOAD_PUSH_FREE_TOKENS=1600000` 控制 **P 主机层** 的冷端向 D 发出备份的提前量。它没有从 P 的 FULL HBM 池减去 160 万。PP 多了一条跨阶段的传输与回收路径，仍可能改变驻留时间和淘汰顺序。

### Exos 启动内存账

West8 的过滤日志保留了最终池容量，缺少逐阶段加载信息。用另一组同 PP 栈、同 P 切分和内存比例的完整日志还原预算。[PP CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-ca4e4401-ff38-4940-9e1a) 和 [SP+EP CC94](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e3c292b5-2404-4f03-894f) 的主机缓存配置和运行时间与 West8 不同。这里只检查内存构成，不能拿来做并发或吞吐 A/B。GiB 是日志对应的二进制单位，数值有舍入误差。

| 每 rank | PP0 | SP+EP rank 0 |
|---|---:|---:|
| 基准可见内存 | 94.74 | 94.74 |
| 权重与此时其他常驻分配 | 65.09 | 61.27 |
| 扣除后可用量 | 29.65 | 33.47 |
| 按静态比例给运行期留出的空间 | 7.58 | 4.74 |
| PP 激活交接预留 | 2.625 | 0 |
| 可用于 KV 的估计 | 19.45 | 28.73 |
| 实测 KV 分配 | 19.43 | 27.80 + 0.92 |
| 其中 FULL K + V | 7.67 + 7.67 | 11.79 + 11.79 |
| 实际 FULL token | 4,022,528 | 6,179,584 |

PP0 负责 embedding 和最前面的八层。PP1–6 加载后可用约 38.70 GiB，但有约 9.88 GiB 收发预留。PP7 加载目标后约 43.45 GiB，加载 draft 后约 34.09 GiB，记录释放了 7.70 GiB 无用 draft 子模块的引用，保留必要投影，末段交接预留 7.25 GiB。释放引用不等于即时收回同样大小的 HBM。PP0 的预计预算已经紧贴实际分配，证据支持 PP0 是这组最紧的站之一。要确认唯一限制站，应在取最小值之前记录所有 rank 的局部可用页数。

P 的 SWA token 也有额外预留。当前 PP8 禁用了重叠调度，配置的 8+5 个槽各留一个 8,192 的窗口块，额外 106,496 token。FULL×1/16 向下按 256 对齐，再加这部分得到 357,888，实际 SWA 分配再按层布局对齐为 356,352。这个预留公式和从 trace 判定最多 12 个先前在途步是不同的计数。

源代码核对基于 West8 `94cf4849a3`，Exos `fefe1f2755`。关键位置包括 `kv_cache_configurator.py::_profile_available_bytes` 和 `_apply_token_constraints`、`pool_configurator.py::_prefill_chunks_in_flight`、`pp_buffered.py::hbm_reserve_bytes`、`hicache_write_back_copy_ahead.py::free_ahead`、`stage_prefill_ops.py::_lead`。


## 3. GPU 和 vLLM‑TorchTPU 怎样做

核查范围是链接所指版本中的标准路径。自定义 allocator、未发布补丁和其他运行时可能不同。

| 实现 | 设备容量与分配 | 回载及就绪 | 能否推出按 PP stage 独立保留历史页 |
|---|---|---|---|
| vLLM V1 GPU | [v0.29.0](https://github.com/vllm-project/vllm/blob/v0.29.0/vllm/v1/core/kv_cache_utils.py#L2351-L2367)、[v0.34.0](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_planning.py#L1683-L1698) 都先找最小块数，再按该数重新规划；[后续代码](https://github.com/vllm-project/vllm/blob/c314ea5e6cf09bdc389a86412c08f918126a1fa3/vllm/v1/core/kv_cache_planning.py#L1306-L1387)先算各 stage 的实际每块字节和可用内存 | [调度器](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L1482-L1599)可以让请求独立等外部 KV | 主缓存仍用统一块数 |
| vLLM‑TorchTPU | [此版依赖 vLLM 0.34](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/pyproject.toml#L140)，[worker](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/worker/tpu_worker.py#L813-L839)扣除 profile 后的预留，[包括 PP 交接](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/runner/tpu_runner.py#L9308-L9339)，[初始化沿用 vLLM 分配的块数](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/worker/tpu_worker.py#L1280-L1288) | [Raiden 按各 rank 实际字节求和定主机容量](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_store.py#L294-L306)，另有异步回载与保存屏障 | 层分片字节和后备存储按 rank 组织，在这些源码中未发现额外的独立 stage HBM 前缀池 |
| SGLang GPU | [容量对 PP 全局取 MIN](https://github.com/sgl-project/sglang/blob/cd81b20cddcdb15094ed4f0d1041f82637a295eb/python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py#L4018-L4037) | [HiCache 逐层完成事件](https://github.com/sgl-project/sglang/blob/cd81b20cddcdb15094ed4f0d1041f82637a295eb/python/sglang/srt/managers/cache_controller.py#L1370-L1404)，[PP 约定控制顺序](https://github.com/sgl-project/sglang/blob/cd81b20cddcdb15094ed4f0d1041f82637a295eb/python/sglang/srt/mem_cache/unified_radix_cache.py#L565-L591)。[官方说明](https://www.sglang.io/blog/hicache)展示前层计算时继续装入后层 | 分层等事件能隐藏传输，与不同 stage 自由保留不同前缀是两种机制 |
| TensorRT‑LLM | [V1 按窗口对齐容量](https://github.com/NVIDIA/TensorRT-LLM/blob/0776a91e2283421276272a4c549a19e69e11610f/tensorrt_llm/_torch/pyexecutor/resource_manager.py#L114-L147)，[同步打开时取最小 token 数](https://github.com/NVIDIA/TensorRT-LLM/blob/0776a91e2283421276272a4c549a19e69e11610f/tensorrt_llm/_torch/pyexecutor/resource_manager.py#L1979-L1996) | [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/latest/kv-offload)也支持按 worker 分层存储、跨实例复用 | 这些路径没有证明单个 PP 实例中可以分段独立命中 |

### Raiden 一次回载的顺序

以下对应 vLLM 的异步 offload connector 和 TorchTPU 的 Raiden 路径。P→D 新 KV 的交接、P 主机→P HBM 回载，以及 D 主机→P 补回旧前缀，分别有自己的生命周期。

1. **先探测。** [调度器查询外部可补的前缀](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L1168-L1237)。查到键只说明可能命中。目标块还没分配，主机上的条目也有可能在此间被淘汰。
2. **保证放得下。** [分配时扣除其他在途请求等预留](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L1482-L1513)。分配目标 HBM 块，并推迟把仍在写入的块公开成可复用命中。一个先拿地址、后等数据的请求会暂时占用容量。
3. **锁源与映射。** [分配后更新 connector](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py#L1504-L1638)，[Raiden 固定仍在本机主机池的源块](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_store.py#L995-L1018)。来自同伴或存储的部分沿用各自的读取信息。目标都是当前实例自己的 HBM。
4. **异步装入。** [为每个键提交对应的目标块 ID](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_connector.py#L299-L316)，[按来源区分 DMA 任务](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_store.py#L1365-L1417)。若锁源失败，返回受影响的目标块而不伪造命中。[请求进入等待外部 KV 的状态](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L1578-L1601)，其余就绪工作仍可被选择。
5. **完成与失败分开处理。** [Raiden 的完成回报](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_connector.py#L27-L45)使调度器知道何时可以继续。失败时要失效或重算受影响部分，取消也不能提前复用写入中的页。反方向的保存要先等所有 rank 的写入完成，避免把未完成的计算结果存入后备。

一个相近的设计是[允许混合模型的 FULL 和 Mamba 命中深度不同](https://github.com/vllm-project/vllm-torchtpu/blob/80c9adce101761a2fc83bd5ae4d57c4bc824d119/src/vllm_torchtpu/offload/raiden_connector.py#L448-L465)。只有 connector 能补齐缺少的状态才使用更深的 FULL 命中，否则退到共同有效边界。这里的 Stage‑3 指功能阶段，不代表第 3 个 PP rank。它对设计 FULL/SWA 恢复有启发，不能直接启用来实现任意 stage 的独立驻留。

### 我们有哪一部分

* `schedule_policy.py` 在准入时持有匹配节点的 host 锁，`prepare_load_back` 结合已有预算检查 FULL、窗口状态、新输入和页边界。`UnifiedRadixCache.load_back` 负责获取资源，`_load_back_transfers` 为成功提交的路径持有设备和主机引用。申请失败时释放临时锁，实际走哪种降级路径取决于原因。
* `TpuDMAHybridCacheController.load` 接受已分配的目标位置，或按需分配；`ready_to_load_host_cache` 在组批后、`prepare_for_extend` 之前触发 `start_loading`。FULL、窗口和 draft 等池共享本 stage 的完成条件。设备转移是异步的，但对应 forward 在批级事件完成前不能读取。
* **差异在等谁。** 这个路径将请求先纳入当前 microbatch，再发起复制。一个大回载可能让同批已就绪请求一起等。它没有 vLLM 上述路径中的独立请求等待状态，也没有所有 rank 预先向第一站报告页数的逐请求握手。全局容量取小与每次分配的事务是两个问题。
* West8 CC66 的 PP0 约 5,203 次 `init_load_back` 占调度线程观察时长 4.6%，`evict_for_alloc` 占 4.7%，`ack_wait` 占 2.6%。这些范围嵌套，不能相加，更不能当成纯 DMA 等待时间。

## 4. 前七站先走，第八站补什么

若已有 100,000 token 的历史，新输入 100 个 token，前七站命中后跨过最后一道边界的通常只有新输入的激活。最后一站的全局注意力仍要用自己各层的历史 K/V。前面各层的 K/V 不能互换。

| 末段状态 | 精确恢复方式 | 影响 |
|---|---|---|
| 主机有全量备份、目标槽已保证 | 提前拷入末段需要的页，并在读之前等该段完成事件 | 这一次请求暴露的额外等待近似为 max(0，完成时间 − 该段本可开算时间)。还要测带宽竞争 |
| 只留了各层输入 | 恢复每层的输入后重做对应投影，恢复位置和窗口状态 | 激活可能更大，读算都要计费 |
| 只留了末段入口激活 | 在末段逐层重放缺失的历史区间；还要有更早的有效状态 | 无需重跑更早的 stage，但末段会额外承担整段计算 |
| 既无备份也无所需激活 | 回退到共同可恢复的位置，从那里重新产生缺少的输入 | 若只有前 80,000 可恢复，约 20,000 个历史 token 需要重放。不能只用新增的 100 个 token |
| HBM 无处写入 | 先分块、腾出空间或延迟准入 | 重算不能消除存储需求。队列积压会使前面阶段停止推进 |

[HCache](https://arxiv.org/abs/2410.05004)研究从中间激活恢复 KV。[KVPR](https://aclanthology.org/2025.findings-acl.997/)研究在拷贝与局部重算之间分配工作。[LayerKV](https://arxiv.org/abs/2410.00428)按层管理 KV，把传输与计算重叠。[CacheFlow](https://arxiv.org/abs/2604.25080)进一步按 token、层和设备安排恢复。这些都是相关思路，不能据此宣称某个公开 TPU 分数已采用该技术。[LMCache](https://docs.lmcache.ai/kv_cache_optimizations/layerwise.html)有逐层加载示例，页面注明是已弃用的进程内模式；[当前 MP 延迟写出策略](https://docs.lmcache.ai/mp/lazy_offload.html)按接近淘汰的位置选择待存块，解决的是另一方向的流量。

**Muse 的具体字节数。** 以这份配方末段为例，FP32 主激活为 8,192 × 4 = 32 KiB/token。末段两层 FULL 的实测 K、V 各约 7.67 GiB，合计每 token 约 4 KiB。存 10 万个 token 的这一份入口状态约需 3.05 GiB；两层 FULL 约 0.38 GiB。仅此相比已是 8 倍。没有计入窗口、draft、页对齐、前级辅助激活，也没有将入口激活误当作每层投影输入。如果要恢复所有层的输入，存储会更多。当前优先保留原精度 KV。


## 5. 可验证的优化顺序

1. **增加 P 主池的可用页。** 已提交仅改变 P 端 SWA/FULL 的 [1/16](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f7decc79-843d-4ca2-b2e6) 和 [1/32](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f3c34eba-f703-48e9-9d0c)。CC80、D 配比固定，两个控制面的参数差异已核对。逻辑 FULL 使用率最高到 100%，SWA 到 42%，缩减 SWA 仍有失去可恢复窗口的风险，必须检查新增重算。
2. **只传已经生成的辅助状态。** 实测 capture 层 1、16、30、44、59，在七条边上传递时已生成的槽位分别为 1、1、2、3、3、4、4。当前每条边都为 5 个槽留空间。满桶时 FP32 主激活 0.25 GiB，每个 BF16 辅助槽 0.125 GiB。若只发已生成的部分，七条边每次满桶的逻辑 payload 从 6.125 降至 4.0 GiB，PP0 三份发送缓冲预留有机会少 1.5 GiB。按 PP0 当前 FULL/SWA 配比，局部容量理论上可多约 33 万 token。必须同步修改收发形状、编译、预热和预留，确认下一个最紧阶段和真实可用量。数值是估算。
3. **有需求才提前回载。** 先保护当前批次、已在途的页和最小前进空间。已决定的工作分配到目标位置并持有源页后，在同批后续准备期间发起传输。大请求单独等 KV 需要额外保证 PP 各 rank 对批次顺序达成一致。重叠请求可能引用同一前缀，未完成的路径不能被另一个读取者、P→D 发送或回收线程提前使用。异常、取消和 reset 都必须等写入退出，且只释放一次。[旧 #27 的实测](PP8_STATIC_RESULTS.md#2026-12-29-bounded-load-ahead-with-worker-verification)中每 stage 的 23 次尝试有 9 次额外保护到期，排除截断轮仍损失 2.38% 总吞吐与 1.74% P90。不能把盲目提前搬运当作收益。
4. **独立 stage 后备池需要单独评估。** 保持公共 HBM 主池容量，在余量已证实的 stage 用独立页映射保留将要换出的副本。按前缀、位置、层范围、版本、FULL/SWA 完整性确认副本，重新进入主池时按缺失片段发起主机读取或本地复制。就绪事件保证读写顺序，超预算时走原路径。命中后还要考虑本地复制、额外目录和一致性开销。若临界路径是 PP0，而它可用于额外缓存的余量又最小，其他七站少传数据也未必改善端到端延迟。先用每站缺页和带宽轨迹证实收益上界。

对每个候选，先检查分配、页内容、异常和实际输出，再跑同集群同时间配方的整小时对照。[实验日志](MAIN_PORT.md)记录新结果。模拟接受率仅用于吞吐曲线，不能用来验收输出精度。

[计数脚本](repro/pp-handoff/perreq/overlap118.py) · [配对脚本](repro/pp-handoff/perreq/tier119.py) · [图表数据](PP8_HBM_TIERS_DEC31.json) · [绘图脚本](repro/pp-handoff/perreq/hbmbars120.py)
