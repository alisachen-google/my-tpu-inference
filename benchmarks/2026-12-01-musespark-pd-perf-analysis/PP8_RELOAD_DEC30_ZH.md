# D 的 KV 放在哪里，哪些值得留在 HBM

2026-12-30 UTC。主样本是 [Exos CC70，PP8 1P2D](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9)，fefe1f2755，D TP8，cap 4，额外 16 个槽，单次 FULL 拷贝上限 24 MiB/TP rank。12 颗有效芯片，一小时 AgentX，9,262 个请求，P90 336.49 token/s/用户，每芯片 32,019.76 token/s。这里的吞吐含输入和输出，模拟接受长度 4.05，只用于开发。真实生成的静态结果另列。代码链接指向公开分支中相应逻辑，集成版行号有差别。

**主要机会在于保住 D 已经接收过的 prompt FULL 页。** D 的本地树既能接收 P 的 prompt KV，也能收录 D 生成时已经提交的 KV。D 主机内存另有一个专门替 P 保管数据的池。两种用途需要分开计数。

## 一轮请求经过的三条路径

| 路径 | 数据与时机 | CC70 的观测 |
|---|---|---|
| D 本机 HBM → D 本地 HiCache → D 本机 HBM | D 上的 TP 格式前缀。当前 PP 组合在结束时登记可复用前缀，在设备页被淘汰时直接释放。 | 每台 D 预留 1,465,088 个本机 FULL 主机槽，每个 rank 约 6 GB。两台 D 的本地 restore 计数均为 0。 |
| P 的 HiCache → D 的主机内存 → P | P 为将被回收的冷前缀寻找备份。D 按 PP 阶段存共享 FULL 路径及可恢复位置的 SWA 尾窗，末级附带有数据的 draft 窗口。P 需要时由 D 报出可用长度，P 读取缺失页、完成各阶段校验和安装，再由 P 端缓存满足请求。 | 每台 D 主机池 47,520 页，即 12,165,120 个 FULL token。两台合计新写 461,532 页，约 1.182 亿 token。P 完成 612 次拉取，增加可用前缀约 1.162 亿 token，612 次在入队时都看到了拉回的前缀。 |
| P 的设备 KV → D 的设备 KV | D 先在自己的树中查找，锁住可复用的 FULL 部分，分配剩余页。P 登记源页。D 通过 Raiden 拉取，按 PP 层到 TP 头的对应关系搬入 HBM。末段包括新分配的滑窗和 draft 窗口。完成后才可消费。 | 两台 D 分钟计数覆盖 9,159 个请求、42,774 次原生传输，905,776 个 FULL 页，包含 2,082 个多段请求。最大一段 24 页。 |

分配本地主机池与使用本地主机池是两个状态。这里初始化了 HiCache，但 [PP 组合的驱逐钩子](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/dram_offload_hooks.py#L755-L767) 直接调用 [drop_device_leaf](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/radix_host_ops.py#L569-L580)。设备副本一旦被淘汰，就没有本地写回。D 不会删除 P 的独立副本。D 替 P 保存的 [stage-layout 备份](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py#L1-L33) 按层分片，D 自己的注意力按头分片。即使同一请求在两处都曾出现，直接交换页号也不能用。

P 接收的备份量、P 在 admission 多命中的量和 D 接收的传输量各有不同分母。P 的 30 秒快照记录拉取 1.213 亿 token，事件记录增加 1.162 亿，两者口径不同。备份还会跨越观察窗口、被多个请求重复访问，不能用拉回量除以新写量当命中率。P 的池分层计数中，31.27% 来自 HBM，65.06% 来自主机缓存，3.67% 是新计算。主机缓存含 P 自己已有的页。

## 为什么要优先保留 prompt

结束时，代码把 [输入与输出 ID 合并](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/managers/schedule_batch.py#L1140-L1161)，用 [已提交长度与停止位置](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/managers/schedule_batch.py#L989-L1002) 限制范围，[释放前登记](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/mem_cache/common.py#L473-L487)，再由 [统一前缀树](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/mem_cache/unified_radix_cache.py#L1762-L1810) 按组件和页边界裁剪。实测 strip_thinking_cache 为 false。尚未提交的 draft 猜测、停止位置之后的 token 和不足一页的尾部不能按完整命中计算。

同一关联键上连续、互不重叠、回到同一 D 的请求共 7,686 条。7,030 条记录非零命中。仅 4 条的命中长度超过上一轮 prompt 长度，每条只多 1 个 token。这里比较的是长度边界，没有逐 token 证明 KV 来源。客户端重新序列化、多轮分叉、256 token 页对齐与 [SWA 尾部重新分配](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/disaggregation/decode.py#L1292-L1316) 都会影响可用长度。保留生成过程仍在使用的页是硬要求。对已经结束的请求，单独保护输出尾部的收益证据很弱。

## 哪些请求触发了大传输

[分析脚本](repro/pp-handoff/perreq/reload53.py) 先按关联键和顺序配对客户端与路由，再按 room 关联 D 的 TP0 记录。拒绝请求数不等、时间重叠或开始时间冲突的关联。主样本 9,262 个请求全部对齐，7,305 条非零命中的持有长度与接收页数全部符合 prompt 边界。服务端只在 prefix_len 大于零时写 [持有日志](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/raiden/pool_transfer.py#L2128-L2136)。缺少这条日志时按零命中估算，存在漏日志风险。重建量与独立 [landing 计数](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/raiden/landing_log.py#L1-L27) 在不同时间边界上相差约 0.3%。

| 上一轮相对于当前 D | 请求 | 非零持有 | 估算接收的 FULL 页折合百万 token |
|---|---:|---:|---:|
| 回到同一台，看到非零前缀 | 7,030 | 7,030 | 28.58 |
| 回到同一台，未看到非零前缀 | 656 | 0 | 129.85 |
| 切换到另一台 | 234 | 67 | 36.31 |
| 观察期内没有可配对上一轮 | 1,342 | 208 | 36.54 |
| 合计 | 9,262 | 7,305 | 231.29 |

仅 820 个请求需要至少 65,536 个未命中 token，却对应约 1.862 亿 token 的对齐接收量，占 80.5%。其中 537 个来自同一台 D 的连续请求。阈值仅用于分析。两轮间隔 2–5 分钟时，回到同一台 D 的 315 个请求中有 296 个没见非零前缀。相隔 5–15 秒时，1,161 条中只有 1 条没见非零前缀。空档较长时保留成本更高。没命中的所有 token 都能通过扩容避免，这个假设没有依据。

在 [CC84，cap 5](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) 上另做复核。可对齐 9,881/9,896 条，其中同一台 D 上未见非零命中的 1,084 条占估算接收量 1.909/2.949 亿 token。两个负载上的集中现象相似，只作独立复核。

## 为什么不能长期锁住所有前缀

每台 D 的 FULL 池有 6,614,784 个 token，SWA 池有 411,648 个 token。FULL 有 16 层，每页 256 token，实测 FP8 缓冲区每 rank 每页合计 1 MiB，8 个 rank 共 8 MiB。每台 D 的 12,165,120 token 远端备份池即使换成正确布局，仍超过整台 D 的 FULL 容量。相同前缀可能重叠。这个容量对比只说明整池常驻不可行。

[池统计](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/python/sglang/srt/managers/scheduler_components/pool_stats_observer.py#L367-L393) 从总量扣除空闲和可驱逐后才算已用。剩余部分包含可复用的缓存。预分配已经占用相应页，不能再加一次。去掉首尾各 300 秒后，按两台 D 的 batch 日志行统计，非均匀时间采样。

| 样本 | 行数 | FULL 不可回收 P50 / P99 / 最大 | 窗口不可回收 P50 / P99 / 最大 | 已预分配占比 P50 / P99 |
|---|---:|---:|---:|---:|
| CC70 | 13,923 | 32% / 72% / 86% | 11% / 13% / 13% | 11% / 65% |
| CC84 | 12,102 | 40% / 88% / 97% | 13% / 14% / 14% | 15% / 76% |

高传输分钟与低传输分钟各 59 个，完整设备时间窗内平均 9,857 vs 5,257 页，draft 超过 4 ms 的步占 2.160% vs 1.246%。这是同时发生，尚未分离上下文、批大小和拷贝的影响。严格匹配慢请求里，主模型耗时 85.61%，draft 8.09%，程序间隔 6.27%。缩短所有主模型步 5% 的固定请求组合回放，将 P90 从 336.49 推到约 349，不能把这项回放当作 KV 的预期收益。

## 实验决策

1. 按实际到达顺序估算扩大 FULL 的边际收益。保留正在生成、已锁定、传输中和预分配的页。优先尝试利用滑窗预算。[#35](https://github.com/alisachen-google/sglang-torchtpu/pull/35#issuecomment-8176673862) 已经验证 D 窗口比例从 1/16 改为 1/32 时 FULL 扩至 7,267,072，窗口缩至 225,280。之前静态样本压力低，剔除截断轮后 P90 +4.79%，吞吐 −5.87%。需要在真实压力下重新测。
2. 只在不造成新抢占的条件下对已结束的前缀改变淘汰顺序。观察同一 D 的重发页、总传输页、长步比例、空行、P90 与每芯片吞吐。回收时不能把活动行和可驱逐缓存混为一谈。
3. 先保留 24 MiB 拷贝上限。[#21](https://github.com/alisachen-google/sglang-torchtpu/pull/21#issuecomment-8226950260) 继续减到 16 MiB 的同时段 P90 从约 340 提到 348，但每芯片吞吐从 32,699 降到 29,930。优先减少总量，再看剩余突发是否需要限流。
4. 维持 [#43](https://github.com/alisachen-google/sglang-torchtpu/pull/43#issuecomment-8185474905) 本地写回和 [#61](https://github.com/alisachen-google/sglang-torchtpu/pull/61#issuecomment-8203853097) 本机重排暂停。前者能回载但 P90 回退，后者出现窗口校验风险。不能用未验证的 KV 换曲线上升。

## 按实测到达顺序做容量回放

[回放脚本](repro/pp-handoff/perreq/retention53.py) 按原始路由将请求分给两台 D。用 D 报送可用前缀的时间估算分配时刻，夹在客户端发出请求与首 token 之间。按原始 trace 的 64-token 块估计共同前缀，再映射到 256-token 的页。模型从入场就为最终输出预留空间，请求结束前保留锁，结束后按页 LRU 回收，并为滑窗留尾部。原始块索引覆盖 CC70 已关联请求的 9,259/9,262，CC84 覆盖 9,877/9,881。其余按新页处理。

| 独立样本 | 逐请求重建的 FULL 接收页 | 661 万容量模型 | 727 万容量模型 | 模型内相对变化 | 766 万容量模型 |
|---|---:|---:|---:|---:|---:|
| CC70 | 903,464 | 878,112 | 813,400 | −7.37% | 777,864 |
| CC84 | 1,151,841 | 1,075,816 | 952,945 | −11.42% | 909,459 |

727 万容量取自 [#35 的分配实测](https://github.com/alisachen-google/sglang-torchtpu/pull/35#issuecomment-8176673862)，766 万取自 [#60 释放冗余权重的实测](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8203852922)。后者过去未通过静态晋级条件，仅作容量情景。模型基线低估实际接收页约 2.8% 和 6.6%。在 727 万情景，CC70 有 146 个请求、CC84 有 421 个请求估算少收页。在请求结束后直接去掉完整输出页时，原始容量下的模型接收量分别额外减少约 1.45% 和 1.89%。这个量级比增加 FULL 容量小。保留输出时，分配时间取整秒开头、中间或末尾得到相同的汇总降幅。

**这些是模型的页数，不能按比例推导吞吐或交互速度。** 真实系统按树节点回收，页分配逐步进行。模型没有计算窗口缩小后的资源冲突、实际传输重叠、队列变化和输出变化。配对实测将保留相同的激活上限、附加槽、客户端和传输块大小，仅改变 D 的窗口比例。

### CC80 对照配置的另一小时

[独立的 CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-1455a36f-9077-4a59-8318) 完成 9,118 次请求，P90 327.24，每芯片 31,273 token/s。可以关联 9,111 次，6,777 条非零前缀均满足长度校验。957 次同一台 D 的回访未见非零命中，估算接收 1.707 亿，占 2.688 亿接收 token 的 63.5%。换 D 的 186 次接收约 2,600 万。分钟统计 1,049,005 页，对齐重建 1,050,069 页。

在 13,419 行稳态采样中，FULL 不可回收占比 P50 / P99 / 最大为 36% / 85% / 97%，窗口为 12% / 13% / 13%。按同一容量模型，FULL 从 661 万扩大到 727 万时，估算入站 991,791 → 869,960 页，降 12.28%。当前模型低估基线约 5.5%。高流量与低流量分钟各 59 个，平均每台 D 收到 11,843 与 5,674 页，draft 超过 4 ms 的比例为 3.062% 与 1.294%。如果这个变化全部来自传输，仍需另外验证能改善多少端到端吞吐。固定请求组合回放中，draft 时间全部压到至多 1 ms，P90 增加约 6.19。目标模型每步耗时缩短 5%，P90 增加约 11.84。两者不能直接相加。

## 只增加 D 上的会话黏性会怎样

在[路由回放](repro/pp-handoff/perreq/route58.py)中，只考虑因为两台 D 负载差距过大而迁移的会话。假设路由器在比较负载时，能扣除本轮可复用的那部分历史负载。上限取两轮 prompt 长度较小值的 50%，每 180 秒减半。这里的权重和半衰期来自原路由的工作集估算，不代表实测命中。仍沿用原有的最低负载、负载比和绝对差值门槛。若这轮因此留在原 D，后续黏性回访也跟随，直到下一次独立选择。保留现有等待保护。扣除为零时检查每个请求的归属和所有汇总量不变。

| 独立样本 | D 激活上限 | 负载迁移中尝试留下 | 归属变化的请求 | 估算入站 FULL 页变化 | 超限请求秒 | 模型锁页超容量次数 |
|---|---:|---:|---:|---:|---:|---:|
| CC64 | 3 | 41 / 237 | 458 | −9.67% | 966 | 0 |
| CC70 | 4 | 43 / 234 | 514 | −6.70% | 1,176 | 2 |
| CC80 | 4 | 36 / 186 | 527 | −2.45% | 1,230 | 0 |
| CC84 | 5 | 35 / 197 | 616 | +0.91% | 1,459 | 5 |

每台 D 上从首 token 到客户端收完的区间，按同时存在的请求数超过激活上限的部分对时间积分，两台相加。原分配的这个量在四个样本中均约为零。客户端时间与设备实际执行时间有偏差。固定原始时间、原始报载与分配顺序后，改动的分配已经无法同时满足原有时序与资源限制。这一列表示额外的并发压力，不能当成排队时延。CC84 的模拟接收量从两台各 54.5 万、53.1 万页变成 70.3 万、38.3 万页。单纯增强黏性会挤占热点 D 的 HBM，很可能抵消少迁移带来的收益。暂不按此方案改线上路由。
