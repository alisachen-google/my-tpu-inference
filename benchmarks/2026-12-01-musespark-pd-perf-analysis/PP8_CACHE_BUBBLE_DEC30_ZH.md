# PP8 P/D 在 P90 300–400 的缓存命中与等待

12 月 30 日 07:40 UTC 截面，共 10 个一小时且客户端零错误的 PP 点。**334 的总缓存命中已经较高，362 有明显的供给不足，389 的空位多数伴随就绪请求。** 不能把 PP 空闲、D 空位和正在生成时的程序间隔相加。每个口径都有不同的分母。

[同速成本和曲线](PP8_VR200_DEC30_ZH.md) · [10 个 TPU 点的完整数字](PP8_CACHE_BUBBLE_DEC30.csv) · [VR200 原始计数汇总](VR200_CACHE_DEC30.csv) · [分析程序](repro/pp-handoff/perreq/cache_bubble30.py)

## 缓存命中

下表的 P 是处理输入的 prefill。客户端总命中以所有 profiling 请求的 usage_prompt_cache_read_tokens 之和除以 prompt tokens 之和。TPU 的 HBM、主机和新算比例来自 PP0 每批计数，各自除以三项之和。来自 D 的备份在 P 回载后可以出现在主机命中中，不能重复加。服务端分块、边界和计数方式会使两种总命中略有差异。理论上限仅供估算同一批次的潜力。

| P90 | 客户端总命中 | 理论上限 | P 直接 HBM | P 主机 | P 新算 | 客户端每请求新 token | D 已持有 FULL 前缀 | D 主机备份报价成功 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [334.10](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e4580164-fa3c-4703-a0d6) | 97.05% | 97.47% | 30.99% | 66.01% | 2.99% | 4,596 | 85.15% | 38.42% |
| [349.18](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7193c9e7-d65d-472f-9d53) | 96.64% | 97.50% | 37.30% | 59.31% | 3.39% | 5,565 | 84.95% | 37.76% |
| [361.59](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-0111413c-03e3-4bd5-bb6a) | 95.07% | 97.00% | 25.30% | 69.50% | 5.21% | 6,784 | 83.32% | 28.33% |
| [388.95](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-70a68afd-1219-49f5-886a) | 96.45% | 97.49% | 34.05% | 62.34% | 3.61% | 5,950 | 85.01% | 36.05% |

**D 指负责逐步生成的 decode。** Raiden 在接收前上报本机已有的 prefix_len，跳过这些 FULL 页。逐请求汇总只数每个 D 的 TP0，每个 room 最多一次，除以客户端 prompt tokens。统计按同一 UTC 秒窗切分，边界有少量错位。West8 的简化日志省略了逐请求行，改从未过滤的完整服务日志读取。334 点从 8,942 个请求中取得 7,138 个非零前缀，直接测量 85.15%。再用 1 − 256 × 已传 FULL 页数 ÷ 落地请求数 ÷ 平均输入长度估算，8,883 个分钟计数覆盖的请求对应 85.21%。Exos 的 362 和 389 以相同估计式得 83.29% 和 84.57%。分钟法受跨窗请求、页取整和请求混合影响。它仅近似省去的 FULL KV，未计 SWA。389 虽然复用率约 85%，每次平均仍需传约 25,826 个 token 的 FULL 页，超过约 5,950 个新 token 的四倍。

D 另有一份给 P 回载的主机备份。“报价成功”是 matched ÷ (matched + not stored + no window)，按次数统计。它不代表设备前缀命中，也不保证最终被 P 采用。例如 334 有 3,434 次匹配、4,682 次未存、821 次缺滑窗。P 侧实际发起 405 次拉取，拉回约 9,130 万 token，入批用到约 7,770 万。备份容量或匹配率改善多少能转成端到端收益，须看入批和发出首 token 的时间。

十个 TPU 点的 D FULL 前缀已在本地持有的比例为 83.32% 至 96.10%。最高为 P90 397.00，每台 D 最多两条请求，三台 D 的总吞吐仅 20,968 token/s/有效芯片。高前缀命中确实减少了传输，仍需结合在跑行数和每步代价判断是否划算。缓存率不能直接用于优化方案排序。

## VR200 能核实到哪一步

[InferenceX Muse Spark Open](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open) 的 12 月 19 日曲线在区间内无直测点。使用 [官方 workflow](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/50357316944/attempts/2) 的 [CC520](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/50357316944/artifacts/17263302777) 和 [CC275](https://github.com/SemiAnalysisAI/InferenceX/actions/runs/50357316944/artifacts/17272597055) 原始压缩包。检查 SHA-256、排除预热、分离 P 和 D 端点后，两个点的服务端 prompt 总数和缓存总数均与客户端逐 token 相等。VR 的 GPU、本地主机、远端主机按 trtllm_prompt_cache_hit_tokens 的 cache_tier 字段统计。三个独立分项比总命中多 0.012 和 0.009 个百分点，表中保留原值。不能把 API 的 external 项再次加到 GPU 和 CPU 上。

| VR200 P90 | P / D 卡数 | 请求 | P 总命中 | GPU | host | host_remote | 新 token/请求 | D 本地 prompt 命中 | D 收到的 KV 平均大小 / 时间 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 271.00 | 8 / 16 | 81,878 | 96.03% | 42.11% | 45.22% | 8.71% | 5,741 | 0% | 4.98 GB / 68.37 ms |
| 467.29 | 4 / 16 | 46,259 | 96.44% | 43.31% | 43.95% | 9.19% | 5,345 | 0% | 5.15 GB / 162.73 ms |

VR 的 D 端 trtllm_prompt_cached_tokens 和逐步复用率均为零，D 仍从 P 收 KV。TPU 的跳传和 VR 的本地缓存计数语义不同，不能直接把差值算成速度优势。VR 有服务端请求计时，缺可按同一方式对齐的设备 Perfetto，无法给出对应的 VR 设备空泡比例。分层命中也受缓存容量、并发、P/D 比例和输入分布影响。

## 性能差在哪里

下表“每 D 实例生成中请求数”用客户端 decode_duration 总和除以测量时长和 D 实例数。TPU 每个实例 4 颗，GPU 每个实例 8 张。输出吞吐仅除以 D 芯片数。最后两列使用输入加输出、按全部有效芯片计算的成本。TPU 每小时 1.03 美元，VR200 每小时 3.61 美元，只对总吞吐的每美元参照做线性插值。模型内计时和缓存率未作插值。

| P90 | 平均 / P90 TTFT 秒 | 每 D 实例生成中请求数 | 输出 token/s/D 芯片 | 总 token/s/有效芯片 | 同速每美元差距 | 吞吐还需增加 |
|---:|---:|---:|---:|---:|---:|---:|
| VR 271.00 | 3.09 / 5.61 | 40.12 | 1,480.33 | 137,176 | 实测参照 | — |
| PP 334.10 | 15.41 / 38.26 | 3.31 | 323.98 | 32,248 | −8.95% | +9.82% |
| PP 361.59 | 13.08 / 32.42 | 2.55 | 278.51 | 27,221 | −19.45% | +24.15% |
| PP 388.95 | 19.22 / 48.58 | 2.20 | 241.63 | 24,379 | −24.24% | +32.00% |
| VR 467.29 | 2.82 / 4.76 | 12.83 | 819.52 | 96,586 | 实测参照 | — |

334 是 12 颗参与、16 颗申请，计入全部申请成本后差距扩大到约 31.7%。VR 的每实例平均生成并发更高，且两个锚点平均接受长度为 4.04 和 4.03。TPU 三个主点用 BF16、宽度 8 和模拟接受长度 4.05，D 日志均约 4.05。不能据此证明真实输出精度或把差异归给单个 kernel。TTFT 可让步，前提是没有因此饿住 D 或积累更大的 KV 压力。

## 哪些等待值得压缩

**第一种是 P 有待办却没有执行 forward 的时间。** 将每条 Perfetto 轨道上的 forward 重叠区间取并集，再对八级取均值。深队列指 PP0 日志在该秒的平均排队数至少 5，缺样最多沿用前 2 秒。队列中还可能有等 KV 的请求。最后列从 PJRT 顺序对齐的批次计算，取每级启动时刻晚于前一级完成和本级上次完成两者中较晚时刻的正值，按级求和。

| P90 | P 全程 forward | 深队列秒 | 深队列时 forward | 深队列未覆盖秒 / 整窗 | 每批过八级 | 后七级输入与设备就绪后仍等 |
|---:|---:|---:|---:|---:|---:|---:|
| 334.10 | 44.76% | 184 | 88.67% | 20.85 s / 0.58% | 1,198 ms | 76 ms |
| 361.59 | 77.25% | 2,101 | 89.43% | 222.08 s / 6.13% | 2,068 ms | 72 ms |
| 388.95 | 45.39% | 556 | 95.57% | 24.63 s / 0.68% | 1,250 ms | 39 ms |

**第二种是 D 的并发空位。** 剔除首尾各 300 秒，取所有 D 同秒有采样的区间。每个 D 在一秒内先做均值，空位按上限减在跑数加权。就绪与在途判断用同一台 D，避免把另一台的排队错归给空闲实例。没有日志的秒可能更闲。表中“有就绪”包含一秒内部分采样有就绪的情形。

| P90 | 覆盖率 | 每 D 在跑 / 上限 | 空位占比 | 空位中有就绪 | 空位中无就绪但有在途 | 后者且 PP0 忙超过 80%，占全部空位 |
|---:|---:|---:|---:|---:|---:|---:|
| 334.10 | 98.71% | 3.71 / 4 | 7.18% | 10.89% | 88.77% | 42.59% |
| 349.18 | 98.08% | 2.86 / 3 | 4.83% | 11.57% | 87.93% | 61.39% |
| 361.59 | 86.81% | 3.18 / 4 | 20.40% | 3.82% | 95.77% | 70.96% |
| 388.95 | 96.69% | 2.45 / 3 | 18.45% | 82.97% | 17.00% | 15.18% |

在途计数涵盖等待 P、等待 KV 和传输过程。无法将 95.77% 归因为网络带宽。限流对照 349→389 同时段、同集群、同配方，改变第 3 条请求的准入。P90 提高 11.39%，总吞吐下降 8.25%。由此应先减少“有就绪却留空”的损失，维护排队公平性。362 更适合从 P 的冷前缀重算、提前回载和每批工作量着手。若 362 的缓存命中离 97.00% 理论值的差距缩小一半，按本次平均长度，每个请求可少算约 1,326 个输入 token。这是工作量估算。

**第三种是已出首 token 的慢流在程序切换中花的时间。** 取可严密对齐到设备周期的最慢十分位，保持其他流及原有调度不变，在全体有效流上重算 P90。实际调度会改变，反事实计算只用于排优先级。

| P90 | 主模型 / 草稿 / 程序间隔 | 全消间隔后 P90 | 主模型减时 10% 后 P90 |
|---:|---:|---:|---:|
| 334.10 | 86.84% / 7.81% / 5.32% | 346.53 | 359.84 |
| 361.59 | 87.85% / 7.47% / 4.66% | 374.05 | 388.75 |
| 388.95 | 82.54% / 10.22% / 7.23% | 404.50 | 412.21 |

334 的目标若在吞吐不降时打平插值，需要约 387.8。仅压程序间隔达不到。该点 337,654 个可核验的四行稳态周期中，30.25% 的输入总长度超过 1,048,576。两组的主模型时间中位数分别是 9.049 和 10.888 ms，草稿是 0.736 和 0.726 ms。优先测试四行时仅限制极重的组合，再测试有界选择已就绪请求，记录 P90、全额芯片成本、慢请求等待和正确性。

## 第一级为什么会空闲

**在 P90 334–381 的三个点上，第一级空闲且 12 个在途位置占满的时间约占 1.7%–2.3%。** 这套配置的 PP 有八级，异步深度为 5。再次发射前要先收一个结果，所以设备上最多允许 8 + 5 − 1 = 12 个在途批次。这里按设备完成事件判断占用，无法直接看到主机因何等待。

| P90 | 覆盖秒 | 第一级执行 | 第一级空闲且 12 批在途 | 空闲且 1–11 批在途 | 空闲且无在途 | 队列 ≥ 5 的秒数 | 队列 ≥ 5 时执行 | 队列 ≥ 5 时空闲且满 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [334.10](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e4580164-fa3c-4703-a0d6) | 3,445 | 47.08% | 1.78% | 42.61% | 8.53% | 159 | 92.88% | 1.21% |
| [363.11](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4e38ba21-ea7e-4aa9-a4f2) | 3,165 | 55.00% | 2.32% | 37.53% | 5.14% | 265 | 94.85% | 1.67% |
| [381.24](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-6220cd54-8d69-468b-b8de) | 3,040 | 49.77% | 1.68% | 38.61% | 9.94% | 330 | 96.02% | 2.15% |

以 334.10 为例，队列至少 5 的 159 秒里，第一级执行了 147.68 秒。未执行的 11.32 秒里，只有 1.92 秒同时满足在途占满。若只增加在途深度，直接能触及的等待很少。其余 9.41 秒要继续区分输入就绪、KV 分配、接收端放行和主机发射。这些时间也可能重叠。整窗内只有部分槽位占用的时间还包括业务到达间隔，不能全部算成可回收的空转。

[复算脚本](repro/pp-handoff/perreq/pp_dispatch30.py) 用 PJRT 起止日志对齐八级 forward，按第一级上批完成、末级最早在途批次完成、末级最近批次完成和下次发射切分间隔。剔除不连续、跨边界、计数矛盾和未覆盖一整秒的样本，只保留所有 D 有采样的秒，并逐秒与 [feed30](repro/pp-handoff/perreq/feed30.py) 的第一级服务时间核对。此表用当秒实测平均排队数，前表的八级 Perfetto 均值允许最多沿用两秒，样本数会不同。三个点均使用 `--limit 12`，按表中顺序分别使用 `--cap 4`、`--cap 3` 和 `--cap 2`。

## 小批次分组能覆盖多少计算

[PR #83](https://github.com/alisachen-google/sglang-torchtpu/pull/83#issuecomment-8228913053) 把短批次中部分填充的查询分组从 256 行缩到 64 行。下面用三条 Exos 基线各自完整的一小时服务记录估算适用范围。三轮均为 PP8、1P2D、并发 70、每台 D 最多生成 4 条、另有 16 个传输槽。表里的百分比都以该轮第一级执行时间为分母。各轮独立统计，不能据此判断搬运大小对覆盖率的影响。

| 每次 D 搬运 | 对齐步骤数 | 1,024 或 2,048 行 | 其中只有 1 条活跃请求 | 至少有一段查询能少算的步骤 |
|---|---:|---:|---:|---:|
| [32 MiB](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-65bfa064-9f89-4b7c-b547) | 17,215 | 36.67% | 30.62% | 5.22%–9.92% |
| [24 MiB](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9) | 17,604 | 40.01% | 32.44% | 6.13%–12.11% |
| [16 MiB](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2152f013-c773-48c7-b9c1) | 16,760 | 35.43% | 29.48% | 5.30%–9.84% |

服务端编译时保留 16 个请求槽，只有一条请求的批次也可能使用新路径。全局注意力每块 1,024 行，滑窗注意力每块 512 行。每块至少有四组，且尾块最多用到一半行时才跳过填充。单请求能直接算出两种分组执行的行数。对于混合请求，日志只有请求数和新增 token 总数。[计算脚本](repro/pp-handoff/perreq/pp_group_coverage48.py) 枚举所有正整数拆分可以达到的总数。下界要求每一种拆分都能减少某个查询块的计算，上界只要求存在一种拆分能减少计算。

24 MiB 那轮，第一级共执行 1,996.67 秒，其中涉及减少计算的步骤合计 122.45–241.75 秒。时间包含整个步骤中的专家计算、投影等，只有部分注意力计算能省下来。小于 2,048 行的形状也可能增加循环开销。上述范围描述覆盖面，不能直接换算成吞吐或 P90 收益。32 和 16 MiB 各有一步的时间戳超过五秒容差，已排除。24 MiB 没有排除步骤。

## 分叉处的滑窗缓存能节省多少重算

12 月 30 日的[静态对照](https://github.com/alisachen-google/sglang-torchtpu/pull/25#issuecomment-8230829477)在第三轮改变文档后半段。每轮包括 16 篇长文档和 8 篇短文档，首轮长度约 195,000 和 2,440 token，混合平均约 131,000。两种 PP 内核都出现了相同的失配。16 篇长文档的完整注意力 KV 各匹配 106,752 个 token，但这个位置没有可复用的滑窗前缀。模型从头计算了每篇长文档，全批新增计算 3,154,211 个 token。

[基线](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-149fca7e-ab6e-44fb-a6ee)第三轮用时 200.96 秒，[候选](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-336ec476-c47b-4c40-a40f)为 198.93 秒。候选唯一一次截断发生在第四轮，最后一个请求比倒数第二个晚完成 8.85 秒。第五轮两边各有 11 次跨机回载完成。静态测试里的分叉集中在一轮，直接外推到 AgentX 会高估保留更多滑窗状态的收益。

在一小时 AgentX 记录中，按输入长度、新计算长度和客户端时间唯一配对每条请求的首次准入日志。下表只统计带滑窗分叉标记、且完整 KV 命中长度减去实际前缀至少为 4,096 的请求。占比的分母是整小时新增计算 token。未唯一配对的请求和更小的差值不进入分子。即使能补上所有这些滑窗状态，也需要承担保存和读取的成本。表中比例衡量潜在重算量，不能当成吞吐增幅。

| 测点 | 满足条件的请求 | 命中却未复用的 token | 占整小时新增计算 |
|---|---:|---:|---:|
| [Exos 291.89](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) | 28 | 1,466,624 | 2.38% |
| [Exos 320.26](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8468b37c-cebd-4f1b-8241) | 27 | 1,877,248 | 3.63% |
| [Exos 330.07](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e973c59b-46a1-4c1d-b016) | 14 | 614,144 | 1.19% |
| [Exos 336.49](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9) | 23 | 820,224 | 1.63% |
| [West8 340.36](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2e57e01e-02f5-4379-968e) | 21 | 748,288 | 1.78% |
| [West8 347.46](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-19c0ace5-474e-452e-a48c) | 18 | 665,344 | 2.16% |

[静态逐轮程序](repro/pp-handoff/perreq/static_turn50.py)用六个客户端窗口分开统计第一级工作量，秒级时间戳同时落入两轮的事件单列。重复的准入记录只计第一次。[AgentX 配对程序](repro/pp-handoff/perreq/available_prefix.py)使用对应客户端与服务端记录。这组补测独立于页首的 10 个点。

## 复核

- [聚合脚本](repro/pp-handoff/perreq/cache_bubble30.py) 在私有实验目录运行。feed 目录由 [feed30](repro/pp-handoff/perreq/feed30.py) 生成。West8 加上 --west-logs 参数指向完整服务日志。缓存读取与重新扫描须产出相同 CSV。原始 prompts、日志和逐请求标识不上传。
- [流水线阶段](repro/pp-handoff/perreq/stagewait.py)、[稳态周期](repro/pp-handoff/perreq/stable30.py)、[慢流回放](repro/pp-handoff/perreq/phase_tail30.py) 各自独立。D 缓存跳传来自 Raiden pool_transfer.py 对 prefix_len 的处理。分钟页数来自 landing_log.py。D 备份命中来自 [offaudit](repro/pp-handoff/perreq/offaudit.py)。

## 646,912 个 token 是怎样算出来的

[这次 PP8 运行](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d7a045e8-7376-47a0-9491)在 12 月 29 日 05:03:35 UTC 的 PP0 记录了一次长度为 646,912 的写入提议。当时每页 256 个 token，等于 2,527 页。05:03:37 有相同长度的 `push_stale`，原因为 `leaf_evicted`。测量区间内该长度仅出现这两条写入事件。随后复用时 D 只报出 143 页，共 36,608 个 token。不能把提议长度当成已写入量，更不能直接当成节省的计算量。

1. P 首先检查完整注意力的缓存树路径、末端的滑窗 KV 是否都在主机内存。[路径长度](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/radix_host_ops.py#L92-L99)由沿途各节点存储的原始 token 个数相加得到。[缺少滑窗](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_prefill_ops.py#L857-L879)时可以退到能恢复的祖先节点。
2. [候选选择](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_prefill_ops.py#L840-L849)每次最多检查 16 个临近驱逐的冷候选。[在途写入](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_prefill_workers.py#L35-L39)最多 4 个。并发写入还受主机池锁定比例、已有备份和重叠路径限制。这些限制与请求本身的前缀长度是两件事。
3. [提议](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_prefill_ops.py#L914-L927)取候选长度。等各阶段同意后，[开始写前还会再查一遍](https://github.com/alisachen-google/sglang-torchtpu/blob/4bdc541b185b468423eacaf031a982f497d79c9f/sglang_tpu/disaggregation/decode_dram_offload/stage_prefill_ops.py#L1048-L1093)。这段时间内仍可能发生驱逐。只有 `push_done stored=1` 表示这次写入成功。D 可复用已有页面，实际传输量还需查看接收方日志。

下表只统计各自测量区间的 PP0 事件。三份源文件在原运行 `b9836dfa27`、后续 `fefe1f2755` 和上述公开版本逐字节相同。这里检查跨配置适用性，没有拿不同时段的性能相减。每次都从启动事件的长度和页数反推每页 256 个 token。所有提议长度都是整页。

| 运行 | 提议事件 | 不同长度数 | 中位 token | 最大 token | 646,912 对应的事件 |
|---|---:|---:|---:|---:|---|
| [ex29-ppa80-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d7a045e8-7376-47a0-9491) | 651 | 344 | 97,280 | 735,744 | 提议、驱逐失效 |
| [ex30-ppkc24-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9) | 2,720 | 895 | 54,272 | 848,128 | 提议、启动、成功 |
| [ex30-ppkp78-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e973c59b-46a1-4c1d-b016) | 2,609 | 874 | 48,896 | 848,128 | 提议、启动、成功 |
| [ex30-ppkt84-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) | 2,970 | 925 | 45,056 | 848,128 | 提议、启动、成功 |
| [ex30-ppks84-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8468b37c-cebd-4f1b-8241) | 2,829 | 931 | 48,640 | 848,128 | 提议、启动、成功 |
| [ex30-ppkx8-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e917c363-5108-4a7f-a4f5) | 2,151 | 809 | 57,088 | 848,128 | 提议、启动、成功 |
| [ex30-ppkc16-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2152f013-c773-48c7-b9c1) | 2,500 | 859 | 52,608 | 848,128 | 仅见提议 |
| [ex30-ppkx16-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-65bfa064-9f89-4b7c-b547) | 2,501 | 862 | 51,968 | 848,128 | 提议、驱逐失效 |

日志会省略连续重复的提议。提议事件数不等于请求数。相同长度可以来自不同请求。按长度筛选的事件不能证明跨运行的身份或因果关系。时间戳精确到秒，在窗口边缘可能漏计或多计一秒内的事件。本逻辑针对启用分阶段 DRAM 卸载的 PP，SP+EP 和 AGG 要单独检查。内核优化也有独立的适用条件，例如 #83 仅选择支持跳过填充且满足长度与槽位条件的 PP 注意力调用。

[统计脚本](repro/pp-handoff/perreq/pp_push_lengths51.py)只输出汇总、可选指定长度的时间与事件类型。[合成测试](repro/pp-handoff/perreq/test_pp_push_lengths51.py)覆盖不同页大小、跨午夜、重复长度、其他阶段和异常记录。

```bash
python3 "$PERREQ/pp_push_lengths51.py" --length 646912 ex29-ppa80-1 ex30-ppkt84-1
```

## 让 P 的滑窗计算块从已有前缀的页边界开始

[Draft #97](https://github.com/alisachen-google/sglang-torchtpu/pull/97) 单独移植了 [Junyan 在 05e5a30ec9 的滑窗优化](https://github.com/sgl-project/sglang-torchtpu/commit/05e5a30ec960394b3359150288f09dbcfc8daa30)，范围限定为按头分组的预填充。保留主模型、草稿、D 端和缓存精度。该改动调整 P 计算窗口内注意力时的取数范围，不改变 D 储存页的位置。

窗口含 2,048 个 token，查询块 512 个，KV 块 1,024 个，页长 256。长前缀如果从 KV 块内第 256 或第 768 个 token 处结束，连续 8,192 个新 token 每组头会访问 56 个 KV 块。用页边界平移计算网格后只需 48 次。余数为 512 时，两种方案都是 48 次，平移仍可避免同一个块里混入缓存和新 KV。前缀很短、未按页对齐、全局注意力、跨设备条带化或仅用缓存时都保留原来的块边界。

[根据 PP0 的启动记录与批次摘要对齐](repro/pp-handoff/perreq/swa_coverage74.py)，只选择单请求且命中量大于零的批次。调度器对已经计入过的连续分块将命中量记为零，多请求批次又只记录总量。两类均不推断起点。

| 并发 | 对齐批次 | 已知前缀 | 块访问次数减少的批次 | 已知前缀的块访问次数，改前 → 改后 | 访问次数减少的批次占第一级服务时间 |
|---|---:|---:|---:|---:|---:|
| [64](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2afd9aea-57bf-4408-a61c) | 15,812 | 2,752 | 1,206 | 22,619 → 21,020 | 5.55% |
| [70](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9) | 17,604 | 2,828 | 1,258 | 24,921 → 23,095 | 5.16% |
| [80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-1455a36f-9077-4a59-8318) | 17,356 | 2,609 | 1,119 | 24,117 → 22,428 | 4.59% |
| [84](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) | 17,487 | 2,249 | 1,019 | 21,373 → 19,790 | 3.74% |

表中按每个滑窗层的一组头计数。末列包含该批次的专家、全局注意力和其他操作，不能当作节省时间。另用 [实际准入的前缀和新增长度](repro/pp-handoff/perreq/swa_cuts74.py) 构造分块情景。CC70 若每次最多切 8,192 个 token，访问次数下降 4.07%。只把长请求第一次切分的上限缩短一页，其他分块上限不变，则下降 9.31%。这是对分块边界的敏感性检查，无法替代真实分块时序。

两个版本各通过 38 个主机测试和 18 个子测试。[主机导出](repro/pp-handoff/perreq/export_swa74.py) 检查了 1,024 和 8,192 行程序的首尾头组以及全局对照，地址校验覆盖每个新页只由最后一个访问它的查询写入。分块可能改变归约顺序。设备检查需同时比较隐藏状态、各层 KV、有限值和真实长文本输出。当前无新 TPU 计时或端到端收益结论。

### 滑窗重新分块的数值风险

[草稿 #97 数值对照](https://github.com/alisachen-google/sglang-torchtpu/pull/97#issuecomment-8237677068) 有轻微舍入差异。五个种子、九种长度组合、65 个查询块。用 [可复现脚本](repro/pp-handoff/perreq/swa_tiles75.py) 解释执行原有和新排程，再调用两个实际的 Pallas 单块计算函数。V 和计算分母的常数行一起做点积。Q、KV、前缀位置和可见窗口完全相同。仅比较有效查询行。

| 分块是否移动 | 查询块 | 头归一化后变化的 BF16 元素 | 整块相对 L2 的最大值 |
|---|---:|---:|---:|
| 否 | 20 | 0 / 7,219,200 | 0 |
| 是 | 45 | 1,481 / 19,655,680 | 3.782 × 10⁻⁵ |

重新分块后注意力结果在舍入前的最大相对 L2 为 1.065 × 10⁻⁷。头归一化后，0.00753% 的元素发生变化，最大绝对差 0.015625。舍入前用相同数值格式、单次 KV 归约和单独构造的因果窗口核对，原版与改版距离该参考最大分别为 1.286 × 10⁻⁷ 和 1.300 × 10⁻⁷。

初版参考将归一化分母独立求和，首块对两侧均有约 0.44% 偏差。改回与生产实现相同的常数行后，在相同输入、相同掩码下再用 NumPy 独立核对 2,000 个头的行输出。按当前 CPU 的 BF16 exp2 实现，ln(2) 和指数函数参数分别舍入为 BF16，矩阵乘积和求和用 float64。两侧与其最大相对 L2 均小于 10⁻⁷。CPU 的完整 TPU 解释器在动态 DMA 和 bitcast 处受限，所以此处传入已经聚集的 K、V，并在打包前用普通除法。设备倒数、跨页读写、模型输出和 SA 质量仍要另行验证。
