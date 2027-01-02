# Muse Spark AgentX 在 TPU7x 上的 P/D 优化复盘

**1 月 2 日实测补充**　[11 个草稿的取舍与逐 PR 评论](PP8_PR_DECISIONS_JAN02_ZH.md#1325-utc-再核对的-11-个草稿)　·　[长前缀未命中与回载](PP8_COLD_RETURN_JAN02_ZH.md)　·　[八组注意力实测](PP8_RPA_LOOP_JAN02_ZH.md)　·　[已构建的镜像](PP8_IMAGES_JAN02_ZH.md)

**新增分析**　[1P2D、2P4D、2P5D 的同场实验](PP8_SCALE_JAN02_ZH.md)　·　[两台 D 的分流与就绪差距](PP8_DECODE_ROUTING_JAN02_ZH.md)　·　[PP8 在途数、回载、层分配与相邻批气泡](PP8_BUBBLES_JAN02_ZH.md)　·　[SP+EP 低延迟点拆解](PP8_WEST92_JAN02_ZH.md)　·　[路由单点收益](PP8_SPILL_JAN02_ZH.md)　·　[页边界精度复测](PP8_ACCURACY_JAN02_ZH.md)

**1 月 2 日补充**　[四个 CC76 整小时与长前缀路由](PP8_CC76_JAN02_ZH.md)　·　[对照、外部经验与实验顺序](PP8_PRIORITIES_JAN02_ZH.md)。四组作为独立附表。PP 的 1/16 实测 32,137 @335.03，较同时 SP+EP 总量 +14.39%、输出 +19.61%、P90 −4.38%。

2027-01-02 UTC　·　PP8 和 SP+EP prefill　·　TP8 decode　·　面向性能与上线评审

[生产代码与单点收益](PP8_PRODUCTION_JAN02_ZH.md)　·　[设备时间、外部方案与一天内的实验](PP8_KERNEL_ENGINE_JAN02_ZH.md)　·　[按集群的前沿](PP8_FRONT_JAN02.csv)　·　[82 条长跑](PP8_HOURS_JAN02.csv)　·　[CDK 成本图](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-98daa381-510e-4d1f-8641)　·　[PP 与 SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-f6d68140-0323-4133-aca9)

## 评审结论

**PP8 已能在部分工作点超过 SP+EP 的吞吐，尚未证明能同时稳定超过它的吞吐与 P90。** 同场 CC70 中 PP 每芯片总吞吐领先 1.89%，P90 落后 2.14%。另一组同源码 CC76 整小时中 PP 输出吞吐多 2.40%，总吞吐少 1.04%，P90 低 3.65%。用户输入长度和 D 同时服务的请求数会改变排序。因此两种吞吐都保留，交互速度单列。

**建议优先复测 Exos 1P2D 的两套设置。** 使用同一 `fa35cc2074`、BF16 DFlash2、验证宽度 8、每台 D 另留 16 行、24 MiB 拷贝。CC84、D 上限 5 达到 33,708 总 token/s/芯片、P90 297.57。CC70、上限 4 达到 31,750、P90 340.30。按相同 P90 的 VR200 成本插值，还需提高吞吐 11.46% 和 10.39%。这两个点均为 12 颗申请芯片全部参与服务。P90 约 389 仍需提高 32.00%，应单独优化。

**下一轮先缩短 D 主模型周期，再压缩 P 高峰时的长块耗时与重复 KV 搬运。** 两个点的 D 主模型占整机芯片时间 56.85% 和 55.10%。P 端平均有约 30% 的时间未记录到设备程序，但排队期间 P 忙碌率已接近 98%。即使把 D 的执行空档全部填满，按当前每单位工作量估算也只够提高 6.10% 和 8.57%。这给出了必须同时改善引擎和计算的依据。

![各集群按有效芯片计费的 PP8 一小时前沿、VR200 同速参考及两个点的设备成本](PP8_CURVE_JAN02.svg)

图中灰点是各集群的其余一小时样本。跨集群只展示观测范围。实心色点是各自集群内没有其他长跑在两轴都不差且至少一轴更优的记录。橙色实点为 VR200 实测，虚线为分段线性插值。不同代码与并发可出现在同一集群前沿。

## 1. 怎样把问题定位到正确的环节

### 先建立 SP+EP 参照

长输入下，SP+EP 将一个序列的工作和专家分布到八个逻辑设备。初期连续放置专家，最忙 rank 的路由负载约为均值的 1.53 倍。我们从实际路由计数做固定映射，逐档看设备 forward。在 1P1D、CC56 的一小时样本中，8,192 行平均时间从 SP+TP 的 487.7 ms 降至连续 SP+EP 的 439.0 ms，再降至固定表的 363.9 ms。4,096 行对应 265.1、223.5、201.3 ms。固定表相对连续放置省 17.1% 和 9.9%。此时 D 已限制整组速度，最终整组相对 SP+TP 只多约 1.5% 总吞吐。[SP+EP #3116 的实测](https://github.com/sgl-project/sglang-torchtpu/pull/3116) · [调优记录](LESSONS.md)

随后跟踪主机前缀的覆盖、滑窗和写回。相同分支重复访问时，FULL 历史页即使仍在，缺少恢复位置对应的 SWA 窗口或 draft 状态也会回退。修复窗口保留的历史 SP+EP CC48 点达到 **31,100、P90 109.0**，任务 `j-b60c6f3f-8ed8-43b9-ba0c`。拆分长短传输槽也曾在 1P1D、CC64/72 的八对样本中提高总吞吐 5.3%。这两项限定于当时的调度配置，后续无在传上限的配置不能复用该百分比。[历史配置](../../skills/musespark-perf/SKILL.md) · [写回实验](WRITE_BACK_JOURNEY.md) · [#3157](https://github.com/sgl-project/sglang-torchtpu/pull/3157)

### 再把 PP 的等待拆开

PP8 把 62 层分为 8/8/8/8/8/8/8/6，八个 stage 处理不同的层。一条请求必须有一段八站都可恢复的前缀。每站的 FULL 页单位成本相近，嵌入、草稿、通信缓冲和运行余量却不同。我们按批次串起 PP0 至 PP7 的提交、设备结束、结果返回、P→D 到达和 KV 解锁，找到了三个独立问题。

1. **D 拿到过的前缀又从 P 重发。** 让 D 在 HBM 留下已服务的 prompt，淘汰后可丢弃，继续开启 P 借 D 主存存放前缀的路径。历史 124k 输入平均只需传约 14.5k 尾部。1P1D CC64 同场总吞吐提高 8.2%。D 的本地命中与借给 P 的主存是两套不同的数据。
2. **交接等待和 KV 预留相互制约。** 原同步交接中 stage 计算约占 39%，wave 程序约占 51%。直接开启 buffered handoff 使末站可用容量由 2.78M 降至 1.02M，吞吐跌约 33%。改成按各站实际需要预留，公共池回到 2,807,040 token。NAP CC80 的 `q-c80 → q-kb80` 同时使用 D 前缀保留和缓冲交接，吞吐 **22,310 → 26,814（+20.2%）**，P90 188.8 → 186.7，平均 TTFT 18.9 → 11.4 秒。同场 `q-s80` 为 32,094、183.8。组合效果无法独立分配给 #3166。
3. **没空间和没空槽需要不同处理。** 最早的日志只统计完全发不出批次的循环，漏掉内存紧张时少装的 token。PP0 还可能已占满八个在途位置，必须等最早一批返回。先把队首放不下的长请求有限次让行，再允许末站先送回结果、延后等待发送完成，深度参数 5 才实测到 12 批在途。后期 CC76 的 1,430.56 秒 PP0 间隔中，满 12 批且最早 PP7 仍在算只覆盖 90.81 秒（6.35%）。继续加深流水线能直接解决的时间已有限。

[PP 历史改进表](PP_PREFILL_IMPROVEMENTS.md) · [12 月 23 日原始对照](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/MAIN_PORT.md?plain=1#L16925-L16946) · [容量与早期诊断修正](../../handoff/muse-pp-prefill-2026-12-25.md) · [八站恢复与在途数据](PP8_KV_MOVES_DEC31_ZH.md)

### 改善 D 的供给与步时

先检查 D 有没有可执行的请求，再看相同行数、相似 KV 长度的 target 与 draft 周期。把 D 的传输元数据槽和已预留请求行对齐后，CC96 的同场短测中，有空行、无就绪请求且元数据耗尽的采样从 403.0 D 秒降到 0，另一处请求池耗尽增至 268.8 D 秒。共同窗口总吞吐提高 3.79%，输出提升 3.63%，P90 基本持平。两组高负载下平均步时都是 11.677 ms，改善来自填充率。[#17 诊断与对照](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_AGG_DEC29.md?plain=1#L633-L653)

在原 PP8、路由和草稿权重保持不变时，回移 v3 TP8 target。61,292 个加权匹配步中 target 从 6.630 降到 6.149 ms，整步从 8.747 降到 8.268 ms。两次完整短测总吞吐 +6.34%、P90 +20.68%，两组在同一时钟上的 479 秒只覆盖一边后半段和另一边前半段，吞吐排序反转。相似占用的 437 条等长响应中 P90 223.73 → 251.56，值得保留为交互改善的证据。[v3 的设备与服务证据](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_AGG_DEC29.md?plain=1#L389-L417)

最后把 **草稿权重、草稿 KV 存储和融合执行** 分开测试。保留原 BF16 权重和计算，KV 可继承目标 E4M3。真实 SPEED-Bench 宽度 8 上 BF16 KV 和继承方案分别为 4.0419 和 4.0607 平均接受长度。真实采样下的融合改动还有额外收益和准确性限制，详见[精度复核](PP8_SA_DRAFT_KV_DEC30_ZH.md)。正式性能点使用配方模拟接受长度，不能用来证明答案等价或宣称通过正式提交验收。

## 2. PP8 与 SP+EP 的同场对照

同一行内先写 PP，再写 SP+EP。总与输出吞吐单位为 token/s/有效芯片，P90 为 token/s/用户，TTFT 为平均秒数。每行是独立实验。共同时间窗和整小时分开标注，跨行变化不能归因给某个 PR。

| 集群与配置 | 总吞吐 | 输出吞吐 | P90 | TTFT | 解读 | PP 总量 / P90 增幅 |
|---|---:|---:|---:|---:|---| ---: |
| 默认集群 1P2D CC96 cap12，整小时 | 37,880 / 35,776 | 303.1 / 267.8 | 172.45 / 190.48 | 13.03 / 20.27 | 高负载下 PP 的输出更多 | +5.88% / −9.47% |
| West8 1P2D CC80 cap12，整小时 | 37,671 / 37,774 | 294.5 / 284.3 | 178.53 / 192.38 | 8.21 / 9.35 | 总吞吐已差不到 0.3%，慢端仍落后 | −0.27% / −7.20% |
| Exos 1P2D CC70 cap4，重叠 3,506 秒 | 31,594 / 31,009 | 218.62 / 210.61 | 339.16 / 346.57 | 14.78 / 17.83 | PP 平均每 D 多服务 0.188 条流，单流更慢。PP 带短查询分组 | +1.89% / −2.14% |
| Exos 1P2D CC76 cap4，同源整小时 | 31,137 / 31,465 | 220.49 / 215.32 | 330.75 / 343.26 | 19.85 / 21.03 | PP 多完成 279 条，但输入更短 | −1.04% / −3.65% |
| West8 1P3D CC36 cap1，整小时 | 14,173 / 14,948 | 89.18 / 93.28 | 599.60 / 578.82 | 7.40 / 7.03 | PP 的 P90 更高，总吞吐少 5.19% | −5.19% / +3.59% |

* **默认集群 CC96**　`j-d06fabfb-4556-4e66-a22d` / `j-8447ae01-e3d3-418f-8bb4`。重叠 2,779 秒总量 37,462 / 37,042（+1.13%），P90 173.70 / 190.96（−9.04%）。[记录](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP_PREFILL_IMPROVEMENTS.md?plain=1#L13-L23)
* **West8 CC80**　`b541bcecd9`，`j-d6c8d249-b9db-4f3e-aac3` / `j-a440ed52-ad77-4e92-a811`。[设备与长短输出](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP_PREFILL_IMPROVEMENTS.md?plain=1#L26-L38)
* **Exos CC70**　`j-2ff9311b-bd5b-4243-bc18` / `j-24efe9e2-5157-457f-bde8`。原 PP 对照被重排，不能直接把收益记给 #83。[共同窗口](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KV_MOVES_DEC31_ZH.md?plain=1#L94-L114)
* **Exos CC76**　两边都是 `51a37490d8`，`j-e026b008-647e-4a6c-a5e7` / `j-bceb47b8-36a2-4ab6-be33`。共同窗口 3,580.68 秒，按完成计总吞吐 31,309 / 31,704，输出 220.86 / 217.54。保留同会话、同轮且两端输入输出都等长的 1,347 条，P90 为 331.37 / 345.27。按会话重采样得到 PP 减 SP+EP 的 95% 区间 −17.93 至 −8.05 token/s，仅反映这场样本的变动。[逐请求复核](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KV_MOVES_DEC31_ZH.md?plain=1#L377-L408)
* **West8 CC36**　`j-5d0710bd-3dbf-4b93-9dc1` / `j-677dbbcd-0922-4a27-96db`。[高交互区记录](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/MAIN_PORT.md?plain=1#L20555)
* **未混入**　新栈 MS76 的 PP 在运行中重新排队，`j-fd39ca7c-e0fa-4f7a-bb5e` 和 `j-723bf7f6-20a9-429c-8728` 的完整小时不重合。保留各自点，排除成对结论。[重启前后分账](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_KV_MOVES_DEC31_ZH.md?plain=1#L542-L553)

**同源 CC76 为什么有差距。** 两边的 D TP8 子树均为 `1b3631cb057`。相同请求的平均周期为 10.751 / 10.527 ms。目标模型相差 0.079 ms，草稿段相差 0.149 ms，切换相差 −0.002 ms。草稿段含同步与资源争用。P 的 HBM 逻辑命中占请求位置 25.15% / 55.11%，加上主机后 95.88% / 95.76%。PP 每秒从主机逻辑复用约 26.4 万 token，SP+EP 约 15.4 万。相似总命中掩盖了驻留层级的差别。不能据此直接换算物理 DMA 字节，也不能断言命中差导致全部草稿延迟。

## 3. 已实测的 PP8 曲线和成本

取 1 月 2 日 01:10 UTC 核验的 `alisachen-muse-tpu7x-pd-frontier-pp8-prefill` 数据源成员。89 条中 7 条时长不足，82 条时长至少 3,599 秒且 `records_error_dropped=0`。Exos 42 条、West8 30 条、默认集群 10 条。按集群内未被双轴支配筛出 26 条。**250–400 闭区间内 55 条，均未超过同速 VR200 成本插值。** 下面是有代表性的实测档位。297.57 不能标成满足 P90 ≥300 的保证，340.30 与 388.95 同理。

| 任务与集群 | 版本 | P:D · CC · D 上限 | 服务/申请 | P90 | 总 / 输出 | TTFT s | 百万 token/美元，服务 / 申请 |
|---|---|---|---|---:|---:|---:|---:|
| [West8 峰值](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-89b83116-a44b-480e-b89b) | `b541bcecd9` | 1:2 · 80 · 14 | 12/16 | 181.12 | 38,747 / 305.84 | 6.41 | 135.43 / 101.57 |
| [West8 CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4ca4689d-ae00-402f-8248) | `476759ddb2` | 1:2 · 80 · 8 | 12/16 | 250.39 | 38,340 / 294.05 | 10.44 | 134.00 / 100.50 |
| [West8 原目标](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a5022a69-466a-45a4-aadc) | `476759ddb2` | 1:2 · 80 · 8 | 12/16 | 253.69 | 37,111 / 282.97 | 11.78 | 129.71 / 97.28 |
| [West8 CC66](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-78a3aea2-ff4b-4d0b-b1bf) | `f24975be07` | 1:2 · 66 · 4 | 12/16 | 336.71 | 32,524 / 217.11 | 15.39 | 113.68 / 85.26 |
| [Exos CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8c7db1f6-5f8a-42c0-9ec6) | `7d625e9483` | 1:2 · 80 · 8 | 12/12 | 250.37 | 36,048 / 277.92 | 11.68 | 125.99 / 125.99 |
| [Exos MU84](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7c5ec4c6-9d82-4f2f-a22a) | `fa35cc2074` | 1:2 · 84 · 5 | 12/12 | 297.57 | 33,708 / 246.68 | 21.48 | 117.81 / 117.81 |
| [Exos NC70](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d820cea8-c5a9-4b32-a47f) | `fa35cc2074` | 1:2 · 70 · 4 | 12/12 | 340.30 | 31,750 / 219.47 | 14.91 | 110.97 / 110.97 |
| [Exos 1P3D](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-0111413c-03e3-4bd5-bb6a) | `7d625e9483` | 1:3 · 80 · 4 | 16/16 | 361.59 | 27,221 / 208.88 | 13.08 | 95.14 / 95.14 |
| [Exos CC62](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-70a68afd-1219-49f5-886a) | `f24975be07` | 1:2 · 62 · 3 | 12/12 | 388.95 | 24,379 / 161.09 | 19.22 | 85.21 / 85.21 |
| [West8 CC36](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5d0710bd-3dbf-4b93-9dc1) | `b541bcecd9` | 1:3 · 36 · 1 | 16/16 | 599.60 | 14,173 / 89.18 | 7.40 | 49.54 / 49.54 |

**命中严格的速度门槛时要重新选点。** 同一集群中先过滤 P90，再按需要付费的芯片计算总吞吐。把低于目标的点向上四舍五入会掩盖成本。在 Exos 上，约 389 的点通过限制第三条流加入时的总提示长度提高单流速度。与其 CC62 基线相比，P90 349.18 → 388.95（+11.39%），总吞吐 26,573 → 24,379（−8.25%），输出 −7.46%，TTFT 16.88 → 19.22 秒。主模型单次执行 8.91 → 7.99 ms，每次调用输出 11.18 → 9.53 token。速度提升能复现于等请求子集，成本尚未改善。[长度预算与等请求验证](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PD_VS_AGG_ZH.md?plain=1#L499-L523)

## 4. 口径、复现与限制

- AgentX 多轮回放。总吞吐计输入加输出，输出吞吐只计生成。每台 P 或 D 都用 4 颗 TPU7x、8 个逻辑设备。P90 interactivity 按有效请求的 token 间隔 P90 取倒数，越高越好。它不包括 TTFT。提前取消、收尾排空和错误分别保留，错误为零不等于所有原始记录都进入计分。例如 MU84/NC70 成功 9,967/9,170，错误丢弃均 0，全部未计分记录 172/144。
- 按看板假设 TPU7x 1.03 美元/芯片时、VR200 3.61 美元/GPU 时。百万 token/美元等于每芯片总吞吐 × 0.0036 ÷ 芯片时单价。按预留计再乘有效/申请芯片。1 月 2 日复核 [InferenceX Muse Spark Open](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open) 与 CDK 的[六个 VR200 点](VR200_DEC19.csv)，数据日为 2026-12-19。297.57 至 388.95 位于 271.00 和 467.29 之间，区间没有公开的等速硬件实测，插值依赖曲线形状。
- [代码树指纹](PP8_TREES_JAN02.csv)保存完整 Git commit、PP 与 D 子树。集成提交可能只存在实验工作树。公开 PR 与具体移植点见[代码清单](PP8_PRODUCTION_JAN02_ZH.md)。[配置表](PP8_RECIPE_MATRIX_DEC31.csv)和[长跑表](PP8_HOURS_JAN02.csv)都按完整 job ID 关联，未核实的参数留空。前沿按看板筛选，有选择偏差，不能用前沿估算平均 PR 收益。
- [复算脚本](repro/pp-handoff/perreq/pp_portfolio.py)只需 Python 标准库。在本目录执行下列命令即可核对[成本](PP8_COSTS_JAN02.csv)与[前沿](PP8_FRONT_JAN02.csv)，无需访问 CDK。设备与短测脚本的私有输入和检查方法见[技术附录](PP8_KERNEL_ENGINE_JAN02_ZH.md)。

```bash
OUT=$(mktemp -d)
python3 repro/pp-handoff/perreq/pp_portfolio.py --out "$OUT"
cmp PP8_FRONT_JAN02.csv "$OUT/PP8_FRONT_JAN02.csv"
cmp PP8_COSTS_JAN02.csv "$OUT/PP8_COSTS_JAN02.csv"
python3 repro/pp-handoff/perreq/pp_curve_svg.py --out "$OUT/curve.svg"
cmp PP8_CURVE_JAN02.svg "$OUT/curve.svg"
```
