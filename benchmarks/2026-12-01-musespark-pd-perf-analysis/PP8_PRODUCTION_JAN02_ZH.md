# PP8 P/D 上线评审清单与单点收益

**2027-01-02 选点更新**　[每 50 档保留吞吐前两名的代码清单](PP8_PR_DECISIONS_JAN02_ZH.md) · [12 个作业的配置](PP8_CURVE_STACKS_JAN02.csv)。本文保留其他单点与旧评审记录。当前是否纳入以新清单为准。

**1 月 2 日补充**　[四个 CC76 整小时与长前缀路由](PP8_CC76_JAN02_ZH.md)　·　[对照、外部经验与实验顺序](PP8_PRIORITIES_JAN02_ZH.md)。四组作为独立附表。PP 的 1/16 实测 32,137 @335.03，较同时 SP+EP 总量 +14.39%、输出 +19.61%、P90 −4.38%。

2027-01-02 UTC　·　[优化复盘](PP8_OPTIMIZATION_JAN02_ZH.md)　·　[设备拆解与实测](PP8_KERNEL_ENGINE_JAN02_ZH.md)　·　[82 条长跑](PP8_HOURS_JAN02.csv)　·　[每条代码树](PP8_TREES_JAN02.csv)

报告保留**任一工作点出现的收益**。部署决策另看三件事。第一，实际改变的是代码、开关还是组合。第二，快了多少，另一个指标和更公平的对照如何。第三，能否在 [sgl-project/sglang-torchtpu 的 main 快照](https://github.com/sgl-project/sglang-torchtpu/tree/0436fb454afa59c377eeaff8287bcee322eddb12) 正确运行。以下数据来自实验集成分支。截至核查时，没有一项同时完成这个 main 上的独立 AgentX 对照、输出验收和上游 CI。

## 1. 先重建哪一版

| 目标与实际点 | 实验集成版本 | 相对上一条相关路径的变化 | 复现约束 |
|---|---|---|---|
| West8 高吞吐 38,747 @181.12 | `b541bcecd9` | PP 缓冲交接、队首让行、提前交接、在途深度、提示哈希、主存预算和防循环等待 | 1P2D CC80 cap14，旧 TP8。不可把该成绩归给 v3 |
| West8 38,340 @250.39 和 37,111 @253.69 | `476759ddb2` | 上一行经 MiniLB、IPv6 与等待修正到 `b9836dfa27`，再移植 [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) 的 v3 TP8 | 1P2D CC80 cap8。两次 P 都是 PP8 |
| Exos 36,048 @250.37 | `7d625e9483` | 上一行加 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17)，D 传输元数据池跟随已有请求行 | 1P2D CC80 cap8。集群差异不能算作补丁增量 |
| Exos 33,708 @297.57 和 31,750 @340.30 | `fa35cc2074` | `7d625e9483` → `fefe1f2755`（[#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49)）→ `084090e7ad`（计数）→ `f3e45a21e0`（[#128](https://github.com/alisachen-google/sglang-torchtpu/pull/128)）→ `fa35cc2074`（[#60](https://github.com/alisachen-google/sglang-torchtpu/pull/60)） | 1P2D CC84 cap5 / CC70 cap4，留 16 行、24 MiB、P 的 SWA/FULL 为 1/16。这条链不含 [#83](https://github.com/alisachen-google/sglang-torchtpu/pull/83) |
| Exos 24,379 @388.95 | `f24975be07` | 另一支的 [#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24) 加 [#44](https://github.com/alisachen-google/sglang-torchtpu/pull/44)，按活跃 prompt 长度控制 D 加入 | 1P2D CC62 cap3，每行附加费 0，保证前两行，第三行受 655,360 token 总预算限制 |
| Exos 29,980 @307.34 | `51a37490d8` | `fefe1f2755` 上单测 [#83](https://github.com/alisachen-google/sglang-torchtpu/pull/83) | CC94 cap4，另有同源 CC76 的 SP+EP 对照。勿把此分支与释放权重的收益相加 |

数值为总 token/s/有效芯片 @ P90 token/s/用户。推荐先复现 297.57、340.30 两点，再单独移入 388.95 的准入控制。前三条中的历史版本用于定位回归。相同 TP 子树不能保证 draft、KV 类型、路由、限流和实际批量相同。详见[逐任务配方](PP8_RECIPE_MATRIX_DEC31.csv)和[长跑表](PP8_HOURS_JAN02.csv)。

## 2. 有独立服务实测支持的改动

下表逐条回溯到实验。总吞吐、输出吞吐和 P90 都是越高越好，TTFT 与时间越低越好。静态、微基准和组合收益另列。小编号跳转到 alisachen-google 的实验 PR，四位编号跳转到上游。

| 改动和证据 | 有收益的点 | 代价、复核与决策 |
|---|---|---|
| [#3104](https://github.com/sgl-project/sglang-torchtpu/pull/3104) `d4c7021d3e`，PP 各站一致地允许队首有限次让行 | NAP 1P2D CC80 cap16，4 对各 900 秒，27,472 → 28,010，平均 **+1.96%**，配对标准误 0.19 个百分点，TTFT −10.5%，P90 近似持平，0 错误 | 优先移植。上限 3 已在两个主点启用。检查被跳过长请求尾延迟与跨站一致性。历史 JobSet `b-ctl1…4` 对 `b-byp1…4`，当时无 CDK ID。[记录](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/MAIN_PORT.md?plain=1#L18074-L18110) |
| [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8191357569) `6abae1cb8d`，TPU Sync D 接收元数据池 | Exos CC96 cap8，900 秒，28,857 → 29,882 **+3.55%**，输出 240.25 → 251.80，P90 249.80 → 249.44，TTFT 14.09 → 12.42 秒。共同 887 秒总量 **+3.79%** | 优先移植到已有请求行多于元数据行的路径。West8 CC80 38,340 → 37,106，共同时间仅 488 秒。[负例](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8215642112)。静态 864 项两基线 740/749，候选 748，不能证明准确率非劣 |
| [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63#issuecomment-8204018243) `873237429a`，v3 TP8 主模型，源自 [#3020](https://github.com/sgl-project/sglang-torchtpu/pull/3020) | Exos CC80，29,028 → 30,869 **+6.34%**，输出 +4.08%，P90 208.28 → 251.35 **+20.68%**。匹配步 target 6.630 → 6.149 ms | 优先做现版 TP8 差异复验。479 秒交集总量排序反转。独立 31 种形状中 Q4 有 16/18、Q8 有 12/13 提速。静态 604 → 608 /720，P90 却从 604 降到 431。[设备分析](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_AGG_DEC29.md?plain=1#L389-L417) |
| [#12](https://github.com/alisachen-google/sglang-torchtpu/pull/12) `e8e5baca74`，到达 prompt 只在原数组哈希一次 | West8 CC40，30,871 → 31,110，P90 177.12 → 181.48 **+2.46%**。长请求到达对应的空档估值 43.81 → 20.72 ms | 保留为主机侧候选。重叠 3,460 秒两边各完成 5,143，输出近似不变。早期静态重复轮 −62.05%，候选一条截断。需重新确认尾延迟 |
| [#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24) `d92e37b865`，按当前 prompt 总量决定是否接收下一行 | 同一个 `f24975be07`，Exos CC62，P90 349.18 → 388.95 **+11.39%**，5,802 条匹配请求区间 +9.60% 至 +12.95%。West8 CC66 336.71 → 346.94 | 作为按速度目标选用的设置。Exos 总吞吐 −8.25%，输出 −7.46%，TTFT +13.86%。West8 总量 32,524 → 30,738。[#44](https://github.com/alisachen-google/sglang-torchtpu/pull/44) 的额外计费为 0，不能分得收益。[逐请求核验](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_PD_VS_AGG_ZH.md?plain=1#L499-L523) |
| [#83](https://github.com/alisachen-google/sglang-torchtpu/pull/83#issuecomment-8296486529) `e0b1fefa23`，PP 短查询分组 | Exos CC94，整小时 29,122 → 29,980 **+2.95%**，输出 207.78 → 217.62，P90 306.01 → 307.34，TTFT 35.80 → 32.54 秒。三个 TPU 形状节省 3.06–6.46% | 共同 3,036 秒总量 −4.22%，但输出 **+2.24%**、P90 **+3.22%**。两端各去 300 秒后总量 −1.03%、P90 +2.66%。两边均模拟接受长度 4.05，已在链接更正早期说法。适合按形状复测 |

可复查的完整任务对如下，左为对照，右为候选。更多组合和静态对照见[早期逐项索引](PP8_PR_EVIDENCE.md)。

| 实验 | 对照 | 候选 |
|---|---|---|
| #17 CC96 | `j-d27a63d0-e8b0-4f53-84c6` | `j-f9344cc7-b612-4132-b336` |
| #63 CC80 | `j-a311d749-210e-46e0-8789` | `j-45552e24-4ba2-4bdb-8878` |
| #12 CC40 | `j-d079b5c3-2d62-4fa5-8e32` | `j-b6eaa247-cac9-4bca-9606` |
| #24 CC62 | `j-7193c9e7-d65d-472f-9d53` | `j-70a68afd-1219-49f5-886a` |
| #24 CC66 | `j-78a3aea2-ff4b-4d0b-b1bf` | `j-188c5088-3c58-4e6e-bd98` |
| #83 CC94 | `j-71ffa4d6-d9a8-418b-9be2` | `j-e3c843cc-ad7c-41e8-94d2` |

## 3. 保留这些单点，不把组合效果拆给每个 PR

| 实验与归属 | 观察到的提升 | 反例与可采用的部分 |
|---|---|---|
| [#21](https://github.com/alisachen-google/sglang-torchtpu/pull/21#issuecomment-8226950260)，D 落地拷贝预算，CC70 | 同栈 32 → 24 → 16 MiB，整小时总量 30,869 → 32,020（**+3.73%**）→ 31,254。输出 214.11 → 221.81 → 216.74，P90 338.13 → 336.49 → 339.87 | 24 MiB 在三方重叠的 2,674 秒总量 +0.69%，两方重叠的 3,006 秒 −3.61%。16 MiB 的 P90 最高，拷贝调用也最多。保留两种配方。任务依次为 `j-65bfa064-9f89-4b7c-b547`、`j-c01f6e21-7008-4dea-b9d9`、`j-2152f013-c773-48c7-b9c1` |
| [#93](https://github.com/alisachen-google/sglang-torchtpu/pull/93)，D 的 SWA/FULL 预算 | `fa35cc2074` 固定，CC76 20 分钟，1/16 → 1/64，28,867 → 29,892 **+3.55%**，输出 +1.56%，P90 344.82 → 348.76，TTFT 12.15 → 9.97 秒 | FULL 7,658,240 → 8,849,664，SWA 477,184 → 137,216，实测峰值 54,784，未采到回退。两边共用原有配置能力。#93 为预算规划工具，不能认领该增量。`j-8c91f227-403c-450d-aa13` → `j-46409184-3ad5-4ca4-9984` |
| P 的 SWA/FULL 预算，CC76 | 另一次只动 P，1/16 → 1/32，29,203 → 30,062 **+2.94%**，输出 **+5.52%**，P90 348.40 → 350.02，TTFT 11.48 → 9.99 秒，HBM 命中 +7.19 个百分点 | 共同 912.75 秒按完成计总量 **−14.74%**，P90 343.83 → 352.76。保留为单点候选，不能合并两条 SWA 实验的增量。[逐窗口结果](PP8_PILOT_WINDOWS_JAN02.csv) |
| [#128](https://github.com/alisachen-google/sglang-torchtpu/pull/128#issuecomment-8257208154)，P 打包后释放原权重 | 静态 P 的 FULL 4,022,528 → 5,029,888，写出 −91.3%，总量 5,157 → 5,491 **+6.47%** | 输出 19.34 → 10.74，698 → 696 /864。单项在线被抢占。另两次独立静态测量见下表 |
| [#60 配 D 的 SWA/FULL 1/64](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8260814441)，CC76 | 两边 P 均已启用 #128，`f3e45a21e0` → `fa35cc2074` 同时释放 D 权重并调整 D 的 SWA/FULL，28,945 → 30,160 **+4.20%**，输出 204.67 → 211.10，P90 347.15 → 347.36 | `j-c7a13c22-5330-4441-aa01` → `j-944ad1f8-e501-4be3-928b`。不能归给 #128、#60 或预算工具 #93 中的任何单项 |
| [#60 单独释放 D 权重](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8262345733)，CC76 | P 已有 #128，两边 D 均为 1/16。总量 30,161 → 28,953 **−4.00%**，P90 350.44 → 348.37 | `j-55f0c7d5-41be-46c5-a4a0` → `j-784a7d8b-652a-423f-9744`。作为组合对照保留，不能列作独立性能改进 |
| [#76](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8225061382) 配 [#79](https://github.com/alisachen-google/sglang-torchtpu/pull/79)，BF16 七个提议的融合 draft | 真实 SPEED-Bench，温度 1、top-p 0.95，输出 1,251.96 → 1,286.21 **+2.74%**，draft 调用 −40.33%，平均周期 −6.27%，接受长度 4.122 → 4.124 | `j-def24dd1-86a2-464e-98e0` → `j-e5eaa9dd-f516-47ea-bf36`。贪心 GSM8K 1,290 → 1,289 /1,319，两边均已融合，不能验证 top-p 路径。[#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49) 为 KV 布局适配，权重仍是 BF16。单独跨时段总量 −3.02%，P90 +0.23%。[精度范围](PP8_SA_DRAFT_KV_DEC30_ZH.md) |
| [#3116](https://github.com/sgl-project/sglang-torchtpu/pull/3116)，SP+EP 固定专家表 | 连续放置 → 路由表，8k forward 439.0 → 363.9 ms，**−17.1%**，4k **−9.9%** | SP+EP 专用。重新核对专家分布。整组约 +1.5% 是相对 SP+TP，基线不同 |
| [#3157](https://github.com/sgl-project/sglang-torchtpu/pull/3157)，长短传输分槽 | 历史 1P1D CC64/72 八对提高 **5.3%** | 当时存在传输数量上限。两个新主点未启用。不能直接叠加 |

## 4. 静态与 kernel 结果也保留

[固定输入原始对照](PP8_STATIC_RESULTS.md)逐条保留冷启动、重复轮、正确数、置信区间和截断。不同测试的生成上限、控制组与输出长度可能不同。以下列举容易被整小时筛选略过的结果。所有百分比只在本行内成立。

| 代码 | 局部提升 | 不能直接上线的原因 |
|---|---|---|
| [#3172](https://github.com/sgl-project/sglang-torchtpu/pull/3172#issuecomment-8181116997) 首站重叠 | 静态重复吞吐 **+6.23%**，692 → 720 /864 | 冷轮 −4.36%，P90 171.46 → 168.56，截断 14 → 10 |
| [#3173](https://github.com/sgl-project/sglang-torchtpu/pull/3173#issuecomment-8181117843) 当轮转交结果 | 冷轮 **+6.74%**，重复 P90 164.74 → 167.26 | 重复吞吐 −4.23%，正确 693 → 697 /864 |
| [#3174](https://github.com/sgl-project/sglang-torchtpu/pull/3174#issuecomment-8181118667) 末站等待 draft KV 写完 | 重复 **+11.72%**，705 → 711 /864 | 这是顺序保护。提前关闭的两次在线对照都已包含这项保护，不能再记一次 |
| [#11](https://github.com/alisachen-google/sglang-torchtpu/pull/11) 配 [#18](https://github.com/alisachen-google/sglang-torchtpu/pull/18)，在途深度和防循环等待 | 深度 5 独立复核，#11 相对 A/B 冷轮 +19.20% / +19.22%，重复 +15.80% / +8.02% | 首轮重复 −74.80%，两条截断。复核 750/742/742。#18 是防死锁依赖。与 #12 组合另有重复 +3.40%、P90 +2.17% |
| [#3166](https://github.com/sgl-project/sglang-torchtpu/pull/3166) 配 [#3163](https://github.com/sgl-project/sglang-torchtpu/pull/3163)、[#3164](https://github.com/sgl-project/sglang-torchtpu/pull/3164) | 缓冲 KV 恢复至 2.807M，配合 D 保留前缀等改动历史同场 **+20.2%** | 组合归因。原版缓冲反而损失约三分之一吞吐 |
| [#113](https://github.com/alisachen-google/sglang-torchtpu/pull/113)、[#114](https://github.com/alisachen-google/sglang-torchtpu/pull/114)、[#116](https://github.com/alisachen-google/sglang-torchtpu/pull/116)，跳过已有 FULL 或避免重复拷贝 | #113 观测 1 次少搬 538 页，#114 在 3 次少搬 1,575 页。#116 测得搬运字节 **−37.14%** | 样本稀少。#116 整组总量 −2.98%，正确数少 9。先记录能实际进入分支的次数。[搬运复盘](PP8_KV_MOVES_DEC31_ZH.md) |
| [#106](https://github.com/alisachen-google/sglang-torchtpu/pull/106#issuecomment-8296488090) 配 [#110](https://github.com/alisachen-google/sglang-torchtpu/pull/110#issuecomment-8296488578)，D 端 KV 读环 | 4 行 Q8、524,288 token，正反两序墙钟 **−1.56% / −0.76%**，核内 −0.82% / −0.78%，两序输出、辅助结果、KV 哈希一致 | 全形状墙钟中位数 −1.10% / +0.25%。只值得对长 KV 分桶复验 |
| [#157](https://github.com/alisachen-google/sglang-torchtpu/pull/157#issuecomment-8296487565)，D 端相邻 KV 槽回填 | 8 行 Q4、131,071 token，核内 **−0.43% / −0.42%** | 墙钟 −0.39% / +0.18%，常见的 4 行 Q8 不能据此提速 |
| [#190](https://github.com/alisachen-google/sglang-torchtpu/pull/190#issuecomment-8296487064)，PP 页边界裁剪 | 4,096 查询、65,792 前缀，墙钟 **−3.55%**，SWA **−25.98%** | **禁止接入当前实现**。隐藏状态仅 24/64 一致，KV 仅 232/512 一致。已停反序和线上测试。[逐形状](PP8_PP_MICRO_JAN02.csv) |

[#4](https://github.com/alisachen-google/sglang-torchtpu/pull/4)、[#5](https://github.com/alisachen-google/sglang-torchtpu/pull/5)、[#15](https://github.com/alisachen-google/sglang-torchtpu/pull/15)、[#18](https://github.com/alisachen-google/sglang-torchtpu/pull/18)、[#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49) 等重试、完成投票、主存预算、发送生命周期和布局适配应分别按功能审查。保留在原栈中不构成独立收益。更宽的静态对照包括 #4、#6–10、#13–23 的单项正负变化，见[原表及后续分组](PP8_STATIC_RESULTS.md)。[实验仓库的 190 个 PR](PP8_REVIEWS_JAN02.csv)提供标题、base、head 和 182 个 PR 的 488 条讨论链接，可按编号搜索，链接数量不表示成功次数。

### 早期配置与固定数据中的额外单点

保留初期对照以便回归。下表前七项来自[早期记录](PP_PREFILL_IMPROVEMENTS.md)及[交接文档](../../handoff/muse-pp-prefill-2026-12-25.md)。requests/s 是每秒完成的请求数，会受长度分布影响，不能换算成同百分比的 token 吞吐。

| 代码、设置或对照 | 该工作点的收益 | 约束与代价 |
|---|---|---|
| `muse-main-pd-pp-budget` 和 `f2eaf5ec5e` | 按芯片池确定推送距离，可覆盖 12.6M → 约 21M token。另扩 P 主存池至 13.7M 后 CC64 请求率 **+5.2%** | 覆盖量与吞吐来自两次不同的修改 |
| `comb-g`，`24b407461a` | 在 PP 后面的 D 恢复融合 BF16 草稿，CC64/56 两对请求率 **+7.1% / +5.0%**，PHX 另测 +4.4% | 早期未融合为基线，与最新 #76 的真实采样对照不同 |
| `comb-ix`，`abc8fe21ce` | PHX 将 D 落地限制到 32 MiB 后每芯片总吞吐 **+8.2%**，请求率 +9.0%，停顿日志行 28% → 8% | 早期单对。上表 #21 是从 32 MiB 再向下试 |
| `f671554b98`，D 保留已服务 prompt | 1P1D CC64 请求率 **+7.1%**，总吞吐 **+8.2%**。NAP CC40 请求率 +4.8%，P90 **+15.7%**，TTFT 5.1 → 3.6 秒 | HBM 淘汰后不保证 D 有备份。另两次回载检查 532、528 /720，零失败 |
| `q-kb80 → q-kb80m` | 放宽 D 在传上限并允许 P 跑 32 行，预分配等待 6.8 → 0.2，P90 **+13%**，P50 +8% | 请求率 +1.8%，部分等待移至 P 队列 |
| `ded96a5168` 内两项独立修正 | 分固定开销与页数估计回载耗时，4 对请求率 **+3.1%**。忽略已覆盖提议，15 对请求率 **+1.6%** | 标准误分别 1.1、1.0 个百分点。后者信号小，需检查实际跳过的提议 |
| 提前关闭和 `e77de8beb8` 写入保护 | 历史同场一对请求率 **+2.9%** | 单对组合，不能记作 #3174 独立加速 |
| [#128 单客户端](https://github.com/alisachen-google/sglang-torchtpu/pull/128#issuecomment-8255783493) | R → T，3,766 → 5,190 **+37.80%**，TTFT 3.944 → 2.716 秒，144 份输出哈希相同，698/864 不变 | P90 −0.96%，均有一条触顶。末轮两端设备执行时间接近，主机等待差很大，未触发远端回载。第二个基线 S 只有 49 份输出与 T 一致。不能用于预测在线增幅 |
| [#128 24 客户端](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_EXPERIMENTS_DEC31_ZH.md?plain=1#L194-L209) | N → O，9,156 → 9,650 **+5.39%**，P90 413.43 → 423.41，701 → 702 /864 | 输出吞吐 −9.76%，输出总量 40,668 → 34,810，单个长答案影响显著 |
| [#126 提前检查就绪](https://github.com/alisachen-google/sglang-torchtpu/pull/126#issuecomment-8254431066) | 同量输入输出 YH → YI，4,868 → 5,430 **+11.55%**，TTFT 33.35 → 29.30 秒，逐页检查无错 | 50.66 秒中约 43.78 秒来自第五轮，基线多两条编译记录。固定输出均被截断 |
| [#131 备份摘要](https://github.com/alisachen-google/sglang-torchtpu/pull/131#issuecomment-8256450701) | 逐页核验开启时 6,513 → 6,840 **+5.02%**，关闭后单场 ON → OO **+0.67%** | 前一组 P90 514.36 → 500.90，候选未触发回载。后一组非同时段，P90 448.53 → 408.97 |
| [#109 首个缺页即停](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_EXPERIMENTS_DEC31_ZH.md?plain=1#L217-L227) | 全轮 6,515.57 → 6,595.48 **+1.23%**，743 → 751 /864 | 先后时段，输出 −63.46%，去掉第五轮后总量 −1.01% |
| [#45 单项和 #45 配 #47](https://github.com/alisachen-google/my-tpu-inference/blob/b5081bb752b5e8edcede3edb3fcddca7a47390fc/benchmarks/2026-12-01-musespark-pd-perf-analysis/PP8_STATIC_RESULTS.md?plain=1#L643-L660) | Exos 路由压力组，基线 P90 471.65，单项 516.63 **+9.54%**，组合 523.08 **+10.90%** | 基线、单项和组合的总量 5,257 / 4,661 / 5,229。重复轮正确 613 / 609 / 612，路由决定不能归因到每个分支 |
| [#26 压缩存储](https://github.com/alisachen-google/sglang-torchtpu/pull/26#issuecomment-8201622671) | 实际 payload 约为原先的 84%。重复轮 7,815 → 7,922 **+1.37%**，成功核验 277 页 | 非同时段，P90 322.22 → 297.53。冷轮与重复合计吞吐仅差 0.02%，不作因果归因 |

## 5. 上游 main 的实际移植检查

以 `0436fb454afa59c377eeaff8287bcee322eddb12` 为目标。上游已有 [PP 缓冲机制](https://github.com/sgl-project/sglang-torchtpu/blob/0436fb454afa59c377eeaff8287bcee322eddb12/sglang_tpu/pp_buffered.py)和提前关闭等基础设施。[Muse prefill 目录](https://github.com/sgl-project/sglang-torchtpu/tree/0436fb454afa59c377eeaff8287bcee322eddb12/sglang_tpu/megakernels/muse_megakernel/prefill)有 `spep` 与 `sptp`，缺实验版 `pp`。TP8 子树是 `6f20cac942c9`，测得收益的 v3 树是 `1b3631cb0574`。上游快照中未找到实验用 `SGLANG_TPU_MUSE_PP_PREFILL` 和 `SGLANG_RAIDEN_DECODE_COPY_MIB`，仅复制环境变量无法复现。

- **直接检查通过**。在隔离 Git 索引上，#17、#24、#93、#190、#3104、#3116、#3166 七个单提交补丁分别及按此顺序组合应用成功。组合涉及 26 个文件，修改的 Python 文件可编译。#190 仅在移植检查中通过，设备正确性失败。
- **需要重新移植**。#12、#49、#60、#63、#128 等原补丁在该快照不能直接套用。先确认已存在的等效逻辑及持有 KV 引用的代码，再按功能拆出差异。[37 项检查记录](PP8_MAIN_CHECK_JAN02.csv)使用各 PR 头提交自身的 diff。多提交 PR 标为 `last_commit_only`，例如 #3174 的最后一笔可以应用，不能据此推断整个 PR 的 19 笔都可移植。
- **建议顺序**。先恢复 PP 模型与运行依赖，保持一致的 TP8 与 BF16 草稿，跑通一对 PP/SP+EP 基线。然后分开验证 #3104、#17、#24，前两个查吞吐，后一个按 P90 门槛选工作点。最后单独复测 #83、#128 和 #106 配 #110。单点有效而全局有损的设置按形状或 SLO 选择，默认保留原行为。
- **上线前验证**。核对开关真正触发、零错误和无漏页。静态长前缀、分支、取消、回收和 draft 写入要单测。精确改写要求所有 rank 的输出及有效 KV 相同。改变数值顺序的实现需独立确认准确率、接受率与允许的数值误差。再做同集群同时间、同输入及同配置的一小时 A/B 与换序复测，同时披露完整窗口、共同窗口、总吞吐、输出、P90、TTFT 和付费芯片数。
