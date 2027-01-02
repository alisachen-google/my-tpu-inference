# Muse Spark PP8 P/D · 每 50 档的最高吞吐与代码清单

2027-01-02 09:04 UTC　·　[CDK 成本看板](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-98daa381-510e-4d1f-8641)　·　[12 个作业的代码与参数](PP8_CURVE_STACKS_JAN02.csv)　·　[226 个 draft 的去留和评论链接](PP8_PR_DECISIONS_JAN02.csv)

**评审先看 [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63#issuecomment-8303451720) 和 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8303450632)。** 这两项在入选点上实际使用，且各自有单项服务对照支持至少一个性能指标。另有 27 项涉及基础实现、移植或依赖，逐一核对目标分支后取缺少的部分。其余 197 项按这次复现目标排除。没有单项改动能直接认领整条曲线的收益。

[SP+EP 的历史收益和 15 个高吞吐点](SPEP_PR_DECISIONS_JAN02_ZH.md)单独记录。下表和 226 个 PR 的分级只回答 PP8 的复现需求。例如 #3116 与 SP+EP 的每个入选点有关，在 PP8 的清单里仍然排除。

[入选点的批次分布、同步写出和验证顺序](PP8_SHAPE_MIX_JAN02_ZH.md)　·　[候选镜像与验证](PP8_IMAGES_JAN02_ZH.md)

## 13:25 UTC 再核对的 11 个草稿

[当前头提交、目标分支和各 PR 的实测评论](PP8_REVISION_CHECK_JAN02.csv)。复核了原清单内的 8 个 PR，另列之后的 #194、#3282 和 #3283。原来 226 行的快照和 12 个入选点保持不变。当前分支头不等于历史实际运行代码。0 个入选点表示这批点的复现不依赖该改动，不能证明在其他配置上没有价值。

| 用途 | 现在的取舍 | 可归因的证据 |
|---|---|---|
| 性能候选 | 先看 [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) 和 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17) | 分别有交互速度和吞吐改善的单项对照，反例与适用条件见下文 |
| 服务依赖和实验 | [#32](https://github.com/alisachen-google/sglang-torchtpu/pull/32) 保留作对照。下一组只切换到 [#45](https://github.com/alisachen-google/sglang-torchtpu/pull/45)。[分段估算迁移成本的 #194](https://github.com/alisachen-google/sglang-torchtpu/pull/194) 排第二 | [#32 和 #45 的镜像及 HTTP 决策](PP8_IMAGES_JAN02_ZH.md)已验证。[#194 的离线选择](PP8_COLD_RETURN_JAN02_ZH.md)比 #45 多改变 20 次，仅多碰到 1 次原目的地零命中 |
| 本轮跳过 | #47、#145、#171 | [相同负载回放](PP8_REHOME_JAN02.csv)中改动更多，对原目的地零命中的覆盖接近或少于 #45 |
| 提交配方 | [#3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281) 保留在 Muse 专用目录 | [单机合成回载](PP8_IMAGES_JAN02_ZH.md)通过。真实接受、输出与端到端吞吐仍待验证 |
| 诊断 | [#3282](https://github.com/sgl-project/sglang-torchtpu/pull/3282) 和 [#3283](https://github.com/sgl-project/sglang-torchtpu/pull/3283) 只用于测试 | [完整八组结果](PP8_RPA_LOOP_JAN02_ZH.md)包含正负两类样本。尚无需要为性能合入的服务路径 |

## 哪些点决定取舍

在看板的 `alisachen-muse-tpu7x-pd-frontier-pp8-prefill` 数据源里，按原始 P90 速度划分左闭右开的 50 token/s 区间。每档按每有效芯片总吞吐降序取前两名，总量相同先取 P90 较高者，再按作业 ID 排序。按看板同一 TPU7x 单价计算，每美元吞吐的排序相同。只比较 PP8 P/D，不混入 AGG、SP+EP、静态回放或短测。

91 个作业中，7 个不足 3,599 秒。其余 84 个的 `records_error_dropped` 均为零，仍可有收尾取消。按看板整条曲线选点，不先做 Pareto 过滤，也不分集群各取两名。跨集群排名只用于选择复现对象。性能归因使用同集群的对照。450 至 550 没有合格作业，599.60 仍属于 550 至 600 档。

总量和输出分别为输入加生成、仅生成的 token/s/有效芯片。P90 为每用户的交互速度，越高越好。CC 为客户端并发数，cap 为单个 D 的运行上限，宽度包含锚点。名次后的分母是该区间的合格作业数。

| P90 区间 · 名次 | P90 | 总量 | 输出 | 集群 · 配比 | CC / cap / 宽度 | 运行版本 | 作业 |
|---|---:|---:|---:|---|---|---|---|
| [150, 200) · 1/18 | 181.12 | **38,747** | 305.84 | West8 · 1P2D | 80 / 14 / 4 | `b541bcecd9` | [j-89b83116-a44b-480e-b89b](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-89b83116-a44b-480e-b89b) |
| [150, 200) · 2/18 | 195.27 | **38,154** | 305.81 | West8 · 1P2D | 88 / 12 / 4 | `b9836dfa27` | [j-7f678a9c-8a87-4c28-8426](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7f678a9c-8a87-4c28-8426) |
| [200, 250) · 1/7 | 237.77 | **38,333** | 298.91 | West8 · 1P2D | 90 / 8 / 4 | `7d625e9483` | [j-4f019351-a76b-44c4-b1c3](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4f019351-a76b-44c4-b1c3) |
| [200, 250) · 2/7 | 249.40 | **37,106** | 284.51 | West8 · 1P2D | 80 / 8 / 4 | `7d625e9483` | [j-b07c9ecd-d79b-48e6-ae0c](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-b07c9ecd-d79b-48e6-ae0c) |
| [250, 300) · 1/17 | 250.39 | **38,340** | 294.05 | West8 · 1P2D | 80 / 8 / 4 | `476759ddb2` | [j-4ca4689d-ae00-402f-8248](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4ca4689d-ae00-402f-8248) |
| [250, 300) · 2/17 | 251.10 | **37,227** | 286.76 | West8 · 1P2D | 80 / 8 / 4 | `94cf4849a3` | [j-746f5b14-1280-4f3b-9867](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-746f5b14-1280-4f3b-9867) |
| [300, 350) · 1/34 | 336.71 | **32,524** | 217.11 | West8 · 1P2D | 66 / 4 / 8 | `f24975be07` | [j-78a3aea2-ff4b-4d0b-b1bf](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-78a3aea2-ff4b-4d0b-b1bf) |
| [300, 350) · 2/34 | 334.10 | **32,248** | 215.99 | West8 · 1P2D | 66 / 4 / 8 | `7d625e9483` | [j-e4580164-fa3c-4703-a0d6](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e4580164-fa3c-4703-a0d6) |
| [350, 400) · 1/6 | 361.59 | **27,221** | 208.88 | Exos · 1P3D | 80 / 4 / 8 | `7d625e9483` | [j-0111413c-03e3-4bd5-bb6a](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-0111413c-03e3-4bd5-bb6a) |
| [350, 400) · 2/6 | 350.98 | **27,139** | 176.04 | Exos · 1P2D | 62 / 3 / 8 | `fa35cc2074` | [j-5b90ba69-8e88-4826-9255](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5b90ba69-8e88-4826-9255) |
| [400, 450) · 1/1 | 444.86 | **23,365** | 151.22 | West8 · 1P3D | 64 / 2 / 8 | `7d625e9483` | [j-853eb555-0e3a-46a7-8951](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-853eb555-0e3a-46a7-8951) |
| [550, 600) · 1/1 | 599.60 | **14,173** | 89.18 | West8 · 1P3D | 36 / 1 / 8 | `b541bcecd9` | [j-5d0710bd-3dbf-4b93-9dc1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5d0710bd-3dbf-4b93-9dc1) |

## 复现只需追踪七个版本

| 版本 | 入选数 | 相对父版本的关键变化 |
|---|---:|---|
| `b541bcecd9` | 2 | 从 [#3170](https://github.com/sgl-project/sglang-torchtpu/pull/3170) 的共同祖先 `ded96a5168` 出发。PP8、旧 TP8、stickyproxy。加入提前交接与写入保护、队首让行、分支重试、释放 P 末站不用的草稿权重、深流水线、哈希、按主机分配预算和防死锁 |
| `b9836dfa27` | 1 | 在 `b541bcecd9` 加入 MiniLB 路由移植 `4458e332fd` 和 `4c7315b526`、IPv6 修正及单 P 有界等待 |
| `476759ddb2` | 1 | 在 `b9836dfa27` 上移植 [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) 的 v3 TP8 主模型。250–300 档第一名用的是此版，尚未加入 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17) |
| `94cf4849a3` | 1 | 从 `476759ddb2` 直接加 [#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49)，沿用目标模型的草稿 KV 精度，按 8 个 D rank 布局。此支没有 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17) |
| `7d625e9483` | 5 | 从 `476759ddb2` 加 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17)，D 的元数据行数覆盖实际预留的传输行。是最多入选点共用的版本 |
| `f24975be07` | 1 | 在 `7d625e9483` 后有 `f62a19dd4f` 和准入计费代码。[#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24#issuecomment-8303452770) 与 [#44](https://github.com/alisachen-google/sglang-torchtpu/pull/44) 的配置均为零，按此次复现目标可省去这两项策略。原数值仍归原版本 |
| `fa35cc2074` | 1 | 从 `7d625e9483` 经 [#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49) 的另一移植 `fefe1f2755`、[#115](https://github.com/alisachen-google/sglang-torchtpu/pull/115) 计数、[#128](https://github.com/alisachen-google/sglang-torchtpu/pull/128) 与 [#60](https://github.com/alisachen-google/sglang-torchtpu/pull/60) 的权重释放。仅 350.98 用此版，D 的 SWA/FULL 比例 1/64。计数器只用于观测 |

**P 端共用一棵 kernel 代码树。** 12 个点的 `prefill/pp` 子树都是 `2314e242067`。P 和 D 均使用 LPF，P 上限 32、8,192 token 分块、异步深度参数 5，8 个 stage 的层数是 8、8、8、8、8、8、8、6。交接使用缓冲、提前关闭、队首最多让行 3 次。D 落地拷贝 32 MiB，传输请求限流关闭。两个基于 `b541bcecd9` 的点用 stickyproxy，8 个 West8 点用 stickyproxy 加 MiniLB，2 个 Exos 点用 MiniLB。

**D 端有两棵目标模型代码树。** P90 181.12、195.27、599.60 为 `46b5df1cdc1`，其余 9 个为 `1b3631cb057`。草稿权重均为 BF16。251.10 和 350.98 使用继承目标精度的草稿 KV，其余 10 个为 BF16 草稿 KV。测速均使用模拟接受，宽度 4 对应 3.06，宽度 8 对应 4.05。历史测速不证明输出等价，也不授权在新提交中改变草稿精度。

## 哪两个 PR 有较强的性能证据

| PR | 入选点上的使用证据 | 同集群独立对照与局限 |
|---|---|---|
| [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63#issuecomment-8303451720) 主模型 TP8 | 9/12，包括 250–300 档两名。保持 PP8 prefill，变更 D 目标实现 | [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63#issuecomment-8303150812) 的 CC80 匹配结果中，437 个等长且占用相近的响应 P90 223.73 → 251.56（**+12.44%**），主模型加权步耗时 6.630 → 6.149 ms。整场总量 +6.34%，共同 479 秒总量排序反转。只认交互改善，移植前检查目标分支是否已含等效代码和数值差异 |
| [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8303450632) D 传输元数据 | 7/12，7 个点都实际超过旧上限。361.59 的 1P3D 旧上限每 D 8 个，实测峰值 18，10,182 个采样 D 秒中有 4,793 个超过 8 | [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8191357569) 的 CC96、cap 8 试验总量 28,857 → 29,882（**+3.55%**），输出 +4.80%，P90 249.80 → 249.44。West8 CC80 [反例](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8215642112)为 38,340 → 37,106。按队列压力复测 |

#17 按每个 D 的 TP0 在途队列记录复核。对计分开始后的前 3,600 秒，逐个 D 取每个有采样的 UTC 秒内最大在途数，再与旧上限 2 × cap 比较。未采样的秒不进入分母。超过旧上限只证明使用了新增容量。上表的百分比来自单独对照，不能直接当成 12 个点各自的增幅。

## 复现涉及的代码

前两行有独立指标支持。其余 27 行用于定位同源实现、依赖与条件分支，**不能按行数直接开合并清单**。“涉及点数”表示相关版本或配置在 12 个作业中的覆盖数，条件分支不保证逐次触发。实现列是实验版本中的定位提交。短编号来自个人实验仓库，四位编号来自上游 `sglang-torchtpu`。基础 PP8、TP8 与路由还需核对其他作者的 [#3020](https://github.com/sgl-project/sglang-torchtpu/pull/3020)、[队首让行 #3104](https://github.com/sgl-project/sglang-torchtpu/pull/3104) 和 [D 亲和 #3098](https://github.com/sgl-project/sglang-torchtpu/pull/3098) 对应的实现，不能重复计算收益。

| Draft | 涉及点数 | 实验实现 | 为什么保留或参考 |
|---|---:|---|---|
| [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17) | 7 | `7d625e9483` | D 传输元数据扩容。7 个点全部实际超过原上限，保留。独立对照有负例。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/17#issuecomment-8303450632) |
| [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) | 9 | `476759ddb2` | 9 个点使用 v3 TP8 目标模型。独立证据支持匹配条件下的交互提升。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/63#issuecomment-8303451720) |
| [#4](https://github.com/alisachen-google/sglang-torchtpu/pull/4) | 12 | `7f1c394795` | P 正在写出时重新取回分支，避免把未完成的备份当成已持有。保留正确性检查。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/4#issuecomment-8181147371) |
| [#5](https://github.com/alisachen-google/sglang-torchtpu/pull/5) | 12 | `26d83f8364` | 提前关闭的 KV 在结果到达前投票。仅复用运行时代码和测试 4bdc541b18，后续测试变更未纳入。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/5#issuecomment-8181148077) |
| [#11](https://github.com/alisachen-google/sglang-torchtpu/pull/11) | 12 | `21bd3153d3` | 所有入选点均配置异步深度 5。保留允许流水线继续派发的实现，单测有反例。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/11#issuecomment-8302968462) |
| [#12](https://github.com/alisachen-google/sglang-torchtpu/pull/12) | 12 | `c73561cf6d` | D 端只对到达的 prompt 数组计算一次哈希。单独服务观察不足以确认稳定增量。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/12#issuecomment-8302969567) |
| [#15](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | 12 | `6d2547def6` | 按主机总预算划分各 rank 的 offload 存储。使用每 rank 平均 75 或 60 GiB，配 12 页。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/15#issuecomment-8302970663) |
| [#18](https://github.com/alisachen-google/sglang-torchtpu/pull/18) | 12 | `b541bcecd9` | 保留提前发送的结果到控制槽复用，避免循环等待。作为正确性保护。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/18#issuecomment-8167160579) |
| [#31](https://github.com/alisachen-google/sglang-torchtpu/pull/31) | 10 | `077029f1e5` | 保留 IPv6 地址修正。代码在这些版本里，是否需要取决于地址族。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/31#issuecomment-8174795569) |
| [#32](https://github.com/alisachen-google/sglang-torchtpu/pull/32) | 10 | `b9836dfa27` | MiniLB 早期单 P 等待实现。只确认路由版本和启动策略，未证明每个点实际等待。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/32#issuecomment-8175789415) |
| [#49](https://github.com/alisachen-google/sglang-torchtpu/pull/49) | 2 | `94cf4849a3/fefe1f2755` | 两个点沿用目标模型的 FP8 草稿 KV 布局，按 8 个目标 rank 传输。草稿权重仍为 BF16。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/49#issuecomment-8221591702) |
| [#60](https://github.com/alisachen-google/sglang-torchtpu/pull/60) | 1 | `fa35cc2074` | 在 350.98 的集成版本释放 TP8 覆盖的 D 权重。无单项正收益证据。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8262345733) |
| [#128](https://github.com/alisachen-google/sglang-torchtpu/pull/128) | 1 | `f3e45a21e0` | 在 350.98 的集成版本释放已打包的 P 权重。真实日志有释放记录，单点线上收益未知。 [验证](https://github.com/alisachen-google/sglang-torchtpu/pull/128#issuecomment-8257208154) |
| [#2767](https://github.com/sgl-project/sglang-torchtpu/pull/2767) | 12 | `2250ea87da` | #3167 中的备份同步优化，保留同一份实现。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/2767#issuecomment-8303061474) |
| [#2815](https://github.com/sgl-project/sglang-torchtpu/pull/2815) | 12 | `f54d7dc2af` | #3167 中的写入边界保护，保留同一份实现。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/2815#issuecomment-8303059122) |
| [#2816](https://github.com/sgl-project/sglang-torchtpu/pull/2816) | 12 | `60c51bdaa6` | #3167 中的滑窗备份，保留同一份实现。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/2816#issuecomment-8303060348) |
| [#2817](https://github.com/sgl-project/sglang-torchtpu/pull/2817) | 12 | `35b9d585fb` | #3167 中的窗口保留策略。历史 SP+EP 增量不能转给 PP。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/2817#issuecomment-8303057932) |
| [#3155](https://github.com/sgl-project/sglang-torchtpu/pull/3155) | 10 | `114ba0802f` | MiniLB 路径有同类连接保活，移植前检查现成实现。不计独立的吞吐提升。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3155#issuecomment-8303024862) |
| [#3156](https://github.com/sgl-project/sglang-torchtpu/pull/3156) | 12 | `48d4fb3ec7/162ba5de31` | P 和 D 都用有界 LPF。按实际实现复现，勿套用无限制 LPF 的结果。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3156#issuecomment-8303019236) |
| [#3160](https://github.com/sgl-project/sglang-torchtpu/pull/3160) | 12 | `5df3a9ea79` | P/D launcher 的早期基础。PP8 还需 #3170 的 PP 配置和 DFlash 支持。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3160#issuecomment-8303028125) |
| [#3163](https://github.com/sgl-project/sglang-torchtpu/pull/3163) | 12 | `9cc8d013cd/2308126207` | 分段落地和回载的代码来源。所有入选点的单次拷贝配置均为 32 MiB。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3163#issuecomment-8303021376) |
| [#3164](https://github.com/sgl-project/sglang-torchtpu/pull/3164) | 12 | `ac6dcbe5d3` | 分站划分主机预算，P 的总配置为 80 或 64 GiB。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3164#issuecomment-8303031411) |
| [#3165](https://github.com/sgl-project/sglang-torchtpu/pull/3165) | 12 | `bd38f84181` | 分块预填充与短请求共享一步的调度路径。单独收益待确认。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3165#issuecomment-8303032426) |
| [#3166](https://github.com/sgl-project/sglang-torchtpu/pull/3166) | 12 | `4936a4b42f` | 按各站交接容量预留页。已启用 buffered handoff。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3166#issuecomment-8303020251) |
| [#3167](https://github.com/sgl-project/sglang-torchtpu/pull/3167) | 12 | `e5dcbcc680/f3cbeafb5f` | 写回、提前腾页与可恢复滑窗。已包括 #2767、#2815、#2816 和 #2817，避免重复合入。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3167#issuecomment-8303033670) |
| [#3168](https://github.com/sgl-project/sglang-torchtpu/pull/3168) | 12 | `089867acd9/64fdf6c3c0` | 卸载和回载时携带草稿滑窗，属于正确性依赖。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3168#issuecomment-8303034757) |
| [#3169](https://github.com/sgl-project/sglang-torchtpu/pull/3169) | 12 | `4fcd57e3ca` | 推送、回载与传输页上限的基础路径。PP 的后续实现见 #3170。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3169#issuecomment-8303035904) |
| [#3170](https://github.com/sgl-project/sglang-torchtpu/pull/3170) | 12 | `ded96a5168` | 集成基线的代码参考。共同祖先之上有额外改动，整包不建议合并。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3170#issuecomment-8303022445) |
| [#3174](https://github.com/sgl-project/sglang-torchtpu/pull/3174) | 12 | `e77de8beb8` | 等待最后一站的草稿 KV 写完再交接，保留保护条件。 [验证](https://github.com/sgl-project/sglang-torchtpu/pull/3174#issuecomment-8181118667) |

## 复核边界

- [#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24#issuecomment-8303452770) 的 388.95 仍是偏好高交互时的可选配置，但在 350–400 档按吞吐落选。[#83](https://github.com/alisachen-google/sglang-torchtpu/pull/83#issuecomment-8303453814) 的 307.34、[#3172](https://github.com/sgl-project/sglang-torchtpu/pull/3172#issuecomment-8303455002) 的独立短测、[#21](https://github.com/alisachen-google/sglang-torchtpu/pull/21) 的 24 MiB 配方和 [#3157](https://github.com/sgl-project/sglang-torchtpu/pull/3157) 的传输限流同样不进入本轮清单。排除项只代表复现这 12 个点无需单独取用。
- 版本取自作业记录、实际启动配置和 Git 子树。主机入口和集成代码有移植，版本 SHA 未必能在公开仓库直接拉取。附表的 `review_head` 为评审时的 draft 版本。`implementation` 为选中作业使用的同源提交或路径。`scope_jobs` 是受影响的候选作业范围。旧实验观察只供追溯。
- 发布时 Muse 专用启动入口在 [#3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281) 对应的 [专用目录](https://github.com/alisachen-google/sglang-torchtpu/tree/2a5702cc22f295198cc5eb9ad48b0d581e093ed2/benchmark/tpu/recipe/configs/muse_spark/pp8_agentx_1p2d)，目标为 `musespark_submission_v3`。该配方和 [#3280](https://github.com/sgl-project/sglang-torchtpu/pull/3280) 均晚于选中作业，不能回填这些成绩。当前还缺正式镜像上的独立对照、真实输出验收和 CI。
- 在此目录运行 `python3 repro/pp-handoff/perreq/pp8_curve_top2.py` 可复算分档、排名、作业与代码树。输入为 [82 个历史整小时](PP8_HOURS_JAN02.csv)、[新增两个 PP8 整小时](PP8_CC76_JAN02.csv)和[代码树](PP8_TREES_JAN02.csv)。脚本不依赖云端访问。CDK 启动命令与设备日志另外核对，未在仓库保存原文。
