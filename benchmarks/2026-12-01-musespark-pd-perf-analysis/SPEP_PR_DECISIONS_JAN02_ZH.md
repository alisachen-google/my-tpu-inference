# SP+EP 的历史收益和 AgentX 复现清单

[先看 PP8 的主清单](PP8_PR_DECISIONS_JAN02_ZH.md) · [SP+EP 15 个点的代码与配置](SPEP_CURVE_STACKS_JAN02.csv) · [全部 103 个候选](SPEP_SHEET_JAN02.csv) · [复算排名](repro/pp-handoff/perreq/spep_curve_top2.py)

2027-01-02 UTC。PP8 仍是提交优先项。SP+EP 单独保留 **#2817 的服务收益和 #3116 的前向收益**。#2655 已合入上游，复现时核对实现即可。#3157 在旧限流配置确有收益，所选 15 个点都没有启用那套长短分槽策略。没有把历史收益叠加到当前曲线。

## 哪些 PR 有用

| 优先级与实现 | SP+EP 成绩和证据边界 | 用在 PP8 上的判断 |
|---|---|---|
| 先保留 [#2817](https://github.com/sgl-project/sglang-torchtpu/pull/2817#issuecomment-8303057932) 的滑窗保护 | 15/15 配置了两个开关。1P1D、48 并发，29,893 → 31,082（+4.0%），P90 106.0 → 109.0，平均 TTFT 5.88 → 4.71 s。已有 FULL 却无法复用的量从 3.43M 降到 0.87M。56 并发的较早版本 +3.3%，P90 102.8 → 101.6。两组都同时切换两个开关 | PP8 已有同源实现，见 [#3167](https://github.com/sgl-project/sglang-torchtpu/pull/3167#issuecomment-8303033670)。保留共同有效的 FULL/SWA 边界。不能再给 PP8 加算 4% |
| SP+EP 专用 [#3116](https://github.com/sgl-project/sglang-torchtpu/pull/3116#issuecomment-8303037135) 专家摆放 | 15/15 显式指定表，所有 62 层的 256 个专家槽位与该 PR 一致。最忙 rank 相对均值 1.53 → 1.07 倍。8,192 行前向 439.0 → 363.9 ms（−17.1%），4,096 行 223.5 → 201.3 ms（−9.9%）。整小时 +1.5% 的对照是 SP+TP，不能算作摆放的独立收益 | PP8 每站执行本地层，无法直接复用跨 rank 专家摆放。可借鉴它的实测负载分布方法。三条真实 prompt 的功能检查不足以证明提交精度 |
| 已合入 [#2655](https://github.com/sgl-project/sglang-torchtpu/pull/2655) 的 ragged all-to-all 和融合 GMM | 与旧 SP+EP 相比，8,192 行、空上下文的 Anvil 单步耗时约 −41%。实际服务中，未加摆放表的 SP+EP 相对 SP+TP 前向中位数在 8,192 / 4,096 行分别 −7.5% / −13.2%，48 并发端到端未同步上升 | 仅作为 SP+EP 基础，见[服务设备测量](README.md) |
| 共享卸载 [#3168](https://github.com/sgl-project/sglang-torchtpu/pull/3168#issuecomment-8303034757) 及其依赖 | 15/15 设置 P 向 D DRAM 卸载。早期 1P1D、56 并发，整套卸载 27,919 → 32,429（+16.2%），P90 87.3 → 120.3，原记录有 5 / 4 错误。1P2D、96 并发 +26.7%，两个作业都有较多错误。单独搬运草稿滑窗的增益未知 | PP8 需支持草稿窗口与完整 KV 一起恢复。只记录功能和组合收益，保留错误信息 |
| 共享调度 [#3156](https://github.com/sgl-project/sglang-torchtpu/pull/3156#issuecomment-8303019236) | 11/15 使用有界 LPF。早期严格长请求优先在 56 并发总量 +12.4%，请求率仅 +0.3%，输入长度 +12.2%，P90 135.5 → 132.7。CDK 的错误丢弃字段为 1 / 92，未入榜 | 保留有界版本作为复现参数。严格排序收益不能转给它 |
| 历史可选 [#3157](https://github.com/sgl-project/sglang-torchtpu/pull/3157#issuecomment-8303018081) | 1P1D、64/72 并发、短 12 长 3、7,168 分界。八对同小时总量均值 +5.3%，标准误 1.5 个百分点，范围 −0.5% 至 +10.7%。五对 72 并发 +6.2%，三对 64 并发 +3.8% | 后期 11 点传输上限为 0，早期 4 点用单一上限 12。PP8 入选点也都关闭限流。仅在重新启用限流时复验 |
| 弱证据 [#3158](https://github.com/sgl-project/sglang-torchtpu/pull/3158#issuecomment-8303025859) 保留 D 主机副本 | 13/15 的代码有该提交。1P2D、48 并发，25,438 → 25,997（+2.2%），P90 270.6 → 270.1。另一个 1P1D 48 并发 +1.7%，P90 131.0 → 136.4。两组均跨日 | 记录有利的单点，不能据此确认独立提升 |
| 共享 D 内核 [#3020](https://github.com/sgl-project/sglang-torchtpu/pull/3020) 的早期版本 | 同一小时的两组 2,700 s SP+EP 对照，1P1D、64 并发，旧版 36,091 / 36,147，版本 910da546cb 为 38,056 / 37,993。总量 +5.3%，P90 +7.4% | 5/15 入选点含 [fork #63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) 的较新 D 树。这里测的是早期版本，不能给 #63 重复记功 |

**还要保留哪些依赖。** 15 个作业的 P 配置都启用 [#2767](https://github.com/sgl-project/sglang-torchtpu/pull/2767#issuecomment-8303061474) 的写入边界判断。其单项计时来自 TP8，不能套给 SP+EP。[#2815](https://github.com/sgl-project/sglang-torchtpu/pull/2815#issuecomment-8303059122) 记录局部等待缩短，[#2816](https://github.com/sgl-project/sglang-torchtpu/pull/2816#issuecomment-8303060348) 保护仅设备持有的滑窗，单独未见吞吐增量。[#3159](https://github.com/sgl-project/sglang-torchtpu/pull/3159#issuecomment-8303027029) 的 EP 权重释放出现在 11 个入选作业中，缺独立性能证据。[#3163](https://github.com/sgl-project/sglang-torchtpu/pull/3163#issuecomment-8303021376) 分段搬运的 PP 结果也不能套给 SP+EP。以上均不要求原样合并整条 [#3170](https://github.com/sgl-project/sglang-torchtpu/pull/3170#issuecomment-8303022445) 分支。

## 按同一规则选出的 SP+EP 作业

[CDK 看板](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-98daa381-510e-4d1f-8641) 的 `alisachen-muse-tpu7x-pd-frontier-spep-prefill` 数据源。103 个作业中 38 个不足 3,599 秒，另 14 个错误丢弃计数不为零。其余 51 个按未取整的 P90 每 50 token/s 分一档，各档按总 token/s/有效芯片取前两名。与 PP8 相同，先按吞吐，再按 P90 降序、作业 ID 升序。空档不补点。每档排名只选复现对象，不给跨集群和跨时段的差异作因果解释。

| 档位和排名 | P90 | 总吞吐 | 输出吞吐 | 集群 · 角色 | 并发 / D 上限 / 验证宽度 | 版本 | 作业 |
|---|---:|---:|---:|---|---|---|---|
| [100, 150) · 1/3 | 143.02 | 34,959 | 235.50 | GSC · 1P1D | 48 / 16 / 4 | `1cfe8e1b81` † | [j-01e5e15d-747b-48ff-987e](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-01e5e15d-747b-48ff-987e) |
| [100, 150) · 2/3 | 136.45 | 34,576 | 232.91 | GSC · 1P1D | 48 / 16 / 4 | `613c70cca2` † | [j-aa48c6a4-75da-47a9-9759](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-aa48c6a4-75da-47a9-9759) |
| [150, 200) · 1/18 | 176.25 | 38,757 | 293.57 | Test · 1P2D | 80 / 16 / 4 | `4bdc541b18` | [j-c08c6724-3f0d-414a-8719](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c08c6724-3f0d-414a-8719) |
| [150, 200) · 2/18 | 189.50 | 38,451 | 289.18 | West8 · 1P2D | 80 / 12 / 4 | `4bdc541b18` | [j-0c9d3ddd-b392-41cb-8f32](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-0c9d3ddd-b392-41cb-8f32) |
| [200, 250) · 1/3 | 200.06 | 36,263 | 274.86 | West8 · 1P2D | 80 / 10 / 4 | `b541bcecd9` | [j-8fb26f5f-688e-4b45-a39d](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8fb26f5f-688e-4b45-a39d) |
| [200, 250) · 2/3 | 200.34 | 36,218 | 272.32 | Test · 1P2D | 80 / 10 / 4 | `b541bcecd9` | [j-89c5109c-46a7-45fe-abaf](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-89c5109c-46a7-45fe-abaf) |
| [250, 300) · 1/9 | 265.01 | 35,650 | 266.11 | West8 · 1P2D | 80 / 8 / 4 | `94cf4849a3` | [j-54b92f3e-7ab8-41f1-ac38](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-54b92f3e-7ab8-41f1-ac38) |
| [250, 300) · 2/9 | 265.65 | 34,264 | 245.87 | West8 · 1P2D | 76 / 6 / 4 | `b9836dfa27` | [j-b7d53feb-4667-462e-bf88](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-b7d53feb-4667-462e-bf88) |
| [300, 350) · 1/11 | 345.24 | 33,720 | 220.44 | West8 · 1P2D | 66 / 4 / 8 | `94cf4849a3` | [j-92c6ca9a-ebb2-4eaf-a545](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-92c6ca9a-ebb2-4eaf-a545) |
| [300, 350) · 2/11 | 304.87 | 32,796 | 234.74 | Exos · 1P2D | 84 / 5 / 8 | `fefe1f2755` | [j-5d1aea85-0ed7-4a53-886c](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5d1aea85-0ed7-4a53-886c) |
| [350, 400) · 1/4 | 352.42 | 28,223 | 179.35 | West8 · 1P2D | 60 / 3 / 8 | `94cf4849a3` | [j-c7c0fe5d-c07d-4054-a557](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c7c0fe5d-c07d-4054-a557) |
| [350, 400) · 2/4 | 350.38 | 28,094 | 189.87 | Exos · 1P2D | 76 / 4 / 8 | `fa35cc2074` | [j-cd51cd14-b3bf-42a0-8366](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-cd51cd14-b3bf-42a0-8366) |
| [400, 450) · 1/2 | 407.20 | 18,638 | 108.11 | GSC · 1P2D | 32 / 2 / 8 | `cdc6c546b8` ‡ | [j-6750b1c6-062d-4ca8-be12](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-6750b1c6-062d-4ca8-be12) |
| [400, 450) · 2/2 | 413.60 | 7,836 | 58.18 | GSC · 1P1D | 16 / 1 / 8 | `cdc6c546b8` ‡ | [j-be2fde6f-b828-4448-9ff6](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-be2fde6f-b828-4448-9ff6) |
| [550, 600) · 1/1 | 578.82 | 14,948 | 93.28 | West8 · 1P3D | 36 / 1 / 8 | `b541bcecd9` | [j-677dbbcd-0922-4a27-96db](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-677dbbcd-0922-4a27-96db) |

11 个版本号来自作业台账，† 两个来自启动记录，‡ 两个根据启动目录和分支记录推断，须以归档源码复核。CSV 的 `*_ancestor` 仅表示提交包含在历史中。每个作业均已核对 CDK 参数和计分字段。九个版本的 `prefill/spep` 子树相同，专家表 JSON 的内容一致。PR 与运行版本的表文件 Git 对象不同，已解析并逐项比较。D 有三种代码树。历史配方不能直接证明新镜像或提交精度。

## 原始对照索引

- [滑窗保护实验 L 节](LESSONS.md) 的 48 并发为 `j-abadce22-1d2e-4729-8dba` 和 `j-b60c6f3f-8ed8-43b9-ba0c`，56 并发为 `j-17ff2577-9b8b-418a-9660` 和 `j-c1d979e8-2e2d-4ed4-9912`。CDK 错误丢弃分别为 2 / 2 和 3 / 3。48 并发控制组的旧命令记录不完整。只作历史证据。
- [专家摆放](JOURNAL.md) 的整小时结果为 `j-11cec81e-190e-489e-8d5a`。和 SP+TP 的差值包含并行方式变化。
- [卸载、调度与 D 对照](MAIN_PORT.md) 包括 12 月 11 日 `j-f0e0b8b0-5a21-42bb-ad5c` 与 `j-2ffae662-da21-488a-9213`，12 月 14 日 `j-751860b8-de44-4621-95da` 与 `j-7ab945b8-18bf-49cb-9b75`，12 月 19 日 21:52 UTC 的八对分槽复盘，以及 12 月 21 日 16:08 UTC 的 `w3sa0`、`w3sa0b`、`w3k16`、`w3k16b`。
- D 主机保留的两组历史对照为 `j-dc3205a9-a12a-4643-861b` 与 `j-73683b9c-c141-4deb-ac80`，`j-f3907970-07eb-436c-8add` 与 `j-aa48c6a4-75da-47a9-9759`。均未作为同场 A/B。
