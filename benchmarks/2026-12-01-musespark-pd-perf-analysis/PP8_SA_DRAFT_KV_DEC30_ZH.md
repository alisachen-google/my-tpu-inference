# Muse PP8 P/D 的 DFlash2 精度与性能验证

**当前选择是原始 BF16 draft 权重和计算，draft KV 沿用目标模型的 FP8 E4M3。** 这个存储选项符合 [InferenceX 的 draft KV 条款](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/CONTRIBUTING.md#draft-model-precision)。现有证据支持把它作为对照候选，尚不足以把本地改动用于正式提交。当前实测没有显示它能稳定提升整步速度。保留 BF16 KV 作为实测对照。

[布局兼容性 PR 与实测](https://github.com/alisachen-google/sglang-torchtpu/pull/49#issuecomment-8217418406) · [PP8 成本曲线](PP8_VR200_DEC30_ZH.md) · [优化验证索引](PP8_PR_EVIDENCE.md)

## 12 月 30 日更正 · 真实采样需要重测

在[上游 #3223](https://github.com/sgl-project/sglang-torchtpu/pull/3223)和[本分支 #79](https://github.com/alisachen-google/sglang-torchtpu/pull/79)核查中，发现普通注意力路径多算了一次草稿块长度。已提交前缀为 10、块宽为 4 时，实际传给注意力的长度为 18，应为 14。宽度为 8 时，实际为 26，应为 18。旧 KV 槽有可能进入注意力范围。融合步骤直接使用块末尾位置，传入方式不同。修复把普通路径的输入统一为前缀长度，在融合步骤内部仅加一次有效扩展长度。

下文涉及从普通路径切换到融合步骤的 [#76 实验](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8222025124)，保留原始数据以便复核。两组同时改变了可见 KV 范围，因此这些数据暂时无法说明单独融合能提升多少，也不能据此判断精度等价。重测保持原始 BF16 权重和计算、默认 KV，分别核对宽度 4 和 8 的真实接受长度与静态答案。模拟接受长度的 AgentX 曲线不能用于这项精度判断。

## 使用范围

- 采用 [RadixArk 原始 DFlash2](https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2/blob/46c90f412549c472941a68382d91a99e5e6372a0/config.json)。实测权重文件与发布版本 SHA-256 一致，4,887,479,552 个参数均为 BF16。关闭 draft 权重量化与另行融合的 FP8 DFlash2 程序。目标模型的 KV 参数为 `--kv-cache-dtype fp8_e4m3`，省略 draft KV 和 draft 量化参数。在测试版本的 Pallas 路径上，未指定 draft KV 时继承目标设置。两端启动记录和分配日志均已核对。
- [Muse DFlash2 的两条参考配置](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/golden_al_distribution/identities.yaml#L326-L350) 均记录默认 draft 精度、默认 draft KV 和显式 FP8 目标 KV。基线显式指定 BF16 draft KV，仅用于真实接受长度的对照。以参考接受长度驱动吞吐测试时，不能直接把这组显式覆盖当成默认配置。参考值还要与实际的采样方法、验证方法、拓扑、是否自适应相符。
- [提交检查表](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/docs/PR_REVIEW_CHECKLIST.md#L64-L76) 要求服务栈使用指定镜像内的代码。本次使用本地集成版本，单头页面布局依赖 #49。候选词投影共用目标模型输出头，需对照指定镜像的默认加载行为核验。当前缺少已确认的 TPU 基线镜像及不带补丁的部署证明。不得把开发环境用的布局选择变量当成正式提交所需的参数。
- [AgentX 的接受长度验证](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/evals/EVALS.md#speculative-acceptance-gate) 需要在同一评测作业、同一服务器上先跑真实接受长度，随后执行评测。这里分开跑是为了快速筛选。还需在获得授权后完成 [GPQA Diamond](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/evals/EVALS.md#agentic-gpqa-diamond) 的 198 题两轮共 396 次请求，与 GSM8K 在同一次 lm-eval 中复验。两个门槛分别为 80% 和 90%。本页的单项结果不作为正式 SA 成绩。

## 同配置 GSM8K

同一集群、同一集成版本 `94cf4849a3`、1P1D、8 芯片，PP8 预填充、TP8 解码，24 并发，最多 6 个解码请求，验证宽度 4，3 个提议 token。开启 DRAM 卸载、页面检查和真实接受。五样本提示，温度 0，最多生成 16,384 个 token。两组全部请求输入摘要、每题输入长度一致，无错误、无重试。成功尝试参与计分，较早被替换的容器没有发送评测请求。

| 指标 | [BF16 KV](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f76d6890-7a1e-4545-b98b) | [继承 FP8 KV](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-355a058d-c9cf-41ce-8125) |
|---|---:|---:|
| 严格匹配 | 1,292 / 1,319 | 1,290 / 1,319 |
| 正确率 | 97.95% | 97.80% |
| 触及长度上限 | 29 | 20 |
| 若长度截断一律算错 | 1,263 / 1,319 | 1,270 / 1,319 |
| 生成 token | 1,356,836 | 1,211,017 |
| 验证调用 | 388,335 | 351,642 |
| 实际平均接受长度 | 3.4906 | 3.4401 |
| 墙钟秒数 | 631.19 | 583.54 |
| 输出 token/s，全组 | 2,149.65 | 2,075.28 |

严格匹配使用 [固定版本 lm-eval](https://github.com/EleutherAI/lm-evaluation-harness/tree/b315ef3b05176acc9732bb7fdec116abe1ecc476) 与 InferenceX 的请求及适配器。私有归档只保留末次严格匹配字段和摘要。在本地重放该字段进行严格评分，不报告宽松评分。4 题从对变错，2 题从错变对。以题为单位重采样 10 万次，正确率差 −0.152 个百分点，95% 区间 [−0.531, +0.227]。没有证明等价，也没有复现逐字一致的输出。

实际平均接受长度取计数差值，公式为（生成 token 数 − 完成请求数）÷ 验证调用数。FP8 KV 的接受长度下降 1.45%，输出量也少了 10.75%，单看整组用时会高估收益。这里的接受长度来自数学题，不能代替下文的编码题验收。

## Perfetto 和 PJRT

对齐每台解码器 8 路设备轨迹。以主模型启动到下一次主模型启动为一步，使用最后到达的设备时间，保留相邻两步的 draft 与主模型程序都相同且周期低于 50 ms 的样本。两边最常见的主模型程序号都是 13。数字仅在本次构建中有意义。

| 最常用程序 | BF16 KV | 继承 FP8 KV | 差值 |
|---|---:|---:|---:|
| 步数 | 61,403 | 55,761 | |
| 主模型，ms | 8.3155 | 8.3563 | +40.8 μs |
| draft，ms | 0.7478 | 0.7239 | −23.9 μs |
| 其余间隔与提交，ms | 0.1868 | 0.1925 | +5.7 μs |
| 整步，ms | 9.2500 | 9.2726 | +22.6 μs |

把筛选上限改为 25 或 100 ms，整步差值仍约 23 μs。计时含同步，设备和请求长度分布也会影响主模型时间。不能将 +40.8 μs 归因于 draft KV。即使其余时间完全不变，单靠这 23.9 μs 的节省也只够把整步缩短约 0.26%。

TP8 下每个 rank 只有一个 draft KV 头。FP8 需要按字补齐，#49 的生产端也按目的 rank 排列。每层每个 token，P 仍为 4,096 B，单个 D rank 仍为 512 B。D 上滑窗池 411,648 个 token，两组 K 和 V 每项各 0.49 GB。P 的末级 167,936 个 token，两组 K 和 V 每项各 1.60 GB。在这个布局上，缩小标量位宽没有减少实际分配，也没有把每页搬运字节数减半。

## 静态长上下文

[BF16 KV 作业](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-262b2be3-b118-42e0-8d8f) 与 [FP8 KV 作业](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-123bb27c-4893-4f02-9957) 各 144 个计分请求，冷启动 24 个，重复访问 120 个。下表仅列重复访问。两组命中率均为 86.795%，输入都是 15,882,386 token。

| 指标 | BF16 KV | 继承 FP8 KV |
|---|---:|---:|
| 每芯片总 token/s | 5,383.08 | 5,149.45 |
| 每芯片输出 token/s | 21.49 | 9.88 |
| P90 交互速度，token/s | 312.49 | 490.86 |
| 平均 TTFT，秒 | 29.36 | 32.07 |
| 正确字段 | 572 / 720 | 576 / 720 |
| 输出 token | 63,662 | 30,545 |
| 流内平均并发数，含当前流 | 2.61 | 1.69 |

BF16 的一条请求生成到 32,768 上限。剔除双方对应的整个第二轮后，吞吐仍从 4,890.76 降至 4,321.45，P90 从 330.20 升至 636.20，正确字段从 460/576 到 458/576。重复访问时间窗只重叠约 86 秒，流内并发也不同。这里的 P90 变化不能外推为 AgentX 服务加速。没有将这些诊断点加入吞吐看板。

## 复核方法

[配对统计与解码时间分解](repro/pp-handoff/perreq/draft_kv36.py) 和 [单测](repro/pp-handoff/perreq/test_draft_kv36.py) 只输出汇总值。使用前先按 [rank_landing](repro/pp-handoff/perreq/rank_landing.py) 和 [pjrt_submission29](repro/pp-handoff/perreq/pjrt_submission29.py) 生成与每个测量窗口一致的数组。静态测试用 [逐轮配对](repro/pp-handoff/static/paired_waves30.py) 再去掉命中长度上限的整轮对照。输入、回答、单题分数和原始轨迹均留在私有归档。

```bash
python3 repro/pp-handoff/perreq/draft_kv36.py "$GOLD" "$CONTROL" "$CANDIDATE" --profiles "$PROFILES"
```

## SPEED-Bench 的真实接受长度

使用同一检查点和 80 个编码提示，核对官方摘要。流式请求，温度 1，top-p 0.95，最大 4,096 token，并发度 64。标准验证以 3 个提议 token 的 3.06 为参考，按官方四位小数比值与 0.95 至 1.05 的范围比较。不能选取更有利的验证方式替换基准。首轮两组均在客户端 tokenizer 初始化时失败，未产生有效计数。经离线请求校验后重新运行 [BF16 对照](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-ffd400b2-391d-4dc2-9121) 和 [继承 FP8 的候选](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7a98a378-44cb-4880-a2fb)。两端计数稳定、请求数和展开后的提示摘要一致，80/80 均成功。[PR #49 讨论](https://github.com/alisachen-google/sglang-torchtpu/pull/49#issuecomment-8218335340)已同步结果。

| 指标 | 显式 BF16 KV | 默认继承 FP8 KV |
|---|---:|---:|
| 生成 token | 152,662 | 147,180 |
| 验证调用 | 49,614 | 48,051 |
| 接受的提议 token | 102,968 | 99,049 |
| 平均接受长度 | 3.0754 | 3.0613 |
| 与标准 3.06 的比值 | 1.0050 | 1.0004 |
| 调用端计时，秒 | 113.35 | 115.75 |

按 [SGLang 的计数规则](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/evals/EVALS.md#speculative-acceptance-gate)，先从生成量中扣除 80 个首 token，再除以验证次数。两组都在 ±5% 内。默认 KV 对 BF16 的真实接受长度下降 0.46%。本轮没有证明整体变快，两个客户端生成量也不同。保留默认继承配置以配合标准参考身份。显式 BF16 KV 继续用作真实评测对照。

**采样时到底运行了什么。** 在 `94cf4849a3` 上，`base_spec_worker.py` 的过滤条件使 top-p 小于 1 的批次进入全词表验证。`block_spec_worker.py` 的 `_step_kernels_serve` 又要求贪心或仅在候选集合验收，因此本轮跳过了融合 draft 和融合提交路径。不能用温度 0 的 GSM8K 分解估计它的耗时。

[分解代码](repro/pp-handoff/perreq/dflash_sampling36.py)按 8 条设备执行轨迹逐一核对程序顺序，限定为从本次选行到下一次选行的完整周期，去掉达到 50 ms 的长间隔。在出现最多的 draft 和目标程序组合中，BF16 与继承 FP8 分别有 7,744 和 7,656 个周期。下表为设备均值，单位为微秒。

| 周期部分 | BF16 KV | 继承 FP8 KV |
|---|---:|---:|
| 选行 | 53.31 | 48.83 |
| Draft 前向 | 1,104.54 | 1,087.51 |
| 候选采样 | 35.73 | 36.68 |
| 目标模型前向 | 8,696.53 | 8,647.17 |
| 过滤与验证 | 600.63 | 594.43 |
| 写入 draft KV | 171.32 | 169.48 |
| 其他程序与间隔 | 90.82 | 75.72 |
| 总计 | 10,752.88 | 10,659.81 |

根据这一观察，可以在保持原始 BF16 draft 的前提下，把候选得分还原到完整词表，继续调用原来的 top-p 验证。不能把过滤条件改成贪心或截断候选验收来节约时间。该改动若经开发验证，仍需上游收录后才能计入正式镜像。

```bash
python3 repro/pp-handoff/perreq/dflash_sampling36.py "$SCORES" "$WINDOWS" "$TRACE" --proposals 3
```

## 七个草稿 token 的真实接受长度

[BF16 KV 对照](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-55c1eba4-8f3b-4cad-a211)和[继承 E4M3 KV](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f706963b-0a76-4e61-8d4c)在 Exos 同期各完成 80 条 SPEED-Bench 请求。两边使用同一集成代码 `94cf4849a3`、1P1D、宽度 8、D 最多同时服务 4 条、客户端并发 64、4096 输出上限、温度 1 和 top-p 0.95。均为标准验证，使用 [4.05 基准](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/golden_al_distribution/muse-spark-open-816b-a42b-nvfp4__dflash__muse-spark-open-dflash2__default-default.yaml)。[PR 讨论记录](https://github.com/alisachen-google/sglang-torchtpu/pull/49#issuecomment-8218945250)同步了数据。

| 指标 | BF16 KV | 继承 FP8 KV |
|---|---:|---:|
| 完成 | 80/80 | 80/80 |
| 生成 token | 150,199 | 156,056 |
| 接受的草稿 token | 112,978 | 117,565 |
| 验证步 | 37,141 | 38,411 |
| 平均接受长度 | 4.0419 | 4.0607 |
| 与 4.05 的比值 | 0.9980 | 1.0026 |
| 代表轨道的主要程序周期 / 可识别完整周期 | 9,024 / 9,381 | 9,391 / 9,715 |
| 平均周期 µs | 10,381.07 | 10,299.02 |
| 选行 / draft 前向 / 候选采样 µs | 50.05 / 1,180.33 / 51.60 | 47.00 / 1,170.02 / 50.90 |
| 主模型 / 过滤与验证 µs | 8,329.53 / 503.75 | 8,275.54 / 504.62 |
| 写入 draft KV / 其他与间隔 µs | 171.57 / 94.24 | 169.82 / 81.11 |

**两组均满足接受长度区间。** 时间是 8 条执行轨道上主要程序组合的均值。继承 FP8 时每步少 82.05 µs，约 0.79%。其中主模型少 53.99 µs，draft 前向和 KV 写入合计少 12.06 µs。两次随机采样输出长度不同，单轮数据不足以把整步变化归因于 KV 或推断 AgentX 性能。复算时将上面的参数换成 `--proposals 7`。

[#76](https://github.com/alisachen-google/sglang-torchtpu/pull/76) 保持标准校验并复用融合 draft 前向。[#77](https://github.com/alisachen-google/sglang-torchtpu/pull/77) 单独验证块校验能否在真实 top-p 下增加接受长度。两者独立基于 `94cf4849a3`，不变更权重精度。正式提交仍需指定未修改镜像与同一服务的完整准确率验证。

## 在 top-p 下融合 BF16 草稿步骤

[PR #76 与完整记录](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8219738426) 将候选分数散射回完整词表。它保留原始 BF16 草稿权重，沿用目标模型的 FP8 KV 和原有 top-p 验证。两次服务运行都使用 Exos 的 8 芯片、1P1D、宽度 4、解码上限 6、并发 64，实际采样，提示渲染摘要完全相同。两次测量的时间窗口不同。

| 观测量 | [原版本](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a5538376-6b88-4d68-8830) | [融合步骤](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-12e1d284-173f-4540-bdf9) |
|---|---:|---:|
| 成功请求 | 80/80 | 80/80 |
| 验证次数 | 50,401 | 50,242 |
| 含额外 token 的接受长度 | 3.0666 | 3.0702 |
| 相对标准 3.06 | 1.0022 | 1.0033 |
| 每个核上占比最高的完整程序组合出现次数 | 8,122 | 8,019 |
| 选行、草稿、采样与候选准备，µs | 1,177.80 | 737.05 |
| 目标模型前向，µs | 8,665.89 | 8,629.38 |
| 过滤与验证，µs | 592.68 | 592.42 |
| 草稿 KV 写入，µs | 169.00 | 150.88 |
| 其余程序与间隔，µs | 70.17 | 18.82 |
| 周期合计，µs | 10,675.54 | 10,128.56 |
| 生成 token 数 | 154,642 | 154,331 |
| 含客户端启动和最终计数采集的总秒数 | 121.1325 | 114.7348 |
| 该区间的全服务输出 token/s | 1,276.64 | 1,345.11 |

**平均周期缩短 5.12%，其中草稿准备减少了 440.75 µs，解释了总差值的 80.58%。** 融合后草稿程序为 713.39 µs，散射为 23.66 µs。目标程序时间也有小幅波动。输出速率按上述整个计时区间估算增加 5.36%。这组数据使用真实采样，不能外推到模拟接受长度的 AgentX，接受长度通过也不保证逐题精度。

复算时为新程序指定实际解码配置。D 的验证器开关、草稿权重和 KV 精度必须与轨迹匹配。

```bash
python3 repro/pp-handoff/perreq/dflash_sampling36.py "$SCORES" "$WINDOWS" "$TRACE" --proposals 3 --route step --decode-config "$DECODE_CONFIG"
```

## 宽度 8 的真实采样与长提示检查

[PR #77 的结果](https://github.com/alisachen-google/sglang-torchtpu/pull/77#issuecomment-8220465297) 支持继续默认使用标准验证。两条路径均保留 BF16 草稿权重，继承 E4M3 KV。下表是 Exos 1P1D、并发 64、D 侧上限 4 的 80 条固定输入。每次提出 7 个候选，接受长度包含额外 token。

| 观测量 | [标准验证](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-44196c8c-064f-49f2-88cc) | [整块验证](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a81a8236-0300-4fa7-bf33) |
|---|---:|---:|
| 成功数 | 80/80 | 80/80 |
| 验证次数 | 38,613 | 38,053 |
| 接受的候选 | 118,707 | 120,361 |
| 接受长度 / 各自参考值 | 4.0743 / 4.05 | 4.1630 / 4.18 |
| 单步耗时，µs | 10,295.13 | 10,424.29 |
| 其中目标前向，µs | 8,272.48 | 8,322.54 |
| 其中过滤和验证，µs | 503.98 | 529.32 |
| 生成 token | 157,400 | 158,494 |
| 客户端全程，秒 | 126.0959 | 126.1885 |
| 全服务输出 token/s | 1,248.26 | 1,256.01 |

整块验证每次相对多接收 2.18%，同时平均周期增加 1.25%。整轮输出率只增加 0.62%。两次计时均包含客户端准备和计数采集。每组仅一次，不能归结为稳定提升。

### 长提示的配对结果

[标准验证](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d91003e0-fe34-4d34-b40b) 与 [整块验证](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e7d4b165-cb9b-4972-aa14) 分别在同一静态测试集群使用 8 芯片，温度 0.2、top-p 0.95、并发 24。剔除预热。逐条匹配 24 条长提示及其五轮复用，共 144 条、19,026,631 个输入 token。两组报告的输入缓存命中率均为 72.234%。

| 指标 | 标准 | 整块 | 变化 |
|---|---:|---:|---:|
| 答对评分项 | 741/864 | 738/864 | −0.35 个百分点 |
| 截断 / 缺答 | 0 / 0 | 0 / 0 | 0 |
| 总 token/s/芯片 | 6,815.30 | 6,663.53 | −2.23% |
| 输出 token/s/芯片 | 12.50 | 12.82 | +2.59% |
| P90 交互速度，token/s | 412.49 | 428.66 | +3.92% |
| 平均首 token 延迟，秒 | 31.10 | 31.40 | +0.30 |

交互速度使用请求首 token 之后生成速度的第 10 百分位，冷启动单独看下降 10.76%。按提示分组配对重采样，重复请求跟随同一提示，正确率差异的 95% 区间为 [−2.55, +1.74] 个百分点。随机采样下 68/144 条答案哈希一致。**现有证据不足以判定精度等价。** 接受长度符合区间仅覆盖其中一项检查，静态数据、AgentX 性能开发点和 SA 正式提交各自分开报告。

## 宽度 8 融合草稿步骤的收益

[PR #76 的宽度 8 结果](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8220582618) 沿用上一节的标准验证、相同提示和参考值 4.05，不使用整块验证。两组均未模拟接受长度，完成 80/80。下面的时间按 8 条 TPU 轨道上的主程序组合求均值。

| 指标 | [原路径](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-44196c8c-064f-49f2-88cc) | [BF16 融合步骤](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f8e06d7b-b6f7-4d2d-aea3) |
|---|---:|---:|
| 平均接受长度 | 4.0743 | 4.1120 |
| 验证调用 | 38,613 | 37,732 |
| 候选准备耗时，µs | 1,264.24 | 768.33 |
| 目标前向耗时，µs | 8,272.48 | 8,271.30 |
| 过滤与验证，µs | 503.98 | 502.69 |
| 写入草稿 KV，µs | 171.66 | 147.99 |
| 其他及空隙，µs | 82.76 | 20.39 |
| 单周期，µs | 10,295.13 | 9,710.71 |
| 全服务输出 token/s | 1,248.26 | 1,268.29 |

候选准备包括融合步骤 693.52 µs 和恢复完整候选词表分布的散射 74.81 µs。比原路径节约 495.91 µs，占整步节省时间的 84.86%。目标前向基本不变。单步缩短 5.68%，客户端全程实际输出速率提高 1.60%。这是一次短测，不能将单步降幅直接外推到一小时 P/D 曲线。

## 同时启用两项优化时，为什么不直接采用吞吐最高的一组

[组合任务](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-be04dd4f-0c95-445e-896e) 在 37,016 次验证中接收 118,199 个候选，完成 80/80。下面是同一批 80 个输入、宽度 8 的四次真实采样。用 [Perfetto 计时脚本](repro/pp-handoff/perreq/dflash_sampling36.py) 复算。程序首尾以每条 TPU 轨道上首次和末次草稿程序的起始时间为界，取 8 条轨道各区间的中位数。尾段含末次草稿计算。客户端耗时还包括启动与读指标。

| 组合 | 接受长度 | 主周期 µs | 客户端输出 token/s | 首次前 s | 首尾之间 s | 尾段 s | 内部最长间隔 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 分开执行、标准验证 | 4.0743 | 10,295.13 | 1,248.26 | 17.47 | 100.63 | 8.10 | 0.092 |
| 分开执行、整块验证 | 4.1630 | 10,424.29 | 1,256.01 | 17.39 | 100.94 | 7.97 | 0.093 |
| 融合、标准验证 | 4.1120 | 9,710.71 | 1,268.29 | 21.94 | 92.64 | 7.91 | 0.030 |
| 融合、整块验证 | 4.1932 | 9,690.42 | 1,332.80 | 17.71 | 95.61 | 3.30 | 4.544 |

组合版全程比原路径高 6.77%。但只看已融合的两组，切换到整块验证，主周期仅缩短 0.21%，接受长度增加 1.97%。首尾间却有一段 4.54 秒的等待。主周期按相同程序组合且间隔小于 50 ms 汇总，未计入这次等待。两组首尾外时长也不同，整块验证的全程速率高 5.09% 没有对应幅度的稳态证据。保留 BF16 融合方向，分开判断验证规则。

[融合 PR 的交叉检查](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8220807391) · [整块验证 PR 的交叉检查](https://github.com/alisachen-google/sglang-torchtpu/pull/77#issuecomment-8220807638)

## 继承 KV 精度的一小时 AgentX 检查

[原来显式 BF16 KV](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8c7db1f6-5f8a-42c0-9ec6) 和 [继承目标 E4M3 KV](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e5d4814c-4074-4ab3-a20f) 在同一集群的**不同时段**运行。两者均为 1P2D，12 颗服务芯片，80 个客户，每台 D 上限 8 条，额外 16 个位置。宽度 4，模拟接受长度 3.06，原始 BF16 DFlash2 权重。两端的服务配置逐项核对，只改了 draft KV 精度覆盖和 P 端适配 TP8 接收布局的设置。

| 指标 | 显式 BF16 KV | 继承 E4M3 KV |
|---|---:|---:|
| 成功请求 / 错误丢弃 | 11,345 / 0 | 11,085 / 0 |
| 总 token/s/芯片 | 36,048.38 | 34,958.86 |
| 输出 token/s/芯片 | 277.92 | 270.54 |
| 解码 P90 | 250.37 | 250.95 |
| 端到端 P90 | 8.87 | 7.95 |
| 平均 TTFT，秒 | 11.68 | 13.46 |
| 输入命中率 | 95.27% | 95.03% |
| 每条新增输入 token | 6,494 | 6,781 |

[PR #49 的性能记录](https://github.com/alisachen-google/sglang-torchtpu/pull/49#issuecomment-8221591702)显示，按各自起点后经过的时间[配对](repro/pp-handoff/perreq/matched_runs30.py)时，304 对 8 条请求的稳定区间中，草稿步骤的耗时差中位数为 −44.3 µs，主模型为 +36.3 µs，整步为 −9.5 µs。配对要求两次运行经过的时长相差不超过 180 秒，D 序号一致，提示总长和排序后对应的每个长度差均不超过 32,768 token。同一批配对的不同列中位数不能直接相加。

整场总吞吐低 3.02%，解码 P90 高 0.23%。每台 D 平均执行的请求数从 6.15 降至 6.00，传输中的从 9.67 增至 10.44。这两场的流量和设备分配有差异，暂时无法归因给精度改动。这里选择继承 E4M3 的理由是与公开基准的默认身份一致，并有真实接受长度检查支持。单头布局还需要填充，不能假定网络流量减半。

## 宽度 4 的融合步骤与真实采样静态对照

[原始流程](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-b8f2ded2-1e22-400b-a395)和[融合步骤](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-36a04be2-1df5-4689-b3d9)都用原始 BF16 草稿、继承 E4M3 KV、标准验证，1P1D 共 8 颗芯片，24 并发，温度 0.2，top-p 0.95，使用真实接受结果。预热后同一批 24 份文档各测 6 次，共 144 条、19,026,631 个输入 token，长度及输入标识逐项相同。P90 取首 token 后每请求生成速度的第 10 百分位。

| 指标 | 原始流程 | 融合步骤 | 变化 |
|---|---:|---:|---:|
| 全部总 token/s/芯片 | 6,728.69 | 6,967.03 | +3.54% |
| 全部输出 token/s/芯片 | 13.56 | 13.63 | +0.46% |
| 解码 P90 | 301.82 | 338.18 | +12.05% |
| 首轮总 token/s/芯片 | 4,465.28 | 4,458.12 | −0.16% |
| 首轮 P90 | 480.82 | 465.23 | −3.24% |
| 重复轮总 token/s/芯片 | 7,475.24 | 7,835.08 | +4.81% |
| 重复轮 P90 | 297.05 | 314.53 | +5.89% |
| 平均 TTFT，秒 | 30.81 | 30.45 | −1.16% |

两组输入命中率均为 72.234%，均无报错、截断或缺字段。输出 token 数为 38,431 和 37,286。通过 864 个字段中的 734 和 747 个，44 个由错变对、31 个由对变错。以整份文档为单位，保留六轮及全部字段做 3,000 次配对重采样，准确率差 +1.50 个百分点，95% 区间为 −0.93 至 +4.28。六项全对的请求由 49 条增至 54 条，答案向量相同的有 61 条。随机采样下尚不能排除小幅质量回退。

[Perfetto 分析](repro/pp-handoff/perreq/dflash_sampling36.py)中，重复轮主导程序序列的完整周期均值从 8,383.77 降至 7,132.55 µs。草稿侧含选择与采样，从 1,813.47 降至 1,158.44 µs，已计入融合后的散射。主模型从 4,052.66 变为 4,079.93 µs。该分解排除不小于 50 ms 的长间隔，整场效果以客户端实测为准。详见 [PR #76](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8221576313)。这组结果不能替代正式提交要求的精度评测。

## 验证宽度 8 的长提示复核

这轮沿用更正前的代码。前后比较的是整套配置，普通路径的长度问题见页首说明。每个配置在 8 枚芯片上使用 24 个长提示各跑 6 次，真实采样温度 0.2，top-p 0.95。总计均为 144 条请求、864 个字段，输入命中率均为 72.234%，没有报错、截断或缺失字段。

| 指标 | 普通路径 | 融合步骤 | 变化 |
|---|---:|---:|---:|
| 总 token/s/芯片 | 6,815.30 | 6,723.54 | −1.35% |
| P90 交互速度 | 412.49 | 437.15 | +5.98% |
| 首轮 P90 | 845.15 | 758.28 | −10.28% |
| 后五轮 P90 | 405.82 | 425.07 | +4.74% |
| 平均 TTFT，秒 | 31.10 | 30.74 | −1.16% |
| 正确字段 | 741 | 740 | −0.12 个百分点 |

45 条请求全部字段正确，两边数量相同。38 个字段由错变对，39 个由对变错，55 条请求答案完全一致。以文档配对的 95% 区间为 −1.97 至 +1.74 个百分点，不能证明精度等价。生成 token 数从 34,951 增加到 35,883。[PR #76 的复核记录](https://github.com/alisachen-google/sglang-torchtpu/pull/76#issuecomment-8222400433)中，重复轮最常见设备程序序列的完整周期均值从 8,633 µs 降至 7,387 µs。草稿和采样部分从 1,764 降至 1,027 µs，主模型从 5,014 变为 4,996 µs。上述设备分解滤掉了 50 ms 以上的间隔，不能代替整段吞吐。

## 如何复核候选配置

[离线检查程序](repro/pp-handoff/perreq/check_draft_settings40.py)读取同一次运行中每个服务进程保存的配置和 InferenceX 的原始参考文件。它只检查选定的标准验证方案，包括目标 KV、draft 继承、提议数量、采样模式、拓扑及已声明的精度开关。可用以下命令复核 1P2D 的模拟接受长度配置。真实采样使用 `--mode sampled`，仅有一个 D 时使用 `--decoders 1` 并只传一份 D 配置。

```sh
python3 check_draft_settings40.py \
  --golden-dir "$INFERENCEX/inferencex-e2e/infx/golden_al_distribution" \
  --mode simulated --decoders 2 "$P_CFG" "$D0_CFG" "$D1_CFG"
```

首批 6 场合计 14 份声明配置符合该候选设置。三项环境开关未列入这 14 份配置，检查结果单列缺失次数。其中 `SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE` 在开发代码中默认为关闭。仍需核对指定镜像和容器生效环境。脚本无法证明检查点内容、共享输出头、运行时的验证算法或实际接受长度，返回的提交资格固定为未验证。[测试](repro/pp-handoff/perreq/test_check_draft_settings40.py)覆盖配置缺失、重复字段、精度覆盖、错误宽度、错误的参考接受长度和参考配置变化等情形。

## 固定 BF16 融合草稿的分块验证对照

[s30-df8-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4b9ddb6d-e3d9-4521-989b) 与 [s30-dx8-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-dd0e3933-7ab9-43f2-a9b1) 都是 1P1D、8 芯片、并发 24、7 个提议、D 上限 4。均使用原始 BF16 草稿、继承 E4M3 KV 和相同的融合步骤。真实采样温度 0.2，top-p 0.95。每组 24 篇长文、6 轮，共 144 条，输入 19,026,631 token，报告命中率 72.234%，无错误、截断或字段缺失。只改变验证规则。两次均在 #79 修正前，融合路径原本已使用追加后的长度，回退路径仍有风险。

| 指标 | 标准验证 | 分块验证 | 变化 |
|---|---:|---:|---:|
| 总 token/s/芯片 | 6,723.54 | 6,612.18 | −1.66% |
| P90 交互速度 | 437.15 | 481.56 | +10.16% |
| 首轮 P90 | 758.28 | 1,035.90 | +36.61% |
| 后五轮 P90 | 425.07 | 469.70 | +10.50% |
| 平均 TTFT，秒 | 30.744 | 31.686 | +3.06% |
| 正确字段 | 740/864 | 747/864 | +0.81 个百分点 |

40 个字段由错变对，33 个由对变错，58 条请求六个回答一致。按文档配对的 95% 区间为 −1.27 至 +2.89 个百分点。生成量从 35,883 增至 37,011，输出吞吐提高 1.43%。剔除至少 50 ms 的间隔后，重复轮主要设备周期从 7,387 降至 7,320 µs，其中验证从 275 降至 252 µs，目标模型从 4,996 降至 4,976 µs。设备单步变化远小于交互速度变化。单轮结果无法证明精度等价或生产曲线改善。保留标准验证作为默认项。[PR #77 记录](https://github.com/alisachen-google/sglang-torchtpu/pull/77#issuecomment-8222821429)。

## 修正位置后重新核对接受长度

[PR #79](https://github.com/alisachen-google/sglang-torchtpu/pull/79#issuecomment-8223266737) 让逐块注意力传入追加前的前缀长度，融合步骤继续显式使用追加后的长度。对照均采用原始 BF16 draft、继承 E4M3 的 KV 和标准验证，温度 1.0、top-p 0.95，1P1D 并发 64。两个宽度分别固定输入做一次修复前后复测。每次 80 条全部成功，真实采样。提交镜像与正式任务精度仍待验收。

| 项 | [3 提议原版](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a5538376-6b88-4d68-8830) | [3 提议修正](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4e52a0bb-6a79-42e6-a51a) | [7 提议原版](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-44196c8c-064f-49f2-88cc) | [7 提议修正](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5653ec87-0ed6-46da-9eaf) |
|---|---:|---:|---:|---:|
| 平均接受长度 | 3.0666 | 3.0637 | 4.0743 | 4.1108 |
| 相对各自参考值 | 1.0022 | 1.0012 | 1.0060 | 1.0150 |
| 验证调用 | 50,401 | 50,333 | 38,613 | 37,343 |
| 输出 token | 154,642 | 154,284 | 157,400 | 153,591 |
| 整体输出 token/s | 1,276.64 | 1,254.24 | 1,248.26 | 1,255.78 |
| 主要设备周期，µs | 10,675.54 | 10,705.49 | 10,295.13 | 10,466.41 |

修正后 3 提议整体输出率降低 1.75%，7 提议提高 0.60%。7 提议最常用设备周期增加 1.66%，但第一个草稿程序前短了 2.93 秒，生成量也减少了 2.42%。四组都通过了参考值 ±5% 的检查，说明仅看接受长度发现不了注意力范围错误。保留修正，以修正后对照验证后续优化。
