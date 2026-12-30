# 同一批 AgentX 请求的两种 P90

**目标继续按解码 P90 250–400 和每美元吞吐考察。** [InferenceX 对 AgentX 的定义](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/docs/MODELS.md#agentx-guidelines)还要求单独看端到端速度。解码快、等待久的点，可能在第二种口径下被其他点超过。两种速度的单位都是每用户输出 token/s。

- 解码 P90 先统计有效请求的平均 token 间隔，取第 90 百分位再取倒数。没有有效间隔的短回复不参与这列。
- 端到端 P90 先逐请求算总耗时除以输出长度，取第 90 百分位再取倒数。排队、预填充和首 token 等待都计入。即使没有 token 间隔，只要延迟和输出长度有效，该请求也计入。
- 按 [InferenceX 的展示规则](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/docs/MODELS.md#north-star-pareto-policy)，还需先在端到端速度对相应纵轴的比较中不被支配。[CDK 的内部成本图](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/dash/d-98daa381-510e-4d1f-8641)继续按解码 P90 优化。这里列出的本地测量均未获 SA 提交认证。

## 对照结果

截至 2026 年 12 月 30 日 20:09 UTC，使用 [InferenceX 原始测量](https://inferencex.semianalysis.com/api/v1/benchmarks?model=Muse-Spark-Open) 中 12 月 19 日同一组 VR200 数据。用官方 [读取规则](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/results/agentic/artifacts.py#L92-L133) 和 [延迟计算程序](https://github.com/SemiAnalysisAI/InferenceX/blob/675a508520e5008c59c52d67e3ceb1f6aa6d5695/inferencex-e2e/infx/results/agentic/request_metrics.py#L96-L153) 对 42 个一小时 PP8 运行的 381,189 次成功请求复算。端到端 P90 与 CDK 记录的最大绝对差小于 0.00001。只做指标对照，各组时段与版本不同。

| 测量 | 解码 P90 | 端到端 P90 | 平均 TTFT 秒 | 总 token/s/参与芯片 |
|---|---:|---:|---:|---:|
| [原始 PP8，West8 CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a5022a69-466a-45a4-aadc) | 253.69 | 8.57 | 11.78 | 37,111 |
| [PP8，West8 CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-4ca4689d-ae00-402f-8248) | 250.39 | 10.09 | 10.44 | 38,340 |
| [PP8，Exos CC80](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8c7db1f6-5f8a-42c0-9ec6) | 250.37 | 8.87 | 11.68 | 36,048 |
| [PP8，Exos CC80，继承 KV 精度](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e5d4814c-4074-4ab3-a20f) | 250.95 | 7.95 | 13.46 | 34,959 |
| [PP8，Exos CC84，每台 D 最多生成 4 条](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8468b37c-cebd-4f1b-8241) | 320.26 | 3.89 | 26.03 | 31,544 |
| [PP8，Exos CC80，每台 D 最多生成 4 条，24 MiB](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-1455a36f-9077-4a59-8318) | 327.24 | 4.47 | 23.05 | 31,273 |
| [PP8，West8 CC72，cap 4](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-0403cf00-1bf0-471b-822c) | 337.15 | 4.82 | 20.43 | 31,753 |
| [PP8，Exos CC64，cap 3](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2afd9aea-57bf-4408-a61c) | 349.74 | 5.45 | 17.81 | 26,192 |
| [PP8，West8 CC66](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e4580164-fa3c-4703-a0d6) | 334.10 | 5.98 | 15.41 | 32,248 |
| [PP8，West8 CC66，无上限](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-78a3aea2-ff4b-4d0b-b1bf) | 336.71 | 6.09 | 15.39 | 32,524 |
| [PP8，West8 CC66，限制第 4 条](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-188c5088-3c58-4e6e-bd98) | 346.94 | 5.25 | 16.94 | 30,738 |
| [PP8，West8 CC78](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-a808cf8c-15ca-42d2-aa2a) | 329.92 | 3.89 | 25.48 | 31,406 |
| [PP8，Exos CC84，每台 D 最多生成 5 条](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) | 291.89 | 4.76 | 21.95 | 33,095 |
| [PP8，Exos CC78](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-e973c59b-46a1-4c1d-b016) | 330.07 | 4.46 | 22.16 | 31,307 |
| [PP8，West8 CC60](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-19c0ace5-474e-452e-a48c) | 347.46 | 4.67 | 18.96 | 27,067 |
| [单机 AGG，CC48](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-f3678411-667c-4393-a297) | 156.09 | 10.43 | 16.81 | 51,970 |
| VR200，449971 | 271.00 | 30.94 | 3.09 | 137,176 |
| VR200，449972 | 123.46 | 53.58 | 1.33 | 186,331 |

West8 CC66 的两条同期记录只改变第 4 条请求进入解码批次时的上下文预算。上限设为 1,048,576 token 后，解码 P90 从 336.71 升到 346.94，端到端 P90 从 6.09 降到 5.25。端到端慢端请求的平均等待占比分别为 99.25% 和 99.36%。这个比例只针对按端到端速度排序最慢的一成请求。

AGG 是独立诊断，有一条错误丢弃，并使用了不同的 draft 权重精度。它不进入 PP8 统计或合规候选。[成本说明](PP8_VR200_DEC30_ZH.md)列出参与和申请芯片两种口径。按该图的内部成本，直接对齐 449971 要达到解码 271.00、每有效 TPU 芯片 39,139 token/s。若关注 SA 端到端曲线，449972 在端到端速度和吞吐上都超过 449971，不能把后者当成该口径的前沿点。

### 并发 84，每台 D 最多生成 5 条

9,896 条请求中，端到端最慢的 990 条有 122 条也在解码最慢的一成，另有 108 条没有有效解码间隔。端到端慢请求的首 token 等待中位数为 39.54 秒。固定其他时间，首 token 等待减半可以把端到端指标从 4.76 提到 9.40，只将解码时间缩短 10% 则为 4.77。这是同一条记录上的敏感性分析。本轮改了并发槽位、传输块大小和运行时段，不能和下一节直接相减来判断第五条请求的收益。

### 并发 84，每台 D 最多生成 4 条

[Exos 的这轮测试](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-8468b37c-cebd-4f1b-8241) 有 8,947 条成功请求，其中 8,652 条有有效解码间隔。端到端最慢的 895 条里，116 条同时属于慢解码组，91 条没有可用间隔。该组的输出长度中位数为 111，TTFT 中位数为 48.38 秒。平均每条请求有 99.46% 的端到端时间花在首 token 前。

保留原到达和其余耗时，逐条把 TTFT 减半，端到端 P90 从 3.893 变为 7.709。仅把解码耗时缩短 10%，端到端 P90 约为 3.897。在允许牺牲 TTFT 的开发目标上，仍可用解码 P90 做定位。正式结果需要独立报告端到端指标。

### 并发 80 的两次补测

[West8 的 PP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-746f5b14-1280-4f3b-9867) 解码 P90 为 251.10，端到端为 8.50。端到端最慢的 1,174 条里，216 条也在解码慢端，251 条没有可计算的 token 间隔。它们的 TTFT 中位数为 24.89 秒。同期 [SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-54b92f3e-7ab8-41f1-ac38) 解码为 265.01，端到端为 6.57。解码指标与端到端指标对这两组的排序相反。

另一个时段的 [Exos PP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-95cb3356-67bf-47cd-a202) 解码 P90 为 251.49，端到端为 5.31。端到端最慢的 979 条里，130 条同时在解码慢端，116 条没有有效间隔。它们的 TTFT 中位数为 40.48 秒。优化交互速度可以接受 TTFT 增长，仍要单独报告整条请求的代价。

### 并发 70 同期对照

[Exos PP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-db0e37cf-89b7-4349-9a0f) 的解码 P90 为 337.42，端到端为 6.08。9,050 条请求中 8,586 条具备有效的解码间隔。端到端最慢的 905 条中，89 条同时落入解码最慢的一成，150 条没有有效解码间隔。这 905 条的 TTFT 中位数为 30.84 秒，等待占总时长的平均比例为 99.24%。[同期 SP+EP](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-173bc313-0b97-41db-a7eb) 的两项指标分别为 349.45 和 6.36。此处两项排序相同。

### 并发 70 的三种 KV 拷贝大小

[24 MiB 组](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9)全程的解码 P90 是 336.49，端到端 P90 是 6.51。9,262 条请求中有 8,816 条具备有效解码间隔。端到端最慢的 927 条里，115 条也在解码最慢的一成内，91 条缺少有效解码间隔。这 927 条的输出长度中位数为 117，TTFT 中位数为 32.25 秒，首 token 前的等待平均占总时间的 99.14%。全程 32 和 16 MiB 的解码 P90 分别为 338.13 和 339.87，端到端 P90 分别为 6.13 和 6.14。只看前者会排出不同次序。运行有部分重叠，调参影响见[共同时间窗分析](PP8_VR200_DEC30_ZH.md#三组同时运行时的-kv-搬运)。

## 慢的请求有多大重合

以 38,340 的 West8 点为例，11,866 次计分请求中 11,233 次有有效 token 间隔。按端到端速度排在最慢一成的 1,187 次请求中，只有 171 次也落在解码慢端，另有 237 次没有有效 token 间隔。这 1,187 次请求的输出长度中位数为 113，TTFT 中位数为 19.68 秒。逐请求计算 TTFT 占总耗时的比例，再取平均得到 98.41%。

在所有请求上独立回放，保持其余时间不动并重新排序。将首 token 之后的时间减去 10%，端到端 P90 从 10.09 到 10.12。将 TTFT 减半，则到 19.55。它们是延迟敏感度，不能推算真实吞吐或相加。当前按解码 P90 冲刺时，应同时记录等待代价。若另做面向端到端的对照，优先测降低并发和限制长请求前方的排队时间。调度不能使用未来输出长度。

## 复算

[逐任务汇总](PP8_P90_DEC30.csv) · [代码](repro/pp-handoff/perreq/agentx_p90_36.py) · [测试](repro/pp-handoff/perreq/test_agentx_p90_36.py)

将 `PYTHONPATH` 包含的 InferenceX 路径固定在 `675a508520e5008c59c52d67e3ceb1f6aa6d5695` 的 `inferencex-e2e` 子目录。输入为本地的任务映射和逐请求文件，输出只有统计量。

```bash
python3 repro/pp-handoff/perreq/agentx_p90_36.py PP8_PD_COST_DEC30.csv "$LEDGER" "$PRIVATE_PROFILES" PP8_P90_DEC30.csv
python3 repro/pp-handoff/perreq/test_agentx_p90_36.py
```
