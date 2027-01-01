# PP8 的一次分配为什么会触发多余写回

2027-01-01 UTC。结论限于四份历史 PP8 形状、一次旧故障和 CPU 回放。**先验证按行取整能否减少正常请求的淘汰。写回尾页单独作为分配失败的补救。** 缺少这两项新代码在 TPU 上的回读、模型答案和性能结果。没有把回放数字填进 AgentX 曲线。

## 两个改动各解决什么

[原故障](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c29c317b-553c-49de-bea2) 中 PP0 要追加 6,896 个 token，当时 FULL 还有 5,120 个空位及 552,704 个可淘汰位置。SWA 有 161,280 个空位。两条设备路径分别长 260,864 和 291,840，合计刚好等于可淘汰量。日志中有三次整棵子树不能丢弃，最后一次主机还空 3,584 个 token，即 14 页。设备叶子自身的 FULL 引用为零。日志没有给出子树检查中拒绝操作的具体字段。段尾被主机引用是可以复现该现象的充分条件，仍需现场记录确认。

一页 256 个 token。即使总空位不足，追加 6,896 个 token 时若只有一行且页对齐，需要 27 页，当前已有 20 页。若按整个叶子备份，两个候选叶子分别要 499 或 115 页，都装不进这 14 页。

* [#175 的代码和分组结果](https://github.com/alisachen-google/sglang-torchtpu/pull/175#issuecomment-8281752940)在常规淘汰和已提交的写回都结束后，重新检查还差几页。只有普通路径未腾够空间、完整写回失败且整棵子树不能丢弃时，才拆一个可安全备份的 FULL 后缀。保持后代引用，等写回完成再释放。跳过活动窗口、其他未结清的搬运和不支持的共享空间。回归用例覆盖另有普通候选时无需拆分的情形。
* [#176 的代码和分组结果](https://github.com/alisachen-google/sglang-torchtpu/pull/176#issuecomment-8281731292)在追加前按每行实际新增 token 向上取整再相加。对页长 P、前缀 p、追加 n，FULL 新页数为 `ceil((p+n)/P) − ceil(p/P)`，不超过 `ceil(n/P)`。独立分配的 SWA 尾部即使无法续用上一页也在此上界内。不能把所有行合起来只取整一次。分片池、环形窗口、单 token 页以及额外预算保留旧逻辑。调度器对以后生成的预留未变。
* [#174](https://github.com/alisachen-google/sglang-torchtpu/pull/174#issuecomment-8281209253)纠正三个旧测试中的缓存树实参校验，只改测试。
* [#177](https://github.com/alisachen-google/sglang-torchtpu/pull/177#issuecomment-8281934594)只在原有 offload trace 打开时记录 PP0 为本批腾空间的调用。统计前后空闲量、主机调用用时和最终分配结果。这个用时包括进入等候的时间，不能直接等同于 TPU 空泡或 DMA 时间。

## 四组对照

用真实的分页分配器和基数树在 CPU 上执行。主机控制器由测试替身提供。两个源码组合独立复核了受阻分配，普通淘汰和总量也交叉验证了。所有形状、页数和压力分组都固定，不能据此估计生产中发生这些情况的概率。

| 指标 | 原版 | 只加 #175 | 只加 #176 | 两者 |
|---|---:|---:|---:|---:|
| 普通分配成功，分母 288 | 288 | 288 | 288 | 288 |
| 普通分配触发淘汰 | 162 | 162 | 72 | 72 |
| 普通分配 FULL 写回页 | 702 | 702 | 312 | 312 |
| 普通分配 SWA 写回页 | 702 | 702 | 312 | 312 |
| 后代有引用时分配成功，分母 64 | 0 | 36 | 0 | 52 |
| 后代有引用时全部写回 FULL 页 | 0 | 332 | 0 | 388 |
| 共同成功 36 例的 FULL 写回页 | — | 332 | — | 268 |
| 空 14 页时 8 例的 FULL 写回页 | — | 76 | — | 60 |

后代有引用的集合取两种插入顺序、1 至 4 行、8 种主机余量。总页数从 332 增至 388，新增 16 次成功分配也需要搬运。仅在共同成功的 36 例里少写 64 页，减少 19.28%。还失败的 12 例里，8 例没有任何主机空页，4 例只剩 7 页却至少需要回收 8 页。旧日志没有可靠行数，不能把模拟的任一行数当成当时实况。每例核对两条路径共 593,920 个 FULL 位置的逻辑顺序和后代 SWA 指针，检查释放锁后能排空。

普通集合取 8 种追加形状、3 种叶子长度、FULL 或 SWA 或两者同时紧张、4 种水位。恰好装下的 72 例由 72 次淘汰变成 0 次，多一页的 72 例由 18 次变成 0 次。实际少一页的 72 例两版都淘汰，旧预留也满足的 72 例两版都没淘汰。每组用新值覆盖两个池各 800,388 个新位置，再核对留在设备或写到主机的 638,976 个原位置，合成 BF16 键和值逐项相等。该检查与模型输出精度验证分开。

## 从四份历史 trace 看上界

在[逐行形状还原](PP8_SHORT_JAN01_ZH.md)中保留唯一可解的 68,338 批，排除另 115 批。每批页长 256，已还原的 90,184 行前缀均页对齐。旧预留按每批最终要覆盖的整页统计。相同形状下新上界逐批等于 FULL 所需页数。

| 历史输入 | 可解批次 | 旧预留页 | 新上界页 | 差额页 |
|---|---:|---:|---:|---:|
| [MT62](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-5b90ba69-8e88-4826-9255) | 15,943 | 169,977 | 151,020 | 18,957 |
| [NC70](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d820cea8-c5a9-4b32-a47f) | 17,267 | 235,881 | 213,493 | 22,388 |
| [MS76](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-fd39ca7c-e0fa-4f7a-bb5e) | 17,201 | 235,242 | 212,922 | 22,320 |
| [MU84](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7c5ec4c6-9d82-4f2f-a22a) | 17,927 | 250,211 | 226,635 | 23,576 |
| 合计 | 68,338 | 891,311 | 804,070 | 87,241 |

**少报 9.79% 的预留页不等于实际写回减少 9.79%。** 空间充足时两个版本都不会淘汰。若释放粒度比短缺量大，两个版本也可能都写相同的叶子。四份旧记录没有给出每次腾空间之前的准确空闲量。八轮交替 CPU 复算中，有充足空位时 #176 每批多耗 1.31 至 1.33 微秒，约每小时 22 毫秒的主机工作。这是主机计算量，尚未确定有多少落在关键路径上。

## 新记录点和实际检查

旧估算会把一行追加一个 token 计成 257 个槽。如果腾出一页 256 个槽，真实分配已能成功。原版 288 个普通案例里有 36 个这种未满足预留却成功的例子。因此独立记录腾空间前、腾完后、分配结束后和真实返回值。每组按顺序重放 352 次，保留 226 次现有或旧预留不足和 8 个其余样本。对照逐批全记录，没有漏掉任何写回或失败。采样索引在清空缓存时重新开始。

交替执行记录关闭、按压力采样、强制记录每次调用，六种顺序各两轮，每轮 225 次分配加释放。三个追加形状、两套代码的配对中位额外开销在采样时为 21.55 至 28.53 微秒，强制逐次记录时为 81.44 至 100.97 微秒。日志只做格式化与长度统计，不含文件写入。空间紧张时仍按次写出。生产计分时两侧应保持相同的采集方式，另以关掉诊断的配对确认性能。

## 静态 TPU 验证准备

四组都加上 #177 诊断和 [#120 完整回读](PP8_STRIPS_JAN01_ZH.md)，不启用额外 D 本地回载。固定 1P2D，PP8，TP8，CC24，BF16 draft 权重，q8，KV 沿用目标精度，真实接受率。保持路由与其他参数不变。独立检查 PP0 的 `ev=extend_room`、`write_back: demoted`、SWA 和 FULL 回读、所有静态答案、HTTP 错误与等待耗时。若没有触发受阻路径，保持 #175 的性能判断未定。未完成的轮次、任何错误或读回差异都不能升级到线上曲线。通过后再配对 AgentX 的每有效芯片 token 吞吐与 P90 交互，核对 TTFT、D 等待和 Perfetto 各站空泡，最后再调路由、P:D、淘汰策略和限额。

[机器可读汇总](PP8_ALLOC_JAN01.csv)按 metric 解释数值列。每行 count 为参与的案例或轮数。ordinary 的 A/B/C 依次为淘汰次数、FULL 写回页、SWA 写回页。blocked 为成功次数、写回页、已检查位置。observer 为涉及压力的次数、实际记录数、未满足预留却成功的次数。clock_us 为关闭时的中位耗时、采样的配对增量和逐次记录的配对增量。shape 为旧预留、新上界和 FULL 所需页数。

### 复现方法

用已配好 SGLang 和 TPU 插件依赖的 CPU 测试环境，让各测试树的根、python 目录、test/registered/unit/hardware_backend/tpu 和本目录下的 repro/pp-handoff/perreq 出现在 PYTHONPATH 中。四组从同一父提交 873237429a 派生，依次不加改动、应用 2fd088b095、应用 9c36e4b022、按此顺序同时应用。测观察器时在每组再应用 db9dfc2812。用合成输入即可重放分配，无需模型权重或用户请求。

在每组独立的解释器中执行[受阻分配](repro/pp-handoff/perreq/pp_blocked_tail.py)、[普通淘汰](repro/pp-handoff/perreq/pp_extend_eviction.py)、[记录点](repro/pp-handoff/perreq/pp_extend_trace.py)与[交替计时](repro/pp-handoff/perreq/pp_extend_trace_modes.py)。将四组输出分别写进 parent、rescue、rounded、combined。下例在输出目录运行，脚本目录记为 P，组名为 arm。

```bash
mkdir -p "$arm"
python "$P/pp_blocked_tail.py" "$arm" > "$arm/locked.csv"
python "$P/pp_extend_eviction.py" "$arm" > "$arm/ordinary.csv"
python "$P/pp_extend_trace.py" "$arm" > "$arm/all.csv"
python "$P/pp_extend_trace.py" "$arm" shared > "$arm/sample.csv"
python "$P/pp_extend_trace_modes.py" "$arm" > "$arm/modes.csv"
```

四组齐备后运行 [pp_extend_summary.py](repro/pp-handoff/perreq/pp_extend_summary.py) 并传入输出目录。只有形状分析另需已有的私有行级还原结果。`pp_extend_demand.py 256 *.rows.npz` 生成可选的 demand.csv，`pp_extend_host.py *.rows.npz` 交替测预留计算与腾空间检查。仓库只发布汇总。
