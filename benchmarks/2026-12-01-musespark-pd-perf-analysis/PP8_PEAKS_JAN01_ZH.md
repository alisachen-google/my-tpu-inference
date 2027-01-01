# PP8 高负载时段的重算来源和 D 恢复窗口

2027-01-01 UTC。四个已经完成的 1P2D AgentX 观测点，各取一小时。硬件、成本、测量时段与任务号见[实验表](PP8_EXPERIMENTS_DEC31_ZH.md)和[预算](PP8_RATIO_BUDGET_JAN01.csv)。这里使用既有运行追踪和本机回放。尚无本文新代码的 TPU 吞吐、P90 或输出对照。

**判断**　高负载分钟里，P 反复处理长历史的占比显著升高。D 已留 FULL、但此前缀没有配套滑窗，只能解释其中一部分。恢复点重排适合单独做压力验证。不能按它的回放节省量外推整条曲线，更不能由 D 的总缓存命中率推算 P 的实际工作量。

## 哪些分钟会限制增加 D 的收益

目标是 1P3D 在各点原 P90 达到 VR200_DEC19 的等成本吞吐。保留实测 PP0 每个 step 的执行时长，按启动所在分钟计入，乘以该点达到目标所需的总吞吐系数。超过 60 秒的整分钟标为高负载。这个筛选假设 P 工作线性增加，只用于挑选要检查的时间片，不能当成真实 1P3D 队列或气泡数据。按整步归箱和按时间交集切割的分钟数可能不同。

| 1P2D | P90 | 高负载分钟 | 这时 P 新算 token | 其中较久未用的历史段 | 其余分钟同一占比 | 仅由这类 token 构成的 PP0 步时 / 该组总步时 |
|---|---:|---:|---:|---:|---:|---:|
| MU84 | 297.57 | 14 | 16,668,304 | 28.20% | 7.76% | 215.1 / 723.5 秒 |
| MS76 | 333.91 | 14 | 16,421,012 | 33.72% | 10.03% | 241.2 / 711.9 秒 |
| NC70 | 340.30 | 17 | 18,333,502 | 35.74% | 9.65% | 331.2 / 875.3 秒 |
| MT62 | 350.98 | 6 | 5,671,786 | 25.85% | 6.31% | 83.2 / 299.7 秒 |

[按 step 汇总](PP8_WINDOW_PEAK_JAN01.csv)取 age=120、overlap=trace、kind=old。all 包含排空部分。pure_s 只计整步，touched_s 包括混合步，fraction_s 按 token 分摊。这三列都不能直接转换成节省的墙钟时间。步骤对齐使用客户端起止、路由、服务端 room、admit、首个 chunk 的形状和时间。无法消歧的工作保留 unknown。201,873,912 个 PP0 新算 token 中的分类依次使用 D 已持有、P 可见 FULL、D 报出的可恢复长度和启动时命中。然后对剩余区间检查此前已出首 token 的请求、正在计算的请求和新内容。old_same 是 old 中路由会话相同的子集。

历史段按来源 trace 的连续 64-token 块估算，按本次输入长度缩放。只计超过 1,024 个 token、距最晚相关请求结束至少 120 秒的重合部分。两端都做长度限制再减 512 个 token 时，四组高负载占比为 28.05%、33.58%、35.62%、25.79%。把时间改为 240 秒，四组为 23.75%、27.82%、31.62%、23.58%。这些只是有共同来源的候选。调度和重分词都能改变真实前缀。

[再核对历史](PP8_WINDOW_RECHECK_JAN01.csv)时，按同轮已接收请求的前 1,024 个实际 token 标签再筛，四组高负载候选从 4.70、5.54、6.55、1.47 百万缩至 3.23、3.45、4.88、0.32 百万。跨轮找到相同回合、相同输入长度且相同标签的候选数为零。只按回合和长度看，其他轮实际命中的交集是 1.18、1.32、0.99、0.001 百万。短标签相同也无法证明整个前缀相同，跨轮不用于计算命中提升。

## 直接从 D 的存储和 P 的接单记录约束上限

1. 在 35,276 条对齐的客户端和服务端记录中，客户端缓存量等于 P 接单时 device+host 与 D 已持有量两者中的较大值。186 条会掩盖 P 多算的 4,034,560 个 token，占对应 P 新算 201,705,577 个 token 的 2.00%。见 decode.py 中 already_computed 和 decode_schedule_batch_mixin.py 的命中合并。bootstrap 与接单时间不同，不能把启动时的差值当成可直接避免的重算。
2. [D 的 stage store](PP8_WINDOW_GAPS_JAN01.csv)另用服务端时段、非空 room 关联和前缀校验统计，覆盖 35,302 次接单。D 的 stage store 保存 PP 各段传来的页，与 D 自己的解码缓存分别记账。6,534 次已存 FULL 大于可供恢复的前缀，共差 119,964,928 个 token。每次取 max(0, FULL 已存量 − max(P 接单命中量, D 可供恢复量))，只有 477 次仍有缺口，合计 7,544,320 / 202,001,216，约 3.73%。此值仍未扣除多搬运的成本和不可恢复的状态。
3. 140 次完全没有可用窗口，合计 5,233,152。另按大小分组，缺口至少 65,536 的 21 次就占 4,318,208。分组会重叠。MU84、MS76、NC70、MT62 各有 153、136、123、65 次，分别占各自 P 工作的 6.00%、3.23%、3.31%、1.64%。

有三个大缺口的 FULL 终点比此前一次候选写入的终点早一页。例如 MU84 有一次写入 781,568 个 token，申报并安装三个窗口。234 秒后该 D 仍有 781,312 个匹配 token，可恢复量和 P 命中都是零。NC70 另两次出现 116,224 到 115,968，之前仅送了最后一个窗口。晚一页的窗口包含了分叉后的状态，不能直接套在早一页的前缀上。[压力计数](PP8_WINDOW_PRESSURE_JAN01.csv)能看到重复窗口被释放，不能由计数认定具体哪一个窗口被删。之前有没有送来正确的终点、到达后是否一直保留，必须分开看。

## #164 尽量保住回退距离过长的恢复点

[实现和首轮结果](https://github.com/alisachen-google/sglang-torchtpu/pull/164#issuecomment-8275388272)　[修正窗口位置后的结果](https://github.com/alisachen-google/sglang-torchtpu/pull/164#issuecomment-8275457888)。当同一段内有后继窗口，旧窗口对继续延长的请求可以是多余的，但对更早分叉的请求可能是唯一可用的状态。只有旧选择会回退超过一个恢复步长、又有能释放足够独占页的候选时才重排。沿用原有 pin、先归还已交回分支以及无替代时的规则。无新增开关。

- [最初的容量回放](PP8_WINDOW_GRID_JAN01.csv)固定 47,520 个 FULL 页，九档窗口量、四组记录下有 9 组少算、24 组持平、3 组多算。实测 495 个窗口只在一组有净收益。旧回放从分叉长度估计窗口数，低估了实际的回收压力。
- 按 P 的发送序号、前缀和长度，8,391 次写入可以和 D 的日志对应，另有 1 次未对应。P 申报 21,856 个窗口，D 安装 19,450 个。原来推断 18,700 个。用已报的窗口数、落在最后一个窗口内的终点个数和唯一 SWA 页数重新构造 2,415 条。终点的精确位置仍然未知。
- [三种终点假设](PP8_WINDOW_MEASURE_JAN01.csv)保持事件顺序固定，对当时实际接单区间计算净少算量。使用原推断附近、最晚、最早的位置分别少算 1,197,824、1,153,536、1,018,112 个 token，约占各自模型工作量 0.60%、0.58%、0.51%。分别只有 6、5、7 次变好，3、3、5 次变差。要求对照重放的 FULL 和可恢复量都严格等于现场时，仅剩一正一负，净少算 772,864、772,864、745,472 个 token。正例都来自 MU84 的同一长请求。不能据此承诺普遍收益。
- [四种严格替代条件](PP8_WINDOW_CAPS_JAN01.csv)把 MU84 的净收益从 1,078,784 降到 26,368–28,416。[本地 CPU](PP8_WINDOW_CPU_JAN01.csv)每轮累计四组，三轮取中位，压力下选择释放对象共耗时从 46.7 增至 133.1 毫秒，整个 reserve 从 7.13 到 7.17 秒。[页槽一致性](PP8_WINDOW_SLOTS_JAN01.csv)包含延迟持有和 423 次中止，未发现 FULL/SWA 页内容错配。尚需 TPU 上的逐条输出与续写验证。
- [静态基线](PP8_WINDOW_STRESS_BASE_JAN01.csv)和[静态改动](PP8_WINDOW_STRESS_ARM_JAN01.csv)取五组原来的静态成功写入，忽略并发读、offer 和 pin。固定每 rank 75 GiB。原切分 619 窗口没有触发。调整到 104 窗口，15 组中 12 组触发重排，两个版本均未驱逐 FULL 页。减至 103 个已经引入 FULL 驱逐。选 104 做压力验证，不用这一配比替换 AgentX。需要同时看 window_reclaim_reordered、resumed_at_spare、superseded_windows、evicted_pages、真实重算、搬运、延迟和输出。没有重排应记为未覆盖。

## 复查方法

在私有工作区运行。[脚本](repro/pp-handoff/perreq)不携带原始数据。需要完整 perreq/、stall/ 以及同一轮的 router.log 和 D 编号、CRI 事件、PP 解析表。PARSED 含 .steps、.runs.tsv、.recomp.tsv 和 .batch.tsv。MEMO 和 HOLDS 为私有可写目录。TRACES 指向用 kvcauses.py --traces 生成的本地可信数据索引。REPLAY_DIR 如使用也仅可指向自己生成的可信缓存。PARENT 和 ARM 分别是 fa35cc2074、b975e8e057 源码。历史、逐请求事件和缓存仅本地复查，不入库。压力回放包含原始写入时序，缺少动态反馈、迁移用时和在途 pin。CPU 时间随主机变化。

```bash
umask 077
export BASE="$PWD" PYTHONPATH="$PERREQ" STRIDE=32768
jobs=(ex31-pp{mu84,ms76,nc70,mt62}-1)
python3 -m unittest test_pp_peak_geometry
python3 "$PERREQ/pp_restore_inputs.py" "$PARSED" "$MEMO" "${jobs[@]}"
for s in peak_work old_work
do
  python3 "$PERREQ/pp_$s.py" "$PARSED" "$MEMO" "$CLOCKS" "$ROUTES" "$HOLDS" "$LOGDIR/PP8_RATIO_BUDGET_JAN01.csv" "${jobs[@]}" > "$s.csv"
done
for s in dram_window window_pressure window_history
do
  python3 "$PERREQ/pp_$s.py" "${jobs[@]}" > "$s.csv"
done
python3 "$PERREQ/pp_window_replay.py" "$PARENT" "$ARM" --sizes 47520:446,47520:470,47520:490,47520:494,47520:495,47520:496,47520:500,47520:520,47520:545 "${jobs[@]}" > grid.csv
python3 "$PERREQ/pp_window_slots.py" "$ARM" "${jobs[@]}" > slots.csv
for s in geometry cpu alternatives
do
  python3 "$PERREQ/pp_window_$s.py" "$PARENT" "$ARM" "${jobs[@]}" > "$s.csv"
done
for branch in PARENT ARM
do
  python3 "$PERREQ/pp_static_store_stress.py" --sizes 75:12,75:80,75:84,75:86,75:88,75:89,75:90,75:92,75:96,75:100,75:104,75:110,75:118 "${!branch}" s30-{qr,qs,qt,ql,qn}8-1 > "static_$branch.csv"
done
```
