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

## 三个改动分别改变了什么

2027-01-01 07:45 UTC。优先用实机查两个点。第一，#165 延长已经发生的回载，能否真的跳过对应的前缀。第二，#166 在写回时少读的 SWA 页，能否缩短数据传输或减轻带宽争用。单独查 #164 在窗口紧张时是否保护了少数很长的前缀，并记录它们补回时的开销。三者不宜直接打包报告收益。

在 [8 组对照的汇总数据](PP8_WINDOW_FACTORS_JAN01.csv) 中，三位依次代表 [#164 留下难恢复的窗口](https://github.com/alisachen-google/sglang-torchtpu/pull/164#issuecomment-8276225165)、[#165 从已提交的两个窗口拼出完整的读位置](https://github.com/alisachen-google/sglang-torchtpu/pull/165#issuecomment-8276225276)、[#166 写回分支时复用已有公共页](https://github.com/alisachen-google/sglang-torchtpu/pull/166#issuecomment-8276225437)。四份观测的请求顺序、原始推送和模型推算的窗口位置不随改动变化。每次读到首 token 所在的秒结束才释放页。all 是总计，以下各分组互斥，不与总计相加。正值表示少算或少写，负值表示更多。

| 改动 | 预计少算 token | 少算 / 多算请求 | 严格对齐后少算 token | 预计少写 GiB |
|---|---:|---:|---:|---:|
| 无 | 0 | 0 / 0 | 0 | 0 |
| #164 | 917,504 | 5 / 4 | 777,216 | −22.25 |
| #165 | 208,640 | 208 / 0 | 151,552 | 0.08 |
| #166 | 121,600 | 2 / 1 | 0 | 39.88 |
| #164 + #165 | 1,124,352 | 212 / 4 | 928,768 | −22.17 |
| #164 + #166 | 927,744 | 5 / 2 | 777,216 | 16.58 |
| #165 + #166 | 330,240 | 210 / 1 | 151,552 | 39.95 |
| 全部 | 1,136,384 | 213 / 2 | 928,768 | 16.66 |

**如何确定可比范围。** 35,049 个请求的基线估计新算总量为 195,033,240 token。先看原来的 D FULL 页数与可恢复页数，再检查 P 实际接单时的命中长度。严格对齐包含 1,482 次实际回载且长度相符、21,275 次原本没有可恢复页、5,370 次有可恢复页但未使用。排除 6,769 次 D 长度对不上、82 次 P 长度对不上、71 次回载证据不全或不一致。由回放判断新回载能否节省重算仍有误差。所有列都未模拟更改后的后续排队和执行时长。

- #164 的严格对齐收益只有 MU84 的一次请求。原来没有可用窗口，改动后要能及时从 D 取回 777,216 个 token 才有收益。去掉它，对齐组没有净节省。单独应用会多写 2,932 个 FULL 页、少写 24 个 SWA 页。
- #165 的 208 次都延长已有读请求，最大只延长 1,792 token。按原回载和 P 命中同时对齐，剩 153 次、152,576 token。再要求 D 两种长度准确，MU84、MS76、NC70、MT62 分别剩 50、45、37、19 次，合计 151 次。在有无另两项改动的四种组合中，这一分组的合计节省量相同。收益约占整个基线模型工作量的 0.078%。必须扣除每次多读的成本。
- #166 的 3 次重算变化都落在 D 长度不符的组。主指标是少写 1,462 个 SWA 页、多写 13 个 FULL 页，净少写约 0.224%。按这套模型八站合计每个 FULL 页 8 MiB、每个 SWA 页含 draft 28 MiB。只估计 P 写回 D 的页内容，未计协议开销、转发和 D 回读。已有页命中计数包含可能撤销的申请，不能直接乘以页大小。没有页要读时仍要发完整确认。
- #164 和 #166 叠加，写入结果受淘汰顺序影响。叠加 #165 后，合计比基线多写 3,037 个 FULL 页，少写 1,477 个 SWA 页。由此得到 16.66 GiB，不能把单项 GiB 直接相加。

**敏感性。** [延迟释放与读端](PP8_WINDOW_READER_JAN01.csv) 和 [延迟释放与写端](PP8_WINDOW_WRITER_JAN01.csv) 比较下一次事件前、首 token、再经历 32 次事件后释放。#164 的少算量从 1,197,824 变为 917,504 和 152,576。#165 分别为 207,616、208,640 和 265,216。#166 单独少写 40.69、39.88 和 40.98 GiB。[另外两种窗口位置](PP8_WINDOW_WRITERALT_JAN01.csv)在首 token 释放时给出 39.36–45.65 GiB。原始事件精度只到秒，不能据此反推出真实页锁时长。[单用 #165](PP8_WINDOW_SPLICE_JAN01.csv) 和 [加上 #164](PP8_WINDOW_SPLICEPAIR_JAN01.csv) 是不延长读锁的几何检查，使用早期回放的对齐上限。延迟释放版按输入长度减一后再按页截断。

**为什么不额外存前一页。** [现有窗口覆盖](PP8_WINDOW_OVERLAP_JAN01.csv)中，按 prior 并要求 D 两个长度对齐，21 次差一页，缺的都是窗口开头，潜在缺口 1,099,008 token。假定写入时就能取得前一个终点的全部状态，[主估计](PP8_WINDOW_EARLY_JAN01.csv)、[另两种位置](PP8_WINDOW_EARLYALT_JAN01.csv)和[深前缀](PP8_WINDOW_EARLYDEEP_JAN01.csv)给出的结果随容量压力变化。主估计每次都补的净收益只有 473,856，包含 5 次退化。较早的 SWA 页可能已释放，所以不据此要求 P 无条件多存一页。

**正确性。** 用逻辑页标签检验读锁释放前的 FULL 和 SWA 内容，并独立回放延迟与撤回，见 [#165](PP8_WINDOW_SLOTS165_JAN01.csv)、[#166](PP8_WINDOW_SLOTS166_JAN01.csv)、[#164 加 #165](PP8_WINDOW_SLOTS164165_JAN01.csv)、[#165 加 #166](PP8_WINDOW_SLOTS165166_JAN01.csv)、[三项](PP8_WINDOW_SLOTSALL_JAN01.csv)。这些检查不能代替 TPU 上目标模型和 draft 的实际页字节校验。新静态验证固定 48 组原文、延长、较短分叉，共 144 次请求和 864 个答案。每个版本带同一份 #120 检查，分别核验输入摘要、每条输出、页校验、实际触发和计时。控制、#165、#166、组合的本地测试分别为 541、548、549、556 项，另各有 301 个子测试通过。还没有这四组的 TPU 静态结果。

### 补充复查方法

下例沿用上面的本地工作区。VARIANTS 中 100、010、001 对应 b975e8e057、94db90cf78、ddda91315d。011 是 77770fd2ad。110、101、111 分别是 100 与 010、001、011 的 Git 自动合并结果。每个目录按原路径放置 stage_layout_store.py。先用 47,520 页和 495 个窗口重放历史 1P2D。新 1P1D 静态验证按每 rank 75 GiB、比例 12 独立分配，容量和负载不能直接横比。

```bash
python3 "$PERREQ/pp_window_overlap.py" "$PARENT" "${jobs[@]}" > overlap.csv
python3 "$PERREQ/pp_window_predecessor.py" "$PARENT" "$PARENT" "${jobs[@]}" > predecessor.csv
python3 "$PERREQ/pp_window_factors.py" "$PARENT" "$VARIANTS" "${jobs[@]}" > factors.csv
python3 "$PERREQ/pp_resume_pins.py" "$PARENT" "${jobs[@]}" \
  --arm splice "$VARIANTS/010" --arm fallback "$VARIANTS/100" --arm both "$VARIANTS/110" > reader.csv
python3 "$PERREQ/pp_resume_pins.py" "$PARENT" "${jobs[@]}" \
  --arm extension "$VARIANTS/001" --arm both "$VARIANTS/011" --arm all "$VARIANTS/111" > writer.csv
```
