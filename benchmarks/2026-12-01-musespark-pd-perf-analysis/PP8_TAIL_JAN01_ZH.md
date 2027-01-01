# PP7 算完之后，D 什么时候真的有位置

更新见[八站执行拆分](PP8_STAGES_JAN01_ZH.md)。本页 34,146 条记录能对应已知的计算步骤，其中 34,004 条也能唯一核对首块起点与末块终点。加入后一个条件的敏感性检查支持相同的优化方向。

2027-01-01 UTC。延续[长短请求合批分析](PP8_JOINS_JAN01_ZH.md)，复查 MU84、MS76、NC70、MT62 四轮 PP8 1P2D 的一小时 AgentX 记录，均为 Exos 上的 fa35cc2074。下面是原始运行的重新分析，没有新计分点。模拟接受长度 4.05，不能替代真实采样正确性验证。

**结论**　把客户端收到首 token 当作 D 开始干活，会把 HTTP 缓冲计入等待。以相同 D 的实测执行行数复核，再把观察截止点移到 D 在 PP7 结束后第一次增行或首 token 中较早的一项，重叠由 1,506.07 降为 588.29 槽秒。两种口径都不能直接换算成可提速的秒数。接下来优先分析 PP0 到 PP7 之间的运行和排队。

## 四段时间能说明什么

PP0 的第一条 `admit` 来自 `UnifiedRadixCache.checkpoint` 完成后。长请求可在中途就有这条记录。四轮都开了 `SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE`，已把页交给传输的末段会跳过提前插树，避免释放传输正在读的页。这类请求可等到传输成功、P 做回收时才留下第一条记录。它无法单独表示传输起止时间。

只取有唯一归属且满足时序的 34,146 条请求。去掉首尾各 60 秒，取不超过 0.5 秒的最近一次 D 采样，要求两边采样都有效。目标 D 仍有传输队列、没有就绪排队且正在运行的行数小于上限时，每空一行一秒记一槽秒。每条请求只能解释对应 D 的一行。多条请求同时竞争一个空位时分别优先和最后分配给某段，因此各段上界不可相加。

[主机计时](PP8_TAIL_CLOCK_JAN01.csv)与[空位明细](PP8_TAIL_HOST_JAN01.csv)可复核第一条记录之前的 1,726.02–1,784.43 槽秒。四轮匹配了 68,453 对末级目标模型和 DFlash 设备程序，逐步检查桶大小、时间顺序与耗时。以下拆分只使用设备程序和主机时间戳，两台主机的时钟偏差仍然存在。

| 时段 | 仅用 D 采样的重叠槽秒 | 再要求 D 设备有空位的上界 |
|---|---:|---:|
| PP7 目标程序结束至 DFlash 结束 | 14.69–21.60 | 18.2 |
| 之后至下一次非空 PP7 主机发起 | 135.09–165.65 | 128.8 |
| 之后至第一条检查点记录 | 1,544.41–1,629.69 | 1,255.2 |
| 之后至客户端首 token | 161.72–220.13 | 171.0 |
| 合并后去重 | 1,946.16 | 1,506.07 |

[末级时间拆分](PP8_TAIL_DRAFT_JAN01.csv)按请求裁剪区间。若前两段尚未结束就已出现检查点，余下部分归入最后一段。若下一次发起已经发生，第二段记零。若测量结束前没有下一次发起，第二段延续至检查点。空迭代也能回传结果，因此这里没有实际的发包时刻。

[设备复核](PP8_TAIL_DEVICE_JAN01.csv)取同一 D 相邻两次目标程序的最大行数计算空位，用它和主机采样中较小的空位数。排除大于 50 毫秒的周期。主机的 6,865.94 槽秒剩 5,795.98，按相同规则统计末级结束至首 token 剩 1,506.07。把周期上限换成 25 和 100 毫秒，分别为 1,462.4 和 1,512.3。若同时要求前后两个 D 采样都表明有空位，50 毫秒口径剩 1,198.50。

## 为什么客户端首 token 可能比 D 补位晚很多

路由日志中四轮的 POST 分别为 10,151、9,350、9,315、7,084 条，均为 `/v1/chat/completions`，含预热。普通流式路径中 MiniLB 虽然只转发 D 的内容，仍会等待两个上游的响应头。检查各运行对应的 Chat API、P 端回收路径和 D 的首轮输出后，顺序如下。

1. `serving_chat.py` 在创建 StreamingResponse 之前先取生成器第一帧，以便先发现验证错误。
2. `disaggregation/prefill.py` 对已完成传输的请求做回收后才输出。D 的 `batch_result_processor.py` 对还要生成的请求把预填充 token 和第一轮解码结果一起输出。
3. `mini_lb.py` 的 `generate_stream` 先等待两份 HTTP 响应，再从 D 读流。因此 D 可能已经产生多个 token，甚至已经完成，客户端还在等 P 的响应头。这里没有按房间关联的响应头抓包。

[D 实际目标程序的行数变化](PP8_TAIL_RISE_JAN01.csv)给出了独立线索。检查点比首 token 早至少 250 毫秒的 23,183 条记录中，95.5% 在首 token 前 25 毫秒内看到目标 D 增行，另一台 D 同时段只有 3.1%。如果检查点距离首 token 不到 25 毫秒，且比 PP7 晚至少 100 毫秒，这 5,754 条的增行比例为 6.4% 和 2.9%。同一窗口内的增行可能来自其他请求，换行也不一定引起净增行。

[客户端回查](PP8_TAIL_HTTP_JAN01.csv)对齐了 33,085 条记录，另两条在首 token 时间附近有歧义。在后者 5,754 条中，目标 D 在 PP7 后 40–150 毫秒内增行的有 3,089 条，另一台 D 只有 788 条。5,533 条输出至少 64 token，其中 852 条的客户端解码时长小于 50 毫秒，751 条只有一次 HTTP 读取。对照组也要求检查点比 PP7 晚至少 100 毫秒，检查点到首 token 至少 250 毫秒的 20,612 条长输出中，只有 14 条的接收时长小于 50 毫秒。

作为敏感性检查，尝试不同截止点，对比末级到首 token 的重叠量。单位为槽秒，以候选请求优先解释空位计算。每行单独计算。

| 保留规则 | 上次 D 采样 | 前后 D 采样 |
|---|---:|---:|
| 保留到客户端首 token | 1,506.07 | 1,198.50 |
| 只把检查点距首 token 不到 25 毫秒的请求截到首次增行 | 927.86 | 705.32 |
| 所有请求都截到首次增行 | 588.29 | 424.09 |
| 只留检查点距首 token 至少 25 毫秒的请求 | 580.30 | 455.25 |
| 只留至少 100 毫秒的请求 | 252.05 | 194.26 |
| 只留至少 250 毫秒的请求 | 149.14 | 107.75 |

首次增行指同一 D 在 PP7 结束后的第一处增行，要求增行前的周期小于 50 毫秒，最晚不越过首 token。若其他请求先增行就会过早截断，若进出相抵则可能过晚。要确认单个请求仍应看 [#148 的 D 入队记录](https://github.com/alisachen-google/sglang-torchtpu/pull/148)。当前四轮无此事件。不能把上表各行之差当作真实传输优化空间。

## 对客户端 P90 的影响

[四个一小时窗口](PP8_TAIL_AUDIT_JAN01.csv)中，移除输出至少 64 token 且客户端解码时长小于 50 毫秒的回复，重新计算剩余正速率样本的每 token 时间 P90 再取倒数，MU84 为 297.57 → 297.51，MS76 为 333.91 → 333.77，NC70 为 340.30 → 340.13，MT62 为 350.98 → 350.88 token/s。短接收时间不证明存在缓冲，其中许多单次读取本来也没有正速率。这只是观测敏感性，不能取代原始成绩或证明真实逐 token 速度不受影响。

[另四组历史对照](PP8_TAIL_PAIRS_JAN01.csv)均为 Exos 同版本配对。MH76 用 51a37490d8，其余三组用 fefe1f2755。仅按共同 3,600 秒测量区间的交集筛选完成请求，每对从较晚的首请求开始，止于较早的首请求加 3,600 秒。MS76 因重排后两个完整测量段错开，不用于这项对照。

| 组别 | 重叠秒数 | PP 原始 → 排除后 | SP+EP 原始 → 排除后 |
|---|---:|---:|---:|
| MH76 | 3,551.316 | 330.62 → 330.55 | 343.14 → 343.01 |
| KP78 | 3,583.610 | 329.89 → 329.77 | 339.75 → 339.63 |
| KT84 | 3,489.203 | 291.29 → 291.19 | 305.13 → 305.02 |
| KT64 | 3,430.915 | 350.33 → 350.03 | 349.90 → 349.86 |

四组都没有因排除而翻转，KT64 的差值很小，不据此宣称领先。保留一致的响应头策略。[早回响应头的旧对照](https://github.com/alisachen-google/sglang-torchtpu/pull/34#issuecomment-8176934642)减少了单次读取，也延长了首 token 到完成的可见时长，总吞吐 +0.42%，输出吞吐 −0.12%。

## 两个暂不推进的计算优化

* **在混合批次补更多长请求页**。[逐步回放](PP8_PADDING_LOCAL_JAN01.csv)在 7,639 个混合步骤中找到 3,903,570 个填充位置。固定其他行与编译桶，4,699 步能多做 2,205,440 token，模型估计这些步骤额外承担 51.98 秒工作。再看[相邻步骤完整的请求链](PP8_PADDING_CHAIN_JAN01.csv)，2,095 条链中有 1,717 条可动，78 条有开销或合批约束风险。其余 1,639 条链提前了 1,439,488 个 token，估计 PP0 的累计成本仅由 1,961.017 秒降到 1,953.977 秒，节省 0.36%，1,060 条链的最慢一步反而更慢。动态可用页、后续合批变化和多级真实执行没有重放。
* **手工复用注意力调度表**。[TPU7x 离线 HLO](PP8_TAIL_AOT_JAN01.csv)让不同头组使用独立的查询与新 KV，按顺序更新同一份 KV。FULL 的 1,024 token 双组、FULL 和 SWA 的 8,192 token 八组都只产生一份调度表，注意力计算分别有 2、8、8 份。编译环境为 JAX 0.11.2，关闭 VMEM MSA 做容量诊断。没有生产内核加速或数值等价结论。

## 复查

时间数组与 D 周期沿用[供给分析的准备步骤](PP8_JOINS_JAN01_ZH.md#如何复查)和 `cycle_service86.py` 的同一轮导出。PERREQ 是仓库的 `repro/pp-handoff/perreq`，BASE 为服务工作区，OUT 存放 `.ext.npz`，ROWS 为 `.rows.npz`，D 为 `.cycle86.npy`，STEPS 包含 `.runs.tsv`。从私有分析目录运行，所有单条请求的中间结果留在临时目录。

```bash
export PYTHONPATH="$PERREQ:$BASE:$BASE/python" OPENBLAS_NUM_THREADS=1
runs=(ex31-ppmu84-1 ex31-ppms76-1 ex31-ppnc70-1 ex31-ppmt62-1)
for n in "${runs[@]}"; do
  awk -F'\t' '$1=="1x0x0_TC1" && $5~/_fwd$/ {print $2,$3,$4,$5}' "$STEPS/$n.runs.tsv" > "$OUT/$n.module"
done
python3 "$PERREQ/test_pp7_device_rows.py"
python3 "$PERREQ/pp_result_wait.py" "$OUT" "$ROWS" timing "${runs[@]}" > "$OUT/timing.csv"
python3 "$PERREQ/pp_result_wait.py" "$OUT" "$ROWS" slots "${runs[@]}" > "$OUT/host.csv"
python3 "$PERREQ/pp7_draft_tail.py" "$OUT" "$OUT" "$ROWS" "${runs[@]}" > "$OUT/draft.csv"
python3 "$PERREQ/pp7_device_rows.py" "$OUT" "$OUT" "$ROWS" "$D" "${runs[@]}" > "$OUT/device.csv"
python3 "$PERREQ/pp7_decode_rise.py" "$OUT" "$D" "${runs[@]}" > "$OUT/rise.csv"
python3 "$PERREQ/pp7_stream_clock.py" "$OUT" "$D" "${runs[@]}" > "$OUT/http.csv"
python3 "$PERREQ/stream_visibility68.py" --min-len 64 --ms 50 perreq/ex31-pp{mu84,ms76,nc70,mt62}-1.jsonl
python3 "$PERREQ/pp7_stream_pair.py" perreq/ex31-{pp,spep}mh76-1.jsonl perreq/ex30-{pp,spep}kp78-1.jsonl perreq/ex30-{pp,spep}kt84-1.jsonl perreq/ex30-{pp,spep}kt64-1.jsonl
python3 "$PERREQ/pp_share_padding.py" "$ROWS" "$OUT/cases.csv" "${runs[@]}"
python3 "$PERREQ/pp_padding_chain.py" "$ROWS" "${runs[@]}"
```

离线编译在有 TorchTPU 与 libtpu 的独立环境运行 `pp_rpa_aot.py 8192 --groups 8 --no-vmem-msa`，滑窗加 `--swa`，双组改为 `1024 --groups 2`，每次指定独立空目录 `--report`。在 `output.hlo` 中统计以 `  %rpa_metadata_schedule` 和 `  %RPAm` 开头的定义。
