# PP8 的 D 能在 HBM 里多留多少前缀

2026 年 12 月 31 日。基于 Exos PP8 1P2D 的已归档一小时运行，两个 D，每个 D 是 TP8，BF16 draft，验证宽度为 8。这里把实测、CPU 复现和固定时间的回放分开。没有新增 TPU 性能点。

**首选单独测试把 D 的 SWA/FULL 比例从 1/16 改到 1/64，暂时保持原锁策略。** 在 P90 336.49、每芯片 32,020 token/s 的 CC70 运行中，按两个池一起回放，D 预计少接收 11.81% 的 FULL 页。几乎全部来自 P 已有的输入。直接影响生成间隔的局部窗口只覆盖 63/882 个慢请求。要显著抬高 P90，还要缩短每步都执行的[主模型验证](PP8_TARGET_DEC30_ZH.md)。

## 为什么 D 上有两段窗口

1. D 收到请求后先找前缀。能复用的 FULL 到本轮滑窗起点为止。[TPU 匹配](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/sglang_tpu/pd_decode_swa_hicache.py#L667-L692) 和[接收前释放旧 SWA 锁](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/python/sglang/srt/disaggregation/decode.py#L2112-L2119) 让 P 重新发送尾部。窗口长度为 2,047，向下对齐起点到 256 的倍数，通常需要 8 或 9 页。
2. 等 P 发来剩下的 KV 和第一个 token，[D 把 prompt 登记到前缀树](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/python/sglang/srt/disaggregation/decode_schedule_batch_mixin.py#L147-L159)。整页前缀由树保护，包含 P 计算的滑窗页。这一步发生在初次匹配之后。
3. D 继续生成，当前注意力窗口向前滑。[旧窗口释放逻辑](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/python/sglang/srt/managers/schedule_batch.py#L3854-L3917) 可以逐页缩小锁，也可以等窗口跨过整页前缀后再解锁。两者默认都关。此时最早一段由树持有，最近一段供生成使用。这两段有重叠时只占一份地址。结束时，D 把已提交的输出和当前输入组成更长的可复用前缀。更多来源分析见[回载路径](PP8_RELOAD_DEC30_ZH.md)。
4. 解锁只让这些页可以被回收。两个池在启动时分别定容，腾出的 SWA 页仍归 SWA。要多留 FULL，需要启动时改变比例，或在定容前释放其他 HBM。D 上存放 P 分阶段布局的 DRAM 由另一套机制管理。

## 先验证滑窗会不会太小

日志里记录的在用量已经扣除空闲和可淘汰的页。CC84 峰值 59,136，当前 5 个请求在解码，16 个在等。只按每个请求 9 页算是 48,384，差 10,752。默认策略下，5 个请求各保留 8 页旧窗口就多 10,240。剩余差额也落在 q8 预留和页边界可能造成的范围内。日志里没有逐页的来源标记，不能断言那个瞬间每一页归谁。

[CPU 压测](repro/pp-handoff/perreq/cap98.py) 使用实际的分页分配器、解码准入、前缀树和窗口回收代码。用 CPU 参考实现填索引，用合成请求代替模型和网络。每条输入 4,097 token，按 8 token 提交至新增 3,328 时统计峰值。调度开销用每次提交 4 token、每条生成 3,072 的配对实验，随机轮换次序，去掉两轮预热后取 12 轮均值的中位数。

| 解码 + 额外槽位 | 策略 | 不可回收峰值 | 末步不可回收 | 实际占用峰值含可回收 | 末步树节点 | 每步窗口管理 CPU 微秒 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 4 + 16 | 默认 | 55,296 | 55,296 | 55,296 | 8 | 19.49 |
| 4 + 16 | 越过整段后解锁 | 54,272 | 47,104 | 55,296 | 8 | 21.38 |
| 4 + 16 | 每 32 步缩小锁 | 47,104 | 47,104 | 55,296 | 36 | 27.28 |
| 5 + 16 | 默认 | 59,904 | 59,904 | 59,904 | 10 | 21.82 |
| 5 + 16 | 越过整段后解锁 | 58,624 | 49,664 | 59,904 | 10 | 24.04 |
| 5 + 16 | 每 32 步缩小锁 | 49,664 | 49,664 | 59,904 | 45 | 30.36 |

在 4,096、4,097、4,351 三个输入长度和三种策略下强制回收，9 组都能找到当前所需行且地址互不冲突，结束后两个池的页数都恢复。这里只检查映射和回收，不验证模型输出。

[准入检查](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/python/sglang/srt/disaggregation/decode.py#L2149-L2179) 也会要求额外空间。单条新请求需要考虑尾窗和 512 token 的预留，还要考虑只有它能继续执行时需要多少空间。对已有请求的[预留量有增长上限](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/python/sglang/srt/disaggregation/decode.py#L3216-L3250)。一次送入 21 个长度 6,397、最大输出 8,192 的冷请求，窗口总量 51,200 时只准入 20 个，53,248 能准入 21 个。随后真正生成时需求还会上升。1/64 的 118,784 是这组配方的待测容量，不能照搬给任意并发或页大小。

## 两个池一起回放

按 D 分开处理，按粗粒度接收标记放置请求，用首 token 近似登记 prompt 的时刻，按输出进度推进分配和释放，按请求结束时间插入最后的完整页。用实际 Python 前缀树分别触发 FULL 和 SWA 淘汰。256 token 算一页，输入共享关系来自原始块索引的近似映射，输出页作为私有页。这样会低估跨轮输出复用。时序、路由和批次固定，网络、队列反馈和 TPU 不参与模拟。

| 并发 | 请求 | 实测推算入站页 | 1/16 回放 | 1/64 回放 | 页数变化 | 至少 256 页的请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [64](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-2afd9aea-57bf-4408-a61c) | 6,782 | 676,479 | 686,419 | 591,505 | −13.83% | 635 → 535 |
| [70](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-c01f6e21-7008-4dea-b9d9) | 9,262 | 903,464 | 901,765 | 795,271 | −11.81% | 820 → 717 |
| [84](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-62be0a8c-7236-4bef-9782) | 9,881 | 1,151,841 | 1,133,892 | 928,499 | −18.11% | 1,076 → 857 |

“实测推算”用输入向上取整的页数减去 D 明确命中的页数。没有命中记录时按零处理。CC70 的基准逐请求匹配 9,083/9,262，误差绝对值之和 23,493 页，占 2.60%，总量偏差 −0.19%。CC80 的基准在两个事件上超过物理上限，最大超过 353 页，排除收益估计。CC70 两种池配置、两个 D、两种淘汰策略分别用每页 4 个重复标记和实际 256 个标记重放，一致的是页数、命中统计和两种策略的差额。

**保留默认的联动淘汰。** 只需要 1 页 SWA 时，叶节点上的 8 页 SWA 和 8 页 FULL 可能一并被回收。若强制保留这些 FULL，在 CC70 的 1/64 配置下有 72 个请求获益，15 个请求受损，总入站变成 805,529 页，增加 1.29%。回收廉价的尾页有机会为更长的共享前缀留空间。不能把每次连带淘汰都算成损失。

## 影响吞吐和 P90 的路径不同

CC70 两台 D 共 9,262 个请求，全部对上 P 的 KV 记录。以基准模拟的 901,765 页为分母。每页按逻辑 FULL 页计数，不折算为链路字节。P 上已有的页按输入中已命中的整页前缀和 D 需要的后缀求交集。

| 方案 | FULL token | SWA token | 模拟入站页 | 净少传 | 其中 P 已命中 | 至少 512 页的请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 基准 | 6,614,784 | 411,648 | 901,765 | 0 | 0 | 513 |
| [#35 的 1/32 实测容量](https://github.com/alisachen-google/sglang-torchtpu/pull/35#issuecomment-8242650114) | 7,267,072 | 225,280 | 834,440 | 67,325 | 67,325 | 472 |
| [#93 的 1/64 保守估算](https://github.com/alisachen-google/sglang-torchtpu/pull/93#issuecomment-8242641825) | 7,637,760 | 118,784 | 795,271 | 106,494 | 106,401 | 442 |
| [#60 旧版实测容量](https://github.com/alisachen-google/sglang-torchtpu/pull/60#issuecomment-8242631950) | 7,658,240 | 477,184 | 802,470 | 99,295 | 99,202 | 448 |
| 若 #60 的余量能复现，再调 1/64 | 8,849,408 | 137,216 | 679,194 | 222,571 | 220,340 | 360 |

按未对齐容量反算 1/64 得 7,643,648 个 FULL token，入站 792,749 页，结论方向相同。#60 旧静态集成对照里实际少传约 55%，总吞吐仍下降 2.59%。因而上表不能直接换成每芯片 token/s。

1/64 有 190 个请求少传 106,815 页，64 个请求多传 321 页。71 个请求的接收量从至少 512 页降到 512 以下，64 个同时满足原始页数吻合、P 新算量至多 8,192 和登记后 25 毫秒内有行释放等条件。沿用[先前的匹配窗口](PP8_RELOAD_DEC30_ZH.md)，只缩短这些事件登记前 0.95 至 0.45 秒内的同 D 稳定步。共覆盖 1,822/427,445 步，影响慢十分位的 63/882 个请求。即便每一步消去观察到的 0.98 毫秒差额，重算 P90 也仅从 336.486 到 336.612。组合容量下，同类估算到 336.854。该假设未模拟新队列、批次和长尾反馈，也未把登记时刻当作 DMA 起止。不能视为实测或服务提升的上限。

**实验顺序** 先固定原权重和 BF16 draft，在相同长输入、真实接受、同样 16 个额外槽位上核对 1/16 和 1/64。检查实际定容、单条和成批准入、回退重算、异常、重复输出、逐项召回和截断情况。只有通过后才测完整 AgentX 配对。#60 要单独验证后再组合。短期不启用逐页缩锁，不关掉联动淘汰。

## 复核

[回放代码目录](repro/pp-handoff/perreq)。`prep98.py` 接收 `segment66.py` 生成的本地索引和同一客户端记录，输出只保存在私有工作区。服务端 CPU 环境使用与原作业一致的服务树，`cap98.py` 和 `test_dual98.py` 在该树根目录运行。以下变量均指本地绝对路径。用同一批运行的 `arrival_times69.py` 结果和已对齐的稳定步序列作交叉检查。

```bash
set -eu
umask 077
export PYTHONPATH="$tools:$PWD/python:$PWD"
for run in "${runs[@]}"; do
  "$host" "$tools/prep98.py" "$cache/$run.compressed66.json" "$client/$run.jsonl" > "$private/$run.d98"
done
"$cpu" "$tools/test_dual98.py"
"$host" "$tools/test_link98.py"
"$cpu" "$tools/cap98.py" > "$private/locks.out"
"$host" "$tools/aggcap98.py" "$private/locks.out"
"$cpu" "$tools/scan98.py" "$private"/*.d98 > "$private/sweep.out"
"$cpu" "$tools/scan98.py" "$private/$cc70.d98" --ps 256 --ratios 16 64 --workers 4 > "$private/check.out"
"$host" "$tools/table98.py" "$private/sweep.out" "$private/check.out"
"$cpu" "$tools/cohort98.py" "$private"/*.d98 > "$private/pages.private"
"$host" "$tools/link98.py" "$private/pages.private" "$cache" "$clock" "$client"
```
