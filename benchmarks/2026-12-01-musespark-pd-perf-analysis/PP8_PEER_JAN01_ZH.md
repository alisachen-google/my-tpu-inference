# PP8 解码换机、原机回收和同一前缀的往返

**优先级**　先核实同一台 D 存着 P 的主机副本、自己却要从 P 重收的情形。再测一次计入迁移成本的路由。暂缓按请求数决定换机。下文是历史记录、CPU 重放和受控假设，没有新的 TPU 端到端增益。

## 同一段 FULL 经过了哪些路径

以 [MS76](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-fd39ca7c-e0fa-4f7a-bb5e)、[MU84](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7c5ec4c6-9d82-4f2f-a22a)、[NC70](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-d820cea8-c5a9-4b32-a47f) 三段各一小时的 Exos PP8 1P2D 记录为例。代码 fa35cc2074，P90 交互依次 333.91、297.57、340.30。每个 FULL 页代表 256 个输入位置。统计逻辑位置，不乘八个 stage，不重复算滑窗和草稿。

1. D 为 P 暂存的 [stage 布局主机页](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/sglang_tpu/disaggregation/decode_dram_offload/stage_layout_store.py#L1-L29)仍按层分组。PP0 日志有唯一的评估、决定、落地、成功完成、握手和接单时才给这次回送计数。供给页数、决定页数和落地页数必须一致。仅凭接单时的命中长度或握手标记无法确认一次完整拉取。
2. D 使用自己按头切分的 HBM 页。[传输元数据](https://github.com/alisachen-google/sglang-torchtpu/blob/873237429ae68002a86e45aaaf1d0d2f5b0a94a5/sglang_tpu/disaggregation/raiden/pool_transfer.py#L2094-L2155)分别报告已锁定的设备前缀和提供给 P 的暂存分支。P 只跳过前者。没有正保留日志时，估计设备保留为零。按输入向上取整到页再减去保留，得到估算接收量。
3. 对同一请求，将回送的 FULL 与 D 缺失区间求交，得到往返位置。再与 P 接单时可用前缀求交，且只计输入末尾 2,047 个位置之前的完整页，作为进一步筛选。重排能否成立还取决于布局、窗口、数据版本、引用保护和协议。分母含尾页填充，交集不含填充。

[往返明细](PP8_PEER_ROUNDTRIP_JAN01.csv) 同时关联 PP 各站、路由、客户端和 D 周期。共 27,202 条，对应 1,760 次有完整记录的拉取，其中 353 条原 D 已持有至少这么长的设备前缀。

|记录|关联请求|有往返位置的请求|D 应收位置|往返位置|其中在 P 可用且早于尾窗|
|---|---:|---:|---:|---:|---:|
|MS76|8,807|455|176,727,040|84,982,528|84,651,008|
|MU84|9,524|563|195,476,224|104,697,088|104,322,304|
|NC70|8,871|389|171,140,096|75,279,104|75,003,648|
|合计|27,202|1,407|543,343,360|264,958,720|263,976,960|

**往返位置占估算接收量的 48.76%。** 这些页已经送到 P，P 计算后缀仍需读它们。若 D 可从自己的主机暂存分支安全重排，省的是从 P 发回 D 的那一段。D 仍要写入 HBM，且会增加 CPU 和内存带宽开销。PP0 的成功标记无法逐字节证明所有 rank 的每一份数据。

进一步要求 CPU 双池回放每次入场的接收页数也吻合，留下 26,588 条。保持原 D 并接收至少 256 页的 1,225 条中，握手标记为真 1,058 条，完整记录确认 1,057 条。其中 1,044 条无正设备保留。合计 279,473,152 个估算接收位置中，244,196,096 个重合（87.38%），243,489,280 个还符合窗口筛选。按回放最后一次释放原因，242,699,008 个来自 FULL 容量压力，68,608 个来自 SWA 压力。释放原因和实际回送是两套分组，不能相加。

在同一子集上，查路由时刻两台 D 的树，23 个请求在原 D 还有额外 2,689,536 个可用位置，合计只占 0.96%。提前 1 秒、5 秒和 30 秒再查，分别有 3,375,616、6,552,064、51,436,544 个。后者需提前知道未来需求。保护这部分也会挤出别的页。单独在路由时锁页不优先。

[旧版 #61](https://github.com/alisachen-google/sglang-torchtpu/pull/61#issuecomment-8203853097)在主机重排后能写入本地 HBM。此前 13 组本地 FULL 读回通过，另有 P 侧 SWA 字节争议和一组分配失败。后续按[完整窗口引用 #120](https://github.com/alisachen-google/sglang-torchtpu/pull/120)校验，要求错误、未知页、超时和分配失败均为零。旧实验继续隔离。

## 把换 D 的损失和保持原 D 的损失分开

加上五段 20 分钟的 Exos 请求。BD76、BV76、MR76 与三个小时组每台 D 都有 FULL 8,849,664、SWA 137,216 个位置。BN76 为 6,614,784 和 411,648，BR76 为 7,658,240 和 477,184。BN76 的代码是 84041927a1，其他七段均为 fa35cc2074。每段都拿自己的请求、容量和默认结果作基线。各段配置与负载有差异，合计用于筛选，不据此比较配置。具体作业编号见 [MAIN_PORT](MAIN_PORT.md)。

在 [43,055 条记录](PP8_PEER_SCREEN_JAN01.csv)上复原两台 D 的 FULL 前缀树。首次绑定有 5,506 条。已有绑定的 37,549 条中，994 条发生软迁移，36,555 条保持不变。按入场重放接收页数与日志估计一致筛选，全体留下 42,049 条。

- 软迁移 947 条中，853 条原 D 可用前缀更长，94 条一样长。530 条原 D 至少多 256 页。两端差 474,807 页，占这些入场估算接收量 576,522 页的 82.36%。将观察点移到入场或路由前一秒，差额为 473,811、473,423 页。这个差额假设只换当前这一条，不能相加当作在线节省。
- 同时有两端近 500 毫秒队列快照的 873 条中，364 条原端在跑、预分配队列、传送和就绪计数之和并不更高。另有 195 条原端有等待预分配、另一端没有，且原端在跑加就绪更多。这 195 条涉及 99,879 页差额。动作要考虑两边供给。
- 保持原 D 的大传输有 2,185 条，2,079 条吻合，实际估计接收 1,878,864 页。只有 33 条对端的可用前缀更长。对这类问题，重新选 D 很少能找到现成副本。

### 如果改变一次选择并延续后续会话

[回放表](PP8_PEER_POLICIES_JAN01.csv)保留录得的负载报告和每条首 token 到结束的服务时间，更新会话绑定、60 秒冷却、请求顺序、设备页、引用和驱逐。先用录得的首 token 时刻作为最早可生成时刻，按 D 空位延后启动。MU84 有 5 行，其余有 4 行，另有 16 个预留位。入场用发放暂存报价的秒级时间加半秒并裁到客户端区间。此时钟会高估同时占用的接收位。对同一会话中互不重叠的相邻轮，分别考虑传递上轮延误（chain）或固定后续到达（loose）。两者都不更新实时负载、P 排队、KV 传输和 D 批次时长。单个短回复按 1 微秒内的时钟抖动处理。默认回放的首 token 时刻逐条误差小于 1 微秒。

各行的负载列先在每段选择生成总行秒较高的 D，再将八段相加。正值表示工作更集中，不能当作运行时间增长。收页以 3,584,172 页的同方法基线为分母，负值为少收。

|方案|软迁移|与记录不同的分配|收页变化，传递延误|收页变化，固定到达|较忙 D 的行秒变化|
|---|---:|---:|---:|---:|---:|
|原规则 1.25|994|0|0|0|0|
|#145 迁移成本加入目标负载|671|3,386|−9.23%|−8.94%|+1.87%|
|#171 迁移成本单独计一次|722|2,832|−8.59%|−7.53%|+0.43%|
|原规则倍率 1.30|475|4,994|−9.34%|−8.24%|+1.69%|
|原规则倍率 1.50|25|9,839|−16.74%|−16.18%|+4.34%|
|从原负载减一半重用估计|841|1,616|−5.59%|−5.25%|+0.30%|
|仅当原端在跑加就绪较少或相等才用 #145|840|1,504|−2.37%|−3.02%|−0.20%|

用 A 代表原端负载，B 代表另一端，C 取当前输入估计与按 180 秒半衰期折算的上一轮输入二者较小值。保持 A 至少 100 万和冷却条件。[#145](https://github.com/alisachen-google/sglang-torchtpu/pull/145#issuecomment-8279991511) 的相对门槛是 A > 1.25 × (B + C)。[#171](https://github.com/alisachen-google/sglang-torchtpu/pull/171#issuecomment-8279991606) 改成 A > 1.25 × B + C，绝对门槛均为 A − B ≥ 50 万 + C。无新的开关。单步起点下 #171 拦截 305 次，延续绑定后少迁移 272 次，涉及 2,832 次分配变化。两次回放回答的问题不同。

#171 在八段中均减少接收页，范围 2.57%–15.68%。在传递延误的估计里，少收 308,054 页。其中更改目的地的请求直接少收 234,012 页，另有 74,042 页来自仍在原处的请求。负载反馈缺失时，传递延误会不断累积。以固定到达作敏感性检查，#171 和 #145 的平均首 token 排队位移分别为 4.44、8.83 秒，不能拿来预测 TTFT。

按队列总数选择是否计价的两个变体只少收 3.07%，较忙一侧的行秒增加 1.69%、1.14%。要求总数和在跑加就绪同时满足只少收 2.22%，行秒增加 0.40%。这些暂缓。单独看在跑加就绪的变体虽然略减工作集中度，但传递延误时 MU84 多收 3.23%。倍率 1.50 的集中度最高，暂不直接作为生产配置。

### 少收是否缓解解码空位

[按时钟交集统计](PP8_PEER_EXPOSURE_JAN01.csv)用[此前的空位口径](PP8_CREDIT_JAN01_ZH.md)。首尾各去掉 60 秒，要求相邻设备周期不超过 50 毫秒，主机和设备都支持有空位。先分配给 PP7 完成到 D 接收的候选，再给 P 执行中和握手后未启动的请求。同一类有多条时按时间平分。不同子集之间有包含关系。

三个小时组共计 4,439.06 空行秒。严格匹配且换 D 损失 FULL 的 533 个请求中，73,202,176 个额外位置里，71,984,128 个与 P 当时的命中重叠。PP7 结束后的空位重叠只有 17.87 行秒（0.40%），P 执行中 64.75 行秒，握手后未启动 7.51 行秒。作为比较，同一 D 严格匹配且完整往返的 1,057 条大传输分别为 61.17、170.52、24.06 行秒。另有共享带宽对正在运行的解码步的影响，本口径不能衡量。

**验证顺序**　静态对照固定原版、#145、#171 和真实接受，首先核对输出与截断。此前 [#145 静态实测](https://github.com/alisachen-google/sglang-torchtpu/pull/145#issuecomment-8268281751)的总吞吐下降 8.80%，不能凭回放推翻。只有正确性通过且触发分支才考虑在线。配置倍率、冷却、P:D 比例、驱逐和上限留到功能筛选后。

## 复现与检查

脚本在 [perreq](repro/pp-handoff/perreq/) 下。只保存聚合表。设备轨迹、主机日志、会话键和逐请求数组在工作目录内。输入沿用[入场级回放](PP8_EXPERIMENTS_DEC31_ZH.md#真的有多少页在-d-被回收了)、[PP 时钟与 D 空位](PP8_CREDIT_JAN01_ZH.md)和[暂存分支回送](PP8_JOINS_JAN01_ZH.md#d-回送-full-时有多少重叠)。

先按合成页路径共享规则合并两端的输入前缀。实际运行 Python 版 D 缓存树与 FULL/SWA 分配器，启用只读 FULL 探测。每个真实页由四个相同整数标记。保留输出长度，生成后缀用私有标识。回放无法识别后来作为输入的某个输出页就是原来的同一份数据。路由与接单时钟若倒置，取较早时间，另存排除这一情况的计数。早于全体记录的前缀状态不可见。默认策略逐条复原原 D、迁移与冷却，每条入场的页数、原因和时长桶与单独重放一致。分别加载 #145 和 #171 的 MiniLB 代码验证已经绑定的每条决策，含延续绑定后的决策。三个测试文件共 14 项通过。

```bash
# From the parent directory of the private perreq/ inputs.
# Add PERREQ and the serving checkout and its python/ to PYTHONPATH.
umask 077
runs=(ex31-pp{ms76,mu84,nc70,bd76,bv76,mr76,bn76,br76}-1)
hour=("${runs[@]:0:3}")
mkdir -p "$PRIVATE"/{data,queue}
data="$PRIVATE/data"
python "$PERREQ/pp_peer_index.py" "$INPUTS" "$ROUTES" "$data" "${runs[@]}"
python "$PERREQ/pp_peer_measure.py" "$data" "$PRIOR" "${runs[@]}"
python "$PERREQ/pp_peer_screen.py" "$data" "$QUEUES" "$ROUTES" "$data" "${runs[@]}" > screen.csv
python "$PERREQ/pp_peer_exposure.py" "$data" "$data" "$TRACK" "$EDGES" "$CYCLES" "${hour[@]}" > exposure.csv
python "$PERREQ/pp_peer_roundtrip.py" "$data" "$data" "$COMPACT" "$CRI" "$TRACK" "$EDGES" "$CYCLES" "${hour[@]}" > roundtrip.csv
scenarios='default.chain,price145.chain,price145.loose,increment.chain,increment.loose,ratio130.chain,ratio130.loose,ratio150.chain,ratio150.loose,self.chain,self.loose,noready.chain,noready.loose,queue.chain,queueinc.chain,balanced.chain'
for task in ${scenarios//,/ }
do
    python "$PERREQ/pp_peer_queues.py" "$data" "$data" "$PRIVATE/queue" "${task%.*}" "${task#*.}" "${runs[@]}"
done
python "$PERREQ/pp_peer_totals.py" "$data" "$data" "$PRIVATE/queue" "$scenarios" "${runs[@]}" > policies.csv
PYTHONPATH="$BINDINGS_145/src:$PYTHONPATH" python "$PERREQ/pp_peer_policy_check.py" "$data" "$data" price145 "${runs[@]}"
PYTHONPATH="$BINDINGS_171/src:$PYTHONPATH" python "$PERREQ/pp_peer_policy_check.py" "$data" "$data" increment "${runs[@]}"
for test in "$PERREQ"/test_pp_peer_*.py
do
    python "$test"
done
```

`INPUTS` 为原始分开的两端 .d98 和 .holds53.json 文件所在目录。`PRIOR` 下按 ms76.idle 这样的短名保留原双池入场报告。`QUEUES` 下为两端 .qq 队列采样。`TRACK` 使用严格检查后的 .ext.npz，`EDGES` 使用 .edge.mass.npz，`CYCLES` 使用两个 D 的 .cycle86.npy。曝光与往返表的队列和设备时间都沿用这组样本。`self` 在策略表对应单步筛选的 `self_live`，均取一半可重用长度。单步表的 `self` 取一半历史长度。所有组均有包含关系，单步表的 all、hour、short 也重复列出聚合，切勿叠加。
