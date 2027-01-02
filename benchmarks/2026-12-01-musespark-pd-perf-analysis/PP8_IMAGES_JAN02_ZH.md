# PP8 提交候选镜像与验证记录

2027-01-02 UTC　·　[八组循环的计时与 KV 检查](PP8_RPA_LOOP_JAN02_ZH.md) · [PP8 入选代码](PP8_PR_DECISIONS_JAN02_ZH.md) · [SP+EP 入选代码](SPEP_PR_DECISIONS_JAN02_ZH.md) · [配方验证记录](https://github.com/sgl-project/sglang-torchtpu/pull/3281#issuecomment-8303111825)

**当前结论**　工作镜像和独立 MiniLB 镜像均已构建。修正后的配方通过镜像内命令测试。要确认正式提交资格，还要跑真实接受、输出正确性和同集群 AgentX 服务对照。这里不增加任何端到端曲线点。

## 如何选择

- `7d625e9483` 用来复现已计分的 PP8 组合，包含 [#63](https://github.com/alisachen-google/sglang-torchtpu/pull/63) 与 [#17](https://github.com/alisachen-google/sglang-torchtpu/pull/17)。这里从源码新构建，历史测量只属于原作业。
- [#3020](https://github.com/sgl-project/sglang-torchtpu/pull/3020) 的 `56a65c7891` 用作新基线和单机注意力诊断。没有把该分支的全部改动归给一个 PR。
- [#3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281) 的 `5f399e06a5` 是 Muse 专有配方。默认 FCFS。启用调优模式需要单独核验 [#3156](https://github.com/sgl-project/sglang-torchtpu/pull/3156) 和 [#3280](https://github.com/sgl-project/sglang-torchtpu/pull/3280)，以及网关支持。BF16 draft 权重保持原样，尚无 FP8 精度结论。

## 镜像清单

使用源码树内的 `docker/tpu-base.Dockerfile`、`docker/tpu.Dockerfile` 和 `docker/gateway.Dockerfile`。按摘要固定镜像，运行时不替换源码。基础环境使用 torch_tpu 0.3.0、torch 2.13、libtpu 0.0.50 和 JAX 0.11.2。

| 用途与源码版本 | 构建 ID | 镜像 SHA-256 |
|---|---|---|
| TPU 基础 `7d625e948363` | `b2149626-ca54-4eb1-bffe-ccb5e489ebfa` | `9aa78bb1688ad5be686338fce2d30352f613282644b5041cae2c90dab6cc230d` |
| 历史组合 `7d625e948363` | `144752dc-12a6-4669-9163-27aae55bd7fa` | `9843896fbedd64beac02d8e37c3f11507a48f06f9ceeae5aa34711cbcbd1e00a` |
| 分支基线 `56a65c7891de` | `212114c7-9af4-4504-af83-04bfedffef62` | `ee95453cba28933cd1b0ff5ddd57bded1c5d94d3e7ffa0d71ad7ccbd37492ecc` |
| 初版配方，停用 `2a5702cc22f2` | `b78ce9cf-8bd0-4545-b4f3-f843a11cf944` | `9b20445bb7f2a65058a07425f64feef62852e5ac3ba75e427f64662bf7f75d16` |
| 解释器修正，已替换 `06c3e35d92f8` | `4de2624a-8c4a-42c2-a89d-c9961f671049` | `788b4a07d69b0d2e052d074d4d9bcd13a726fa149e590178bdf93b8d293d3b5b` |
| 独立网关 `2a5702cc22f2` | `97377e40-ec24-4173-94e4-104c9a5beb34` | `3fb8cc69b8fa58118363a1e4f41b71ae9f430dced8b55e62ff4cf960d16d52d2` |
| 当前候选配方 `5f399e06a566` | `9a44fcf1-ea0c-4d57-9f59-254be32f2063` | `cc974950e22e92f311867d59d0879af36289746d52aef63e9a11411fa9f6e030` |
| SP 参考测试修正 `4664b420d0fb` | `8b74c662-b3b1-423e-a98f-5f08aaf81ca6` | `bfd2a124138d1e6c9673e0f9679266ee73da31059f01a709d58b89f784d6442c` |

## 通过和失败的检查

1. 初测 `245c8f5c-4508-4666-ab66-2f750bc5d0c5` 允许独立步骤失败。外层状态为成功，逐步核对发现初版配方有 8 个子用例失败。测试记录器指定了镜像内不存在的 `/usr/bin/python3`。另两份工作镜像的服务器帮助命令通过，基线注意力测试入口也通过。
2. 改用当前 Python 解释器并补充网关示例测试。复测 `46bb89f1-3dda-47c4-bfb6-c534d5e77ece` 在新镜像里通过全部 6 项测试、服务器和注意力入口检查。仍可复现自带 PyPI 路由包缺少会话策略参数。
3. 单独构建源码内网关，其源码及 Dockerfile 在两版配方之间无变化。镜像 `--help` 明确列出 `--mini-lb-policy {random,session_affinity}`。上线前仍需做实际会话固定和端到端路由验证。
4. 分支基线的 CPU 注意力测试有 1,079 项通过、2 项失败。BKV 2048 和 4096 的分片大小预期与代码不一致。保留失败记录，TPU 首轮只比较 1024 和 1536。不能据此确认模型精度。
5. 两端原有的时钟覆盖与交接要求冲突。`5f399e06a5` 改用平台时钟，为回放和真实服务同时检查。镜像内复测 `309ddbdf-0123-4464-9729-f0a841a33314`，6 项测试、注意力入口和服务入口均通过。此前版本仅用于检查命令，不能当作待提交工作镜像。
6. [#3282](https://github.com/sgl-project/sglang-torchtpu/pull/3282#issuecomment-8304570208) 单独修复手工对照脚本的 dtype 和失败退出码，未改动服务代码。它不进入为复现曲线筛选的生产收益清单。

7. [同机 TPU7x 复测](PP8_RPA_JAN02_ZH.md)的 120 项均有有效计时。修复的脚本不会改变线上服务路径。

8. [#3283](https://github.com/sgl-project/sglang-torchtpu/pull/3283#issuecomment-8305607945) 单独保留八组输出，检测分块和 KV 循环的影响。源码 `3b448fb97693`，构建 `1476de19-c04a-4566-b39f-5066497d0e1f`，摘要 `sha256:ec161ff6c86309d203ff240290ea5fb40218b5e8c922a2ac7ccee338fd1f74a1`。27 组 CPU 形状检查和异常检测通过。诊断镜像不进入生产代码清单。

## 12:35 UTC 补充验证

新网关使用各自 Git 提交内的 `docker/gateway.Dockerfile`。两版构建输入的源码差异仅在 MiniLB 策略和会话亲和性测试。[路由回放](PP8_COLD_RETURN_JAN02_ZH.md)和[同命中请求排队](PP8_TTFT_OVERLAP_JAN02_ZH.md)解释候选选择。

| 网关和提交 | 构建 ID | 镜像 SHA-256 |
|---|---|---|
| [#32](https://github.com/alisachen-google/sglang-torchtpu/pull/32#issuecomment-8306947339) `57f1213424c5` | `47a36459-7601-4bd1-8fd8-440070c5bc4d` | `52a43e456caadb3176b5fafec88e53641abdc6cde0dfa50edc9c5143c743e105` |
| [#45](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8306947970) `40881369a555` | `6068ff98-4a21-4194-b71e-cc7a1aafde73` | `2ea3bbd305e11caec2094b1dc3684a80669ee64025ac2d33aff1f48cf1249221` |

- `533ebbe6-f23c-49b5-a1de-90d9a4fe8263` 使用上表的两个不可变镜像。两版安装的策略文件分别与提交逐字节一致，均能从 CLI 选择会话亲和性。固定第一次选 A，第二次 A、B 的负载为 160 万、100 万，估算输入 20 万。间隔 181 秒时 #32 选 B，#45 留在 A。若 A 上等待数为 129，超过硬上限 128，两版都选 B。间隔 90 秒时也都选 B。
- [#3281 最新测试](https://github.com/sgl-project/sglang-torchtpu/pull/3281#issuecomment-8306960312) `4503dc4f-e5ba-4fa2-8921-977612fa4c2f` 在工作镜像 `cc974950e22e` 内先核对五个文件，再直接运行配方与 TPU 分块调度器原有的 CPU 测试。29.40 秒内 159 项通过，另有 17 个子测试通过，15 条警告。包括首个短请求加入、注意力容量不足和 KV 分配失败的路径。
- 下一轮对照使用相同工作镜像、默认 FCFS、相同集群与同一物理单元。只改变网关。两个独立网关均有单 P 等待逻辑，未启用 `--tuned`。只有通过实际 TPU、真实接受和输出验证后，才能评定生产价值。

## 13:02 UTC 补充验证

- [配方 #3281](https://github.com/sgl-project/sglang-torchtpu/pull/3281#issuecomment-8307392540) 在固定镜像 `cc974950e22e` 上通过两项原有的 TPU 实机检查。GSC 单主机四颗芯片，八个逻辑设备，任务 `ra86db-dma-2`。稳定缓冲区在设备第 4、5 页读回 101 和 102，主机池按页分配与释放通过。另一个合成测试把 FULL 三页、SWA 两页和 draft 三页恢复到新位置，分别覆盖两层、一层和一层。恢复的 BF16 张量全部相等。该测试的草稿是 EAGLE 风格。它没覆盖生产 KV 精度、Muse DFlash2、跨主机传输和准确率。日志出现单通道回退警告。跨机服务测试要核对实际网卡。
- [#32](https://github.com/alisachen-google/sglang-torchtpu/pull/32#issuecomment-8307463210) 和 [#45](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8307463856) 的同组网关验证构建为 `e06fde81-9975-4bb4-beee-d9dec6b7cd8a`。[测试脚本](repro/pp-handoff/perreq/pp8_gateway_http.py) 启动镜像里的 MiniLB 并用 HTTP 请求验证。网关轮询三台模拟后端。每次都发同一个会话标识、80 万字符。首次请求选 A，真实等待 182 秒后，A 和 B 分别报告 160 万与 100 万驻留 token。第二次用流式请求，#32 选 B，#45 留在 A。第三次把已选机器的队列设为 129，#32 切到 A，#45 切到 B。六次请求的 P、D 引导房间号、端口和会话头全部通过检查。这项结果只确认路由决策和 HTTP 链路。

在各自镜像中执行以下命令，参数为对应 PR 号和已安装策略的 SHA-256。

```bash
python3 pp8_gateway_http.py 32 1bd84b52b48a80ef4b7b716aaac45a52507d8aca4fb4e23be78655f5ca2429fe
python3 pp8_gateway_http.py 45 a5e4516f2277fbdd06cffbd21a0ae8a877dd5426cc5421100044584bae2f8a67
```
