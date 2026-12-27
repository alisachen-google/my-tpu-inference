# PP8 fixed-input tests on TPU7x, December 27

Each row compares the indicated draft against its matching control. The test uses real generation, temperature zero, 1P:1D on 8 chips. Each client sends 24 initial prompts of about 130K tokens and five follow-ups per document. Throughput includes input and output tokens per second per serving chip. P90 interactivity is the lower tenth percentile of per-request output rates after the first token. Missing answers count as wrong. The confidence interval resamples documents across turns. Capped answers stay in every measurement.

Read across a row only. Clusters, times, concurrency and parents differ. The earlier runs allowed 8,192 generated tokens and also included GSM8K. Later ones used low reasoning effort and 32,768 tokens. #8, #9, #14 and #15 include forked prefixes. The numbers describe these samples. A confidence interval containing zero leaves both benefit and harm possible. No row alone certifies accuracy equivalence or predicts an AgentX curve.

| Draft | Cold tok/s/chip change | Repeat tok/s/chip | Change | Repeat P90 tok/s | Repeat TTFT s | Correct /864 | Change in pp [95% CI] | Capped /144 | GSM8K correct /1319 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [#3172](https://github.com/sgl-project/sglang-torchtpu/pull/3172) | -4.36% | 12,886.29 → 13,689.21 | +6.23% | 171.46 → 168.56 | 4.54 → 4.63 | 692 → 720 | +3.24 [-2.43, +9.14] | 14 → 10 | 1,288 → 1,286 |
| [#3173](https://github.com/sgl-project/sglang-torchtpu/pull/3173) | +6.74% | 13,759.51 → 13,177.16 | -4.23% | 164.74 → 167.26 | 4.57 → 4.30 | 693 → 697 | +0.46 [-5.67, +6.25] | 16 → 14 | 1,281 → 1,288 |
| [#3174](https://github.com/sgl-project/sglang-torchtpu/pull/3174) | +0.20% | 13,039.22 → 14,567.90 | +11.72% | 169.38 → 170.43 | 4.73 → 4.57 | 705 → 711 | +0.69 [-4.98, +6.13] | 15 → 14 | 1,288 → 1,288 |
| [#4](https://github.com/alisachen-google/sglang-torchtpu/pull/4) | -0.02% | 10,001.90 → 10,935.14 | +9.33% | 233.35 → 238.05 | 1.79 → 1.83 | 699 → 677 | -2.55 [-9.14, +4.17] | 17 → 18 | 1,285 → 1,286 |
| [#5](https://github.com/alisachen-google/sglang-torchtpu/pull/5) | -0.52% | 12,886.29 → 11,263.12 | -12.60% | 171.46 → 164.25 | 4.54 → 4.48 | 692 → 658 | -3.94 [-10.07, +2.20] | 14 → 22 | 1,288 → 1,285 |
| [#6](https://github.com/alisachen-google/sglang-torchtpu/pull/6) | -7.43% | 11,263.12 → 13,759.51 | +22.16% | 164.25 → 164.74 | 4.48 → 4.57 | 658 → 693 | +4.05 [-0.81, +9.26] | 22 → 16 | 1,285 → 1,281 |
| [#7](https://github.com/alisachen-google/sglang-torchtpu/pull/7) | -4.10% | 13,177.16 → 14,263.63 | +8.24% | 167.26 → 164.26 | 4.30 → 4.53 | 697 → 722 | +2.89 [-2.66, +8.56] | 14 → 11 | 1,288 → 1,287 |
| [#8](https://github.com/alisachen-google/sglang-torchtpu/pull/8) | +0.82% | 12,245.03 → 12,278.72 | +0.28% | 177.58 → 169.33 | 17.61 → 12.67 | 741 → 735 | -0.69 [-2.66, +1.39] | 0 → 1 | — |
| [#9](https://github.com/alisachen-google/sglang-torchtpu/pull/9) | -0.04% | 12,278.72 → 16,813.49 | +36.93% | 169.33 → 169.91 | 12.67 → 12.88 | 735 → 743 | +0.93 [-1.27, +3.24] | 1 → 0 | — |
| [#10](https://github.com/alisachen-google/sglang-torchtpu/pull/10) | -0.15% | 22,483.30 → 21,255.56 | -5.46% | 291.90 → 311.71 | 1.95 → 2.01 | 745 → 742 | -0.35 [-1.74, +1.04] | 1 → 1 | — |
| [#11](https://github.com/alisachen-google/sglang-torchtpu/pull/11) | +18.58% | 66,438.49 → 16,742.13 | -74.80% | 179.46 → 169.50 | 3.10 → 2.61 | 748 → 729 | -2.20 [-3.82, -0.81] | 0 → 2 | — |
| [#12](https://github.com/alisachen-google/sglang-torchtpu/pull/12) | -0.19% | 65,601.11 → 24,894.86 | -62.05% | 214.36 → 178.33 | 3.55 → 3.28 | 753 → 746 | -0.81 [-3.24, +0.93] | 0 → 1 | — |
| [#13](https://github.com/alisachen-google/sglang-torchtpu/pull/13) | +0.72% | 65,601.11 → 26,236.04 | -60.01% | 214.36 → 218.51 | 3.55 → 3.23 | 753 → 748 | -0.58 [-2.78, +1.62] | 0 → 1 | — |
| [#14](https://github.com/alisachen-google/sglang-torchtpu/pull/14) | −1.01% | 9329.63 → 12234.48 | +31.14% | 231.74 → 222.50 | 17.86 → 17.65 | 733 → 742 | +1.04 [−0.93, +3.01] | 1 → 0 | — |
| [#15, 72 GiB](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | −0.07% | 9362.11 → 12090.83 | +29.15% | 212.75 → 223.60 | 17.59 → 17.72 | 738 → 741 | +0.35 [−1.97, +2.78] | 1 → 0 | — |
| [#15, 75 GiB](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | +0.60% | 9362.11 → 11709.53 | +25.07% | 212.75 → 206.01 | 17.59 → 17.73 | 738 → 746 | +0.93 [−1.27, +3.01] | 1 → 0 | — |

## Interpretation

- #4 had zero takebacks in the main comparison. The conditional path requires a separate forced-return run. #9 is incremental to #8. Its control had one capped repeat.
- #11 compares depth five on both sides. Two candidate answers hit the output limit. The first pair showed a lower score. The independent run below includes two identical controls.
- #12 and #13 each had one capped repeat. Their control had none. The wall time includes the longer answer. The observation does not isolate cache or scheduling cost.
- Full runs and short screening runs have separate [one-hour](http://go/cdk-portal/dash/d-98daa381-510e-4d1f-8641) and [15-minute](http://go/cdk-portal/dash/d-af659615-7e3f-4848-9430) CDK dashboards. See [the engineering log](MAIN_PORT.md) for job identifiers and mechanism checks.

## Independent #11 check at depth five

The second run kept the initial result above in the record. It used two identical controls, the same inputs and no capped answers.

| Comparison | Cold tok/s/chip | Cold P90 | Repeat tok/s/chip | Repeat P90 | Correct /864 | Change in pp [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Control A → #11 | +19.20% | −3.47% | +15.80% | +4.09% | 750 → 742 | −0.93 [−2.20, +0.23] |
| Control B → #11 | +19.22% | −15.52% | +8.02% | −6.30% | 742 → 742 | 0.00 [−0.81, +0.81] |

The two controls agreed on 66 of 120 complete repeat answers. The patch agreed with A on 64 and B on 71. Cold throughput rose in both replications. Repeat throughput and accuracy need more observations. The separate combination of #11 and #12 at depth five scored 743 → 748 /864, paired interval [−0.46, +1.62] pp, repeat throughput +3.40% and repeat P90 +2.17%.

## Store size and output length

All three builds in each comparison did within two tokens of the same 4,716,097 new tokens of PP0 work on repeats. None evicted a stage store entry. All arms served real pulls. Throughput gains in the table are dominated by one baseline generation hitting the limit in each control. Retain all rounds in the headline result.

- NAP #14 repeats generated 63,697 → 29,776 tokens. In the two fork rounds without caps on all three builds, throughput changed −0.58% and P90 +8.90%. With #12 added on the larger store, all five repeats fell 36.85% vs #14 alone with two capped generations. P90 rose 3.33%. Correct values 742 → 733 /864, paired interval [−3.47, +1.50] pp.
- West8 #15 fourth round lasted 56.52s on the control vs 7.60s and 6.72s. In the four rounds without caps, throughput vs control was −0.31% at 72 and −4.11% at 75. On the two fork rounds, throughput changed +0.04% and −0.25%. These are post-hoc diagnostics with output lengths still varying. Only a longer run that fills the old store can decide the benefit of extra capacity.

## Deeper pipeline with #12 and #15 on NAP

Each arm used 144 measured requests, the same 24 documents, real generation and 8 serving chips. All served five reloads with zero failed pulls. No requests failed. The total input work in the five repeat rounds was exactly 4,716,097 new PP0 tokens per arm in 641 batches. The store never evicted an entry.

| Build | Cold tok/s/chip | Cold P90 | Repeat tok/s/chip | Repeat output tok/s/chip | Repeat P90 | Mean repeat TTFT s | Correct /864 | Capped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 4bdc541b18 depth 1 | 4,210.26 | 644.28 | 9,502.06 | 38.16 | 207.62 | 17.47 | 742 | 1 |
| #11 + #12 depth 5 | 5,120.77 | 514.24 | 13,946.83 | 26.08 | 184.07 | 15.56 | 737 | 0 |
| Same plus #15 at 75:12 | 5,161.43 | 474.33 | 13,830.30 | 28.95 | 182.66 | 15.53 | 748 | 0 |

The control generated 64,099 tokens across repeats, including a capped response in the second round with six missing values. The other builds generated 29,783 and 33,345. Compared to the control, the paired accuracy differences for all 864 values were −0.58 pp [−2.43, +1.16] and +0.69 pp [−1.27, +3.01]. Complete parsed answers matched on 80/144 and 81/144 requests. Identical scores would not imply identical outputs.

On rounds 3–6, without the round affected by the cap, the control measured 10,130.60 tok/s/chip and 236.41 P90. The deeper pipeline reached 11,610.68 and 253.44 (+14.61%, +7.20%). With #15 it reached 11,713.77 and 268.88 (+15.63%, +13.74%). This post-hoc check had 497, 485 and 495 correct values out of 576. The depth-five build without #15 lost 2.08 pp [−4.34, 0.00] in this subset. Adding #15 alone changed all-repeat throughput −0.84% and P90 −0.77% against the deeper pipeline. There is no evidence of a gain from extra store capacity here.

Perfetto shows a maximum of 8 → 12 batches in flight. During cold work, stage 0 idle time coinciding with the last stage still computing the batch one pipeline depth back fell from 18.827 s to 2.794 s and 2.848 s. This explains a scheduling opportunity without using output length as a proxy for prefill progress. Unpatched depth five remains on hold due to an AgentX warmup stall.
