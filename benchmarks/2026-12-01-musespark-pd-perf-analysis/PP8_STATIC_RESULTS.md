# PP8 fixed-input tests on TPU7x, December 27

Each row compares the indicated draft against its matching control. The test uses real generation, temperature zero, 1P:1D on 8 chips. Except for the 36-document #20 experiment below, each client sends 24 initial prompts of about 130K tokens and five follow-ups per document. Throughput includes input and output tokens per second per serving chip. P90 interactivity is the lower tenth percentile of per-request output rates after the first token. Missing answers count as wrong. The confidence interval resamples documents across turns. Capped answers stay in every measurement.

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
| [#13 integrated](https://github.com/alisachen-google/sglang-torchtpu/pull/13) | +0.93% | 14,109.82 → 8,553.34 | −39.38% | 205.95 → 209.80 | 15.08 → 15.17 | 750 → 736 | −1.62 [−3.36, +0.12] | 0 → 2 | — |
| [#14](https://github.com/alisachen-google/sglang-torchtpu/pull/14) | −1.01% | 9329.63 → 12234.48 | +31.14% | 231.74 → 222.50 | 17.86 → 17.65 | 733 → 742 | +1.04 [−0.93, +3.01] | 1 → 0 | — |
| [#15, 72 GiB](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | −0.07% | 9362.11 → 12090.83 | +29.15% | 212.75 → 223.60 | 17.59 → 17.72 | 738 → 741 | +0.35 [−1.97, +2.78] | 1 → 0 | — |
| [#15, 75 GiB](https://github.com/alisachen-google/sglang-torchtpu/pull/15) | +0.60% | 9362.11 → 11709.53 | +25.07% | 212.75 → 206.01 | 17.59 → 17.73 | 738 → 746 | +0.93 [−1.27, +3.01] | 1 → 0 | — |
| [#16, control A](https://github.com/alisachen-google/sglang-torchtpu/pull/16) | +0.50% | 11,930.87 → 10,841.61 | −9.13% | 205.09 → 229.95 | 17.63 → 17.62 | 751 → 723 | −3.24 [−5.32, −1.27] | 0 → 1 | — |
| [#16, control B](https://github.com/alisachen-google/sglang-torchtpu/pull/16) | +0.46% | 9,584.58 → 10,841.61 | +13.12% | 216.24 → 229.95 | 17.54 → 17.62 | 731 → 723 | −0.93 [−3.13, +1.27] | 1 → 1 | — |
| [#16, repeat A](https://github.com/alisachen-google/sglang-torchtpu/pull/16) | +0.36% | 12,253.00 → 12,000.06 | −2.06% | 171.49 → 190.85 | 17.36 → 17.43 | 741 → 740 | −0.12 [−1.27, +1.16] | 0 → 0 | — |
| [#16, repeat B](https://github.com/alisachen-google/sglang-torchtpu/pull/16) | −0.44% | 12,253.00 → 12,169.44 | −0.68% | 171.49 → 183.82 | 17.36 → 17.80 | 741 → 738 | −0.35 [−1.39, +0.69] | 0 → 0 | — |
| [#17, control A](https://github.com/alisachen-google/sglang-torchtpu/pull/17) | −1.37% | 10,715.76 → 12,316.74 | +14.94% | 239.84 → 235.06 | 17.46 → 17.39 | 740 → 749 | +1.04 [−1.27, +3.70] | 1 → 0 | — |
| [#17, control B](https://github.com/alisachen-google/sglang-torchtpu/pull/17) | −1.35% | 12,054.40 → 12,316.74 | +2.18% | 224.66 → 235.06 | 17.77 → 17.39 | 748 → 749 | +0.12 [−1.62, +1.97] | 0 → 0 | — |
| [#18](https://github.com/alisachen-google/sglang-torchtpu/pull/18) | +0.80% | 14,087.94 → 8,456.10 | −39.98% | 189.86 → 193.01 | 15.23 → 15.19 | 733 → 729 | −0.46 [−3.70, +2.20] | 0 → 2 | — |
| [#18 with #15](https://github.com/alisachen-google/sglang-torchtpu/pull/18) | +0.81% | 14,087.94 → 10,461.97 | −25.74% | 189.86 → 185.13 | 15.23 → 15.55 | 733 → 733 | 0.00 [−1.85, +1.74] | 0 → 1 | — |
| [#19](https://github.com/alisachen-google/sglang-torchtpu/pull/19) | −1.20% | 12,029.89 → 12,238.31 | +1.73% | 217.27 → 270.48 | 17.79 → 17.71 | 738 → 755 | +1.97 [+0.46, +3.47] | 0 → 0 | — |
| [#19 vs repeat](https://github.com/alisachen-google/sglang-torchtpu/pull/19) | −0.90% | 11,911.12 → 12,238.31 | +2.75% | 182.79 → 270.48 | 17.50 → 17.71 | 743 → 755 | +1.39 [0.00, +2.89] | 0 → 0 | — |
| [#21](https://github.com/alisachen-google/sglang-torchtpu/pull/21) | −0.35% | 10,361.19 → 14,032.40 | +35.43% | 199.94 → 204.89 | 15.23 → 15.41 | 734 → 737 | +0.35 [−2.55, +3.36] | 2 → 0 | — |

[#20](https://github.com/alisachen-google/sglang-torchtpu/pull/20) uses 36 documents and 1,296 values. [See the separate results](#decode-row-capacity-20) for both controls and generation caps.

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

## #16 on NAP, two controls and a hold for accuracy

**Hold this patch out of the AgentX stack pending a repeat of the answer check.** A faster CPU lookup did not translate into a reliable end-to-end gain. There is a negative score signal on forked inputs.

One TPU7x 1P:1D cohort, eight serving chips per client. Two instances of e8e5baca74 and the patch a7e54d3bf5 used the same 24 documents of about 130K tokens and five follow-ups per document, including two forks. Temperature zero, real speculative acceptance, 32,768-token generation limit. All 144 requests succeeded on each build. Compiles finished at different times, so the short client intervals were staggered. Each score counts six requested values per turn with missing values counted as wrong.

| Measure | Parent A | Patch | Parent B |
|---|---:|---:|---:|
| Cold total tok/s/chip | 4,229.02 | 4,250.04 | 4,230.78 |
| Cold P90 tok/s | 648.76 | 705.86 | 531.01 |
| Repeat total tok/s/chip | 11,930.87 | 10,841.61 | 9,584.58 |
| Repeat output tok/s/chip | 26.34 | 44.23 | 38.00 |
| Repeat P90 tok/s | 205.09 | 229.95 | 216.24 |
| Repeat mean TTFT s | 17.63 | 17.62 | 17.54 |
| Repeat generated tokens | 35,172 | 65,119 | 63,282 |
| Capped generations | 0 | 1 | 1 |
| Correct /864 | 751 | 723 | 731 |
| Forks correct /288 | 250 | 234 | 245 |

* Against A and B respectively, all-repeat throughput changed −9.13% and +13.12%, P90 +12.12% and +6.34%. On the three repeat rounds without caps on any build, throughput was 10,971.03 / 11,357.43 / 11,242.97 and P90 was 159.94 / 248.97 / 188.18. Generated lengths still differed.
* The patch scored −3.24 pp [−5.32, −1.27] against A and −0.93 pp [−3.13, +1.27] against B. A and B themselves differed by 20 values and agreed on 77/144 full parsed answers. The patch agreed with A on 85 and B on 68. Exploratory difference vs the mean of A and B was −2.08 pp [−3.99, −0.29], or −1.94 pp [−3.65, −0.35] after dropping both cap-affected requests. These document-bootstrap intervals do not account for between-run variation.
* All 144 cached lengths agreed. Repeat prefill work was 4,716,097 / 4,716,097 / 4,716,098 tokens. Successful long pulls 5 / 5 / 4, no failed pulls or stage store evictions. In 147 patch offers, 37 missed at the first page. Trace depths imply 27,604 of 74,257 complete pages did not need hashing. Idle time while the eighth previous forward was outstanding on repeats was 23.60 / 23.68 / 23.54 s.

The trace and CPU checks have not identified an incorrect KV match. A replication with independent controls and direct checks of retrieved content is needed before attributing the score change to lookup semantics or accepting the patch.

### Which requests used the stage store?

Matched each successful stage pull to its PP0 admission by room, verified all 24 prompt lengths against the client in each round, then included every same-length request as a possible match. All 14 pulls across the three arms occurred in round 5. The union of possible pull recipients scored 75 / 74 / 74 out of 84 values in control A / patch / control B. The other 130 requests scored 676 / 649 / 657 out of 780. In round 3 alone, before any such pull, the scores were 123 / 115 / 121 out of 144 without truncation. A wrong page returned by a stage pull cannot explain that earlier difference. Scheduling effects, other cache paths and between-run variability remain possible. Keep the hold.

### A second cohort in reverse order

In the replication the parent scored 741/864. Two new copies of #16 scored 740 and 738. Neither had a cap or missing answer. Their repeat P90 was 11.29% and 7.19% faster than the fresh parent. Repeat total tokens/s/chip fell 2.06% and 0.68%, and output tokens/s/chip increased 8.16% and 11.41%. These are observations with staggered starts and variable generated lengths. All three had 86.451% repeat hit rates. Of 16 possible stage-pull recipients the parent scored 78/96, the two copies scored 81 and 84. Every pull was in round five.

**Keep #16 out of the curve.** In the second cohort the mean patch score minus the parent score was −0.23 pp [−1.04, +0.52]. The forked turns moved in the opposite direction from the first cohort. Average the two within-cohort contrasts for each document, then resample the 24 documents 10,000 times. The score change was −1.16 pp [−2.29, −0.06], or −1.14 pp [−2.16, −0.18] on the turns uncapped across all six arms. The intervals condition on these runs and leave variation between servers unresolved. This evidence cannot confirm output equivalence or locate a KV fault. Reproduce with [reversed_pairs.py](repro/pp-handoff/static/reversed_pairs.py) using the first cohort in parent, patch, parent order and the second in patch, parent, patch order.

## #17 on NAP, transfer metadata at decode cap eight

The new capacity was used. With decode cap eight, the patch allocated 24 metadata indices. On 54 TP0 log samples, more than 16 requests were in transfer. Neither parent exceeded 16. This supports a matched AgentX test at cap 12.

Three 1P:1D runs, eight serving chips each, same 24 long documents and six rounds per document, real speculative acceptance, temperature zero, generation limit 32,768 tokens. Both controls ran the same 4bdc541b18 parent. 6abae1cb8d changes only metadata capacity. All 144 requests per run succeeded, with no failed pulls. The short client measurements started at different times in one cohort due to compilation.

| Measure | Parent A | Patch | Parent B |
|---|---:|---:|---:|
| Peak concurrent transfers | 16 | 23 | 16 |
| Successful stage pulls | 3 | 5 | 4 |
| Cold total tok/s/chip | 4,263.92 | 4,205.35 | 4,262.74 |
| Cold P90 tok/s | 551.66 | 659.69 | 534.61 |
| Repeat total tok/s/chip | 10,715.76 | 12,316.74 | 12,054.40 |
| Repeat output tok/s/chip | 41.12 | 23.17 | 25.08 |
| Repeat P90 tok/s | 239.84 | 235.06 | 224.66 |
| Repeat mean TTFT s | 17.46 | 17.39 | 17.77 |
| Repeat generated tokens | 61,242 | 29,958 | 33,149 |
| Capped requests | 1 | 0 | 0 |
| Correct /864 | 740 | 749 | 748 |

* Against parent B, with no caps on either build, repeat total throughput gained 2.18%, P90 gained 4.63% and output throughput fell 7.62%. The patch generated 9.6% fewer tokens. Cold total throughput fell 1.35%.
* Against A, all-repeat total throughput gained 14.94% and P90 fell 1.99%. Excluding the entire fifth round affected by the cap on A changes those deltas to +0.08% and −1.95%. Device idle while waiting on the eighth previous forward was 23.45 / 23.55 / 23.55 s during repeats. The cache hit fraction was 86.451% on each.
* Accuracy changed +1.04 pp [−1.27, +3.70] and +0.12 pp [−1.62, +1.97] against A and B. The patch matched 79 and 78 of 144 parsed answers respectively. The controls matched each other on 74. Missing values count as wrong, and 95% intervals resample whole documents. No observed aggregate loss, with remaining uncertainty in both directions.

These measurements exercise the extra slots. They do not establish a gain on the replay curve. Compare both PP8 and SP+EP against the parent at the same cap, including time at transfer capacity, throughput, interactivity and TTFT.

## Deferred waits on the last PP stage (#18)

West8 ret1, depth 5. In table order c73561cf6d, b9bdc5a64d and b541bcecd9. The cache split changed from 72:16 to 75:12 in the third arm.

24 concurrent requests, six rounds on the same 24 documents, including two rounds of forks. Real speculative acceptance, bf16, 32,768-token generation limit. The first comparison isolates the send wait change. The last includes a different host-cache partition as well. Each build reached 12 in flight. Across cold and repeated prompts, Perfetto found zero order or depth violations and all eight TPU tracks were present. All three completed the workload.

| Measurement | Parent | Deferred wait | Deferred wait + cache split |
|---|---:|---:|---:|
| Successful long KV pulls / failures | 6 / 0 | 8 / 0 | 4 / 0 |
| Cold total tok/s/chip | 5182.44 | 5224.07 | 5224.14 |
| Cold P90 tok/s | 571.57 | 531.87 | 549.02 |
| Cold PP0 idle with the oldest return outstanding, s | 2.828 | 2.182 | 2.011 |
| Repeat total tok/s/chip | 14087.94 | 8456.10 | 10461.97 |
| Repeat output tok/s/chip | 28.60 | 54.47 | 40.95 |
| Repeat P90 tok/s | 189.86 | 193.01 | 185.13 |
| Repeat mean TTFT, s | 15.23 | 15.19 | 15.55 |
| Repeat generated tokens / capped requests | 32345 / 0 | 103076 / 2 | 62465 / 1 |
| Correct values / 864, including caps | 733 | 729 | 733 |

The isolated change lost 39.98% in repeat total throughput with 3.19× as many generated tokens. Across the three repeat rounds uncapped on both parent and isolated change, total throughput fell 1.07% and P90 fell 11.22%. On the two rounds uncapped across all three, total throughput changed +0.95% and +0.97%, P90 +13.09% and +13.80% vs parent. These post-hoc subsets give different answers. No stable interactivity benefit established.

Score changes vs parent were −0.46 pp (paired 95% interval −3.70 to +2.20) and 0.00 pp (−1.85 to +1.74). Across the 18 requests with a real pull on any build, counts were 93, 93 and 97 correct of 108. All capped generations occurred on requests without a pull. No evidence here of a pull-specific loss. Aggregate equivalence is unresolved. The static test does not reproduce the original warmup stall. A matched stress trial is still required.

## Shared scan (#13) on the depth-five build

Two candidate responses reached the 32,768-token cap in rounds five and six. Among 118 repeat pairs below the cap on both builds, total throughput still fell 1.87% after recomputing each round's span. Output throughput rose from 27.11 to 27.47 and P90 from 205.93 to 209.45. The omitted requests were still running during the experiment. Across all 142 uncapped pairs the score was 740 → 736 of 852 (−0.47 pp, paired interval −2.21 to +1.31). No demonstrated gain or accuracy equivalence. Hold.

## Receiver polling (#19)

Shared NAP, depth one, cap 16 and 72:16. Both table rows use the same 6874303732 patch run. The two 4bdc541b18 controls ran at 19:12:10–19:16:28 and 19:15:23–19:19:43 UTC. The candidate ran at 19:21:58–19:26:14. No overlap with its controls. Repeat total throughput was higher against both, output throughput +1.24% and −1.57%. The observed P90 differences +24.49% and +47.97% exceed the throughput changes. Two copies of the parent differed by 34.48 tok/s on P90. No causal speedup estimate.

Controls agreed on 85/144 parsed answers. The patch agreed with A on 77, B on 87. The patch reversed eight values the controls both got right and gained thirteen both missed. Relative to the mean control score it gained 1.68 pp (paired document bootstrap +0.46 to +2.95 pp). No caps or omissions, no failed pulls or ordering violations. These results do not establish answer equivalence.

## Decode row capacity (#20)

[Draft #20](https://github.com/alisachen-google/sglang-torchtpu/pull/20). Shared NAP, b541bcecd9. Cold total −0.33% vs A and −0.36% vs B. Repeat profile times in UTC were A 19:46:50–19:51:55, 36 rows 19:41:58–19:47:09 and B 20:02:26–20:08:09. The second control finished later and its repeat profile did not overlap either of the first two.

**Inconclusive.** Applied the recipe setting to the same integrated build on all arms. 1P:1D, cap 10, PP8 depth five, real greedy generation, 36 documents × six turns of about 130K prompt tokens. The two 30-row controls bound substantial variability. The treatment overlapped the first control for only 19 s of repeated turns and had no overlap with the second.

| Rows | Repeat total tok/s/chip | Output tok/s/chip | P90 tok/s | TTFT s | Correct /1,296 | Capped /216 |
|---|---:|---:|---:|---:|---:|---:|
| 30 A | 9,842.87 | 18.92 | 253.00 | 27.93 | 1,119 | 0 |
| 36 | 9,652.20 | 31.53 | 214.42 | 25.87 | 1,120 | 1 |
| 30 B | 8,737.83 | 39.89 | 212.19 | 25.50 | 1,110 | 2 |

Repeats with the full data changed total by −1.94% vs A and +10.46% vs B. P90 changed by −15.25% and +1.05%. Responses reaching 32,768 tokens distort output throughput. Restricting **all three** to the same three complete uncapped repeat rounds, total changed +9.99% and +1.80%, output −1.03% and −0.19%, P90 +6.06% and +4.29%. The controls themselves differ by 8.04% in total on those rounds.

Score difference vs the average control +0.42 pp (paired document bootstrap 95% interval −1.20 to +1.97). The two controls matched on 114/216 parsed answers. The candidate matched A on 122 and B on 115. Across values where the controls agreed on correctness it lost 23 and gained 18. The score interval and single TP0 sample above 30 rows preclude a confident accuracy or performance conclusion.

The device pool reported 6,614,784 tokens in every decode. In A / 36 / B order the reconstructed device traces contain 2,089 / 1,893 / 1,948 ordered forward pairs and zero ordering violations. Counted 27 / 34 / 35 successful recalls with no failed pulls. The candidate cleared the functional checks for a controlled pilot. Keep the default unchanged pending stronger evidence.

## Landing size #21

NAP 1P:1D, b541bcecd9, cap 12, 24 documents. The 32 MiB control measured 20:15:40–20:20:09 UTC and 24 MiB measured 20:16:44–20:20:22. The largest landing changed from 32 to 24 pages. Both showed 86.45% repeat hits. The same 5,892-page interval required 208 vs 266 transfers. The reconstructed traces show 1,026 / 1,019 ordered pairs, zero ordering errors, 7 / 3 host recalls and zero failed pulls.

Two capped control answers explain much of the apparent +35.43% total and −52.42% output change. Restricting both to the same four complete uncapped repeat rounds gives −0.39% total, +7.13% output, +3.76% P90 and +0.55% TTFT. 78/144 parsed answers agreed. Excluding just the two capped request IDs from both arms yields 734 vs 727 correct of 852, −0.82 pp [−3.03, +1.18]. Accuracy equivalence is unresolved. Test the mechanism under simulated acceptance before drawing conclusions on speed.

## Archived NAP tests for #22, #23 and #24

On December 27 each arm ran 24 documents, 144 generated answers, 864 values, 130K context, real acceptance, temperature zero, five repeat rounds and a 32,768-token output cap. Source and archived request coverage checked on December 28 after the JobSets expired. Terminal cluster status is unavailable. Compare only within each row. Bootstrap intervals resample the 24 documents.

| Draft | Cold total change | Repeat total tok/s/chip | Repeat output tok/s/chip | Repeat P90 tok/s | Repeat TTFT s | Correct /864 | Change in pp [95% CI] | Capped /144 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [#22](https://github.com/alisachen-google/sglang-torchtpu/pull/22) | +1.30% | 10,639.73 → 13,835.23 | 41.28 → 29.21 | 206.59 → 204.77 | 15.30 → 15.31 | 734 → 737 | +0.35 [−1.74, +2.66] | 1 → 0 |
| [#23](https://github.com/alisachen-google/sglang-torchtpu/pull/23) | +0.94% | 10,639.73 → 10,359.31 | 41.28 → 65.48 | 206.59 → 211.32 | 15.30 → 15.27 | 734 → 736 | +0.23 [−3.13, +3.59] | 1 → 2 |
| [#24](https://github.com/alisachen-google/sglang-torchtpu/pull/24) | −1.02% | 13,054.85 → 9,986.38 | 31.23 → 38.85 | 210.42 → 229.80 | 15.31 → 15.48 | 735 → 737 | +0.23 [−1.85, +2.32] | 0 → 1 |

s27-stref-8 b541bcecd9 controls s27-stcut-8 3f9da3372d and s27-stage64-8 b541bcecd9. The latter changed the decode staging allocation from 96 to 64 GiB and reduced staging slots from three to two. s27-jbase-8 b541bcecd9 controls s27-jlim-8 9b0ea9ae69. The 1.36M token budget with floor ten reduced peak requests from 12 to 10. Four samples at ten had ready backlog.

The main results keep every request. Removing a repeat round from both arms whenever either hit the cap is a sensitivity check. Total throughput and P90 changed by −2.74% and −12.36% on four rounds for #22, −1.45% and +7.22% on three for #23, +4.97% and +7.34% on four for #24. The #24 subset lost 11.59% output throughput. Parsed answers agreed on only 81, 84 and 69 turns out of 144 respectively. No sample establishes equivalence. The point estimates are vulnerable to response-length variation.

## 2026-12-28 23:43 UTC. PP kernel integration, default global block

West8 kernel28. 1P:1D, eight active chips, cap 14, verify four, real bf16 draft acceptance. Static long-context fork workload with 24 documents and six rounds, same client hashes. Started at 23:16:55 and 23:36:42 UTC. All 144 long requests completed per arm. Captured and checked both trace and engine archives before release. Branch b541bcecd9 vs integrated 4d8cf0128f, which brings #3020 at 105addf06d and the PP workspace bound 1edb88c592. At BKV 1024 this bound does not change the tile. Do not attribute this to #25.

| Run | Phase | Seconds | Total per chip | Output per chip | P90 | Mean TTFT | Correct | Capped |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s28-classic-1 j-9e47f70f-14c8-4ba3-bd4d | cold | 76.70 | 5,161.98 | 62.58 | 627.60 | 41.57 | 123/144 | 1 |
| s28-pkern-1 j-1fa6aed8-00ee-4a6d-8dd7 | cold | 70.90 | 5,530.32 | 14.05 | 637.49 | 39.33 | 126/144 | 0 |
| s28-classic-1 | reuse | 139.38 | 14,289.96 | 32.92 | 272.73 | 15.28 | 607/720 | 0 |
| s28-pkern-1 | reuse | 127.83 | 15,574.67 | 28.38 | 232.14 | 14.16 | 610/720 | 0 |

Reuse hit 86.451% on each arm. Real recalls used 5/5 vs 4/4. Throughput +8.99% total, −13.79% output. P90 −14.88% with mean TTFT down 7.35%. Generated 36,711 vs 29,026 tokens. On 70 paired responses differing by less than 20% of the larger output length, mean lengths 222.41 vs 220.79, P90 275.21 vs 253.10. On the three growth rounds P90 253.39 vs 227.34, on the two forks 706.74 vs 733.26. Treat these as client timing diagnostics. Short responses can finish in a few streaming chunks.

All long requests scored 730 vs 736 of 864. Paired document bootstrap 95% interval for the change +0.694 pp is [−2.083,+3.588] pp. On 143 mutually uncapped requests 730 vs 730 of 858, 44 right-to-wrong and 44 wrong-to-right transitions. Extracted answers identical on 44/144, including 32/120 on reuse. The test does not establish accuracy non-inferiority.

Perfetto reuse. PP0 83.3% vs 82.2% service, 24.90 vs 22.67 µs per new token. Mean split9 service over 565 vs 568 batches fell from 200 to 182 ms on PP0 and 202 to 184 ms on PP6. Average pipeline time 2,001 vs 1,837 ms, of which 1,455 vs 1,323 ms service. Eligible pending-return idle 2.21 vs 2.16 s. Decode sampled running requests 1.81 vs 1.94 and acceptance 3.261 vs 3.154. The prefill service change warrants testing at fixed acceptance. It cannot establish a better AgentX curve.

Reuse burst check. Run repro/pp-handoff/static/burst.py s28-classic-1 s28-pkern-1 in the archive directory. Across append rounds 2, 4 and 6 the mean first-token spread for 24 clients narrowed from 3.01 to 2.65 s. For each request average the number of concurrent client streams (including itself) over its streaming interval. The mean rose from 6.27 to 6.72, while mean peak count changed from 10.00 to 9.67. TP0 averaged 5.20 vs 5.76 running and acceptance 3.129 vs 3.126 on 25 vs 21 logged samples lying in whole seconds of these rounds. Fork-round streaming overlap 1.15 vs 1.02. This supports a burstier handoff as one explanation of the slower tail, with limited sampling. Compare fixed cap at equal arrivals in a future test.

## 2026-12-29. Static workload crossing UTC midnight

The reported prefix hits dropped to zero on 24 of 24 appends immediately after midnight in two runs, despite deterministic client documents. Full reuse arms are disqualified. Preserve all original data. For clock-only trace parsers, local derived copies for the two crossing phases shift time by 12 hours modulo 24. A subsequent post-midnight arm needs the previous day's compilation records excluded from the per-stage sequence match. Only the diagnostic views use shifted clocks. No change to client scores.

* [Workspace cap #25, impact](https://github.com/alisachen-google/sglang-torchtpu/pull/25#issuecomment-8168702678). s28-pbef-1 j-2476eb27-7fa0-4928-95c7 vs s28-paft-1 j-00308958-4d1c-47bc-8afd, cap 14 and BKV 4096. Both cold and first append phases completed before midnight. Compared 48 turns. Total tok/s/chip 7,704.76 vs 7,948.88, output 14.58 vs 15.20, P90 271.84 vs 263.94, TTFT 27.85 vs 27.23 s. 254 vs 250 of 288 correct, −1.39 pp [−5.21,+2.08] with 23/48 identical extracted answers. Cold stage 0 service 28.29 vs 28.13 µs per token. Pipeline service sum 1,731 vs 1,697 ms. The third round of the treatment straddled midnight. No recall completed on the treatment. Both archives checked and jobs released.
* qfour28 s28-qsbase-1 j-6e06d500-2417-433b-b1bd vs s28-qsnew-1 j-7418dcee-752f-4228-8ae6. Static cap six verify four. The base lost all cached tokens on long6, the first round started after midnight. Exclude the entire repeat comparison. The first four complete rounds (one cap each) are diagnostic only as they used opposite UTC dates. Total 8,402.55 vs 8,527.58, output 38.10 vs 36.80, P90 283.04 vs 283.03, mean TTFT 20.43 vs 20.68 s. 478 vs 496 of 576, +3.125 pp [−0.174,+6.250], 40/96 identical answers. Five recalls used on each run over all reuse rounds. Both archives verified and jobs released.

## 2026-12-29. Bounded load-ahead with worker verification

[Draft #27, impact](https://github.com/alisachen-google/sglang-torchtpu/pull/27#issuecomment-8169479901) on West8. Same 1P:1D and cap six. Real acceptance, identical 24 long documents, six rounds. Intrusive page verification on both arms. Control s28-abase-1 j-f6cf6d9a-ef9e-4c3d-80ce 8a90b3e413 at 00:07:41–00:13:38 vs s28-ald-1 j-0dbc7884-fa67-493f-9075 d6665d313a at 00:32:12–00:38:12. Both archived and released.

| Reuse phase | Control | Load ahead |
| --- | ---: | ---: |
| Total tok/s/chip | 7,438.23 | 7,311.88 |
| Output tok/s/chip | 29.54 | 20.07 |
| P90 interactivity | 320.92 | 309.45 |
| TTFT seconds | 28.85 | 28.77 |
| Cached input | 86.451% | 86.451% |
| Correct, of 720 | 610 | 625 |
| Truncated responses | 1 | 0 |

Exclude the entire round with a baseline cap and the untruncated four rounds still lose 2.38% total throughput and 1.74% P90. Output throughput swings from −32.06% to +44.75% with that exclusion. Full six-round score 735 vs 753 of 864. Paired difference +2.08 pp [−0.12,+4.51], only 56 of 144 identical answers. No output equivalence claim.

All eight stages loaded 1,933,056 tokens in 23 attempts each. 14 pins removed at departure and nine expired per stage. PP0 logged nine quota skips and 0.084 s of uncovered copy waits, 554 verified pages and 16 unknown, with zero mismatches. Perfetto PP0 occupancy 39.15% vs 38.54%, mean 165.3 vs 165.6 ms. Stage alignment 642/642 vs 640/640. Pipeline late host launches averaged 1,550 vs 1,525 ms. Return-pending idle time fell from 7.46 to 5.65 s, but the saved time did not improve forward utilization. Hold the original change out of production. Screen the bounded retry only once.

## 2026-12-29 01:38 UTC. Full isolated workspace rerun

West8 vmemr28 single pair. s28-pbef-2 j-b046be87-a413-4fdc-919a cfe19efec0 timed 01:20:39–01:25:25, s28-paft-2 j-b59ffe74-640c-46ff-9746 4d8cf0128f timed 01:29:38–01:34:05. Both archived and released. [Draft #25 results](https://github.com/alisachen-google/sglang-torchtpu/pull/25#issuecomment-8170663718). PP kernel #3020 105addf06d with and without the 1edb88c592 change. This replaces the partial cross-date screen for analysis.

### Complete static rerun with the 4,096-key block

One PP8 prefill and one decode replica on eight TPU7x chips, verification width four, real bf16 draft acceptance, decode cap 14. Same client and prompts, 24 documents and six rounds. The two starts were nine minutes apart on the same cluster. The serving change under test was the PP workspace bound. This rerun completed on a single UTC day.

| Measure | Before | With bound |
|---|---:|---:|
| Cold total tok/s per chip | 4,126.18 | 4,147.17 |
| Cold P90 tok/s | 1,390.44 | 978.92 |
| Five reuse rounds total tok/s per chip | 10,516.12 | 11,627.08 |
| Reuse output tok/s per chip | 40.53 | 20.61 |
| Reuse P90 tok/s | 302.53 | 296.89 |
| Reuse mean TTFT, seconds | 18.89 | 18.87 |
| Reuse cache hit | 86.451% | 86.451% |
| Correct values, all rounds | 734/864 | 742/864 |

**Impact.** The apparent +10.56% in reuse throughput is sensitive to one baseline response hitting the output cap. In that round the baseline generated 37,955 tokens versus 6,074. Excluding that entire round from both arms leaves +1.66% total, −4.38% output and −3.90% P90 over four reuse rounds. Counting all five, P90 changed −1.86%. No demonstrated end-to-end speedup from this pair.

The stage-zero Perfetto device track averaged 218.1 → 214.3 ms per reuse step over 697 → 700 steps. All eight device tracks were present per server. All four baseline and five bounded-build pulls completed and the requested prefix was present at admission. No client errors.

The six-round score difference was +0.93 percentage points with a paired document bootstrap 95% interval from −2.08 to +3.94 points. Only 53 of 144 extracted responses matched exactly. There were six missing values on the control and zero on the treatment. This does not establish output equivalence or rule out a regression. Retain the change for workspace headroom pending more evidence.

## December 29, matched request sets and output cap sensitivity

All trials below used one PP8 prefill and one TP8 decoder, 8 TPU7x chips, real bf16 draft acceptance, 24 fixed documents and 6 scored rounds. The reuse rows cover rounds 2–6. The second row in each block with a cap drops the entire affected round on both sides. This sensitivity analysis changes the workload. It cannot recover an uncapped result or support a causal effect size. Throughput includes all input and output tokens divided by 8 and by client time. Output counts only generated tokens. Higher P90 is faster.

| Comparison and reuse set | Total tokens/s/chip | Output tokens/s/chip | P90 tokens/s | Mean TTFT s | Correct fields |
|---|---:|---:|---:|---:|---:|
| West8, v3 TP8 decode, all five | 15,361 → 15,260 | 27.30 → 27.47 | 289.71 → 294.39 | 14.24 → 14.38 | 621 → 619 / 720 |
| West8, smaller decode tile, all five | 15,260 → 12,290 | 27.47 → 49.52 | 294.39 → 289.48 | 14.38 → 13.90 | 619 → 601 / 720 |
| Same, omit round 4 | 12,764 → 13,082 | 23.24 → 26.47 | 315.88 → 304.71 | 17.13 → 16.67 | 497 → 489 / 576 |
| Default cluster, fused draft, all five | 9,639 → 11,638 | 37.00 → 21.41 | 542.01 → 643.99 | 22.90 → 18.46 | 614 → 611 / 720 |
| Same, omit round 5 | 14,054 → 14,475 | 24.74 → 26.32 | 550.31 → 638.87 | 15.43 → 15.04 | 490 → 488 / 576 |
| West8, interior page check, all five | 7,208 → 7,035 | 13.00 → 26.85 | 347.28 → 337.71 | 29.22 → 30.11 | 619 → 620 / 720 |
| Same, omit round 5 | 7,927 → 7,886 | 14.16 → 14.26 | 333.81 → 330.25 | 26.92 → 26.69 | 499 → 501 / 576 |

Cached input was 86.451% for every five-round run. Paired document bootstrap intervals use the same 24 documents in all six rounds. A capped response left six fields missing. Exact match compares the extracted answers. The intervals include zero, and none establishes equivalent accuracy.

| Comparison | All correct fields out of 864 | Change in points and paired 95% interval | Exact out of 144 | Cap | Measured windows UTC |
|---|---:|---:|---:|---|---|
| v3 decode | 748 → 747 | −0.12 [−2.43, +2.20] | 54 | Neither | 02:41:57–02:45:17 and 02:53:37–02:56:59 |
| Smaller tile | 747 → 726 | −2.43 [−5.32, +0.35] | 58 | Candidate | 02:53:37–02:56:59 and 03:07:07–03:11:01 |
| Fused draft | 741 → 737 | −0.46 [−2.20, +1.39] | 82 | Baseline | 02:59:35–03:04:18 and 02:51:54–02:56:03 |
| Interior check | 742 → 746 | +0.46 [−2.08, +3.01] | 69 | Candidate | 02:58:19–03:04:22 and 02:59:04–03:05:14 |

**Kernel detail.** Only the verification pair has overlapping windows. Perfetto has eight tracks per server. The TP8 v3 change saved target time on the smallest bucket (4.319 → 3.948 ms) but the pre-draft gap rose from 1.183 to 1.647 ms. Mean complete step 6.750 → 6.860 ms. On split 13, target 9.505 → 9.176 and complete step 10.794 → 10.557 ms. These are reuse steps without separately marked copies or extra work. The smaller-tile configuration improved split 13 further to 8.150 and 9.666 ms, respectively, with a different mix of requests. Since the client lost both P90 and correct fields, leave this setting out of the main stack. Both v3 tests used cap six and width four.

**High interactivity.** The fused draft, head and KV writer at cap one and verify eight merit more testing. After excluding round five on both sides, the changes were +3.00% total, +6.39% output and +16.09% P90. Stage-zero device time per forward rose from 169.1 to 171.6 ms across all reuse steps. Keep the client and kernel evidence separate.

**Page verification.** [Draft #29 validation](https://github.com/alisachen-google/sglang-torchtpu/pull/29#issuecomment-8172864106). Control verified 554 pages per stage, and 16–32 were unknown. Candidate verified 285–293 per stage and zero unknown. Zero reported mismatches. The candidate reported a late offer. A completed timely interior recall is still required.

**Receipts.** v3 j-ed6dd81f-80b0-49bb-8f7b vs j-3bc4c516-5437-4c8e-a87b, 4d8cf0128f vs 8a90b3e413. Smaller tile on the second tree j-19c4a51c-f2a9-444e-8254 with SGLANG_TPU_MUSE_MK_DEV_BASE_STEP_MAX_ROWS=16. Fused draft j-4e98231e-9f52-4869-8360 vs j-f103b371-1cfc-446e-a9df on b541bcecd9. Interior check j-15d8ea6c-2157-4e5d-aeac vs j-7b2da53b-d567-4acc-8175, cbe05588e8 vs cc5a956412.

### Verify eight at cap one with the v3 TP8 decode change

Default cluster on December 29. s28-qebase-1 j-72a8a175-54b0-4a45-a357 (4d8cf0128f, 03:36:20–03:40:12 UTC) and s28-qenew-1 j-8f336411-1dd8-4b89-bbcb (8a90b3e413, 03:37:44–03:41:40 UTC). PP remains fixed. Both sides use the three fused paths and real acceptance with the shipped draft. The two measured reuse windows overlap for 77 seconds. No response hit the length cap. Each side answered all 864 fields.

| Metric | Before | v3 decode |
|---|---:|---:|
| Cold total tokens/s/chip | 5,539.73 | 5,527.88 |
| Cold P90 | 999.78 | 916.75 |
| Reuse total tokens/s/chip | 12,461.12 | 12,172.63 |
| Reuse output tokens/s/chip | 22.07 | 22.80 |
| Reuse P90 | 603.82 | 636.79 |
| Reuse mean TTFT in seconds | 17.69 | 18.06 |
| Reuse cached input | 86.451% | 86.451% |
| All correct fields | 742 | 732 |

Reuse P90 improved 5.46% and output 3.31%, with total throughput down 2.32%. All-round paired accuracy difference −1.16 points, 95% interval −3.82 to +1.51, 61 of 144 matching extracted responses. Do not promote this result as a joint win or evidence of identical answers. Reuse PP0 first-device forwards took 155.8 → 152.9 ms each across 690 → 699 steps. Both sides recorded four pulls during reuse. Among single-row, no-copy decode steps with no separately marked extras and under 30 ms, 6,062 → 6,632 steps, target 5.128 → 4.876 ms, draft 1.201 → 1.203 ms, mean step 7.175 → 6.970 ms.

## Exos IPv6 and router validation on 1P:2D

[Draft #31](https://github.com/alisachen-google/sglang-torchtpu/pull/31#issuecomment-8173434148) and [draft #32](https://github.com/alisachen-google/sglang-torchtpu/pull/32#issuecomment-8173521672) both ran on b9836dfa27 in this study. There were no timed requests on the failed IPv6 baseline. Registration and service worked after the fix. The router never recorded an admission after queueing or a 429 here, so there is no separate queue performance estimate either.

The routing check used 12 active chips, one PP8 prefill and two decoders, real bf16 draft, width four, cap six and a stable identifier per document. P had 18 GiB per rank, D had 6 GiB plus 60 for the PP stage store. Random j-de1e257f-4168-4740-bd42 ran 03:13:07–03:18:59 UTC on December 29. Session affinity j-82ddd90e-8ab7-4783-b96b ran 03:20:40–03:26:26, using resident decode KV with a 60 second cooldown. The second job restarted before measurement. Both attempts were archived. Only the final three pods contribute counters. The measurements were sequential.

| Metric | Random | Affinity |
|---|---:|---:|
| Cold total token/s/chip | 2,976.61 | 2,967.72 |
| Cold P90 | 732.13 | 714.32 |
| Reuse total token/s/chip | 5,074.11 | 5,132.18 |
| Reuse output token/s/chip | 19.85 | 9.50 |
| Reuse P90 | 410.68 | 543.59 |
| Reuse mean TTFT in seconds | 28.15 | 27.43 |
| Reuse cached input | 83.539% | 86.451% |
| Scored HTTP successes | 144 | 144 |
| Cold correct fields / 144 | 127 | 129 |
| All correct fields / 864 | 735 | 738 |

One random response hit the cap with six missing values. Across all requests, paired accuracy changed +0.35 pp [−1.39, +2.32] and extracted answers agreed on 76/144 requests. Omitting round five from both arms for a sensitivity analysis gives 96 reuse requests each. Total throughput went from 5,605.49 to 5,566.93, output from 9.94 to 10.45, P90 from 374.80 to 527.26 and cache hit from 85.802% to 88.035%. All eight stages matched 636/636 and 624/624 reuse batches, with 33/33 and 32/32 pushes stored and zero completed reuse pulls. Test with a larger working set before attributing changes to recall.

### December 29. Retry of a skipped prefetch, draft #30

West8, one PP8 prefill and one decoder, 8 effective chips, real generation. Control s28-told-1 j-212b364c-530b-4ecc-8b80 a5785b5fca ran 03:57:29–04:03:36 UTC. Treatment s28-tnew-1 j-fdc28100-05bb-441c-aa88 0761c7ecf9 ran 04:01:48–04:08:31. Only part of the phases overlapped.

| Metric | Control | Retry |
|---|---:|---:|
| Cold total tokens/s/chip | 4,551.98 | 4,477.75 |
| Reuse total tokens/s/chip | 7,122.26 | 6,347.30 |
| Reuse P90 | 348.19 | 338.98 |
| Reuse cached input | 86.451% | 86.451% |
| Correct fields / 864 | 728 | 730 |
| Length-capped responses | 0 | 2 |

The capped responses left twelve missing values and inflated output throughput from 12.48 to 36.78. Omitting rounds five and six on both sides leaves 72 reuse requests per arm. Total throughput 6,603.78 vs 6,347.10 (−3.89%), output 11.24 vs 10.87, P90 316.90 vs 312.47. Paired field accuracy difference +0.23 pp [−3.82, +3.94], 50/144 extracted answers identical. Equivalence is unresolved.

All eight PP ranks reported three retry recoveries apiece. Total loads 27 vs 26 and tokens 2,464,256 vs 2,391,808. No unknown or mismatched pages among 285–293 verified per stage. Stage-zero exposed copy wait summed to 134 vs 120 ms over 637 aligned reuse forwards. The control already hid almost all copies here. Leave the retry out of the next serving trial. [Review measurements](https://github.com/alisachen-google/sglang-torchtpu/pull/30#issuecomment-8173916068).

### December 29. Packed PP8 exchange, draft #33

West8 s28-gold-1 j-f40e02bc-90e7-4163-83e1 b541bcecd9, 04:07:41–04:13:50 UTC. s28-gnew-1 j-176c8659-5b6a-487d-bf19 6a3a787f6d, 04:17:30–04:23:40 UTC. Consecutive measured intervals. Eight serving chips each. Both archives verified and released. [Review discussion](https://github.com/alisachen-google/sglang-torchtpu/pull/33#issuecomment-8174202559).

| Metric | Original collective | Packed collective |
|---|---:|---:|
| Cold total tokens/s/chip | 4,320.86 | 4,283.56 |
| Cold P90 in tokens/s | 510.26 | 615.04 |
| Reuse total tokens/s/chip | 7,200.32 | 7,199.87 |
| Reuse output tokens/s/chip | 28.48 | 29.77 |
| Reuse P90 in tokens/s | 341.65 | 311.16 |
| Reuse mean TTFT in seconds | 29.76 | 28.37 |
| Reuse cached input | 86.451% | 86.451% |
| Correct fields out of 864 | 735 | 737 |
| Successful requests out of 144 | 144 | 144 |
| Capped replies | 1 | 1 |

Both arms hit the generation limit in round five. Removing that entire round on both sides leaves 96 reuse requests per arm. Total throughput rises by 2.17% (7,951.12 to 8,123.63), output throughput rises from 15.29 to 17.47 and P90 falls by 9.39% (337.27 to 305.61). The change in output length makes the output-rate result hard to interpret. The full paired accuracy difference was +0.23 pp with a 95% interval of −1.51 to +2.08. Extracted fields agreed on 81 of 143 mutually answered requests, with one additional shared missing response. Equivalence is unresolved.

All eight prefill stages aligned on 642 vs 640 reuse forwards. Stage-zero device time occupied 41.84% of both intervals. Each control stage recorded two pulls and 554 verified pages, along with 16–32 pages without a reference digest and no mismatches. The treatment held three offers and recorded no completed pulls. This test cannot validate the candidate's recall path. Measure it under sustained cache pressure before promotion.

## Dec 29, Exos host-hit cap retry, #31

`ex29-hfree-2` (`j-109f2d53-3369-40a6-9740`, 04:21:12–04:26:53 UTC) and `ex29-hbound-2` (`j-07068051-ae92-4b55-b6e2`, 04:20:24–04:26:25 UTC) used `8a0d16c399` on both sides. The host-hit cap differs. Both archives passed verification and the jobs were released. [Draft discussion](https://github.com/alisachen-google/sglang-torchtpu/pull/31#issuecomment-8174795569).

### IPv6 follow-up on one decoder

Two 1P1D deployments with the IPv6 fix and 60 GiB per-rank stage storage completed all 144 scored requests each, including a real 70,912-token restore per stage and no registration failures. Both earlier attempts at 75 GiB stopped in warmup. The smaller budget and the retry both changed, so this does not isolate the cause of that failure. There is no pre-fix performance comparison on this cluster.

The simultaneous deployments used the same 8a0d16c399 code. The second additionally capped cumulative host-hit tokens per prefill batch at 262,144. The following table measures that scheduling experiment only. Both used real generation and eight serving chips.

| Metric | No limit | 262,144 limit |
|---|---:|---:|
| Cold total tokens/s/chip | 4,383.88 | 4,414.43 |
| Reuse total tokens/s/chip | 7,945.53 | 7,347.62 |
| Reuse output tokens/s/chip | 15.15 | 28.26 |
| Reuse P90 | 322.85 | 339.20 |
| Reuse mean TTFT in seconds | 27.96 | 27.91 |
| Correct fields / 864 | 737 | 734 |
| Length-capped responses | 0 | 1 |

One capped response inflated the output rate in the limited arm. Removing round five on both sides gives 96 reuse requests per arm. Total throughput fell 3.96% (8,777.79 to 8,430.20), output fell 2.80% (15.72 to 15.28) and P90 rose 3.85% (316.08 to 328.25). Overall paired field accuracy changed −0.35 pp with a 95% interval of −2.32 to +1.39. Extracted answers agreed on 80/144 requests. Equivalence is unresolved.

Stage-zero forwards occupied 46.4% vs 42.9% of the reuse interval. All eight stages aligned on 637 vs 642 batches. Only 7/1,029 vs 0/1,033 captured prefill batches exceeded the limit. The older page checker verified 277 pages and lacked 8–16 reference digests per stage on both sides, with zero reported mismatches. Subsequent pool tests will include the interior-window checker from #29. Leave this host-hit cap out of the next serving trial.

### Dec 29 06:26 UTC — decode pool ratio, draft #35

[Report and measurements](https://github.com/alisachen-google/sglang-torchtpu/pull/35#issuecomment-8176673862). The only difference across the two simultaneous Exos 1P:1D arms was the existing decode ratio. Both used cf80076d55 at cap 14 with real BF16 draft on eight chips and P18 D6+60. The prefill kernel matched 3adf07f62c. The jobs were ex29-mem16-1 `j-f74ca2a2-e79d-400c-b59e` and ex29-mem32-1 `j-879f0056-e981-40d2-b2e9`. Archived native logs, client rows, coverage, counters and Perfetto for both before release.

| Metric | Default 1/16 | Candidate 1/32 |
| --- | ---: | ---: |
| Full capacity | 6,614,784 | 7,267,072 |
| Window capacity | 411,648 | 225,280 |
| Full high water | 48.62% | 44.26% |
| Window high water | 13.56% | 24.66% |
| Cold total tokens/s/chip | 4,303.54 | 4,404.30 |
| Repeat total tokens/s/chip | 6,974.95 | 7,233.60 |
| Repeat output tokens/s/chip | 27.09 | 13.27 |
| Repeat P90 tokens/s | 326.70 | 345.69 |
| Repeat TTFT in seconds | 28.37 | 29.23 |
| Repeat hit rate | 86.451% | 86.451% |
| Correct fields / 864 | 730 | 738 |
| Answer caps / 144 | 1 | 0 |

The apparent 3.71% repeat throughput gain reversed when excluding both fifth rounds to check sensitivity to the one baseline answer at the 32,768-token cap. On the other four repeat rounds, 96 turns, total throughput fell 5.87%, output fell 8.27% and P90 grew 4.79%. Mean TTFT grew 4.85%. All-stage alignment 640/640 vs 636/636 batches. Stage-zero forward occupancy was 40.6% and 42.2%. Two vs one recall on every stage with no failed calls. The paired field difference of +0.93 pp had a 95% bootstrap interval of [−0.69, +2.55]. Exactly 80 answers matched. Retain the default in the frontier. Revisit on a workload that actually approaches capacity.

### Dec 29 07:08 UTC. Verified recalls at higher host pressure

Two independent West8 pairs. P12 D6+75, 196,608-token context, cap six and real BF16 draft acceptance with four positions, 24 documents and six rounds. Each row below uses all five repeat rounds for throughput in tokens/s/chip, P90 in tokens/s, mean TTFT in seconds and field scores out of 720. Each static case uses 8 chips. Control vs treatment comparisons stay within each pair.

| Treatment | IDs in MAIN_PORT | Total | Output | P90 | TTFT | Fields | Full run fields / 864 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original budget | s28-rbef-1 | 5538.72 | 10.82 | 492.23 | 32.76 | 620 | 749 |
| [Context budget #36](https://github.com/alisachen-google/sglang-torchtpu/pull/36#issuecomment-8177580716) | s28-raft-1 | 5368.72 | 20.79 | 367.31 | 33.39 | 610 | 737 |
| Raw | s28-zbase-1 | 5886.58 | 10.25 | 499.07 | 29.78 | 630 | 758 |
| [Compressed #26](https://github.com/alisachen-google/sglang-torchtpu/pull/26#issuecomment-8177579041) | s28-zfull-1 | 5595.98 | 10.16 | 392.86 | 32.18 | 628 | 747 |

* #36 cf80076d55 vs cd25800c89. Two waits, one late recall with the new budget. Repeat verified pages ranged from 3,467–3,531 to 4,274–4,354 per stage over the test. One treatment answer hit the length cap in round six. Removing it together with the entire corresponding round on both arms, total fell 4.19%, output 12.79% and P90 21.22%. Prefill Perfetto tracks showed 903 vs 865 forwards and 45.22 vs 41.49% activity on the first rank. All six rounds had 82/144 matching answers and 32/144 exact outputs. The paired document bootstrap interval for the field difference was −3.36 to +0.46 points.
* #26 both 5fc5091a5a, raw vs 0.90 with 4,096 staging pages. Codec activity included real restores. Repeat pulls fell 8 to 4, skipped as too slow rose 1 to 5. All stages verified 3,752–3,824 pages on raw and 2,090–2,122 with compression over the test. One compressed response reached the cold output cap. The repeats had no capped turns or missing fields. Across six rounds, 73/144 answers and 5/144 exact outputs matched. Paired field interval −3.82 to +1.04 points. These modes remain disabled. Byte verification is a separate measurement from answer equivalence.

### Dec 29 07:26 UTC. Exos early streaming headers, draft #34

Paired PP8 prefill and TP8 decode, eight effective chips per arm, 24 long documents over six rounds with the same 19,026,631 input tokens. Real BF16 speculative acceptance at width four and cap six. Both clients finished all 144 turns without a request error.

| Metric | Default | Early HTTP headers |
| --- | ---: | ---: |
| Repeat total tokens/s/chip | 6,204.47 | 7,065.45 |
| Repeat output tokens/s/chip | 37.46 | 26.78 |
| Repeat P90 tokens/s/user | 296.60 | 279.85 |
| Repeat mean TTFT, seconds | 26.83 | 27.69 |
| Repeat cache hit | 86.451% | 86.451% |
| Repeat fields correct / 720 | 596 | 612 |
| All fields correct / 864 | 724 | 741 |
| Capped outputs / 144 | 2 | 1 |

Total throughput rose 13.88% in the five repeat rounds while output throughput fell 28.51% and P90 fell 5.65%. Long capped generations landed in different rounds. Excluding any round with a cap on either side left 48 paired turns. On those, total throughput changed from 5,317.68 to 5,253.86 (−1.20%), output from 9.69 to 9.07 (−6.40%) and P90 from 315.96 to 286.50 (−9.32%). This sensitivity check covers a smaller workload mix.

Perfetto recorded eight tracks on each worker. PP stage zero spent 36.0% vs 40.9% of repeat time in forward execution. Only the treatment consumed a remote recall, with 277 pages verified at each stage. Across all rounds, 73/144 answers and 31/144 exact outputs matched. The paired document bootstrap 95% interval for the +1.97 percentage point field difference was [0.00, +4.05]. Exact equivalence remains unproven. Keep this option for measuring stream arrival consistently. This pair gives no robust evidence for a speed gain.

### Dec 29 07:49 UTC. Port allocation and early cold recalls

West8. 1P1D PP8 against TP8. Same baseline cf80076d55 for each pair, 8 chips per run. 24 documents for six rounds with 196,608 context, 1M device capacity and 12 GiB host per prefill rank. Decode 6+75 GiB per rank. Cap six, shipped BF16 real draft. Each run completed all 144 client requests with no request errors. The following rows are within-pair aggregates over the five reuse rounds.

| Setting | Total / chip | Output / chip | Client P90 | Mean TTFT s | Fields / 720 | First-to-last output under 10ms / 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Port control | 5,504.30 | 12.31 | 645.03 | 34.45 | 610 | 80 |
| [#37](https://github.com/alisachen-google/sglang-torchtpu/pull/37#issuecomment-8178554743) 6b94b95ba7 | 5,249.04 | 9.57 | 345.32 | 35.20 | 610 | 67 |
| Cold control | 5,216.46 | 20.06 | 414.35 | 35.53 | 617 | 74 |
| [#38](https://github.com/alisachen-google/sglang-torchtpu/pull/38#issuecomment-8178554899) 9ba6daf623 | 4,960.80 | 8.80 | 572.43 | 37.89 | 612 | 71 |

* #37. 17 distinct P and 25 distinct D control ports. No transfer deadline on either side. 10 completed reads each, stage-zero native landing mean 863 vs 625 ms and late recalls two vs zero. Decision to admission rose from 19.3 to 31.8 s. PP0 repeat forward share 40.79% vs 42.46%. Verified 5,087–5,183 and 4,274–4,354 pages on eight stages. Field totals 738 vs 737/864, paired 95% document bootstrap interval −2.66 to +2.08 points. 82/144 matching answers, 28/144 exact outputs. No evidence of faster service. The reliability effect needs the original fault.
* #38. Four early pulls per stage. 9 vs 10 total successful reads (3,752–3,824 vs 4,517–4,597 verified pages), 729,344 vs 1,064,960 tokens consumed at admission. Mean PP0 evaluation to decision 3.33 vs 0.70 s, decision to completion 4.33 vs 6.30 s and decision to admission 26.89 vs 29.20 s. Whole-second timing across different requests. PP0 repeat forward share 41.05% vs 41.64%. A baseline reply hit the cap in round three. Removing that round leaves 96 repeat turns each with total −14.63%, output −16.20%, TTFT +10.60% and client P90 +33.71%. For 15 uncapped pairs with both output spans at least 100 ms, P90 326 vs 416. At 250 ms only eight pairs remain and P90 changes direction, 312 vs 292. All-round field totals 746 vs 740/864, interval −2.55 to +1.39 points. 84/144 matching answers, 30/144 exact outputs. Keep the standard start.
* Both tests had no page mismatches. The verification does not imply answer equivalence. Delivery buffering makes the static client rate especially sensitive to the output distribution.

### Dec 29, serialized writes with the initial four-writer threshold

One PP8 host and one D host in West8, 24 documents with six passes, one million device tokens and 196,608 context. Real BF16 acceptance. Throughput and score below cover the five repeated phases.

| Version | Total / chip | Output / chip | P90 | Mean TTFT s | Correct / 720 | Identical parsed answers / 144 |
|---|---:|---:|---:|---:|---:|---:|
| Control | 4,011.98 | 7.10 | 421.74 | 47.58 | 613 | — |
| [#39 initial](https://github.com/alisachen-google/sglang-torchtpu/pull/39#issuecomment-8179549117) | 4,572.08 | 17.76 | 332.22 | 37.74 | 618 | 82 |

* No treatment exposure. Page verification limited writes to one, with four and two over-budget read evaluations against a busy writer. The old condition required four. PP0 completed 25 vs 23 pulls. No byte mismatches or native transfer failures. Cold score 127 vs 124 of 144.
* The candidate hit the response cap once in pass two. Excluding that pass gave 3,869.41 vs 4,572.85 total and 6.87 vs 8.48 output per chip. Only 21 repeat requests showed at least 100 ms of client streaming on both sides. Their paired P90 was 325.50 vs 361.75. No evidence for speedup or answer equivalence.

### Dec 29, serialized writes with the corrected limit

The real-generation check for [#39 at ec8cb44f2f](https://github.com/alisachen-google/sglang-torchtpu/pull/39#issuecomment-8180644661) includes four actual waits on each stage. Same fixed inputs and verification mode as the previous table. Full run counters show 31 vs 24 recalls and 1 vs 3 late. The control had one recall without landing memory and the candidate had zero. No page mismatches on 13,568–13,816 vs 12,922–13,138 verified pages per stage.

| Five repeated passes | Total / chip | Output / chip | P90 | Mean TTFT | Right of 720 |
|---|---:|---:|---:|---:|---:|
| Control | 4,050.12 | 6.92 | 478.75 | 47.42 | 605 |
| Candidate | 4,485.47 | 7.81 | 353.77 | 41.71 | 615 |

* First pass 127 vs 128 of 144. No client errors or truncated answers. Fifty-three of 120 repeated answer sets identical. Paired bootstrap interval for the repeated field score change −0.14 to +3.06 points. This leaves accuracy equivalence unproven.
* Stage-zero service fraction 38.62% vs 39.08%. Pass four accounted for almost 30 of the 48 seconds saved. Just 20 repeated requests had at least 100 ms of observed streaming on both arms, with P90 314.68 vs 302.84. Keep the change out of AgentX until the late reads and ordinary four-write case are understood.

### Dec 29 four simultaneous writers with the original pressure vote

[Draft #39 and detailed results](https://github.com/alisachen-google/sglang-torchtpu/pull/39#issuecomment-8181668754). West8 j-664f3cbd-30ad-4074-9c08 and j-32e4383d-2de4-46c6-805a, cf80076d55 vs 674b40f388, PP8 1P1D cap six, real acceptance. Both ran without serial page verification. A preemption separated the timing.

| Five repeat passes | Base | With #39 |
|---|---:|---:|
| Total per chip | 9,449.49 | 8,134.27 |
| Output per chip | 36.48 | 48.43 |
| P90 interactivity | 499.45 | 501.80 |
| Mean TTFT, s | 20.223 | 20.190 |
| Correct fields out of 720 | 621 | 604 |
| Capped replies | 1 | 2 |
| Recalls / pages on all eight stages | 33 / 16,477 | 32 / 15,019 |

No pressure wait recorded. Two candidate landings with four writers in the reconstructed event order. Excluding the two passes affected by output caps gives 374 vs 371 correct fields of 432, throughput −6.44%. All repeats give −13.92% total throughput and field difference −2.36 percentage points with paired interval −5.14 to +0.14. Only 57 of 120 repeat answers matched exactly. The candidate generated 40,403 vs 6,006 output tokens on the first repeat. For 71 common repeat requests with both read spans over 100 ms, P90 was 433.00 vs 476.47. No accuracy or performance promotion.

### Dec 29 decoder-only TP8 v3 backport

West8 j-1863c872-1477-451d-9e8a and j-0d540885-7552-4ef0-95ea on cf80076d55 and fa661c8afe. Same PP8, BF16 real acceptance, cap 14 and page verification. The backport follows the existing v3 work on the decode target. The draft is unchanged.

| Five repeat passes | Reference | v3 target |
|---|---:|---:|
| Total per chip | 4,319.71 | 4,233.07 |
| Output per chip | 8.23 | 7.88 |
| P90 interactivity | 603.92 | 430.85 |
| Mean TTFT s | 43.539 | 44.845 |
| Correct fields of 720 | 604 | 608 |
| Generated tokens | 30,346 | 29,652 |
| Recall pulls / late | 27 / 4 | 23 / 2 |
| Verified pages across ranks, range | 12,769–13,001 | 11,587–11,779 |

All 144 answers on each side completed without truncation or page verification errors. 47 of 120 repeated answer sets were identical. The repeat field difference of +0.56 percentage points had a paired interval of −2.50 to +3.75. Including the first pass yields 731 vs 738 of 864. Accuracy equivalence remains open.

Only 21 repeats had at least 100 ms of observed streaming on both sides. Their P90 was 363.24 vs 385.84. Over half of each arm's repeat spans were below 10 ms, so the headline P90 is unreliable. First-track target programs ran predominantly one row (7,838 of 8,998 vs 7,859 of 8,832), with median 4.274 vs 3.907 ms. Seven-row support on the reference was just 84 programs. The sparse static recipe cannot resolve the multi-row question. Total throughput fell 2.01%. Keep v3 experimental and require a loaded comparison.

### Dec 29 approved victims under host pressure

[Draft #40](https://github.com/alisachen-google/sglang-torchtpu/pull/40#issuecomment-8182533860). West8 1P1D, 8 serving chips, 24 documents times six passes. Control j-9dd71912-23f2-4cd5-a8cc at cf80076d55 and candidate j-cce5cf02-1cd5-4f40-8d44 at 58e7e31088. Real BF16 draft with verification. The time windows are separated.

| Five repeat passes | Control | Candidate |
|---|---:|---:|
| Total tokens/s/chip | 3,786.48 | 4,511.74 |
| Output tokens/s/chip | 14.44 | 9.13 |
| P90 interactivity | 611.67 | 393.11 |
| Mean TTFT, s | 49.21 | 41.70 |
| Correct fields of 720 | 603 | 613 |
| Capped outputs | 1 | 0 |
| Pulls / late on all stages | 28 / 1 | 29 / 2 |

The control produced 37,902 tokens in pass three vs 5,751. With that entire pass omitted on both sides the rows give 4,285.06 vs 5,182.41 total and 7.70 vs 10.75 output per chip. With all passes retained, 57 of 120 repeated answer sets matched exactly and the paired score interval was −1.81 to +4.72 percentage points. Only 20 pairs had at least 100 ms of streaming in both runs. No failed page verification. Control recorded a stale push. The candidate recorded zero landing guards. Do not attribute the apparent improvement to this patch. A useful follow-up must demonstrate simultaneous landing shortage and a decoder-backed alternative to the approved victim.

### Dec 29 inactive overlap test and backend alias fix

[Draft #42, first static test](https://github.com/alisachen-google/sglang-torchtpu/pull/42#issuecomment-8183440096). West8 1P1D with eight serving chips per arm. Both arms used the old admission path. TPU argument resolution replaces the launch alias raiden with tpu-sync. The initial code only checked the alias, and there was no activation log. The repeat windows overlapped for 8.27 seconds.

| Repeat result | Parent | Inactive change |
|---|---:|---:|
| Total tokens/s/chip | 4,329.87 | 4,328.61 |
| Generated tokens/s/chip | 33.66 | 7.64 |
| P90 interactivity | 488.48 | 685.15 |
| Mean TTFT, s | 45.09 | 43.06 |
| Correct / 720 | 596 | 604 |
| Capped outputs | 3 | 0 |
| Spans below 10 ms / 120 | 69 | 75 |

The three caps produced a large difference in generated tokens (124,539 vs 28,097). The repeat score difference was +1.11 percentage points, paired bootstrap interval [−1.67, +4.17]. Both scored 129/144 cold with zero request errors. Excluding repeat phases with caps in either arm left two phases with 4,182.13 vs 4,083.84 total tokens/s/chip, 246 vs 241 correct of 288. No optimization effect can be inferred. [Fix and regression checks](https://github.com/alisachen-google/sglang-torchtpu/pull/42#issuecomment-8183536453) reproduce four failures before the fix and eight passing order tests and seven passing subtests after the fix.

### Dec 29 second lossless stage compression test

[Draft #26](https://github.com/alisachen-google/sglang-torchtpu/pull/26#issuecomment-8183757490). Default-site compressed treatment only. All eight ranks recorded 277 pages in the first restore. At the 8,192-page checkpoint, the encoded size was 83.575–84.366% of logical bytes. Each rank reported 15 raw pages. PP0 counted one late recall of 70,912 tokens with 614 ms landing time and 28 filtered offers. Cold 4,480.59 total tokens/s/chip and 123/144. Repeats 7,922.42 total, 16.24 generated, P90 297.53, TTFT 27.52 s and 620/720, zero truncations and zero errors. The raw control has not completed. No throughput or quality gain inferred.

### Dec 29 duplicate host reclaim setting on PP

West8, 1P1D, build cf80076d55, P8 D6+75 per rank, real speculative acceptance. Control j-7f4d9e96-bb6e-4819-9ac0 vs j-c99064ac-44d0-4658-bcf5 with SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1 on P. Existing option. No source change.

| Repeat metric | Control | Skip duplicate reclaim |
|---|---:|---:|
| Seconds | 466.87 | 511.37 |
| Total tokens/s/chip | 4,264.43 | 3,893.75 |
| Output tokens/s/chip | 8.01 | 7.74 |
| P90 interactivity | 466.13 | 392.17 |
| Mean TTFT, s | 43.44 | 45.75 |
| Correct / 720 | 618 | 616 |
| Output caps | 0 | 0 |
| Spans below 10 ms / 120 | 68 | 62 |

Repeat total −8.69%, output −3.37%, P90 −15.87%. Short measured spans make P90 unstable. Accuracy changed by −0.28 percentage points with a paired bootstrap interval of [−1.94, +1.25]. The cold phases scored 129 and 127 of 144. Per rank restore counters showed 26 vs 25 pulls, 11,954 vs 11,446 pages, 2 vs 5 late and 3,261,440 vs 2,859,264 used tokens. Neither run had losses at full write occupancy. Keep the default. This pair provides no evidence for improving saturation losses under long replay.

### Dec 29 local write-back on the pipeline decoder

West8 j-41e5ff78-d7b4-4cb5-b60f vs j-98d6c1ef-5a76-4dd1-a96b, cf80076d55 and 82a49e09f4, cap six, 1P1D, P8 and D6+75. [Draft #43 results](https://github.com/alisachen-google/sglang-torchtpu/pull/43#issuecomment-8185474905) include the main table. All 144 input hashes match, 144 complete on each side with real BF16 draft acceptance. Two reference responses hit the generation limit. Total field scores including the first pass were 732 and 740 out of 864. 69 of 144 answer sets were identical.

- Repeat throughput was 4,028.79 vs 4,292.65 total tokens/s/chip and 23.88 vs 8.27 output. Excluding both entire affected rounds leaves three rounds with 3,594.55 vs 3,709.96 total, 6.87 vs 6.95 output, TTFT 55.10 vs 51.89 s and field scores 372 and 371 out of 432. P90 for the 25 shared repeat responses with at least 100 ms of streaming was 304.50 vs 259.28. Coverage does not support promoting this change.
- All eight D ranks copied 10,196,480 tokens each. The 484 copy-ahead operations per rank were acknowledged. Rank zero recorded 41 restore operations in 109 pieces, 22,768 pages. A restore is a host load, not a unique request. No reference restore was recorded. Repeat per-minute logs covered 126 and 109 rooms with 51,424 and 20,584 landing pages. These rounded windows do not cover exactly the same set of turns. P reported 24 and 22 pulls, three late on both sides, 2,867,200 and 3,048,704 recovered tokens per rank, with no digest failures.
- Perfetto first D track forward counts for repeat windows were 67,392 and 20,831, consistent with the output length imbalance. The reference wrote 37,863 and 38,589 output tokens in passes two and four. The treatment wrote 6,628 and 6,092. Field difference on all repeats was +1.25 pp, paired interval −1.67 to +4.72 pp. The clean subset was −0.23 pp, interval −3.01 to +2.55 pp. The acceptance test does not demonstrate equivalence. Repeat with full streams before making a serving claim.

### Dec 29 decode preallocation after KV registration

[Active test in #42](https://github.com/alisachen-google/sglang-torchtpu/pull/42#issuecomment-8187045270). West8 j-6cf8bd5b-face-4b64-9824 vs j-296feb38-d97d-40fd-9287, cf80076d55 vs 1d7357297c. Repeats ran 12:52:53–13:00:50 and 13:14:19–13:22:30 UTC. The registration-first message appeared on eight D ranks. No phase hit a cap, no fields missing. The time windows are disjoint.

- Repeat total per chip 4,193.24 vs 4,068.72, output 7.52 vs 7.41, P90 595.71 vs 445.90 and mean TTFT 44.81 vs 46.91 s. Respectively 66 vs 68 of 120 streaming spans were under ten milliseconds. For the 20 pairs with at least 100 ms on both sides P90 was 576.31 vs 291.13.
- Repeat field scores 615 vs 614 of 720. Lost 29 and gained 28. Paired bootstrap interval for change −2.50 to +2.08 percentage points. Same extracted answer on 55 of 120 repeats, same exact output on 9. Cold score 129 vs 125 of 144 fields. Across the six phases the change was −0.58 pp (−2.78 to +1.51 pp). Output equality unproven.
- Observed 24 vs 26 completed pulls, 2 vs 4 late and 12,631–12,839 vs 13,484–13,716 page checks per stage, no reported mismatch. Perfetto coverage of forward dispatches on TC0 for P 39.55% vs 37.77%, D 8.27% vs 8.06%. Retain original preallocation. Short streamed responses limit extrapolation of these P90 values.

### Dec 29 row cost in decode admission

[Measured result for draft #44](https://github.com/alisachen-google/sglang-torchtpu/pull/44#issuecomment-8188456848). West8 j-114d8228-b1c3-44e5-8b08 vs j-8df3d865-f707-4c59-b124 at b87320417b vs 36972cf21c. Both use PP8 1P1D, eight chips, cap 14, floor six and a 5.2M prompt budget. Charge zero vs 524,288 tokens per row. Same 24 long documents over six rounds. All client records present without length caps.

- Cold accuracy 128/144 for each arm. Repeats 610/720 vs 614/720. Twenty-five fields gained and 21 lost. Paired bootstrap change +0.56 percentage points with 95% interval [−1.53, +2.78]. Identical extracted answers 57/120, exact outputs 11/120.
- Repeats total/chip 4,016.94 → 4,157.49, generated 7.05 → 7.24, TTFT 48.80 → 47.64 seconds. P90 397.12 → 527.41 on all repeats. On just 20 matched streams lasting at least 100 ms on both clients, P90 was 397.12 → 319.97. At least six active rows on 6/146 vs 5/152 D samples. No simultaneously queued ready work on those samples. The change needs a busier test.
- Perfetto first decode track 17,744 vs 18,390 forwards. All eight P stages agree on 26 vs 30 pulls and 2,773,760 vs 3,179,776 tokens used. One no-memory recall in the reference. No evidence of accuracy equivalence or a reliable P90 gain.

### Dec 29 recall admission, routing and page accounting

The first and third pairs use one decoder and eight serving chips on West8. The middle pair uses two decoders and 12 chips on Exos. Each uses six passes of 24 fixed documents with real model generation.

| Draft and comparison | Cold correct /144 | Repeat correct /720 | Repeat total tok/s/chip | Output tok/s/chip | Mean TTFT s | Raw P90 tok/s |
|---|---:|---:|---:|---:|---:|---:|
| [#41 recheck](https://github.com/alisachen-google/sglang-torchtpu/pull/41#issuecomment-8189397563) | 128 → 128 | 611 → 611 | 4,169.16 → 4,369.43 | 7.79 → 7.58 | 43.99 → 44.10 | 567.31 → 498.57 |
| [#45 prefix cost](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8189099232) | 130 → 130 | 614 → 611 | 4,877.22 → 5,222.65 | 19.73 → 20.23 | 27.28 → 27.58 | 495.03 → 543.11 |
| [#46 page accounting](https://github.com/alisachen-google/sglang-torchtpu/pull/46#issuecomment-8190146062) | 127 → 124 | 608 → 609 | 4,605.14 → 3,965.85 | 18.19 → 15.74 | 39.46 → 45.00 | 564.39 → 465.16 |

* #41 j-bb5eb9df-cf35-45df-8b7a vs j-a99ad6f1-0335-4209-ae49. The aggregate score hid 25 corrections and 25 regressions. Pulls rose from 23 to 28. On 20 repeats with at least 100 ms of measured generation on both clients P90 moved from 302.97 to 324.95, reversing the raw direction. The saturated writer case was absent.
* #45 j-cb2c9b0d-22e7-4c2f-b526 vs j-d8e9f8ce-114f-41d2-9a98. None of 120 returns per client left the decoder. All load differences were below the threshold. Do not credit this change for the apparent improvement. There were 19 corrections and 22 regressions, six missing answers each. Both arms verified 554 pages per PP stage.
* #46 j-769502ec-4bc5-4955-b9be vs j-cc837109-d6fa-47cf-837b. PP0 recorded seven vs one write waits and verified 12,964 vs 13,484 pages. The host still evicted 6.3M vs 6.7M tokens with no stored copy. Only 13 comparable repeats had measurable generation for 100 ms on both clients. Total throughput fell 13.88%, and still fell 10.04% after excluding the two passes containing capped generations. Each client had six missing repeat answers. All three pairs had zero request errors and no observed page mismatches. None establishes unchanged output text or a win on serving traffic.

### Dec 29 • Prefill host memory split

West8 s28-hsth-1 j-dbf4c4f9-f5cc-4628-9032 vs s28-hstw-1 j-a02d3d86-25f0-4dcb-b309. Same cf80076d55, eight chips, cap 14, 24 documents with real generation. This changes a recipe parameter, with no source patch. The 0.30 control restarted after preemption. Checked the final successful benchmark and exactly its final two server archives. Both server objects were compared byte-for-byte with the originals. The clients ran at different times, about 62 minutes apart.

| Prefill SWA share | Cold correct | Repeat correct | Total tok/s/chip | Output tok/s/chip | Mean TTFT s | Raw P90 | Pulled pages per stage | Late recalls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 129/144 | 624/720 | 4254.50 | 7.81 | 43.25 | 379.07 | 9,619 | 5 |
| 0.22 | 127/144 | 610/720 | 4182.28 | 7.83 | 44.86 | 422.66 | 10,377 | 2 |

Neither client had errors, missing answers or capped generations. The two repeated scores differed on 52 subanswers with 19 corrections and 33 regressions. The change across all six passes was −1.85 percentage points with a paired resampling interval of −3.47 to −0.12. No KV digest mismatches were reported. Stage zero verified 10,843 and 11,587 pages. Only 16 repeat pairs measured at least 100 ms of generation in each arm. Their P90 was 332.90 vs 316.27. Keep 0.30. This comparison does not establish deterministic drift from the setting.

### Dec 29 22:15 UTC • Four recovered real-generation comparisons

All jobs here used 24 documents, six rounds, real BF16 draft acceptance and temperature zero. Scores are correct fields out of 144 cold and 720 repeat. Rates count serving chips. Raw static P90 includes many short responses and depends on output length. The conversation links give paired sensitivity and limitations.

| Draft and integration | Build | CDK job | Cold / repeat correct | Repeat total / output tok/s/chip | P90 | Mean TTFT s |
|---|---|---|---:|---:|---:|---:|
| Raw stage storage | f2a7924111 | j-c31e029e-3eab-4c89-9c57 | 125 / 619 | 7,815.25 / 14.85 | 322.22 | 27.76 |
| [#26 compressed](https://github.com/alisachen-google/sglang-torchtpu/pull/26#issuecomment-8201622671) | f2a7924111 | j-9eee5731-44b7-42bc-bfac | 123 / 620 | 7,922.42 / 16.24 | 297.53 | 27.52 |
| West8 control | 476759ddb2 | j-d452d5a1-9eaa-4567-9855 | 130 / 605 | 4,581.09 / 9.11 | 560.41 | 40.48 |
| [#48 refresh offers over 511 pages](https://github.com/alisachen-google/sglang-torchtpu/pull/48#issuecomment-8201622670) | 865e509040 | j-a5328ffd-4750-4afe-8537 | 130 / 614 | 4,452.45 / 8.70 | 421.26 | 41.75 |
| Exos stressed router | 476759ddb2 | j-2f2acfdc-6fda-41d1-8eef | 131 / 613 | 5,256.59 / 9.25 | 471.65 | 27.11 |
| [#45 cold credit](https://github.com/alisachen-google/sglang-torchtpu/pull/45#issuecomment-8201622557) | 682b0784e7 | j-40d8bf01-2178-41b6-a139 | 130 / 609 | 4,661.46 / 18.37 | 516.63 | 28.05 |
| [#45 and #47](https://github.com/alisachen-google/sglang-torchtpu/pull/47#issuecomment-8201622726) | 8affcbb67c | j-de4b68f1-3c17-437a-afa2 | 129 / 612 | 5,229.27 / 9.54 | 523.08 | 28.11 |

* The DC #26 1P1D windows were in different hours. One remote restore on every compressed rank, all 277 pages verified, late. Payload size reached 83.575–84.366% of raw at the 8,192-page checkpoint. Total cold plus repeat throughput differed by 0.02%. The paired 95% interval for repeat accuracy change was −2.36 to +2.78 points. Fifty identical answer sets out of 120 repeats.
* The West8 #48 1P1D windows did not overlap. Decode rank zero reached 23 refreshed offers. Repeat pulls changed from 23 to 21 with 3,048,704 vs 2,765,056 tokens used and two late per arm. The repeat accuracy interval is −0.42 to +3.19 points with 59 identical extracted answer sets. Check displaced branches before any new change.
* The three Exos 1P2D repeat windows overlapped by about three minutes. Same cap six, P18, D6+60, 100 s half-life, 200,000 minimum load, 1.005 multiplier and 8,192 delta. Observed 14, 10 and 22 overload decisions. The router trace cannot prove which specific choices were reversed by either credit. A single capped response in #45 shifts both throughput metrics substantially. Excluding the entire affected round on both sides leaves −0.04% total for #45 vs the parent and −0.25% for #47 on top of #45. All-repeat accuracy intervals are −2.64 to +1.39 and −1.53 to +2.64 percentage points respectively. Only #45 exercised remote recall in this triple. All stages verified 277 pages.
* Evidence remains insufficient for an accuracy equivalence claim. Hold all four changes out of the production curve pending stronger results.

### Dec 29 sensitivity table correction for #45 and #47

Each 1P2D group used 12 physical chips. The original all-repeat table above already used that denominator. The separate sensitivity check excludes the whole long5 round in all three arms because one #45 response hit the generation limit. Its first absolute throughput figures had used eight chips. Both draft descriptions and their linked conversations now show the 12-chip values. Relative deltas use unrounded measurements.

| Exos arm without long5 | Total tokens/s/chip | Output tokens/s/chip | Total change vs preceding arm | Output change vs preceding arm |
|---|---:|---:|---:|---:|
| Parent | 5,671.50 | 9.98 | — | — |
| #45 | 5,669.20 | 10.51 | −0.041% | +5.292% |
| #45 and #47 | 5,654.89 | 9.99 | −0.252% | −4.908% |

### Dec 30 06:31 UTC • Launch decode before page reservation

[Draft #69, repeat results and limits](https://github.com/alisachen-google/sglang-torchtpu/pull/69#issuecomment-8212388455). Exos j-46e67b72-4cca-4123-95a0 and j-888729b8-b28f-42db-9752 on 89fa46e2d1, the same instrumented stack with deferred preallocation off and on. One pipeline prefill, one decode, cap 8 plus 16 transfer rows, q4 real BF16 DFlash. The 176 sidecar records per arm and both full archives produced identical scores for each arm.

| Metric | Control | Deferred |
|---|---:|---:|
| Cold total/chip | 4,085.36 | 4,098.37 |
| Cold P90 | 708.13 | 650.39 |
| Repeat total/chip | 5,533.50 | 5,561.03 |
| Repeat output/chip | 10.82 | 10.13 |
| Repeat P90 | 349.94 | 328.16 |
| Repeat mean TTFT, s | 31.24 | 28.92 |
| Correct cold / 144 | 120 | 124 |
| Correct repeat / 720 | 577 | 579 |
| Capped / errors, all 144 | 0 / 0 | 0 / 0 |

- The repeated documents had 15,882,386 input tokens per arm. Generated tokens fell from 31,123 to 28,975. Paired document bootstrap 95% intervals span −10.75% to +3.78% for relative P90 and −3.19 to +3.33 percentage points for field accuracy. 41 repeat fields improved, 39 regressed. Only 50 of 120 parsed answers and one combined reasoning and content hash matched. Equivalence is unproven.
- On all eight decode ranks, each positive allocation poll agreed on the launch flag and number of new rows. With repeat windows mapped using the log second midpoint, 0 of 123 rows and 48 of 118 rows arrived under an outstanding launch. Summing the slowest rank per positive poll yielded 0.956 and 0.927 seconds over 359.48 and 357.65 seconds. This is a scale check, not a critical-path attribution. Polls adding no rows are excluded.
- Perfetto PP0 TC0 forward program coverage 36.0% to 37.2%, count 626 to 640. The admission trace found 73.1% to 72.2% of prompt tokens. Successful remote pulls fell from 11 to 5 and the late counter rose from zero to nine. Peak D store usage 11,117 and 14,083 of 47,520 pages. Neither evicted a D store page. The control push length warning was the dropped record with no length field. All matched successful writes agreed. Do not promote this change on these results.

## Dec 30 · Refreshing long prefixes in the decode store

[Draft #48, results and trade-offs](https://github.com/alisachen-google/sglang-torchtpu/pull/48#issuecomment-8213476508). The control was [ex30-ret0-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-25c55a16-fce2-4db5-9a6b), the refresh arm [ex30-ret128-1](https://cloud-devkit-portal-oeg7kpsrqa-uc.a.run.app/?tab=jobs&job=j-7a07e001-c4e5-4d6a-aa13). Both used d1b4fdecee on Exos with one PP8 prefill, one TP8 decode, eight chips, concurrency 24, real width-four BF16 DFlash and at most eight active requests. Only the stage refresh threshold differed. The server logs confirm zero versus 128 pages. The controller did not export a count of refreshed offers in the captured logs.

| Metric | Disabled | Refresh from 128 pages |
|---|---:|---:|
| Cold total tokens/s/chip | 4,107.22 | 4,059.24 |
| Cold P90 output tokens/s | 756.75 | 770.45 |
| Repeat total tokens/s/chip | 5,320.90 | 5,317.71 |
| Repeat output tokens/s/chip | 21.64 | 9.76 |
| Repeat P90 output tokens/s | 325.93 | 409.61 |
| Repeat mean TTFT, seconds | 26.48 | 31.19 |
| Correct cold / 144 | 121 | 125 |
| Correct repeat / 720 | 569 | 590 |
| Capped / errors, all 144 | 1 / 0 | 0 / 0 |

Both trials have 15,882,386 input tokens across the same 120 repeat prompts. Repeat wall times were 374.64 and 374.02 seconds. The control generated 64,862 tokens, including one 32,768-token capped response, versus 29,207 on the refresh arm. **P90 improved by 25.67% while total throughput moved by −0.06%.** Omitting the entire sixth wave on both sides gave 342.82 → 414.31 P90 (+20.85%), 4,890.20 → 4,580.45 total (−6.33%) and 10.12 → 8.23 generated (−18.67%). Among the 58 paired responses within 10% of the longer output, 42 were faster. The mean number of streams seen by a request while generating fell from 2.74 to 2.17, based on client intervals. With wave six omitted it fell from 2.27 to 1.91. These are diagnostics conditional on the completed work.

Pre- and post-refresh host counters recorded 12 recall offers each. Pulls rose from 6 to 11, late offers fell from 6 to 1. The client cached fraction changed from 86.795% to 86.769%. The prefill host evicted 0.23M versus 0.52M tokens without a copy in the decode store. Mean PP forward occupancy was 36.6% versus 37.1%. This run leaves the size and origin of the speed gain uncertain.

47 wrong fields became correct, 31 correct fields became wrong, and 5 of 6 missing fields became correct. 53 of 119 jointly answered responses agreed. The 95% paired document bootstrap interval for the score change is −0.28 to +6.11 percentage points. This does not establish output equivalence or rule out an accuracy regression. Leave the option disabled by default. [Reproduction of paired results](repro/pp-handoff/static/compare_pp30.py) and [leave-one-wave-out sensitivity](repro/pp-handoff/static/paired_waves30.py) take the same two local static archives with `--chips 8`.

**[Delivery-time sensitivity](https://github.com/alisachen-google/sglang-torchtpu/pull/48#issuecomment-8213520964).** The first and last visible content arrived less than 10 ms apart for 48 of 120 control repeats and 76 of 120 treatment repeats. Median spans were 205.7 and 0.78 ms. Client-derived overlap over such bursts is a delivery measure and cannot establish how many requests were executing together on the TPU. At least 100 ms on both sides leaves 27 paired responses, 20 faster on treatment and P90 303.56 → 393.73. At least 200 ms leaves 21 pairs at 300.79 → 390.78. Both are small selected samples. The whole-run nominal improvement cannot be interpreted as a kernel speedup.
