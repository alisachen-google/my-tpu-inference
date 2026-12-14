# Extracts for the KV cache hit-rate investigation at high concurrency

Read-only extracts from cdk job outputs (`gs://cloud-devkit/jobs/<id>/...`). No recipe files, tokens or prompts.
Context: `../../KV_CACHE_HIGH_CONC_HANDOFF.md`.

## Files

| File | Run | What |
|---|---|---|
| `off.<job>.txt.gz` | j-c17e7531-25a3-4826-8770 (48 lanes), j-cc14fe9e-debb-4f4c-bcc3 (76, control), j-65c04449-f79e-4c62-9ca3 (76, decode reclaim skipped), j-e8f486f1-4d2d-4323-b291 (88) | prefill rank-0 `[dram-offload]` counter lines (`gsutil cat <diag-prefill> \| zcat \| grep ' TP0[ \]]' \| grep dram-offload \| gzip`) |
| `rc.<job>.txt.gz` | 48, 76 control, 76 reclaim skipped, 88 | all prefill rank-0 `Recompute diag` lines |
| `lost.<job>.txt` | same | `uncached rid isl` of each lost-prefix request (`repro/noprefix_join.py`), largest first |
| `headline.j-65c04449-f79e-4c62-9ca3.txt` | 76, reclaim skipped | `repro/gscres.sh` headline |
| `dec<k>.j-e8f486f1-4d2d-4323-b291.txt.gz` | 88 | decode rank-0 lines matching `dram-offload\|SWA host eviction\|Window host eviction diag\|SWA drop diag\|Cache wait diag`, one file per decode pod |
| `cli.j-e8f486f1.txt.gz` | 88 | reduced client log read by `trace_agent_join.py` |
| `pool_fill.j-e8f486f1-4d2d-4323-b291.tsv` | 88 | full-KV host pool use per engine over time |
| `landing.j-e8f486f1-4d2d-4323-b291.tsv` | 88 | decode landing counters over time (window-pool proxy) |

Decode pods of j-e8f486f1-4d2d-4323-b291: dec1 = `sglang-server-0-1-ncvt6`, dec2 = `sglang-server-1-0-9czf9`,
dec3 = `sglang-server-1-1-wmjzk`. No file was over 2 MB (3.3 to 3.5 KB each). **The decode diag files contain only
`[dram-offload] landing` counter lines** (181 to 186 per pod): no SWA host eviction, window host eviction, SWA drop or
cache wait lines; those diagnostics were not enabled on the decode.

`cli.j-e8f486f1.txt` columns: correlation id, turn index, agent depth, phase, request start (epoch s), request end,
input tokens, ok flag, TTFT (ms), error flag, source trace id, root correlation id.

## Item 4: how the decode pool fill times were measured

- **Full-KV host pool:** `sglang:hicache_host_used_tokens` of each engine, TP rank 0, sampled once a minute into
  `engine_metrics.txt.gz` on server pod 0 (`pool_fill.*.tsv`). Maximum per decode about 13.23M tokens (13,229,568,
  13,223,424, 13,228,288); prefill 12,304,896. First sample at 98% or more of each decode's maximum: decode2 00:51:14,
  decode3 01:02:23, decode1 01:05:25 UTC. (The 00:53 to 01:03 range in the handoff came from a different threshold;
  use these.)
- **Window host pool:** there is no gauge for it. The fill time is inferred from the decode landing counter
  `landed_draft_swa_tokens` (cumulative since start, `landing.*.tsv`) reaching 785K of a pool of 823,552 tokens at
  `granted=400` windows: dec2 00:51:12, dec3 00:51:36, dec1 00:51:40 UTC. Because the counter is cumulative, not an
  occupancy, this is the time by which enough windows had landed to fill the pool, not a measured occupancy.

## Item 5: stored recipe of j-e8f486f1-4d2d-4323-b291 (values only)

| Setting | Prefill | Decode |
|---|---|---|
| `SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED` | 1 | not set |
| `SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES` | 1 | not set |
| `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM` | not set | not set |
| `enable_session_radix_cache` | not set | not set |

`enable_session_radix_cache` is set neither in the recipe nor in the Muse Spark engine config; its default is
`False` (`python/sglang/srt/mem_cache/cache_init_params.py:44`). Read from code, not confirmed from a start-up log.

## Item 6: `dropped without|TTL eviction` in container stdout

Not answerable from stdout: it is incomplete. Prefill pod `sglang-server-0-0-2tftg`: 60,133 lines covering only
01:35:39 to 01:38:02 UTC (the last minutes of the run), 0 matches. The three decode pods: 39 lines each, 0 matches.
The scheduler output of the run is in the diag files, whose filter drops these warnings.

## Result of the reclaim test (j-65c04449-f79e-4c62-9ca3)

1P:3D, 76 lanes, cap 4, decodes with `SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM=1`, against j-cc14fe9e-debb-4f4c-bcc3:

| | Control | Reclaim skipped | Change |
|---|---|---|---|
| tok/s per chip | 17,079 | 18,578 | +8.8% |
| Requests per s | 2.040 | 2.284 | +12.0% |
| p90 interactivity | 279.3 | 275.1 | -1.5% |
| TTFT mean | 30.7 s | 25.3 s | -5.4 s |
| Hit rate (whole run) | 0.938 | 0.944 | +0.6 points |
| Lost-prefix requests / tokens (timed hour) | 44 / 6.9M | 19 / 1.8M | -74% tokens |
| Recalls from decode: pulls / tokens | 407 / 83.8M | 551 / 105.2M | +35% / +25% |
| Input tokens per request | 132,944 | 129,129 | -2.9% |

Single run a side.

## Item 7: per-request offload diagnostics

Branch `muse-main-offload-offer-diag` on the fork (https://github.com/alisachen-google/sglang-torchtpu/tree/muse-main-offload-offer-diag),
commit `8252bb52db`, one commit on the serving branch `cdc6c546b8`. Switch `SGLANG_DRAM_OFFLOAD_DIAG=1` (default off,
`sglang_tpu/envs.py`; needed on prefill and decode). Lines, logged on the first rank of the attention-TP group:

```
[dram-offload] diag offer room=7 rid=r1 prompt=20 matched=8 full_host=0 offered=0 reason=full_not_on_host gap_at=0 gap_on_device=1 gap_pending=0
[dram-offload] diag push seq=1 decode=<host:port> tokens=8 skipped_pages=0 outcome=stored|declined|prefix_missing|no_reply
[dram-offload] diag recall room=7 decode=<host:port> offered=16 covered=8 outcome=taken why=- first_page=8 pages=8
```

- offer (decode, `DecodeDramPrefixOfferer.offer_host_prefix`): no extra `match_prefix` and no extra collective;
  `matched` / `full_host` / gap from one walk from the matched node to the root (`radix_host_ops.first_host_gap`).
  Reasons `no_match`, `full_not_on_host` (gap depth, whether on device, whether a backup is pending),
  `window_missing`, `ranks_disagree`; they are the logging rank's view (the agreement returns yes or no only).
- recall (prefill puller): `why` for a filtered offer is one of `covered`, `bad_length`, `window_short`,
  `local_covered`, `local_host`, `other_rank`, `ranks_disagree`, `over_budget`, `ask_failed`.
- Not covered: offers the channel's listener thread drops on arrival (`dram_offload_channel.py:506`); that thread
  does not know its rank. The `filtered_offers` counter still counts them.
- Tests: 13 new (`test/registered/unit/hardware_backend/tpu/test_decode_dram_offload_diag.py`); with the module's
  existing tests 168 passed with the switch off and 168 with it on (CPU, in a container). Not yet run on TPU.
