# Muse Spark P/D recipe: where each part lives

Run shape: AgentX, 1 prefill + 2 decodes (12 chips counted), 80 lanes, 16 running requests per decode, 900 s.
Serving tree: `alisachen-google/sglang-torchtpu`, branch `muse-main-pd-pp-rt-cov`, runs at `ded96a5168`
(draft PR sgl-project/sglang-torchtpu#3170).

| Part | Directory | On GitHub |
|---|---|---|
| Engine settings, one command per engine | `sglang-torchtpu`: `benchmark/tpu/recipe/configs/muse_spark/pd_agentx.sh` and `README.md` | yes, in #3170 |
| Config code behind it | same directory: `agentic.py`; TP8 prefill part is #3160 | yes |
| cdk job recipe (JobSet, router, client) | `cloud-devkit-recipes`: `recipes/experimental/<user>/` plus an entry in `recipes.yml` | that repo is not on GitHub; copy: [`../repro/musespark-pd-agentx.jsonnet`](../repro/musespark-pd-agentx.jsonnet), [`../repro/cloud-devkit.recipes-yml.diff`](../repro/cloud-devkit.recipes-yml.diff) |
| Launch scripts | [`../repro/pp-handoff/`](../repro/pp-handoff/): `matched.sh <spep or pp> ...` | yes, here |
| Exact settings of the two benchmarked jobs | [`spep.json`](spep.json) (`j-3cf21570-349f-4a78-acde`), [`pp.json`](pp.json) (`j-18b39931-9cd0-4fbc-91b3`) | yes, here |

`pd_agentx.sh` renders the same server arguments as those jobs. It leaves out nine variables the jobs still set
that nothing in the tree reads.
