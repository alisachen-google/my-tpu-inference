#!/bin/bash
# done.sh: every finished job of mine with its tags and, for P/D runs, the result line.
export PATH="$HOME/bin:$PATH" CDK_CLUSTER=cloud-tpu-shared-capacity-gsc KUBECONFIG=$HOME/.config/cdk/kubeconfig-gsc
cd /mnt/disks/scratch/alisachen/tmp/lad
cdkx job list -n 300 -o json > jl.json
python3 - <<'PY'
import json,subprocess,collections
c=collections.Counter()
for j in sorted(json.load(open("jl.json")), key=lambda j:j.get("create_time","")):
    s=j.get("job_status")
    if s=="Deleted": continue
    c[s]+=1
    if s not in("Succeeded","Failed"): continue
    tag=[t.split("run16-")[-1] for t in j.get("tags",[]) if "run16-" in t or "muse-agg" in t][-1:]; cc=[t for t in j.get("tags",[]) if t.startswith("conc-")][-1:]
    print(j["id"],s,j.get("recipe")[:14],tag,cc)
print(dict(c))
PY
