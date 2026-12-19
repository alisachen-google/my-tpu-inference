"""napfree.py: chips the nap cohort can lend right now (`kubectl get clusterqueue -o json` on stdin).
Free = lendable chips of queues with unused nominal quota, less what the cohort's borrowers have reserved
(status.flavorsReservation counts workloads still waiting on the capacity check; flavorsUsage does not)."""
import json, sys
tpu = lambda r: "tpu" in r["name"]
lend = borrowed = 0
for q in json.load(sys.stdin)["items"]:
    sp, st = q["spec"], q.get("status", {})
    if (sp.get("cohort") or sp.get("cohortName")) != "tpu-shared-cohort":
        continue
    res = [r for rg in sp.get("resourceGroups", []) for f in rg["flavors"] for r in f["resources"] if tpu(r)]
    nom = sum(int(str(r["nominalQuota"])) for r in res)
    limits = [r.get("lendingLimit") for r in res if int(str(r["nominalQuota"])) > 0]
    lendable = sum(int(str(r["nominalQuota"])) if r.get("lendingLimit") is None else int(str(r["lendingLimit"])) for r in res)
    used = sum(int(str(r["total"])) for f in st.get("flavorsReservation", []) for r in f["resources"] if tpu(r))
    bor = sum(int(str(r.get("borrowed", 0))) for f in st.get("flavorsReservation", []) for r in f["resources"] if tpu(r))
    idle = max(0, min(lendable, nom - used))
    if nom or used:
        print(f"{q['metadata']['name']:20s} nominal={nom:4d} lendable={lendable:4d} reserved={used:4d} borrowed={bor:3d} idle-lendable={idle}")
    lend += idle; borrowed += bor
print(f"free to borrow now: {lend - borrowed} (idle lendable {lend}, borrowed {borrowed})")
