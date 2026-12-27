#!/usr/bin/env python3
"""ubench_port.py <rendered-cdk.yaml> <name> > manifest.yaml

Rewrites a rendered musespark-pd-agentx-alisachen JobSet for the ubench-regression-tests queue on bodaborg-tpu7x-nap:
weights from the gs://inference-models-ubench gcsfuse mount, outputs and the staged tree under
gs://ubench-logs/alisachen-tpu7x/muse-pd/<name>/, Kueue queue multislice-queue. Emits a <name>-launcher ConfigMap
(the JobSet's owner, see apply-jobset.sh) followed by the JobSet.
"""
import os, sys, yaml

src, name = sys.argv[1], sys.argv[2]
QUEUE, PRIO = "multislice-queue", "medium"
OUT_BUCKET, OUT_DIR = "ubench-logs", f"alisachen-tpu7x/muse-pd/{name}"
MODEL_BUCKET = "inference-models-ubench"
GCS_OPTS = ("implicit-dirs,metadata-cache:negative-ttl-secs:0,metadata-cache:ttl-secs:-1,"
            "metadata-cache:stat-cache-max-size-mb:-1,metadata-cache:type-cache-max-size-mb:-1,"
            "file-system:kernel-list-cache-ttl-secs:-1,read:enable-buffered-read:true,read_ahead_kb=131072")
MODELS = {"meta-models/Muse-Spark-Open-816B-A42B-NVFP4": "Muse-Spark-Open-816B-A42B-NVFP4",
          "RadixArk/Muse-Spark-Open-DFlash2": "Muse-Spark-Open-DFlash2"}
LINK = "set -e; " + " ".join(
    f'mkdir -p "$(dirname /models/{k})"; ln -sfn /gcs-models/{v} /models/{k}; test -f /models/{k}/config.json;'
    for k, v in MODELS.items()) + " set +e\n"

# UB_CC_FROM=<name of an earlier run made with COMPILE_CACHE_SAVE=true>: start from that run's compile archive
# (outputs/<pod>/sglang-server/sglang-cache-<role>.tar.NNN, read through a second, read-only mount). The engine keys
# every entry on its sources, so an archive of another tree is a miss, not an error.
CC_FROM = os.environ.get("UB_CC_FROM", "")
RESTORE = r"""
_cch=$(hostname); _ccj=${_cch%-*}; _ccj=${_ccj##*-}; case "$_ccj" in ''|*[!0-9]*) _ccj=0;; esac
idx=$(( _ccj * @HOSTS@ + ${JOB_COMPLETION_INDEX:-${HOSTNAME##*-}} )); ccrole=decode; if [ "$idx" -lt "@NP@" ]; then ccrole=prefill; fi
cccache=/models/sglang-cache; mkdir -p "$cccache"; cct0=$(date +%s)
ccmark=$(ls /cc-from/*/sglang-server/sglang-cache-${ccrole}.parts 2>/dev/null | head -1)
ccparts=""; if [ -n "$ccmark" ]; then ccparts=$(ls "${ccmark%.parts}".tar.* 2>/dev/null | sort); fi
if [ -n "$ccparts" ] && [ "$(echo "$ccparts" | wc -l)" = "$(tr -d '[:space:]' < "$ccmark")" ] && cat $ccparts | tar -C "$cccache" -xf -; then
  echo "compile cache of ${ccrole} restored from @FROM@: $(du -sh "$cccache" | cut -f1), $(find "$cccache" -type f | wc -l) files, $(( $(date +%s) - cct0 )) s"
else
  find "$cccache" -mindepth 1 -delete 2>/dev/null; echo "no usable compile cache for ${ccrole} in @FROM@: compiling from scratch"
fi
"""
d = [x for x in yaml.safe_load_all(open(src)) if x and x.get("kind") == "JobSet"][0]
d["metadata"] = {"name": name, "namespace": os.environ.get("UB_NS", "ubench-regression-tests"),
                 "labels": {"kueue.x-k8s.io/queue-name": QUEUE}}
sp = d["spec"]
sp.pop("suspend", None); sp.pop("ttlSecondsAfterFinished", None)
sp["network"] = {"enableDNSHostnames": True, "publishNotReadyAddresses": True}

def fix_env(c, cname):
    env = [e for e in c.get("env", []) if not e["name"].startswith("CDK_") and e["name"] != "JS_NAME"]
    head = [
        {"name": "CDK_JOB_ID", "value": name},
        {"name": "CDK_POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
        {"name": "CDK_CONTAINER_NAME", "value": cname},
        {"name": "CDK_OUTPUT_DIR", "value": "/cdk-outputs/outputs/$(CDK_POD_NAME)/" + cname},
        {"name": "JS_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.labels['jobset.sigs.k8s.io/jobset-name']"}}},
    ]
    c["env"] = head + env

for rj in sp["replicatedJobs"]:
    rj["template"]["spec"].pop("ttlSecondsAfterFinished", None)
    t = rj["template"]["spec"]["template"]
    ps = t["spec"]
    server = rj["name"] == "sglang-server"
    t["metadata"] = {
        "labels": {"kueue.x-k8s.io/queue-name": QUEUE, "kueue.x-k8s.io/podset": rj["name"]},
        "annotations": {"gke-gcsfuse/volumes": "true", "kueue.x-k8s.io/podset-unconstrained-topology": "true",
                        # the cluster autoscaler removed the client pods' nodes mid-run on 2026-12-23 (three runs lost)
                        "cluster-autoscaler.kubernetes.io/safe-to-evict": "false",
                        "kubectl.kubernetes.io/default-container": rj["name"] if server else "bench"},
    }
    ps["priorityClassName"] = PRIO
    if os.environ.get("UB_SA"):  # service account of a reservation namespace (bucket access goes by namespace/account)
        ps["serviceAccountName"] = os.environ["UB_SA"]
    out_vol = {"name": "cdk-outputs", "csi": {"driver": "gcsfuse.csi.storage.gke.io", "volumeAttributes": {
        "bucketName": OUT_BUCKET, "mountOptions": f"implicit-dirs,only-dir={OUT_DIR}"}}}
    vols = [v for v in ps.get("volumes", []) if v["name"] in ("dshm", "sidecar-tmp")] + [out_vol]
    ps["initContainers"] = []
    if server:
        ps["tolerations"] = [{"key": "google.com/tpu", "operator": "Exists", "effect": "NoSchedule"}]
        # Pin to the reservation so Kueue cannot fall through to the tpu7x-spot flavor when the reserved nodes are
        # full: spot nodes are preempted within the hour and a run needs about 110 minutes. ALLOW_SPOT=1 lifts it.
        if os.environ.get("ALLOW_SPOT") != "1":
            ps.setdefault("nodeSelector", {})["cloud.google.com/reservation-name"] = "cloudtpu-20261125183000-1760475719"
        vols += [
            {"name": "gcs-models", "csi": {"driver": "gcsfuse.csi.storage.gke.io", "readOnly": True,
                                           "volumeAttributes": {"bucketName": MODEL_BUCKET, "mountOptions": GCS_OPTS}}},
            {"name": "model-storage", "emptyDir": {}},
            {"name": "code", "emptyDir": {}},
            {"name": "code-dec", "emptyDir": {}},
        ]
        if CC_FROM:
            vols.append({"name": "cc-from", "csi": {"driver": "gcsfuse.csi.storage.gke.io", "readOnly": True, "volumeAttributes": {
                "bucketName": OUT_BUCKET, "mountOptions": f"implicit-dirs,only-dir=alisachen-tpu7x/muse-pd/{CC_FROM}/outputs"}}})
        ps["initContainers"] = [{
            "name": "stage-tree", "image": "busybox", "command": ["/bin/sh", "-c"],
            "args": ["set -e; ls -la /cdk-outputs/mapped-dirs; tar -xzf /cdk-outputs/mapped-dirs/tree.tar.gz -C /code; "
                     # A second tree for the decode pods (ubench_submit.sh with UB_DTREE), read through DECODE_CODE.
                     "if [ -f /cdk-outputs/mapped-dirs/tree-dec.tar.gz ]; then tar -xzf /cdk-outputs/mapped-dirs/tree-dec.tar.gz -C /code-dec; fi; "
                     "cat /code/.sglang_rev 2>/dev/null || true; mkdir -p /cdk-outputs/outputs"],
            "volumeMounts": [{"name": "cdk-outputs", "mountPath": "/cdk-outputs"}, {"name": "code", "mountPath": "/code"},
                             {"name": "code-dec", "mountPath": "/code-dec"}],
        }]
    else:
        # No topology request: the CPU flavor (cpu-user) has no topology, and a request sends the pod to the TPU flavor.
        t["metadata"]["annotations"].pop("kueue.x-k8s.io/podset-unconstrained-topology")
        ps.pop("nodeSelector", None)
        for c in ps["containers"]:
            c["resources"] = {"requests": {"cpu": "16", "memory": "64Gi"}, "limits": {"cpu": "32", "memory": "128Gi"}}
    ps["volumes"] = vols
    if os.environ.get("UB_CLUSTER") == "phx" and server:  # one slice for the whole replicated job
        js = rj["template"]["spec"]; hosts = int(rj.get("replicas") or 1) and int(js.get("parallelism") or 1)
        topo = {1: "2x2x1", 2: "2x2x2", 4: "2x2x4"}[hosts]
        d["metadata"].setdefault("annotations", {})["cloud.google.com/gke-tpu-slice-topology"] = topo
        t["metadata"]["annotations"]["cloud.google.com/gke-tpu-slice-topology"] = topo
        ns = ps.setdefault("nodeSelector", {}); ns.pop("cloud.google.com/gke-tpu-topology", None)
        t["metadata"]["annotations"].pop("kueue.x-k8s.io/podset-unconstrained-topology", None)
    for c in ps["containers"]:
        fix_env(c, c["name"])
        res = c.get("resources") or {}
        for k in ("limits", "requests"):
            (res.get(k) or {}).pop("ephemeral-storage", None)
        mounts = [m for m in c.get("volumeMounts", []) if m["name"] in ("dshm", "sidecar-tmp")]
        mounts.append({"name": "cdk-outputs", "mountPath": "/cdk-outputs"})
        args = "\n".join(c.get("args") or [])
        pre = 'mkdir -p "$CDK_OUTPUT_DIR" || true\n'
        if server:
            mounts += [{"name": "gcs-models", "mountPath": "/gcs-models", "readOnly": True},
                       {"name": "model-storage", "mountPath": "/models"},
                       {"name": "code", "mountPath": "/workspace/sglang"},
                       {"name": "code-dec", "mountPath": "/workspace/sglang-dec"}]
            pre += LINK
            if CC_FROM:
                mounts.append({"name": "cc-from", "mountPath": "/cc-from", "readOnly": True})
                np_ = next((e.get("value") for e in c["env"] if e["name"] == "NUM_PREFILL"), None) or "1"
                hosts_per_job = int(rj["template"]["spec"].get("parallelism", 1))
                pre += (RESTORE.replace("@FROM@", CC_FROM).replace("@NP@", str(np_))
                        .replace("@HOSTS@", str(hosts_per_job)))
        for k, v in MODELS.items():
            args = args.replace(f"gs://cloud-devkit/ckpt/hf/{k}", f"gs://{MODEL_BUCKET}/{v}")
        # Reservation jobs use GCS artifacts and have no CDK result service.
        # Match only the CDK-specific prelude. Unknown bucket references still fail closed.
        if not server:
            args = args.replace('''# On offline CDK clusters the older image cannot write results.json.
if [ "${CDK_OFFLINE_RESULT_UPDATE:-}" = 1 ]; then
  mkdir -p "$CDK_OUTPUT_DIR" /tmp/cdk-bin
  gcloud storage cp -q gs://cloud-devkit/tools/result-updater /tmp/cdk-bin/result-updater || exit 1
  chmod 0755 /tmp/cdk-bin/result-updater || exit 1
  export PATH="/tmp/cdk-bin:$PATH"
  result-updater --help >/dev/null 2>&1 || exit 1
fi
''', "", 1)
        assert "gs://cloud-devkit" not in args, "unported gs://cloud-devkit reference"
        c["args"] = [pre + args]
        c["volumeMounts"] = mounts

cm = {"apiVersion": "v1", "kind": "ConfigMap",
      "metadata": {"name": f"{name}-launcher", "namespace": os.environ.get("UB_NS", "ubench-regression-tests")},
      "data": {"owner": "alisachen", "purpose": "owner object of the JobSet " + name}}
print(yaml.safe_dump(cm, sort_keys=False)); print("---")
print(yaml.safe_dump(d, sort_keys=False, width=10**6))
