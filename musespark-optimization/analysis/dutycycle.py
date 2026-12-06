#!/usr/bin/env python3
"""TPU utilization of a job's server pods from Cloud Monitoring (read-only).

  TOK=$(gcloud auth application-default print-access-token) python3 dutycycle.py <job> <start RFC3339> <end RFC3339>

Prints, per pod and metric, the mean / p10 / p50 / p90 of the 60 s means over the window, per accelerator.
"""
import json
import os
import statistics as st
import sys
import urllib.parse
import urllib.request

P = "cloud-tpu-shared-capacity"
METRICS = (
    "kubernetes.io/container/accelerator/duty_cycle",
    "kubernetes.io/container/accelerator/tensorcore_utilization",
    "kubernetes.io/container/accelerator/memory_bandwidth_utilization",
)


def query(tok, metric, job, start, end):
    flt = f'metric.type = "{metric}" AND resource.labels.pod_name = starts_with("{job}-sglang-server")'
    out, page = [], None
    while True:
        q = {"filter": flt, "interval.startTime": start, "interval.endTime": end,
             "aggregation.alignmentPeriod": "60s", "aggregation.perSeriesAligner": "ALIGN_MEAN", "pageSize": "200"}
        if page:
            q["pageToken"] = page
        url = f"https://monitoring.googleapis.com/v3/projects/{P}/timeSeries?" + urllib.parse.urlencode(q)
        try:
            d = json.load(urllib.request.urlopen(urllib.request.Request(url, headers={"Authorization": "Bearer " + tok}), timeout=60))
        except urllib.error.HTTPError as e:
            return None, f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"
        out += d.get("timeSeries", [])
        page = d.get("nextPageToken")
        if not page:
            return out, None


def main():
    job, start, end = sys.argv[1:4]
    tok = os.environ["TOK"]
    for metric in METRICS:
        series, err = query(tok, metric, job, start, end)
        name = metric.rsplit("/", 1)[1]
        if err:
            print(f"{name}: {err}")
            continue
        print(f"{name}: {len(series)} series")
        rows = []
        for s in series:
            pod = s["resource"]["labels"].get("pod_name", "?")
            lab = s.get("metric", {}).get("labels", {})
            vals = [float(p["value"].get("doubleValue", p["value"].get("int64Value", 0))) for p in s.get("points", [])]
            if vals:
                rows.append((pod[len(job) + 1:], lab.get("accelerator_id", lab.get("tpu_topology", ""))[-14:], vals))
        for pod, acc, vals in sorted(rows):
            v = sorted(vals)
            print(f"   {pod:28s} {acc:14s} n={len(v):3d} mean {st.mean(v):6.1f}  p10 {v[len(v) // 10]:6.1f}  p50 {v[len(v) // 2]:6.1f}  p90 {v[9 * len(v) // 10]:6.1f}")
        by_pod = {}
        for pod, acc, vals in rows:
            by_pod.setdefault(pod, []).append(st.mean(vals))
        for pod, v in sorted(by_pod.items()):
            print(f"   => {pod}: mean over {len(v)} accelerators {st.mean(v):.1f}")


if __name__ == "__main__":
    main()
