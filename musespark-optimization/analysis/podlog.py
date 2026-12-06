#!/usr/bin/env python3
"""Read a job's server-pod log lines back from Cloud Logging (read-only, project cloud-tpu-shared-capacity).

The pods' whole stdout and stderr are kept there, which the tailed logs of the journal are not: every
`Decode batch` line (one per 40 forwards, with the entry's own nanosecond timestamp), the `KV free fence` line of
each rank and minute, and the runtime's launch log (one line when a program is queued on a device, one when it
completes; the recipe turns it on with TPU_VMODULE).

  TOK=$(gcloud auth application-default print-access-token) python3 podlog.py <job> <pod: 0 prefill, 1 decode, or ''>
      <start RFC3339> <end RFC3339> <extra filter or ''> <out.txt.gz or '-'> [max pages]

Writes `<timestamp> <text>` lines in time order. With '-' it prints the line shapes (digits folded) with counts,
which is the way to see what a pod logs. Filters used here:

  'textPayload:"Decode batch" OR textPayload:"KV free fence"'      the decode's own lines of a whole run
  'jsonPayload.message:"Executables"'                               the launch log of all devices (keep it to seconds)
  'jsonPayload.message:"(<device>)Executables"'                     one device; names are in the lines above

Two things to know. A page is 1,000 lines and the API allows about 60 pages a minute; the script waits and
retries when it is told to. And Cloud Logging does not hold every line of these pods: stretches of about 22 s are
missing, 60 to 290 of them per hour. stepmean.py and launchlog.py detect and skip them.
"""
import collections
import gzip
import json
import os
import re
import sys
import time
import urllib.request

P = "cloud-tpu-shared-capacity"


def pages(tok, flt, max_pages):
    page, n = None, 0
    while n < max_pages:
        body = {"resourceNames": [f"projects/{P}"], "filter": flt, "orderBy": "timestamp asc", "pageSize": 1000}
        if page:
            body["pageToken"] = page
        req = urllib.request.Request("https://logging.googleapis.com/v2/entries:list", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + tok, "Content-Type": "application/json"})
        for attempt in range(6):
            try:
                d = json.load(urllib.request.urlopen(req, timeout=120))
                break
            except urllib.error.HTTPError as e:
                msg = e.read()[:700].decode(errors="replace")
                if e.code in (429, 500, 503) and attempt < 5:
                    print(f"HTTP {e.code}, retry {attempt + 1}: " + " ".join(msg.split())[:300], file=sys.stderr)
                    time.sleep(15 * (attempt + 1))
                    continue
                raise SystemExit(f"HTTP {e.code}: {msg}")
        n += 1
        if os.environ.get("CL_VERBOSE"):
            es = d.get("entries", [])
            print(f"page {n}: {len(es)} entries, to {es[-1]['timestamp'] if es else '-'} at {time.strftime('%H:%M:%S')}", file=sys.stderr)
        yield d.get("entries", [])
        page = d.get("nextPageToken")
        if not page:
            return
    print(f"stopped after {max_pages} pages (more remain)", file=sys.stderr)


def main():
    job, idx, start, end, extra, out = sys.argv[1:7]
    max_pages = int(sys.argv[7]) if len(sys.argv) > 7 else 200
    tok = os.environ["TOK"]
    pod = f"{job}-sglang-server-0-{idx}" if idx else f"{job}-sglang-server"
    flt = (f'resource.type="k8s_container" AND resource.labels.pod_name:"{pod}" AND timestamp>="{start}" '
           f'AND timestamp<="{end}"')
    if extra:
        flt += f" AND ({extra})"
    total = 0
    if out == "-":
        shapes, first = collections.Counter(), {}
        for es in pages(tok, flt, max_pages):
            for e in es:
                t = e.get("textPayload") or json.dumps(e.get("jsonPayload", ""))
                s = re.sub(r"\d+(\.\d+)?", "N", t)[:150]
                shapes[s] += 1
                first.setdefault(s, t[:330])
                total += 1
        print("entries", total, "shapes", len(shapes))
        for s, c in shapes.most_common(60):
            print(f"{c:6d}  {first[s]}")
        return
    with gzip.open(out, "wt") as f:
        for es in pages(tok, flt, max_pages):
            for e in es:
                t = (e.get("textPayload") or json.dumps(e.get("jsonPayload", ""))).rstrip("\n")
                f.write(f'{e["timestamp"]} {t}\n')
                total += 1
    print(job, idx, "entries", total, "->", out, os.path.getsize(out), "bytes")


if __name__ == "__main__":
    main()
