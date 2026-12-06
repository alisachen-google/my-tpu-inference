#!/usr/bin/env python3
"""Read the result a cdk bench job published, straight from the job's bucket (read-only).

  python3 fetch_results.py <job id> [<job id> ...]            one line per job
  python3 fetch_results.py --json out.json <job id> ...       also write the raw records

The bench pod prints one line per concurrency level:
    Publishing c<N> to CDK (exit=<code>): {<metrics as JSON>}
into gs://cloud-devkit/jobs/<job>/logs/<job>-bench-0/<pod>/bench.log.gz. A restarted job has several bench
pods; the last Publishing line found is used. Two more numbers come from the same log: the trace's
theoretical prefix-cache hit and the share of prompt tokens the server reported as read from cache.

Needs application-default credentials that can read the bucket:  gcloud auth application-default login
Other files of a job that the analysis here uses (see ../README.md):
    outputs/<job>-bench-0/<pod>/bench/conc_<N>/aiperf_artifacts/profile_export.jsonl     per-request client records
    outputs/<job>-sglang-server-0/<pod>/sglang-server/pftrace/prefill-batches-<pid>.tsv  per-batch prefill trace
    recipe.yaml                                                                          the configuration that ran
"""
import gzip, json, re, subprocess, sys, urllib.error, urllib.parse, urllib.request

BUCKET = "cloud-devkit"
API = "https://storage.googleapis.com/storage/v1/b/" + BUCKET + "/o"


def token():
    return subprocess.run(["gcloud", "auth", "application-default", "print-access-token"],
                          capture_output=True, text=True, check=True).stdout.strip()


def get(url, tok):
    try:
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + tok})
        return 200, urllib.request.urlopen(req, timeout=120).read()
    except urllib.error.HTTPError as e:
        return e.code, b""


def result(job, tok):
    code, body = get(API + "?maxResults=400&fields=items(name)&prefix=" + urllib.parse.quote(f"jobs/{job}/logs/", safe=""), tok)
    if code != 200:
        return {"job": job, "error": f"listing the job's logs failed: http {code}"}
    names = [it["name"] for it in json.loads(body).get("items", []) if it["name"].endswith("bench.log.gz")]
    out = {"job": job, "error": "no bench log" if not names else "no Publishing line"}
    for name in names:
        code, raw = get(API + "/" + urllib.parse.quote(name, safe="") + "?alt=media", tok)
        if code != 200:
            continue
        text = gzip.decompress(raw).decode("utf-8", "replace")
        for line in text.splitlines():
            m = re.match(r"^Publishing c\d+ to CDK \(exit=(\d+)\): (\{.*\})\s*$", line)
            if m:
                out = dict(json.loads(m.group(2)), job=job, exit=int(m.group(1)))
        if "error" not in out:
            for key, pat in (("theoretical_hit_pct", r"Theoretical Prefix Cache Hit \(%\)\D+([0-9.]+)"),
                             ("cache_read_pct", r"Overall Usage Prompt Cache Read %\D+([0-9.]+)")):
                found = re.findall(pat, text)
                if found:
                    out[key] = float(found[-1])
    return out


def main():
    args = sys.argv[1:]
    dump = None
    if args[:1] == ["--json"]:
        dump, args = args[1], args[2:]
    tok = token()
    rows = [result(job, tok) for job in args]
    for r in rows:
        if "error" in r:
            print(f"{r['job']}  {r['error']}")
            continue
        if "token_throughput_per_chip" not in r:  # a level that failed publishes its exit code and no metrics
            print(f"{r['job']}  exit={r.get('exit')}  lanes={r.get('conc')}  published without metrics")
            continue
        print(f"{r['job']}  exit={r['exit']}  lanes={r['conc']}  tok/s/chip={r['token_throughput_per_chip']:.0f}  "
              f"p90 interactivity={r['p90_interactivity_tok_s']:.1f}  req/s={r['request_throughput']:.3f}  "
              f"e2e={r['mean_e2el_ms']/1e3:.2f}s  ttft={r['mean_ttft_ms']/1e3:.2f}s  input={r['mean_input_tokens']:.0f}  "
              f"output={r['mean_output_tokens']:.0f}  cache read {r.get('cache_read_pct')}% of theoretical {r.get('theoretical_hit_pct')}%")
    if dump:
        json.dump(rows, open(dump, "w"), indent=1)


if __name__ == "__main__":
    main()
