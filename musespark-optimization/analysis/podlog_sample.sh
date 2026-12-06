#!/bin/bash
# Sample one device's launch log of a decode pod: N windows of W seconds spread evenly over the timed hour.
#   podlog_sample.sh <job> <device> <end of the timed hour, RFC3339> [windows=10] [seconds=6]
# Writes v_<job id>_<nn>.txt.gz in the current directory; read them with launchlog.py. Device names: fetch one
# second with the filter 'jsonPayload.message:"Executables"' and look at the name in parentheses.
here="$(cd "$(dirname "$0")" && pwd)"
job=$1; dev=$2; end=$3; n=${4:-10}; w=${5:-6}
TOK=$(gcloud auth application-default print-access-token 2>/dev/null)
export TOK
e=$(date -u -d "$end" +%s)
for i in $(seq 1 "$n"); do
  off=$(( 3600 - (i * 3600 - 1800) / n ))
  s=$(( e - off ))
  out="v_${job:2:8}_$(printf %02d "$i").txt.gz"
  [ -s "$out" ] && continue
  python3 "$here/podlog.py" "$job" 1 "$(date -u -d @"$s" +%Y-%m-%dT%H:%M:%SZ)" "$(date -u -d @"$(( s + w ))" +%Y-%m-%dT%H:%M:%SZ)" \
    "jsonPayload.message:\"($dev)Executables\"" "$out" 40 2>&1 | grep -v "^HTTP 429" | tail -1
done
