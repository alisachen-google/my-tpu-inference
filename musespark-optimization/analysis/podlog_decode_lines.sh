#!/bin/bash
# The decode pod's `Decode batch` and `KV free fence` lines of whole runs, from Cloud Logging (read-only).
#   podlog_decode_lines.sh <start RFC3339> <end RFC3339> <job> [job ...]     -> <job>.d.cl.txt.gz in the current directory
# Give a window that covers the pods' lives; a run of today takes about two minutes, an older one longer.
here="$(cd "$(dirname "$0")" && pwd)"
TOK=$(gcloud auth application-default print-access-token 2>/dev/null)
export TOK
START=$1; END=$2; shift 2
for j in "$@"; do
  [ -s "$j.d.cl.txt.gz" ] && { echo "have $j"; continue; }
  python3 "$here/podlog.py" "$j" 1 "$START" "$END" 'textPayload:"Decode batch" OR textPayload:"KV free fence"' "$j.d.cl.txt.gz" 60 2>&1 | grep -v "^HTTP 429" | tail -1
done
