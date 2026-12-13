"""tracemix.py < profile_export.jsonl: per source trace, the profiled requests and their mean input tokens.
Prints one JSON object: {trace_id: [requests, sum_input_tokens, first_session_num]} plus totals on stderr."""
import json, sys, collections
n = collections.Counter(); s = collections.Counter(); first = {}
for line in sys.stdin:
    if not line.strip(): continue
    try: r = json.loads(line)
    except Exception: continue
    md = r.get("metadata", {})
    if md.get("benchmark_phase", "profiling") != "profiling" or r.get("error"): continue
    t = md.get("source_trace_id") or md.get("conversation_id")
    v = (r.get("metrics", {}).get("input_sequence_length") or {}).get("value")
    if t is None or v is None: continue
    n[t] += 1; s[t] += v; first.setdefault(t, md.get("session_num"))
print(json.dumps({t: [n[t], s[t], first[t]] for t in n}))
tot = sum(n.values()); sys.stderr.write("traces %d requests %d mean input %.0f\n" % (len(n), tot, sum(s.values()) / max(tot, 1)))
