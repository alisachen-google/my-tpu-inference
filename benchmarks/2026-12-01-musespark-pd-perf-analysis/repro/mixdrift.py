#!/usr/bin/env python3
"""mixdrift.py [slices=6] < profile_export.jsonl

Does the token mix drift during the timed phase? Splits the profiled requests of one run into equal time slices
by request start and prints, per slice: requests, mean input tokens, mean output tokens, the share of requests
that open a session (turn 0), and the mean turn index. Also prints the same by turn index bucket.
"""
import collections
import json
import sys

k = int(sys.argv[1]) if len(sys.argv) > 1 else 6
rows = []
keys = collections.Counter()
for line in sys.stdin:
    if not line.strip():
        continue
    try:
        r = json.loads(line)
    except Exception:
        continue
    md = r.get("metadata", {})
    if md.get("benchmark_phase", "profiling") != "profiling" or r.get("error"):
        continue
    m = r.get("metrics", {})
    isl = (m.get("input_sequence_length") or {}).get("value")
    osl = (m.get("output_sequence_length") or {}).get("value")
    t = md.get("request_start_ns") or md.get("timestamp_ns") or md.get("request_end_ns")
    if isl is None or t is None:
        continue
    for kk in md:
        keys[kk] += 1
    rows.append((t / 1e9, isl, osl or 0, md.get("turn_index"), md.get("conversation_id") or md.get("x_correlation_id"), md.get("source_trace_id")))
if not rows:
    print("no rows")
    sys.exit(1)
rows.sort()
t0, t1 = rows[0][0], rows[-1][0]
print(f"requests {len(rows)} over {t1 - t0:.0f} s; mean input {sum(r[1] for r in rows) / len(rows):.0f}; metadata keys: {sorted(keys)[:24]}")
w = (t1 - t0) / k + 1e-9
print("slice  start_s  requests  mean_input  mean_output  turn0_share  mean_turn  distinct_traces")
for i in range(k):
    s = [r for r in rows if t0 + i * w <= r[0] < t0 + (i + 1) * w]
    if not s:
        continue
    turns = [r[3] for r in s if r[3] is not None]
    print(
        f"{i:5d} {i * w:8.0f} {len(s):9d} {sum(r[1] for r in s) / len(s):11.0f} {sum(r[2] for r in s) / len(s):12.0f} "
        f"{(sum(1 for x in turns if x == 0) / len(turns) if turns else float('nan')):12.3f} {(sum(turns) / len(turns) if turns else float('nan')):10.1f} {len({r[5] for r in s}):16d}"
    )
by = collections.defaultdict(list)
for r in rows:
    if r[3] is not None:
        b = r[3] if r[3] < 4 else (4 if r[3] < 8 else (8 if r[3] < 16 else (16 if r[3] < 32 else 32)))
        by[b].append(r[1])
if by:
    print("turn index bucket: requests, mean input")
    for b in sorted(by):
        print(f"  from {b:3d}: {len(by[b]):6d} {sum(by[b]) / len(by[b]):10.0f}")
