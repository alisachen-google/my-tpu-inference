#!/usr/bin/env python3
"""noprefix_join.py <recompute diag lines of prefill rank 0> < profile_export.jsonl

Requests of the timed hour for which the prefill found no cached prefix at all (first "Recompute diag" line of
the request has full_kv_hit=0 and prefix=0), joined to the client's per-request log by prompt length and start
time, and split by what the client had sent before in the same conversation (x_correlation_id):
  first request of its conversation      -> nothing could be cached; no cache policy helps
  later turn, earlier turn completed      -> a prefix existed and was lost on the way (device, host, decode)
"""
import sys, re, json, calendar, time, collections, bisect
rows = []; off = 0; prev = None; day0 = None
for l in open(sys.argv[1]):
    m = re.search(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) TP0.*rid=(\w+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\d+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+)', l)
    if not m: continue
    ep = calendar.timegm((int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6])))
    rows.append((ep, m[7], int(m[8]), int(m[10]), m[11], int(m[14]), int(m[15])))
t1 = rows[-1][0] - 30; t0 = t1 - 3500; first = {}
for r in rows:
    if t0 <= r[0] <= t1 and r[1] not in first: first[r[1]] = r
B = [r for r in first.values() if r[3] == 0 and r[5] == 0]
conv = collections.defaultdict(list); byisl = collections.defaultdict(list)
for line in sys.stdin:
    try: r = json.loads(line)
    except Exception: continue
    md = r.get('metadata', {}); me = r.get('metrics', {})
    isl = (me.get('input_sequence_length') or {}).get('value')
    if isl is None: continue
    rec = (md.get('request_start_ns', 0) / 1e9, md.get('request_end_ns', 0) / 1e9, int(isl), md.get('x_correlation_id'), md.get('turn_index'), md.get('agent_depth', 0), md.get('benchmark_phase'), bool(r.get('error')))
    conv[rec[3]].append(rec); byisl[rec[2]].append(rec)
for v in conv.values(): v.sort()
out = collections.Counter(); tok = collections.Counter(); gaps = []; ex = []; rids = []
for ep, rid, isl, fk, swa, pre, unc in B:
    cands = [c for c in byisl.get(isl, []) if c[0] - 5 <= ep <= c[1] + 5]
    if not cands: k = 'not matched to a client request'
    else:
        c = min(cands, key=lambda c: abs(c[0] - ep)); earlier = [e for e in conv[c[3]] if e[0] < c[0]]
        done = [e for e in earlier if e[1] <= c[0] and not e[7]]
        size = 'prompt under 60K' if isl < 60000 else 'prompt 60K or more'
        if not earlier: k = 'first request of its conversation (%s, %s)' % ('subagent' if c[5] else 'root', size)
        elif not done: k = 'later turn, earlier turn still running or failed (%s)' % size
        elif max(e[2] for e in done) < 0.5 * isl: k = 'later turn, but no earlier turn had half this prompt (%s)' % size
        else:
            k = 'later turn, an earlier completed turn had most of this prompt: prefix was lost (%s)' % size
            rids.append((unc, rid, isl))
            big = max(done, key=lambda e: e[2]); gaps.append(c[0] - big[1]); ex.append((isl, big[2], round(c[0] - big[1]), c[5]))
    out[k] += 1; tok[k] += unc
print('no-prefix requests in the timed hour: %d, %.1fM tokens computed' % (len(B), sum(tok.values()) / 1e6))
for k, v in tok.most_common(): print('  %4d req %6.1fM tok  %s' % (out[k], v / 1e6, k))
if gaps:
    gaps.sort(); print('  lost-prefix cases: seconds since that earlier turn ended: p10 %.0f p50 %.0f p90 %.0f max %.0f' % (gaps[len(gaps) // 10], gaps[len(gaps) // 2], gaps[9 * len(gaps) // 10], gaps[-1]))
    for e in sorted(ex, reverse=True)[:6]: print('    prompt %d, largest earlier turn %d, %d s after it ended, depth %d' % e)
if len(sys.argv) > 2: open(sys.argv[2], 'w').write(''.join('%d %s %d\n' % r for r in sorted(rids, reverse=True)))
