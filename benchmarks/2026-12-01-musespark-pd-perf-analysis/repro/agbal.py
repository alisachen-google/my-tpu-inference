"""agbal.py <engine_metrics.txt.gz> <t0_epoch> <t1_epoch>: per-engine figures over [t0, t1] from the sampler rows
(<epoch> <engine tag> <metric>{labels} <value>). Counters are differenced per label series and summed."""
import collections, gzip, re, sys
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
pat = re.compile(r'^(\d+) (\S+) (sglang:[a-z_]+)(\{[^}]*\})? ([0-9.eE+-]+)$')
ser = collections.defaultdict(list)
for line in gzip.open(sys.argv[1], 'rt', errors='replace'):
    m = pat.match(line.strip())
    if not m: continue
    t, eng, name, lab, val = int(m.group(1)), m.group(2), m.group(3), m.group(4) or '', float(m.group(5))
    if not t0 <= t <= t1: continue
    if 'tp_rank' in lab and 'tp_rank="0"' not in lab: continue
    ser[(eng, name, lab)].append((t, val))
def total(eng, name, want=None):
    d = 0.0; span = 1
    for (e, n, lab), s in ser.items():
        if e != eng or n != name or len(s) < 2 or (want and want not in lab): continue
        d += s[-1][1] - s[0][1]; span = max(span, s[-1][0] - s[0][0])
    return d, span
def mean(eng, name):
    v = [x for (e, n, lab), s in ser.items() if e == eng and n == name for _, x in s]
    return sum(v) / len(v) if v else float('nan')
for eng in sorted({k[0] for k in ser}):
    nreq, span = total(eng, 'sglang:num_requests_total'); ptok, _ = total(eng, 'sglang:prompt_tokens_total'); gtok, _ = total(eng, 'sglang:generation_tokens_total')
    cdev, _ = total(eng, 'sglang:cached_tokens_total', 'device'); chost, _ = total(eng, 'sglang:cached_tokens_total', 'host')
    qs, _ = total(eng, 'sglang:queue_time_seconds_sum'); qc, _ = total(eng, 'sglang:queue_time_seconds_count')
    ev, _ = total(eng, 'sglang:evicted_tokens_total'); lb, _ = total(eng, 'sglang:load_back_tokens_total')
    print(f"{eng}: {span} s; requests {nreq:.0f} ({nreq/span:.3f}/s); prompt tokens per request {ptok/max(nreq,1)/1e3:.1f}K; total tok/s {(ptok+gtok)/span/1e3:.1f}K; output tok/s {gtok/span:.0f}; "
          f"cache hit {(cdev+chost)/max(ptok,1)*100:.1f}% (host {chost/max(ptok,1)*100:.1f}%); queue time per request {qs/max(qc,1):.1f} s; running mean {mean(eng,'sglang:num_running_reqs'):.1f}; "
          f"queued mean {mean(eng,'sglang:num_queue_reqs'):.1f}; evicted {ev/1e6:.0f}M tokens; loaded back {lb/1e6:.0f}M")
