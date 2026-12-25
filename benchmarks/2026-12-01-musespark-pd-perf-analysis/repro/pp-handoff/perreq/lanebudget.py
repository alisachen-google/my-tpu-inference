"""lanebudget.py <perreq.jsonl> <prefill log (gz or text)> <decode log (gz or text)> <t0 unix> <t1 unix> [lanes=64]:
where the lanes are over the timed phase, time-weighted. Client side from the per-request export (in a request,
before the first token, streaming; the rest is between requests); engine side from the rank-0 batch lines (each
value held until the next line, at most 10 s). The engine counts overlap: a request in the prefill's bootstrap
queue is the same request the decode has not pre-allocated yet."""
import sys, json, gzip, re, datetime
pr, pf, dc, t0, t1 = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
lanes = int(sys.argv[6]) if len(sys.argv) > 6 else 64; T = t1 - t0
out = ttft = n = 0.0; intok = outtok = 0
for l in open(pr):
    try: d = json.loads(l)
    except Exception: continue
    m = d['metadata']; a = m['request_start_ns'] / 1e9; e = m['request_end_ns'] / 1e9
    if e < t0 or a > t1: continue
    x = d['metrics']; tf = x.get('time_to_first_token', {}).get('value'); lo = max(a, t0)
    out += max(0, min(e, t1) - lo)
    if tf is not None: ttft += max(0, min(a + tf / 1e3, t1) - lo)
    if t0 <= e <= t1: n += 1; intok += x.get('input_sequence_length', {}).get('value', 0); outtok += x.get('output_sequence_length', {}).get('value', 0)
print('requests ended in the phase %d = %.3f/s; input %.0fK tok/s, %.1fK a request; output %.0f tok/s' % (n, n / T, intok / T / 1e3, intok / max(n, 1) / 1e3, outtok / T))
print('lanes of %d: between requests %.1f | before the first token %.1f | streaming %.1f' % (lanes, lanes - out / T, ttft / T, (out - ttft) / T))
def tw(path, pat, tag, keys):
    op = gzip.open if path.endswith('.gz') else open; rows = []
    for l in op(path, 'rt', errors='ignore'):
        if pat not in l or tag not in l[:60]: continue
        m = re.match(r'\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)', l)
        if not m: continue
        t = datetime.datetime(*map(int, m.groups()), tzinfo=datetime.timezone.utc).timestamp()
        if t < t0 or t > t1: continue
        try: rows.append((t, [float(re.search(re.escape(k) + r': ([\d.]+)', l).group(1)) for k in keys]))
        except AttributeError: pass
    acc = [0.0] * len(keys); tot = 0.0
    for i in range(len(rows) - 1):
        dt = min(rows[i + 1][0] - rows[i][0], 10.0); tot += dt
        for j, v in enumerate(rows[i][1]): acc[j] += v * dt
    return ', '.join('%s %.1f' % (k.lstrip('#'), acc[j] / max(tot, 1e-9)) for j, k in enumerate(keys))
print('prefill:', tw(pf, 'Prefill batch', __import__('os').environ.get('PFTAG', ' TP0 EP0 '), ['#queue-req', '#bootstrap-req', '#inflight-req']))
print('decode: ', tw(dc, 'Decode batch', ' TP0 ', ['#running-req', '#prealloc-req', '#transfer-req', '#queue-req']))
