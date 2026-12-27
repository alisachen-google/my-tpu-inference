"""ppstep_parse.py <prefill log gz> <out prefix>: one pass over the log; writes
<out>.runs.tsv  (device, start_launch, run_start, complete, name) for every program, exact FIFO runs
<out>.batch.tsv (t_sec(1 s resolution), rank, seq_in_file, new_seq, new_tok, cached, hbm, host, running, queue, pending, bootstrap, inflight)
<out>.recomp.tsv (line order, t, rank, rid, isl, prefix, uncached, waited, host_loaded)
Times are seconds of the day (float)."""
import sys, re, gzip, collections
f, out = sys.argv[1], sys.argv[2]
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
rx = re.compile(r'I\d{4} (\d\d:\d\d:\d\d\.\d+)\s+(\d+) tpu_pjrt_client.cc:\d+\] \((\dx\dx\d_TC\d)\)Executables(Start|Complete)(?:\(([^)]*)\))?')
rb = re.compile(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP(\d) PID\d+\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), #hbm-hit-token: (\d+), #host-hit-token: (\d+),.*?#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), #bootstrap-req: (\d+), #inflight-req: (\d+)')
rr = re.compile(r'\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) PP(\d) PID\d+\] Recompute diag: rid=(\S+) isl=(\d+) waited=([\d.]+)s full_kv_hit=(\S+) swa_branch=(\S+) host_promised=(\d+) host_loaded=(\d+) prefix=(\d+) uncached=(\d+) running=(\d+) queue=(\d+)')
Q = collections.defaultdict(collections.deque); last = {}
fr = open(out + '.runs.tsv', 'w'); fb = open(out + '.batch.tsv', 'w'); fc = open(out + '.recomp.tsv', 'w')
n = 0; lastdev_t = 0.0
for l in gzip.open(f, 'rt', errors='ignore'):
    n += 1
    # a line can hold a progress bar followed by an I line; find the I part
    i = -1
    if 'Executables' in l and 'tpu_pjrt_client.cc' in l:
        stamp = re.search(r'I\d{4} ', l)
        if stamp: i = stamp.start()
    if i >= 0 and 'Executables' in l:
        m = rx.match(l[i:])
        if m:
            t = sec(m.group(1)); d = m.group(3); lastdev_t = t
            if m.group(4) == 'Start': Q[d].append(t)
            elif Q[d]:
                s0 = Q[d].popleft(); s = max(s0, last.get(d, 0.0)); last[d] = t
                fr.write('%s\t%.6f\t%.6f\t%.6f\t%s\n' % (d, s0, s, t, (m.group(5) or '?').replace('tt_jit_', '')))
            continue
    if 'Prefill batch' in l:
        m = rb.search(l)
        if m:
            fb.write('\t'.join([str(sec(m.group(1))), m.group(2), str(n), '%.6f' % lastdev_t] + list(m.groups()[2:])) + '\n')
    elif 'Recompute diag' in l:
        m = rr.search(l)
        if m:
            fc.write('\t'.join([str(n), str(sec(m.group(1))), m.group(2), '%.6f' % lastdev_t, m.group(3), m.group(4), m.group(10), m.group(11), m.group(5), m.group(9)]) + '\n')
