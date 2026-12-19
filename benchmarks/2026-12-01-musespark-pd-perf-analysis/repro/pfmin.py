"""pfmin.py <diag-prefill.txt.gz> <HH:MM:SS start> [rank tag=TP0 EP0]: the prefill scheduler's "Cache wait diag over
60s" lines from a start time, one row a minute: seconds in evict_for_alloc, in backup_for_write_back, in load_back
(recall from host), in forming batches, running them and processing results, and the tokens backed up synchronously."""
import gzip, re, sys
f, a = sys.argv[1], sys.argv[2]; tag = sys.argv[3] if len(sys.argv) > 3 else "TP0 EP0"
A = int(a[:2]) * 3600 + int(a[3:5]) * 60 + int(a[6:8])
rx = re.compile(r'^\[\d{4}-\d\d-\d\d (\d\d):(\d\d):(\d\d) ' + re.escape(tag) + r'[^\]]*\] Cache wait diag over (\d+)s: (.*)$')
def ms(body, key):
    m = re.search(r'(?<![a-z_])' + key + r' (\d+) / (\d+) ms', body)
    return (int(m.group(1)), int(m.group(2)) / 1e3) if m else (0, 0.0)
def stage(body, key):
    m = re.search(key + r' (\d+)', body.split('stages ms:')[1]) if 'stages ms:' in body else None
    return int(m.group(1)) / 1e3 if m else 0.0
print("| Minute | evict_for_alloc (s) | backup_for_write_back (count, s) | load_back (count, s) | Forming batches (s) | Running (s) | Results (s) | Sync backup tokens (K) |")
print("|---|---|---|---|---|---|---|---|")
tot = [0.0] * 6; n = 0
for line in gzip.open(f, 'rt', errors='replace'):
    m = rx.match(line)
    if not m: continue
    t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) - A
    if t < 30: continue
    body = m.group(5)
    ev = ms(body, 'evict_for_alloc'); wb = ms(body, 'backup_for_write_back'); lb = ms(body, 'load_back')
    tk = re.search(r'backup_sync (\d+)', body.split('tokens:')[1]) if 'tokens:' in body else None
    row = (ev[1], wb[1], lb[1], stage(body, 'get_next_batch_to_run'), stage(body, 'run_batch'), stage(body, 'process_batch_result'))
    tot = [x + y for x, y in zip(tot, row)]; n += 1
    print(f"| {t/60:.0f} | {ev[1]:.1f} | {wb[0]}, {wb[1]:.1f} | {lb[0]}, {lb[1]:.1f} | {row[3]:.1f} | {row[4]:.1f} | {row[5]:.1f} | {int(tk.group(1))/1e3 if tk else 0:.0f} |")
if n: print("| mean | " + " | ".join(f"{x/n:.1f}" for x in tot[:1]) + f" | {tot[1]/n:.1f} | {tot[2]/n:.1f} | {tot[3]/n:.1f} | {tot[4]/n:.1f} | {tot[5]/n:.1f} | |")
