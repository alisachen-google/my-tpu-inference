#!/usr/bin/env python3
"""emmin.py <engine_metrics.txt.gz> <engine, e.g. decode1> [--from EPOCH] [--to EPOCH]

Per sample interval of one decode engine: decode steps (verify calls), generated tokens, the mean number of running
requests they imply (tokens / (accepted per step x steps)), the mean step cycle, the cycle expected at that running
count from the step table, and the excess as a share of the interval. Next to it: scheduler time in process_queue,
tokens evicted / loaded back / backed up, new requests, and the pool gauges. Rank-0 series only where a rank label
exists; series without one (cache counters) are summed over the ranks that export them and shown per rank.
"""
import collections, gzip, re, sys

LINE = re.compile(r"^(\d+) (\S+) sglang:([a-zA-Z0-9_]+)(?:\{(.*)\})? ([-+0-9.eE]+|NaN|[+-]Inf)$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
TABLE = [(1, 7.8), (4, 9.2), (6, 11.5), (8, 13.2), (12, 16.4), (16, 18.8)]
ACC = float(dict(a.split("=") for a in sys.argv if a.startswith("acc=")).get("acc", 3.06))


def expected(n):
    if n <= TABLE[0][0]:
        return TABLE[0][1]
    for (a, x), (b, y) in zip(TABLE, TABLE[1:]):
        if n <= b:
            return x + (y - x) * (n - a) / (b - a)
    return TABLE[-1][1]


path, eng = sys.argv[1], sys.argv[2]
t_from = int(sys.argv[sys.argv.index("--from") + 1]) if "--from" in sys.argv else None
t_to = int(sys.argv[sys.argv.index("--to") + 1]) if "--to" in sys.argv else None
data = collections.defaultdict(lambda: collections.defaultdict(float))
nser = collections.defaultdict(lambda: collections.defaultdict(int))
with gzip.open(path, "rt", errors="replace") as f:
    for line in f:
        m = LINE.match(line.rstrip("\n"))
        if not m or m.group(2) != eng:
            continue
        ts, _, name, labels, value = m.groups()
        try:
            v = float(value)
        except ValueError:
            continue
        lab = dict(LABEL.findall(labels or ""))
        if lab.get("tp_rank", "0") != "0":
            continue
        key = name + (":" + lab["category"] if "category" in lab else "")
        data[int(ts)][key] += v
        nser[int(ts)][key] += 1
stamps = [t for t in sorted(data) if (t_from is None or t >= t_from) and (t_to is None or t <= t_to)]
print("   t  steps  gen_tok  run_mean  cycle_ms  table_ms  excess%  proc_queue_s  batch_result_s  run_batch_s  reqs  evictedK  loadbackK  backupK  evict_s  alloc_ms  running queue transferq  kv_usedK  kv_availK")
tot = collections.Counter()
for a, b in zip(stamps, stamps[1:]):
    A, B = data[a], data[b]
    d = lambda k: B.get(k, 0.0) - A.get(k, 0.0)
    ranks = lambda k: max(nser[b].get(k, 1), 1)
    steps = d("spec_verify_calls_total")
    gen = d("generation_tokens_total")
    dt = b - a
    if steps <= 0:
        continue
    run = gen / (ACC * steps)
    cyc = 1000.0 * dt / steps
    exp = expected(run)
    exc = 100.0 * (cyc - exp) / cyc
    tot["dt"] += dt; tot["steps"] += steps; tot["gen"] += gen; tot["exp_s"] += exp * steps / 1000.0
    print(
        f"{b - stamps[0]:4d} {steps:6.0f} {gen:8.0f} {run:9.2f} {cyc:9.2f} {exp:9.2f} {exc:8.1f} {d('scheduler_stage_seconds_total:process_queue'):13.2f} "
        f"{d('scheduler_stage_seconds_total:process_batch_result'):15.2f} {d('scheduler_stage_seconds_total:run_batch'):12.2f} {d('num_requests_total'):5.0f} "
        f"{d('evicted_tokens_total') / ranks('evicted_tokens_total') / 1e3:9.0f} {d('load_back_tokens_total') / ranks('load_back_tokens_total') / 1e3:10.0f} "
        f"{d('hicache_backup_tokens_total') / ranks('hicache_backup_tokens_total') / 1e3:8.0f} {d('eviction_duration_seconds_sum') / ranks('eviction_duration_seconds_sum'):8.2f} "
        f"{d('kv_transfer_alloc_ms_sum') / max(d('kv_transfer_alloc_ms_count'), 1):9.0f} {B.get('num_running_reqs', float('nan')):8.0f} {B.get('num_queue_reqs', float('nan')):5.0f} "
        f"{B.get('num_decode_transfer_queue_reqs', float('nan')):9.0f} {B.get('kv_used_tokens', float('nan')) / 1e3:9.0f} {B.get('kv_available_tokens', float('nan')) / 1e3:10.0f}"
    )
if tot["steps"]:
    print(f"total: {tot['dt']} s, {tot['steps']:.0f} steps, mean cycle {1000 * tot['dt'] / tot['steps']:.2f} ms, table time {tot['exp_s']:.0f} s, excess {100 * (tot['dt'] - tot['exp_s']) / tot['dt']:.1f}% of the window")
