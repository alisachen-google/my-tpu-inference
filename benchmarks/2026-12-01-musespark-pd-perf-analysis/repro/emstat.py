#!/usr/bin/env python3
"""emstat.py <engine_metrics.txt.gz> [--from EPOCH] [--to EPOCH] [--minutes]

Reads the once-a-minute engine metrics the recipe's sampler writes on server pod 0
(lines: "<epoch> <role><index> <prometheus line>") and prints, per engine, over the
chosen window:
  - scheduler stage seconds of TP rank 0 (exclusive wall time by stage) and their share of the window
  - mean and max of the running / queued / transfer-queue gauges and of pool use
  - token counters: prompt, cached (by source), generated; hit rate; evicted / loaded back
With --minutes, one row per sample for the stage clock deltas and the gauges.

Counters are differenced between the first and last sample inside the window, so the
window should start and end at least one sample inside the timed phase.
"""
import collections
import gzip
import re
import sys

LINE = re.compile(r"^(\d+) (\S+) sglang:([a-zA-Z0-9_]+)(?:\{(.*)\})? ([-+0-9.eE]+|NaN|[+-]Inf)$")
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')
GAUGES = (
    "num_running_reqs",
    "num_queue_reqs",
    "num_decode_prealloc_queue_reqs",
    "num_decode_transfer_queue_reqs",
    "num_prefill_inflight_queue_reqs",
    "kv_used_tokens",
    "kv_evictable_tokens",
    "kv_available_tokens",
    "window_used_tokens",
    "hicache_host_used_tokens",
    "kv_transfer_oldest_inflight_age_seconds",
)


def key_of(name, labels):
    """The series key: the metric name plus the labels that split it meaningfully."""
    parts = [name]
    for lab in ("category", "stage", "cache_source", "forward_overlap"):
        if lab in labels and not (lab == "forward_overlap" and labels[lab] == "none"):
            parts.append(labels[lab])
    return ":".join(parts)


def load(path):
    """{engine: {epoch: {key: value}}}; series that share a key are summed."""
    data = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(float)))
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as f:
        for line in f:
            m = LINE.match(line.rstrip("\n"))
            if not m:
                continue
            ts, engine, name, labels, value = m.groups()
            try:
                v = float(value)
            except ValueError:
                continue
            if v != v:  # NaN
                continue
            lab = dict(LABEL.findall(labels or ""))
            # Per-rank series (tp_rank label) would be summed over the eight ranks: keep rank 0.
            if lab.get("tp_rank", "0") != "0":
                continue
            data[engine][int(ts)][key_of(name, lab)] += v
    return data


def main(argv):
    if len(argv) < 2 or argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0
    path = argv[1]
    t_from = int(argv[argv.index("--from") + 1]) if "--from" in argv else None
    t_to = int(argv[argv.index("--to") + 1]) if "--to" in argv else None
    per_minute = "--minutes" in argv
    data = load(path)
    if not data:
        print("no samples")
        return 1

    def order(e):
        m = re.match(r"([a-z]+)(\d+)$", e)
        return (m.group(1) != "prefill", int(m.group(2))) if m else (True, 0)

    for engine in sorted(data, key=order):
        samples = data[engine]
        stamps = [t for t in sorted(samples) if (t_from is None or t >= t_from) and (t_to is None or t <= t_to)]
        if len(stamps) < 2:
            print(f"{engine}: fewer than two samples in the window")
            continue
        first, last = samples[stamps[0]], samples[stamps[-1]]
        span = stamps[-1] - stamps[0]
        print(f"== {engine}: {len(stamps)} samples over {span} s ({stamps[0]} to {stamps[-1]})")

        def delta(key):
            return last.get(key, 0.0) - first.get(key, 0.0)

        stages = sorted(
            {k for k in last if k.startswith("scheduler_stage_seconds_total:")},
            key=lambda k: -delta(k),
        )
        total = sum(delta(k) for k in stages)
        if stages:
            print("  stage clock, s (share of the clock):")
            for k in stages:
                d = delta(k)
                if d > 0.0005 * max(total, 1e-9):
                    print(f"    {k.split(':', 1)[1]:32s} {d:9.1f}  {100 * d / max(total, 1e-9):5.1f}%")
            cpu = delta("scheduler_process_cpu_seconds_total")
            idle = delta("scheduler_idle_seconds_total")
            its = delta("scheduler_iterations_total")
            print(f"    clock total {total:.1f} s of {span} s; process cpu {cpu:.1f} s; idle counter {idle:.1f} s; iterations {its:.0f}")
        print("  gauges, mean / max:")
        for g in GAUGES:
            vals = [samples[t][g] for t in stamps if g in samples[t]]
            if vals:
                print(f"    {g:42s} {sum(vals) / len(vals):12.1f} / {max(vals):12.1f}")
        prompt = delta("prompt_tokens_total")
        cached = {k.split(":", 1)[1]: delta(k) for k in last if k.startswith("cached_tokens_total:")}
        cached_all = sum(cached.values()) if cached else delta("cached_tokens_total")
        gen = delta("generation_tokens_total")
        reqs = delta("num_requests_total")
        if prompt > 0:
            by = ", ".join(f"{s} {100 * v / prompt:.1f}%" for s, v in sorted(cached.items()))
            print(
                f"  tokens: prompt {prompt:.0f}, cached {cached_all:.0f} (hit rate {cached_all / prompt:.4f}{'; ' + by if by else ''}), "
                f"new {prompt - cached_all:.0f} ({(prompt - cached_all) / span:.0f}/s), generated {gen:.0f} ({gen / span:.0f}/s), requests {reqs:.0f} ({reqs / span:.3f}/s)"
            )
        elif gen > 0 or reqs > 0:
            print(f"  tokens: generated {gen:.0f} ({gen / span:.0f}/s), requests {reqs:.0f} ({reqs / span:.3f}/s)")
        extra = []
        for k, label in (
            ("evicted_tokens_total", "evicted"),
            ("load_back_tokens_total", "loaded back"),
            ("hicache_backup_tokens_total", "backed up"),
            ("backuped_tokens_total", "backed up (legacy counter)"),
            ("num_retracted_requests_total", "retracted requests"),
        ):
            d = delta(k)
            if d:
                extra.append(f"{label} {d:.0f}")
        for k, label in (
            ("eviction_duration_seconds", "eviction"),
            ("load_back_duration_seconds", "load back"),
            ("hicache_backup_duration_seconds", "backup"),
            ("queue_time_seconds", "queue time"),
            ("kv_transfer_latency_ms", "kv transfer ms"),
            ("kv_transfer_alloc_ms", "kv transfer alloc ms"),
        ):
            s, c = delta(k + "_sum"), delta(k + "_count")
            if c:
                extra.append(f"{label}: sum {s:.1f} over {c:.0f} (mean {s / c:.3f})")
        if extra:
            print("  other: " + "; ".join(extra))
        if per_minute:
            names = [k.split(":", 1)[1] for k in stages if delta(k) > 0.001 * max(total, 1e-9)][:6]
            print("  per sample: t-t0 | " + " | ".join(f"{n[:14]:>14s}" for n in names) + " | running queue kv_used")
            for a, b in zip(stamps, stamps[1:]):
                row = [f"{samples[b].get('scheduler_stage_seconds_total:' + n, 0) - samples[a].get('scheduler_stage_seconds_total:' + n, 0):14.2f}" for n in names]
                s = samples[b]
                print(
                    f"    {b - stamps[0]:6d} | " + " | ".join(row)
                    + f" | {s.get('num_running_reqs', float('nan')):5.0f} {s.get('num_queue_reqs', float('nan')):5.0f} {s.get('kv_used_tokens', float('nan')):9.0f}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
