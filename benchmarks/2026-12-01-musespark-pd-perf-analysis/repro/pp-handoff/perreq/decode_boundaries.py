"""Attribute empty intervals by the programs on either side during steady decode.
Count only seconds with at least 15 completed dflash2 steps. Attribution describes
the next device op, which need not be the host work responsible for a gap.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import gzip
import sys

from decode_idle import nm
from decoder_gaps import EXE, sec


def run(pair):
    name, role = pair
    a, b = map(sec, Path('stall', name + '.collect.txt').read_text().split()[2:5:2])
    start, end = a + 300, min(b, a + 3500)
    counts = defaultdict(Counter)
    prev = pending = None
    with gzip.open('stall/' + name + '.' + role + '.gz') as src:
        for line in src:
            if b'0x0x0_TC0)Executables' not in line or not (m := EXE.match(line)):
                continue
            s = sec(m[1])
            if not start <= s < end:
                continue
            t = s + int(m[2]) / 1e6
            if m[3] == b'Start':
                if int(m[5]) == 1 and prev:
                    pending = t - prev[0], prev[1]
                    prev = None
            else:
                program = nm((m[4] or b'').decode())
                c = counts[s]
                if program == 'dflash2':
                    c['steps'] += 1
                if pending:
                    dt, left = pending
                    if dt > 0:
                        edge = (left, program)
                        c[edge] += dt
                        c[edge + ('n',)] += 1
                        c[edge + ('lt',)] += dt if dt > .005 else 0
                    pending = None
                prev = (t, program) if int(m[5]) == 0 else None
    all_steps = Counter()
    for c in counts.values():
        if c['steps'] >= 15:
            all_steps.update(c)
    assert all_steps['steps']
    times = Counter({k: v for k, v in all_steps.items() if isinstance(k, tuple) and len(k) == 2})
    out = [f"{name} {role} {all_steps['steps']} steps, {sum(times.values()):.2f} s empty"]
    for edge, secs in times.most_common(10):
        out.append(' '.join(map(str, [*edge, all_steps[edge + ('n',)], round(secs, 2),
                                     round(all_steps[edge + ('lt',)], 2),
                                     round(secs / all_steps['steps'] * 1000, 4)])))
    return '\n'.join(out)


if __name__ == '__main__':
    print('prev next count seconds seconds_in_over_5ms ms_per_step')
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(run, [(n, r) for n in sys.argv[1:] for r in ('decode', 'decode2')
                                    if Path('stall', n + '.' + r + '.gz').exists()]):
            print(result, flush=True)
