"""ppstep_lib.py: shared loaders for the ppstep_* scripts (runs.tsv from ppstep_parse.py)."""
import collections, re
sec = lambda s: int(s[:2]) * 3600 + int(s[3:5]) * 60 + float(s[6:])
def load_runs(f):
    """-> {device: [(launch, run_start, complete, name), ...]} in completion order"""
    R = collections.defaultdict(list)
    for l in open(f):
        d, s0, s, t, n = l.rstrip('\n').split('\t')
        R[d].append((float(s0), float(s), float(t), n))
    return R
_rb = re.compile(r'split(\d+)_fwd')
def is_fwd(n): return n.endswith('_fwd') and (n.startswith('muse_spark') or n.startswith('unquant'))
def is_ck(n): return 'custom_kernel' in n
def fwd_list(runs):
    """stage forwards of one device with the bucket rank (split index minus the device's smallest split index)"""
    fw = [(s0, s, t, int(_rb.search(n).group(1))) for s0, s, t, n in runs if is_fwd(n)]
    return fw
def permutes(runs):
    """hand-off permutes of one device: every custom kernel except the last stage's tiny sampling kernel, which is
    always followed by uniform_ (checked against the other devices by completion time in ppstep_wave.py)"""
    out = []
    for i, (s0, s, t, n) in enumerate(runs):
        if is_ck(n) and not (i + 1 < len(runs) and runs[i + 1][3] == 'uniform_'): out.append((s0, s, t))
    return out
