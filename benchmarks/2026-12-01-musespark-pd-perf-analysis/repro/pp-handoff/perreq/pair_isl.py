"""Pair equal-length outputs and near-equal inputs. Split by both cache misses.

No matching by interactivity. Decompose elapsed time by TTFT and the stream.
"""
import collections
import statistics
import sys
from cache_tail_pair import read
from streamcheck import load, percentile

def report(first, second):
    a,b = read(first), read(second)
    x,y = load(first), load(second)
    groups = collections.defaultdict(list)
    for k in a.keys() & b.keys():
        if abs(a[k][0]-b[k][0])>64 or a[k][3]!=b[k][3]:
            continue
        prefix = max(a[k][0], b[k][0])
        miss = max(a[k][1], b[k][1])
        cap = next(n for n in [1024,4096,16384,2000000] if miss<=n)
        bucket = next(n for n in [128000,256000,400000,2000000] if prefix<=n)
        for label in [(cap, bucket), (cap,0), (0,bucket), (0,0)]:
            groups[label].append(k)
    print(first,second,'max_miss max_input pairs new_A new_B TTFT_A TTFT_B diff stream_diff first_diff_sum both_rates p90_A p90_B')
    for (m,i), keys in sorted(groups.items()):
        if len(keys)<10:continue
        rates = [k for k in keys if x[k].rate and y[k].rate]
        delta = sum(b[k][2]-a[k][2] for k in keys)
        print(m,i,len(keys),
              *[round(statistics.mean(d[k][j] for k in keys),3) for j in (1,2) for d in (a,b)],
              round(delta/len(keys),3),round(statistics.mean(y[k].stream_ms-x[k].stream_ms for k in keys)/1e3,3),
              round(delta),len(rates),
              *[percentile([d[k].rate for k in rates],10) if rates else None for d in (x,y)])

if __name__=='__main__':
    report(*sys.argv[1:])
