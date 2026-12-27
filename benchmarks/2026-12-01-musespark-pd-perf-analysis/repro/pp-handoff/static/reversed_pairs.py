"""Sensitivity analysis across two reversed static cohorts.

One A/B/A and one B/A/B. Compare scores within each cohort. Resample all
observations of a document together. This describes 24 prompts under these
two replications, not uncertainty across TPU runs. Never pool speed metrics.
"""
from collections import Counter
from pathlib import Path
import random
import sys
import metrics


def cohort(*names):
    data = [metrics.load(n) for n in names]
    for arm in data:
        metrics.validate(arm, ['warmup'] + metrics.groups['cold'] + metrics.groups['repeat'])
    return data


def evaluate(first, second):
    rows = []
    for k in metrics.groups['cold'] + metrics.groups['repeat']:
        for doc in range(24):
            arms = [arm[k]['rows'][doc] for arm in first + second]
            assert len({(v['prompt'], v['isl'], len(v['score'])) for v in arms}) == 1
            rows.append((k, doc, arms))

    for label in ('all', 'uncapped', 'fork', 'extension', 'cold'):
        delta, counts = Counter(), Counter()
        agree = Counter()
        for k, doc, arms in rows:
            if label == 'fork' and k not in ('long3', 'long5'):
                continue
            if label == 'extension' and k not in ('long2', 'long4', 'long6'):
                continue
            if label == 'cold' and k != 'long1':
                continue
            if label == 'uncapped' and any(v['finish'] == 'length' for v in arms):
                continue
            for value in zip(*(v['score'] for v in arms), strict=True):
                a, b, c, d, e, f = (int(x == 'R') for x in value)
                one = b - (a+c)/2
                two = (d+f)/2 - e
                delta[doc] += (one+two)/2
                counts[doc] += 1
                agree['unanimous_parent_only'] += a+c+e == 3 and b+d+f == 0
                agree['unanimous_patch_only'] += a+c+e == 0 and b+d+f == 3
                agree['negative_both'] += one < 0 and two < 0
                agree['positive_both'] += one > 0 and two > 0

        assert len(delta) == 24
        rng = random.Random(3172)

        def score(ids):
            return round(100 * sum(delta[i] for i in ids)/sum(counts[i] for i in ids), 3)

        draws = sorted(score(rng.choices(range(24), k=24)) for _ in range(10000))
        print(label, sum(counts.values()), score(range(24)), draws[250], draws[9749], dict(agree))


if __name__ == '__main__':
    assert len(sys.argv) == 7
    evaluate(cohort(*sys.argv[1:4]), cohort(*sys.argv[4:7]))
