"""Break down a throughput gap, without changing any recorded times.

Pass reference + candidates as CHIPS,SECONDS,PROFILE or CHIPS,auto,PROFILE.
The benchmark duration is preferred. Auto uses successful client boundaries.
Every admitted turn with client timing enters throughput, including those
without a speed. The attribution is accounting, not a speed prediction.
"""
import argparse
from collections import Counter
import json
import statistics as st
from pathlib import Path
from typing import NamedTuple


class Turn(NamedTuple):
    start: float
    end: float
    prompt: int
    output: int
    new: int
    ttft: float
    rate: float
    chunks: int

    @property
    def total(self):
        return self.prompt + self.output

    @property
    def generation(self):
        return self.end - self.start - self.ttft


def extract(profile):
    turns = {}
    omitted = Counter()
    with Path(profile).open() as client:
        for line in client:
            obj = json.loads(line)
            d, m = obj['metadata'], obj.get('metrics') or {}
            if d['benchmark_phase'] != 'profiling':
                continue
            if d.get('was_cancelled'):
                omitted['cancelled'] += 1
                continue

            def value(name):
                return (m.get(name) or {}).get('value') or 0
            prompt = value('input_sequence_length')
            output = value('output_sequence_length')
            ttft = value('time_to_first_token') / 1000
            if not prompt or not output or not ttft:
                omitted['incomplete'] += 1
                continue
            key = tuple(d[k] for k in ('conversation_id', 'turn_index', 'source_trace_id',
                                        'source_outer_idx', 'agent_depth'))
            if key in turns:
                raise ValueError('Duplicate client key')
            itl = value('inter_token_latency')
            rate = value('output_token_throughput_per_user') or (1000 / itl if itl > 0 else 0)
            turns[key] = Turn(d['request_start_ns'] / 1e9, d['request_end_ns'] / 1e9,
                              prompt, output, prompt - value('usage_prompt_cache_read_tokens'),
                              ttft, rate, value('http_req_chunks_received'))
    return turns, omitted


class Sample:
    def __init__(self, spec):
        chips, seconds, profile = spec.split(',', 2)
        self.chips = int(chips)
        self.name = Path(profile).stem
        self.turns, omitted = extract(profile)
        rows = list(self.turns.values())
        span = max(v.end for v in rows) - min(v.start for v in rows)
        self.duration = span if seconds == 'auto' else float(seconds)
        if abs(self.duration - span) > 5 or self.chips < 1:
            raise ValueError((self.name, self.duration, span))
        self.rate = len(rows) / self.duration / self.chips
        self.means = means(rows)
        self.tpc = self.means['total'] * self.rate
        self.initial = [v for k, v in self.turns.items() if k[1] == 0]
        self.later = [v for k, v in self.turns.items() if k[1] != 0]
        self.share = len(self.initial) / len(rows)
        self.m0, self.m1 = map(means, (self.initial, self.later))
        self.streams = self.means['generation'] * self.rate
        print(self.name, 'complete', len(rows), 'omitted', dict(omitted),
              'rated', sum(v.rate > 0 for v in rows),
              'single read', sum(v.chunks == 1 for v in rows))
        # Check sensitivity to jointly missing read intervals. An output
        # of one token cannot supply a post-first-token interval.
        valid = [v.rate for v in rows if v.rate > 0]
        unknown = [v for v in rows if not v.rate and v.output > 1]
        print('unrated multi-token, share of output, extreme P90 limits',
              len(unknown), *fmt(sum(v.output for v in unknown) / sum(v.output for v in rows),
                                 *(st.quantiles(valid + [x] * len(unknown), n=10,
                                                method='inclusive')[0] for x in (0, max(valid)))))
        print('per chip tpc opc req/s waiting generating effective_stream_rate',
              *fmt(self.tpc, self.rate * self.means['output'], self.rate,
                   self.rate * self.means['ttft'], self.streams,
                   self.means['output'] / self.means['generation']))
        print('first share, input first/later, new first/later, new mean, P90',
              *fmt(self.share, self.m0['prompt'], self.m1['prompt'],
                   self.m0['new'], self.m1['new'], self.means['new'], p90(rows)))


def fmt(*values):
    return [round(x, 4) for x in values]


def p90(rows):
    return st.quantiles([v.rate for v in rows if v.rate > 0], n=10, method='inclusive')[0]


def means(rows):
    return {k: st.fmean(getattr(v, k) for v in rows)
            for k in ('prompt', 'output', 'total', 'new', 'ttft', 'generation')}


def compare(target, arm):
    print('target minus', arm.name)
    rate = arm.rate
    share = (target.share + arm.share) / 2
    # First hold the candidate's completion rate fixed and change length.
    # Within length, split share and conditional means at their midpoints.
    for key in ('total', 'new'):
        mean = target.means[key]
        rate_term = mean * (target.rate - arm.rate)
        mix_term = rate * (target.share - arm.share) * sum(
            s.m0[key] - s.m1[key] for s in (target, arm)) / 2
        first_term = rate * share * (target.m0[key] - arm.m0[key])
        later_term = rate * (1 - share) * (target.m1[key] - arm.m1[key])
        delta = target.rate * target.means[key] - arm.rate * arm.means[key]
        assert abs(delta - rate_term - mix_term - first_term - later_term) < 1e-5
        print(key, 'gap, completion rate, first share, first length, later length',
              *fmt(delta, rate_term, mix_term, first_term, later_term))
    keys = sorted(k for k in target.turns.keys() & arm.turns.keys()
                  if min(target.turns[k].rate, arm.turns[k].rate) > 0)
    if len(keys) < 2:
        return
    print('common speed, conversations', len(keys), len({k[0] for k in keys}))
    for s in (target, arm):
        rows = [s.turns[k] for k in keys]
        stats = means(rows)
        print(s.name, 'matched input output new TTFT P90',
              *fmt(*(stats[k] for k in ('prompt', 'output', 'new', 'ttft')), p90(rows)))
    print('required req/s/chip at target mean, observed mean',
          *fmt(target.rate, target.tpc / arm.means['total']))
    print('required streams for target output at observed stream rate',
          *fmt(target.means['output'] * target.rate * arm.means['generation'] / arm.means['output']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference')
    parser.add_argument('candidates', nargs='+')
    args = parser.parse_args()
    target = Sample(args.reference)
    for candidate in args.candidates:
        compare(target, Sample(candidate))
