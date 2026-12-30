import unittest

import numpy as np

from paired_window48 import analyze, measure, quantiles
from target_mix import Turn


def rows(offset=0, rate=300):
    return [
        Turn(t + offset - 2, t + offset, 1000, 100, 300, 1, rate, 10)
        for t in range(1, 1801)
    ]


class PairedTest(unittest.TestCase):
    def test_quantile_matches_repeated_streams(self):
        rates = np.arange(1, 56, dtype=float)
        group = np.arange(55) % 6
        counts = np.random.default_rng(11).multinomial(6, [1 / 6] * 6, size=133)
        expected = [np.percentile(np.repeat(rates, c[group]), 10) for c in counts]
        np.testing.assert_allclose(quantiles(rates, group, counts), expected)

    def test_completion_edge_in_earlier_block(self):
        r = rows()[:5]
        m = measure(r, 1, 5, 1, np.array([[2, 0], [0, 2]]))
        np.testing.assert_allclose(m["total_per_chip"], [1100, 1100])
        r[2] = r[2]._replace(output=300)
        m = measure(r, 1, 5, 1, np.array([[2, 0], [0, 2]]))
        np.testing.assert_allclose(m["output_per_chip"], [200, 100])

    def test_missing_rate_still_counts_toward_throughput(self):
        r = rows()
        r[2] = r[2]._replace(rate=0, output=300)
        m = measure(r, 1, 5, 1, np.array([[1, 1]]))
        self.assertEqual(m["p90"][0], 300)
        self.assertEqual(m["total_per_chip"][0], 1150)
        with self.assertRaises(ValueError):
            measure([r[2]], 1, 5, 1, np.array([[1, 1]]))

    def test_three_percent_p90_gain(self):
        d = analyze(rows(), rows(50, 309), trim=120, draws=128)
        self.assertEqual(d["duration_s"], 1511)
        r = d["values"]["p90"]
        self.assertAlmostEqual(r["change_pct"], 3)
        np.testing.assert_allclose(r["sensitivity_pct"], [3, 3])
        self.assertEqual(d["fraction_both_up"], 0)

    def test_reject_short_or_unrelated_windows(self):
        with self.assertRaises(ValueError):
            analyze(rows(), rows(1900))
        with self.assertRaises(ValueError):
            analyze(rows(), rows(1000), trim=160)
        with self.assertRaises(ValueError):
            analyze(rows(), rows(), seconds=-1)


if __name__ == "__main__":
    unittest.main()
