"""Check interpolation, gauge freshness, polarity and unmatched tails."""

import unittest
import numpy as np
from pp_service_interval import curve


class Clock(unittest.TestCase):
    def setUp(self):
        def item(t, full):
            return [t, 4 if full else 2, 0, 2, 1 if full else 0, 0]

        self.q = [
            np.array([item(2.0, False), item(2.5, True), item(4.0, True)]),
            np.array([item(2.125, True), item(2.625, False), item(4.0, True)]),
        ]

    def test_vacancy_polarity_and_expiry(self):
        measure = curve(self.q, 4, 0.5)
        np.testing.assert_allclose(measure(np.array([0.0, 2.0, 2.125])), 0)
        np.testing.assert_allclose(measure(2.25), [0.125, 0.125, 0, 0.125, 0])
        np.testing.assert_allclose(measure(3.0), [0.875, 0.375, 0.375, 0.375, 0.375])
        np.testing.assert_allclose(measure(30.0), [1.375, 0.375, 0.375, 0.375, 0.375])
        np.testing.assert_allclose(measure(4.0) - measure(3.0), 0)

    def test_partial_and_duplicate_snapshots(self):
        q0, q1 = self.q
        q0 = np.vstack([q0[0], q0])
        m = curve([q0, q1], 4, 0.25)
        np.testing.assert_allclose(m(3.0), [0.25, 0.125, 0.125, 0.125, 0.125])
        np.testing.assert_allclose(m(2.875) - m(2.6875), [0.0625, 0, 0.0625, 0, 0.0625])

    def test_no_waiting_is_only_broad_vacancy(self):
        a, b = self.q
        b[:, 4] = 0
        np.testing.assert_allclose(curve([a, b], 4, 0.5)(2.5), [0.375, 0, 0, 0.375, 0])


if __name__ == "__main__":
    unittest.main()
