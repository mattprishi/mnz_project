import itertools
import unittest
from functools import lru_cache

import numpy as np

from model import CALENDARS, PRICES, T, demand_pmf, dp_rule, optimize, threshold_rule
from prepare_data import PERIODS, PRODUCT, aggregate
from simulator import SEEDS, Paths, Trace, delay, generate, metrics, profit, simulate


def fixed_flow(counts):
    base = np.array(counts)[:, None, None]
    return Paths(base, np.zeros((4, *base.shape), dtype=int))


class Preparation(unittest.TestCase):
    def test_calendar_boundaries(self):
        parts = list(PERIODS.values())
        self.assertTrue(all(left[1] == right[0] for left, right in zip(parts, parts[1:])))
        self.assertEqual(len(set(SEEDS.values())), 3)

    def test_day_eligibility_and_intervals(self):
        def row(day, time, quantity, article=PRODUCT):
            return {"date": day, "time": time, "Quantity": quantity, "article": article}

        rows = [row("a", "15:59", 5), row("a", "17:30", 5),
                row("b", "16:00", 1, "other"),
                row("c", "17:29", 2), row("c", "17:30", 3), row("c", "17:45", 2),
                row("c", "17:55", -2), row("c", "18:59", 1), row("c", "19:00", 5)]
        self.assertEqual(aggregate(rows), {"b": [0] * 7, "c": [2, 3, 2, 0, 0, 0, 1]})


class Decisions(unittest.TestCase):
    def test_calendars_exhaustive(self):
        legal = []
        for plan in itertools.product(range(4), repeat=T):
            differences = np.diff(plan, prepend=0)
            if np.all(differences >= 0) and np.count_nonzero(differences) <= 2:
                legal.append(plan)
        self.assertEqual(len(legal), 64)
        self.assertEqual(CALENDARS, legal)

    def test_known_cash_flows(self):
        price = [0, 1, 1, 3, 3, 3]
        trace = simulate(fixed_flow([1, 2, 0, 8, 2, 2]), 5, price)
        self.assertEqual(trace.sales.ravel().tolist(), [1, 2, 0, 2, 0, 0])
        self.assertEqual(profit(trace, 5).item(), 100 + 180 + 2 * 67 - 5 * 40)
        self.assertEqual(metrics(trace, 5)["early_pct"].item(), 100.)
        empty = simulate(fixed_flow([0] * T), 5, price)
        self.assertEqual(profit(empty, 5).item(), -225)
        last = simulate(fixed_flow([0] * 5 + [5]), 5, price)
        self.assertEqual(metrics(last, 5)["early_pct"].item(), 0.)

    def test_violation_measurement_is_not_hardcoded(self):
        trace = Trace(np.array([90, 95, 80, 67, 67, 67])[:, None, None],
                      np.ones((T, 1, 1), dtype=int))
        audit = metrics(trace, 5)
        for key, excess in [("stock", 1), ("cuts", 1), ("raise", 5), ("grid", 5)]:
            self.assertEqual(audit[key + "_violation_pct"].item(), 100)
            self.assertEqual(audit[key + "_excess"].item(), excess)

    def test_no_lookahead_and_reset(self):
        history = np.array([[0, 1, 1, 2, 1, 0], [1, 1, 1, 1, 4, 2]])
        left = fixed_flow([1, 0, 0, 0, 0, 0])
        right = fixed_flow([1, 0, 8, 9, 8, 7])
        for rule in (dp_rule(optimize(history, 6)[0]), threshold_rule(history, 0.9)):
            first = simulate(left, 6, rule)
            other = simulate(right, 6, rule)
            np.testing.assert_array_equal(first.prices[:3], other.prices[:3])
            np.testing.assert_array_equal(first.prices, simulate(left, 6, rule).prices)

    def test_dp_by_scalar_recursion(self):
        q = 3
        history = np.array([[0, 1, 1, 0, 1, 0], [1, 2, 0, 1, 2, 1]])
        pmf = demand_pmf(history, q)
        np.testing.assert_allclose(pmf.sum(axis=2), 1)
        np.testing.assert_allclose(pmf[0, 0], [.5, .5, 0, 0])
        self.assertAlmostEqual(pmf[0, 3, 0], .5 * np.exp(-.4))

        @lru_cache(None)
        def value(t, stock, price, budget):
            if t == T:
                return -5 * stock
            options = []
            for level, offer in enumerate(PRICES):
                cost = int(offer < price)
                if offer <= price and cost <= budget:
                    total = 0.
                    for x, probability in enumerate(pmf[t, level]):
                        y = min(stock, x)
                        total += probability * (offer * y + value(t + 1, stock - y, offer, budget - cost))
                    options.append(total)
            return max(options)

        table, _, adaptive, fixed = optimize(history, q)
        self.assertAlmostEqual(adaptive, value(0, q, 100, 2) - 40 * q)
        self.assertGreaterEqual(adaptive + 1e-10, fixed)
        for previous in range(4):
            self.assertTrue((table[:, :, previous, :] >= previous).all())
            self.assertTrue((table[:, :, previous, 2] == previous).all())

    def test_ties_keep_full_price(self):
        table, calendar, adaptive, fixed = optimize(np.zeros((1, T), dtype=int), 4)
        self.assertEqual(calendar, (0,) * T)
        self.assertTrue((table[:, :, 0, 0] == 0).all())
        self.assertEqual(adaptive, fixed)


class Scenarios(unittest.TestCase):
    def test_common_randomness_and_demand_ordering(self):
        x = np.arange(12).reshape(2, 6)
        paths = generate(x, x, "train")
        self.assertTrue((paths.bonus[0] == 0).all())
        self.assertTrue((np.diff(paths.bonus, axis=0) >= 0).all())
        self.assertTrue((paths.bonus >= generate(x, x, "train", retention=.5).bonus).all())
        self.assertFalse(generate(x, x, "train", beta=0).bonus.any())
        np.testing.assert_array_equal(paths.bonus, generate(x, x, "train").bonus)
        dispersed = generate(x, x, "train", stress="dispersion")
        np.testing.assert_array_equal(paths.bonus, dispersed.bonus)
        np.testing.assert_array_equal(dispersed.base.mean(axis=2), x.T)

    def test_delay_moves_an_item_only_once(self):
        original = fixed_flow([1, 2, 3, 0, 0, 0])
        shifted = delay(original, np.array([[0, 1, 3, 3, 3, 3]]), "train", fraction=1)
        self.assertEqual(shifted.base.ravel().tolist(), [0, 1, 5, 0, 0, 0])
        self.assertEqual(shifted.base.sum(), original.base.sum())


if __name__ == "__main__":
    unittest.main()
