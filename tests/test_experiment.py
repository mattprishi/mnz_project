import unittest

import numpy as np

from exact import expected_profit, sales_pmf
from experiment import bootstrap_weights, scenarios
from run import Evenings, training_groups


class Comparison(unittest.TestCase):
    def test_direct_expectation(self):
        self.assertEqual(list(sales_pmf(3, 5, 2)), [(3, 1.)])
        self.assertAlmostEqual(sum(p for _, p in sales_pmf(4, 1, 2)), 1.)
        sales = np.array([1, 0, 3, 0, 0, 0])
        value = expected_profit(sales, np.ones(6), 5, .8, None, calendar=[0] * 6)
        self.assertAlmostEqual(value, 400 - 200 - 5)
        value = expected_profit(np.zeros(6, dtype=int), np.ones(6), 1, .8, None, calendar=[3] * 6)
        self.assertAlmostEqual(value, 67 - 72 * np.exp(-6 * .8) - 40)

    def test_calendar_week_resampling(self):
        dates = np.array(["2022-01-02", "2022-01-03", "2022-01-05", "2022-01-16"], dtype="datetime64[D]")
        config = {"bootstrap_samples": 200, "bootstrap_seed": 1}
        weeks, index, weights = bootstrap_weights(dates, config)
        self.assertEqual(list(map(str, weeks)), ["2021-12-27", "2022-01-03", "2022-01-10"])
        self.assertEqual(index.tolist(), [0, 1, 1, 2])
        np.testing.assert_array_equal(weights[:, 1], weights[:, 2])
        np.testing.assert_allclose(weights.sum(axis=1), 1.)

    def test_retention_and_waiting_affect_different_rules(self):
        base = np.array([[1, 2, 0, 1, 1, 1], [1, 1, 1, 3, 1, 0]])
        data = Evenings(np.array(["2021-01-04", "2021-01-05"]), np.array([3, 5]), base)
        history = training_groups(data, 4)
        calendar = [0, 0, 1, 1, 3, 3]
        rules = dict(calendar=calendar, open_loop=calendar, threshold=0.8)
        settings = dict(pooled=calendar, low=rules, high=rules)
        config = dict(sizes=[6, 8, 10], policies={str(q): settings for q in [6, 8, 10]},
                      retention=[1., 0.], sensitivity=[0.], beta=0.8)
        runs = {(params["scenario"], params["rho"]): result
                for params, result in scenarios(data, np.array([0, 1]), history, "validation", config)
                if params["q"] == 8}
        normal = runs["base", 1.]
        reduced = runs["base", 0.]
        for name in ("full", "fixed", "pooled", "calendar", "open_loop"):
            np.testing.assert_array_equal(normal[name]["profit"], reduced[name]["profit"])
        for name in ("threshold", "dp"):
            np.testing.assert_array_equal(runs["response", 1.][name]["profit"], reduced[name]["profit"])
            np.testing.assert_array_equal(normal[name]["profit"], runs["waiting", 1.][name]["profit"])
            self.assertFalse(np.array_equal(normal[name]["profit"], reduced[name]["profit"]))
