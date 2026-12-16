import unittest

import numpy as np
from policy import BankIndex, run_policy


def bank(size, positives):
    labels = np.arange(size) < positives
    return BankIndex(labels[:, None].astype(float), labels, np.ones(size, bool), [np.array([0.5])])


class AlarmTests(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(run_policy(bank(11, 1), "none", 0, None)["action"], 0)
        self.assertEqual(run_policy(bank(10, 1), "none", 0, None)["action"], 1)

    def test_query_and_condition(self):
        index = bank(20, 2)
        for reply in (0, 1):
            result = run_policy(index, "evsi", 2, lambda j, reply=reply: reply)
            self.assertEqual(result["queried"], [0])
            self.assertAlmostEqual(result["query_values"][0], 0.9)
            self.assertEqual(result["action"], reply)

    def test_no_query_at_equal_price(self):
        result = run_policy(bank(20, 2), "evsi", 1, None, query_cost=0.9)
        self.assertEqual(result["queries"], 0)

    def test_abstain_on_thin_support(self):
        result = run_policy(bank(20, 1), "random", 1, lambda j: 1)
        self.assertEqual(result["action"], 2)
        self.assertEqual(result["reason"], "insufficient_support")

    def test_invalid_power_flow(self):
        index = BankIndex(np.array([[0.0], [1.0]]), [0, 1], [True, False], [np.array([0.5])])
        result = run_policy(index, "evsi", 2, None)
        self.assertEqual(result["reason"], "invalid_power_flow")
        self.assertEqual(result["queries"], 0)
