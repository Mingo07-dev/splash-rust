import unittest

from planner import plan


class Plan(unittest.TestCase):
    def test_batches(self):
        targets = {"app": {"needs": ["lib", "ui"]}, "ui": {"needs": ["lib"]}, "lib": {}, "docs": {}}
        self.assertEqual(plan(targets), [["docs", "lib"], ["ui"], ["app"]])

    def test_priority(self):
        self.assertEqual(plan({"a": {}, "b": {"priority": 2}, "c": {"priority": -1}}), [["b", "a", "c"]])

    def test_unknown_need(self):
        with self.assertRaises(KeyError):
            plan({"a": {"needs": ["zzz"]}})


if __name__ == "__main__":
    unittest.main()
