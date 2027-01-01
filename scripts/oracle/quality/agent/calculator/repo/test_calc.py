import unittest

from calc import CalcError, evaluate


class Calc(unittest.TestCase):
    def test_binding(self):
        self.assertEqual(evaluate("1 + 2 * 3 - 4"), 3)
        self.assertEqual(evaluate("2^3^2"), 512)
        self.assertEqual(evaluate("-2^2"), -4)
        self.assertEqual(evaluate("8 / 4 / 2"), 1)

    def test_names(self):
        self.assertEqual(evaluate("max(1, x) * 2", {"x": 5}), 10)

    def test_errors(self):
        with self.assertRaises(CalcError) as caught:
            evaluate("1 + (2")
        self.assertEqual(caught.exception.position, 6)
        with self.assertRaises(CalcError) as caught:
            evaluate("4 / 0")
        self.assertEqual(caught.exception.position, 2)


if __name__ == "__main__":
    unittest.main()
