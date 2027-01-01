import unittest

from billing import invoice_totals, load


class Totals(unittest.TestCase):
    def test_a_simple_invoice(self):
        found = invoice_totals(load('{"lines": [{"quantity": 2, "unit_price": "10.00", "vat": 22}]}'))
        self.assertEqual(str(found["total"]), "24.40")


if __name__ == "__main__":
    unittest.main()
