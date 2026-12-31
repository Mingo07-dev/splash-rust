from decimal import Decimal as D

from billing import invoice_totals, load


def totals(*lines):
    return invoice_totals(load('{"lines": [%s]}' % ", ".join(lines)))


one = totals('{"quantity": 1, "unit_price": 0.285, "vat": 0}')
assert one["net"] == D("0.29") and str(one["net"]) == "0.29", one
assert totals('{"quantity": -1, "unit_price": "0.285", "vat": 0}')["net"] == D("-0.29")
assert totals('{"quantity": 1, "unit_price": "0.125", "vat": 0}')["net"] == D("0.13")
many = totals(*['{"quantity": 1, "unit_price": "0.33", "vat": 22}'] * 5)
assert many["vat"] == {"22": D("0.36")} and many["total"] == D("2.01"), many
two = totals('{"quantity": 3, "unit_price": "19.99", "discount": 12.5, "vat": 22}', '{"quantity": 1, "unit_price": 5, "vat": 10}')
assert two == {"net": D("57.47"), "vat": {"22": D("11.54"), "10": D("0.50")}, "total": D("69.51")}, two
assert str(two["vat"]["10"]) == "0.50" and isinstance(two["total"], D)
half = totals('{"quantity": 0.5, "unit_price": "0.01", "vat": 22}')
assert half["net"] == D("0.01"), half
