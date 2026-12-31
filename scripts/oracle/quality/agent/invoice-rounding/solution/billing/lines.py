from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def exact(value):
    return Decimal(str(value))


def cents(value):
    return value.quantize(CENT, ROUND_HALF_UP)


def line_net(line):
    net = exact(line["quantity"]) * exact(line["unit_price"])
    return cents(net * (100 - exact(line.get("discount", 0))) / 100)
