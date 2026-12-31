import json
from decimal import Decimal

from .lines import cents, exact, line_net


def load(text):
    return json.loads(text, parse_float=Decimal)


def invoice_totals(invoice):
    net, by_rate = Decimal("0.00"), {}
    for line in invoice["lines"]:
        amount = line_net(line)
        net += amount
        rate = str(line["vat"])
        by_rate[rate] = by_rate.get(rate, 0) + amount
    vat = {rate: cents(amount * exact(rate) / 100) for rate, amount in by_rate.items()}
    return {"net": net, "vat": vat, "total": net + sum(vat.values())}
