import json

from .lines import line_net


def load(text):
    return json.loads(text)


def invoice_totals(invoice):
    """The net, the VAT by rate (keys are the rates as strings, e.g. "22") and the total."""
    net, vat = 0, {}
    for line in invoice["lines"]:
        amount = line_net(line)
        net += amount
        rate = str(line["vat"])
        vat[rate] = round(vat.get(rate, 0) + amount * line["vat"] / 100, 2)
    return {"net": net, "vat": vat, "total": round(net + sum(vat.values()), 2)}
