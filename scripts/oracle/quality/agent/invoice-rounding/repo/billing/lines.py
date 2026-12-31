def line_net(line):
    net = line["quantity"] * float(line["unit_price"])
    net -= net * float(line.get("discount", 0)) / 100
    return round(net, 2)
