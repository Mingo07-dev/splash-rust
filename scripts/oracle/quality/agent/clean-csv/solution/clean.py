import csv
import re
import sys
from decimal import Decimal

customers = {}
with open(sys.argv[1], encoding="utf-8", newline="") as file:
    for row in csv.DictReader(file, delimiter=";"):
        email = row["email"].strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            continue
        amount, date = row["amount"].strip(), row["date"].strip()
        if "," in amount:
            amount = amount.replace(".", "").replace(",", ".")
        if "/" in date:
            date = "-".join(reversed(date.split("/")))
        one = customers.setdefault(email, {"total": Decimal(0), "orders": 0, "date": ""})
        one["total"] += Decimal(amount)
        one["orders"] += 1
        if date >= one["date"]:
            one.update(date=date, name=row["name"].strip().title(), city=row["city"].strip())
with open(sys.argv[2], "w", encoding="utf-8", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["email", "name", "city", "total", "orders", "last_date"])
    for email, one in sorted(customers.items()):
        writer.writerow([email, one["name"], one["city"], f"{one['total']:.2f}", one["orders"], one["date"]])
