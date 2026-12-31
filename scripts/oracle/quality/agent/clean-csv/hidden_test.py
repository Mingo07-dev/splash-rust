import csv
import re
import subprocess
import sys
from decimal import Decimal


def expected(name):
    found = {}
    for row in csv.DictReader(open(name, encoding="utf-8", newline=""), delimiter=";"):
        email = row["email"].strip().lower()
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
            continue
        amount = row["amount"].strip()
        amount = Decimal(amount.replace(".", "").replace(",", ".") if "," in amount else amount)
        date = row["date"].strip()
        date = "-".join(reversed(date.split("/"))) if "/" in date else date
        one = found.setdefault(email, {"total": 0, "orders": 0, "date": ""})
        one["total"] += amount
        one["orders"] += 1
        if date >= one["date"]:
            one |= {"date": date, "name": row["name"].strip().title(), "city": row["city"]}
    head = [["email", "name", "city", "total", "orders", "last_date"]]
    return head + [
        [email, one["name"], one["city"], f"{one['total']:.2f}", str(one["orders"]), one["date"]]
        for email, one in sorted(found.items())
    ]


def rows(name):
    return list(csv.reader(open(name, encoding="utf-8", newline="")))


assert rows("clean.csv") == expected("customers.csv"), rows("clean.csv")
open("other.csv", "w", encoding="utf-8").write(
    "name;email;city;amount;date\n"
    "zoe  ;Z@x.io ;Bari;1.000,00;01/02/2026\nZOE BO;z@x.io;\"A, B\";0.10;2026-02-01\n"
    "al;a@b;Bari;5;2026-01-01\nal;a@@b.it;Bari;5;2026-01-01\nal;a@b.it;Bari;1.234.567,89;2025-12-31\n"
)
subprocess.run([sys.executable, "clean.py", "other.csv", "other-clean.csv"], check=True)
assert rows("other-clean.csv") == expected("other.csv"), rows("other-clean.csv")
