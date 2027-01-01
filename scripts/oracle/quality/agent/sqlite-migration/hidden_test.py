import re
import sqlite3

from migrate import migrate

V1 = open("schema_v1.sql").read()


def database(*rows):
    base = sqlite3.connect(":memory:")
    base.executescript(V1)
    base.executemany("INSERT INTO books VALUES (?, ?, ?, ?, ?)", rows)
    base.commit()
    return base


def dump(base):
    return list(base.iterdump()), base.execute("PRAGMA user_version").fetchone()[0]


def plain(sql):
    return re.sub(r"\s+", " ", sql.replace('"', "")).strip()


base = database(
    (3, "C", "Ann ; Bob;", 19.99, None), (7, "G", "Bob;Ann;Bob", None, "  "), (9, "I", " ;", 0.29, "Eva"), (10, "L", "Cy", 1.15, "Bo"))
migrate(base)
base.commit()
assert base.execute("PRAGMA user_version").fetchone() == (2,)
assert base.execute("SELECT * FROM books ORDER BY id").fetchall() == [(3, "C", 1999), (7, "G", None), (9, "I", 29), (10, "L", 115)]
assert base.execute("SELECT name FROM authors ORDER BY name").fetchall() == [("Ann",), ("Bob",), ("Cy",)]
joined = "SELECT book_id, name, position FROM book_authors JOIN authors ON author_id = authors.id ORDER BY book_id, position"
assert base.execute(joined).fetchall() == [(3, "Ann", 1), (3, "Bob", 2), (7, "Bob", 1), (7, "Ann", 2), (10, "Cy", 1)]
assert base.execute("SELECT * FROM loans ORDER BY book_id").fetchall() == [(9, "Eva"), (10, "Bo")]
fresh = sqlite3.connect(":memory:")
fresh.executescript(open("schema_v2.sql").read())
tables = "SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY name"
assert [(n, plain(s)) for n, s in base.execute(tables)] == [(n, plain(s)) for n, s in fresh.execute(tables)]
before = dump(base)
migrate(base)
assert dump(base) == before
base = database((1, "A", "Ann", 1.0, "Bo"), (42, "  ", "Bob", None, None))
before = dump(base)
try:
    migrate(base)
except ValueError as error:
    assert "42" in str(error)
else:
    raise AssertionError
base.commit()
assert dump(base) == before, dump(base)
