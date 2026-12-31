from pathlib import Path

NEW = Path(__file__).with_name("schema_v2.sql")


def migrate(connection):
    if connection.execute("PRAGMA user_version").fetchone()[0] >= 2:
        return
    level, connection.isolation_level = connection.isolation_level, None
    try:
        connection.execute("BEGIN")
        try:
            _move(connection)
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        connection.execute("COMMIT")
    finally:
        connection.isolation_level = level


def _move(connection):
    rows = connection.execute("SELECT id, title, authors, price, lent_to FROM books ORDER BY id").fetchall()
    connection.execute("DROP TABLE books")
    for statement in NEW.read_text(encoding="utf-8").split(";"):
        if statement.strip():
            connection.execute(statement)
    known = {}
    for book, title, authors, price, lent_to in rows:
        if not title.strip():
            raise ValueError(f"book {book} has no title")
        cents = None if price is None else round(price * 100)
        connection.execute("INSERT INTO books VALUES (?, ?, ?)", (book, title, cents))
        names = dict.fromkeys(name.strip() for name in authors.split(";") if name.strip())
        for position, name in enumerate(names, start=1):
            if name not in known:
                known[name] = connection.execute("INSERT INTO authors (name) VALUES (?)", (name,)).lastrowid
            connection.execute("INSERT INTO book_authors VALUES (?, ?, ?)", (book, known[name], position))
        if lent_to and lent_to.strip():
            connection.execute("INSERT INTO loans VALUES (?, ?)", (book, lent_to))
