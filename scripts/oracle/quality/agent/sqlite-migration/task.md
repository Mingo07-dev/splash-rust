Write `migrate.py`, with a function `migrate(connection)` that takes a `sqlite3` connection to a database
of version 1 (`schema_v1.sql`) to version 2 (`schema_v2.sql`). `NOTES.md` says how the data moves. The
version is in `PRAGMA user_version` (1 before, 2 after). On a database already at version 2 it does
nothing. If anything fails, the exception goes on to the caller and the database stays as it was, tables
included.
