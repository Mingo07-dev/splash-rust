CREATE TABLE books (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    authors TEXT NOT NULL,
    price REAL,
    lent_to TEXT
);
PRAGMA user_version = 1;
