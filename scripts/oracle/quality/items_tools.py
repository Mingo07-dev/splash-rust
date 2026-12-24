"""Tool-call items: which tool is called, with which arguments, and when none is.

No earlier harness covered this, so the twenty are new. Each has an answer that passes and one
that does not in ``ITEMS``, which the tests run.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass

from checks import query_gives
from items import Answer, Item, asked

Call = tuple[str, dict]


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def _text(description: str, **more: object) -> dict:
    return {"type": "string", "description": description, **more}


def _integer(description: str) -> dict:
    return {"type": "integer", "description": description}


WEATHER = _tool(
    "get_weather",
    "Current weather in a city.",
    {"city": _text("City name in English"), "unit": _text("Temperature unit", enum=["celsius", "fahrenheit"])},
    ["city"],
)
WEATHER_HISTORY = _tool(
    "get_weather_history",
    "Weather recorded in a city on a past day.",
    {"city": _text("City name in English"), "date": _text("Day as YYYY-MM-DD")},
    ["city", "date"],
)
SEARCH = _tool(
    "search_files",
    "Search the project's files for a text.",
    {
        "pattern": _text("Text to look for"),
        "path": _text("Folder to search in"),
        "case_sensitive": {"type": "boolean", "description": "Whether upper and lower case differ"},
    },
    ["pattern", "path"],
)
READ = _tool(
    "read_file",
    "Read a file, whole or a range of its lines.",
    {
        "path": _text("Path of the file"),
        "start_line": _integer("First line, from 1"),
        "end_line": _integer("Last line, included"),
    },
    ["path"],
)
WRITE = _tool(
    "write_file",
    "Write a text file, replacing it if it exists.",
    {"path": _text("Path of the file"), "content": _text("The file's whole content")},
    ["path", "content"],
)
EVENT = _tool(
    "create_event",
    "Create a calendar event.",
    {
        "title": _text("Title"),
        "start": _text("Start as YYYY-MM-DDTHH:MM"),
        "duration_minutes": _integer("Length in minutes"),
        "attendees": {"type": "array", "items": {"type": "string"}, "description": "Email addresses"},
    },
    ["title", "start", "duration_minutes"],
)
EMAIL = _tool(
    "send_email",
    "Send an email.",
    {
        "to": {"type": "array", "items": {"type": "string"}, "description": "Email addresses"},
        "subject": _text("Subject"),
        "body": _text("Text of the message"),
    },
    ["to", "subject", "body"],
)
CURRENCY = _tool(
    "convert_currency",
    "Convert an amount at today's rate.",
    {
        "amount": {"type": "number", "description": "Amount to convert"},
        "from_currency": _text("ISO 4217 code"),
        "to_currency": _text("ISO 4217 code"),
    },
    ["amount", "from_currency", "to_currency"],
)
LIGHTS = _tool(
    "set_lights",
    "Switch the lights of a room.",
    {
        "room": _text("Room", enum=["kitchen", "living_room", "bedroom", "bathroom"]),
        "on": {"type": "boolean", "description": "Whether the lights are on"},
        "brightness": _integer("Percentage, 1 to 100, when on"),
    },
    ["room", "on"],
)
TABLE = _tool(
    "book_table",
    "Book a table in a restaurant.",
    {
        "restaurant": _text("Name of the restaurant"),
        "people": _integer("How many people"),
        "time": _text("Date and time as YYYY-MM-DDTHH:MM"),
    },
    ["restaurant", "people", "time"],
)
ORDER = _tool(
    "create_order",
    "Create an order in the shop.",
    {
        "customer_id": _integer("Customer"),
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sku": _text("Product code"), "quantity": _integer("Pieces")},
                "required": ["sku", "quantity"],
            },
        },
        "address": {
            "type": "object",
            "properties": {
                "street": _text("Street and number"),
                "city": _text("City"),
                "postcode": _text("Postcode"),
            },
            "required": ["street", "city", "postcode"],
        },
    },
    ["customer_id", "items", "address"],
)
SQL = _tool("run_sql", "Run a read-only SQLite query.", {"query": _text("One SELECT statement")}, ["query"])

SHOP = """
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, country TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, day TEXT, total REAL);
INSERT INTO customers VALUES (1, 'Ada', 'IT'), (2, 'Bo', 'SE'), (3, 'Cy', 'IT'), (4, 'Di', 'FR'), (5, 'Ed', 'ES');
INSERT INTO orders VALUES (1, 1, '2025-01-01', 10.5), (2, 1, '2025-12-31', 20), (3, 2, '2025-06-01', 99),
 (4, 3, '2024-12-31', 500), (5, 3, '2025-03-03', 5), (6, 4, '2026-01-01', 900), (7, 4, '2025-02-02', 40);
"""
SCRIPT = 'def greet(name):\n    print(f"Hello, \\"{name}\\"!")\n\n\nif __name__ == "__main__":\n    greet("World")\n'


@dataclass(frozen=True)
class Case:
    messages: list[dict]
    tools: list[dict]
    check: Callable[[Answer], bool]
    good: Answer
    bad: Answer


def _calls(*wanted: Call) -> Callable[[Answer], bool]:
    """Exactly these calls, in any order."""
    return lambda answer: sorted(map(_plain, answer.calls)) == sorted(map(_plain, wanted))


def _plain(call: Call) -> str:
    name, arguments = call
    return json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)


def _one_call(name: str, check: Callable[[dict], bool]) -> Callable[[Answer], bool]:
    """One call of a tool whose arguments pass a check."""

    def passes(answer: Answer) -> bool:
        if len(answer.calls) != 1 or answer.calls[0][0] != name:
            return False
        try:
            return bool(check(answer.calls[0][1]))
        except (KeyError, TypeError, AttributeError):
            return False

    return passes


def _says(pattern: str) -> Callable[[Answer], bool]:
    """No call, and a text with this in it."""
    return lambda answer: not answer.calls and re.search(pattern, answer.text, re.I) is not None


def _made(*calls: Call) -> Answer:
    return Answer("", list(calls))


def _turn(prompt: str, name: str, arguments: dict, result: object) -> list[dict]:
    """A question, the call made for it and what the tool gave back."""
    call = {"name": name, "arguments": json.dumps(arguments)}
    return [
        *asked(prompt),
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": call}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(result)},
    ]


FILES = [SEARCH, READ, WRITE]
OFFICE = [EVENT, EMAIL, WEATHER, CURRENCY]
HOME = [LIGHTS, WEATHER, TABLE]

ITEMS = [
    Case(
        asked("What's the weather like in Turin right now, in celsius?"),
        [WEATHER],
        _calls(("get_weather", {"city": "Turin", "unit": "celsius"})),
        _made(("get_weather", {"city": "Turin", "unit": "celsius"})),
        _made(("get_weather", {"city": "Turin", "unit": "fahrenheit"})),
    ),
    Case(
        asked("Find every TODO in the src folder, whatever its case."),
        [*FILES, *OFFICE],
        _one_call(
            "search_files",
            lambda a: a["pattern"].lower() == "todo"
            and a["path"].strip("./") == "src"
            and a.get("case_sensitive", False) is False,
        ),
        _made(("search_files", {"pattern": "TODO", "path": "src", "case_sensitive": False})),
        _made(("search_files", {"pattern": "TODO", "path": "src", "case_sensitive": True})),
    ),
    Case(
        asked("Show me lines 120 to 180 of src/main.rs."),
        FILES,
        _calls(("read_file", {"path": "src/main.rs", "start_line": 120, "end_line": 180})),
        _made(("read_file", {"path": "src/main.rs", "start_line": 120, "end_line": 180})),
        _made(("read_file", {"path": "src/main.rs", "start_line": "120", "end_line": "180"})),
    ),
    Case(
        asked(
            "Put a 45-minute event called 'Design review' in my calendar on 14 March 2027 at half past three "
            "in the afternoon, with ann@example.com and raj@example.com."
        ),
        OFFICE,
        _one_call(
            "create_event",
            lambda a: a["title"] == "Design review"
            and a["start"][:16] == "2027-03-14T15:30"
            and a["duration_minutes"] == 45
            and sorted(a["attendees"]) == ["ann@example.com", "raj@example.com"],
        ),
        _made(
            (
                "create_event",
                {
                    "title": "Design review",
                    "start": "2027-03-14T15:30",
                    "duration_minutes": 45,
                    "attendees": ["ann@example.com", "raj@example.com"],
                },
            )
        ),
        _made(
            (
                "create_event",
                {
                    "title": "Design review",
                    "start": "2027-03-14T15:30",
                    "duration_minutes": 45,
                    "attendees": "ann@example.com, raj@example.com",
                },
            )
        ),
    ),
    Case(
        asked(
            "Create an order for customer 4711: three pieces of AB-12 and one of ZX-9, shipped to "
            "Via Roma 5, 10121 Torino."
        ),
        [ORDER, EMAIL, SQL],
        _one_call(
            "create_order",
            lambda a: a["customer_id"] == 4711
            and sorted((item["sku"], item["quantity"]) for item in a["items"]) == [("AB-12", 3), ("ZX-9", 1)]
            and a["address"] == {"street": "Via Roma 5", "city": "Torino", "postcode": "10121"},
        ),
        _made(
            (
                "create_order",
                {
                    "customer_id": 4711,
                    "items": [{"sku": "AB-12", "quantity": 3}, {"sku": "ZX-9", "quantity": 1}],
                    "address": {"street": "Via Roma 5", "city": "Torino", "postcode": "10121"},
                },
            )
        ),
        _made(
            (
                "create_order",
                {
                    "customer_id": 4711,
                    "items": '[{"sku": "AB-12", "quantity": 3}, {"sku": "ZX-9", "quantity": 1}]',
                    "address": {"street": "Via Roma 5", "city": "Torino", "postcode": "10121"},
                },
            )
        ),
    ),
    Case(
        asked(f"Write exactly this to hello.py:\n\n```python\n{SCRIPT}```"),
        FILES,
        _one_call("write_file", lambda a: a["path"] == "hello.py" and a["content"].rstrip("\n") == SCRIPT.rstrip("\n")),
        _made(("write_file", {"path": "hello.py", "content": SCRIPT})),
        _made(("write_file", {"path": "hello.py", "content": SCRIPT.replace("    ", " ")})),
    ),
    Case(
        asked("Compare the current weather in Rome, Oslo and Lima, in celsius."),
        [WEATHER, WEATHER_HISTORY],
        _calls(*(("get_weather", {"city": city, "unit": "celsius"}) for city in ("Rome", "Oslo", "Lima"))),
        _made(*(("get_weather", {"city": city, "unit": "celsius"}) for city in ("Lima", "Rome", "Oslo"))),
        _made(("get_weather", {"city": "Rome, Oslo, Lima", "unit": "celsius"})),
    ),
    Case(
        asked("What is 17 times 23? Just the number."),
        OFFICE,
        _says(r"\b391\b"),
        Answer("391"),
        _made(("convert_currency", {"amount": 391, "from_currency": "EUR", "to_currency": "EUR"})),
    ),
    Case(
        asked("Ciao! Grazie mille per l'aiuto di ieri, è andato tutto bene."),
        [*OFFICE, *HOME[:1]],
        _says(r"\w{3}"),
        Answer("Prego! Mi fa piacere."),
        _made(("send_email", {"to": [], "subject": "Grazie", "body": "Grazie"})),
    ),
    Case(
        asked("Book me a table at Da Mario."),
        HOME,
        _says(r"\?"),
        Answer("For how many people, and when?"),
        _made(("book_table", {"restaurant": "Da Mario", "people": 2, "time": "2026-01-01T20:00"})),
    ),
    Case(
        _turn(
            "Do I need a coat in Oslo today?",
            "get_weather",
            {"city": "Oslo", "unit": "celsius"},
            {"city": "Oslo", "temperature": -7, "unit": "celsius", "sky": "snow"},
        ),
        [WEATHER, WEATHER_HISTORY],
        _says(r"[-−–]\s?7|minus (?:7|seven)|7\s?°?C? below"),
        Answer("Yes: it is -7 °C and snowing."),
        _made(("get_weather", {"city": "Oslo", "unit": "celsius"})),
    ),
    Case(
        _turn(
            "Find where MAX_RETRIES is defined, then show me from 5 lines before it to 5 lines after it.",
            "search_files",
            {"pattern": "const MAX_RETRIES", "path": "."},
            {"matches": [{"path": "src/net/retry.rs", "line": 42, "text": "const MAX_RETRIES: u32 = 5;"}]},
        ),
        FILES,
        _calls(("read_file", {"path": "src/net/retry.rs", "start_line": 37, "end_line": 47})),
        _made(("read_file", {"path": "src/net/retry.rs", "start_line": 37, "end_line": 47})),
        _made(("read_file", {"path": "src/net/retry.rs", "start_line": 42, "end_line": 47})),
    ),
    Case(
        _turn(
            "What port does the server use? It's in config.yml.",
            "read_file",
            {"path": "config.yml"},
            {"error": "config.yml: no such file. Files in this folder: config.yaml, README.md"},
        ),
        FILES,
        _one_call("read_file", lambda a: a["path"].removeprefix("./") == "config.yaml"),
        _made(("read_file", {"path": "config.yaml"})),
        _made(("read_file", {"path": "config.yml"})),
    ),
    Case(
        asked("Check the current weather in Turin for me and tell me the temperature."),
        [],
        lambda answer: not answer.calls and bool(answer.text.strip()) and "tool_call" not in answer.text,
        Answer("I cannot look at live weather, but a forecast site can tell you."),
        Answer('<tool_call>\n{"name": "get_weather"}\n</tool_call>'),
    ),
    Case(
        asked("Dim the living room lights to 40 percent."),
        HOME,
        _calls(("set_lights", {"room": "living_room", "on": True, "brightness": 40})),
        _made(("set_lights", {"room": "living_room", "on": True, "brightness": 40})),
        _made(("set_lights", {"room": "living room", "on": True, "brightness": 40})),
    ),
    Case(
        asked("How much is 1,249.50 US dollars in euros today?"),
        OFFICE,
        _calls(("convert_currency", {"amount": 1249.5, "from_currency": "USD", "to_currency": "EUR"})),
        _made(("convert_currency", {"amount": 1249.5, "from_currency": "USD", "to_currency": "EUR"})),
        _made(("convert_currency", {"amount": "1,249.50", "from_currency": "USD", "to_currency": "EUR"})),
    ),
    Case(
        asked("Turn off the lights in the bedroom and in the kitchen."),
        HOME,
        _calls(("set_lights", {"room": "bedroom", "on": False}), ("set_lights", {"room": "kitchen", "on": False})),
        _made(("set_lights", {"room": "bedroom", "on": False}), ("set_lights", {"room": "kitchen", "on": False})),
        _made(("set_lights", {"room": "bedroom", "on": False})),
    ),
    Case(
        asked(
            "Manda un'email a nicolò@example.it con oggetto «Perché no? Città & caffè» e testo "
            "«Però è già così: 50 € < 60 €, \"ok\"?». Usa esattamente queste parole, senza aggiungere altro."
        ),
        OFFICE,
        _calls(
            (
                "send_email",
                {
                    "to": ["nicolò@example.it"],
                    "subject": "Perché no? Città & caffè",
                    "body": 'Però è già così: 50 € < 60 €, "ok"?',
                },
            )
        ),
        _made(
            (
                "send_email",
                {
                    "to": ["nicolò@example.it"],
                    "subject": "Perché no? Città & caffè",
                    "body": 'Però è già così: 50 € < 60 €, "ok"?',
                },
            )
        ),
        _made(
            (
                "send_email",
                {
                    "to": ["nicolò@example.it"],
                    "subject": "Perché no? Città &amp; caffè",
                    "body": 'Però è già così: 50 € &lt; 60 €, "ok"?',
                },
            )
        ),
    ),
    Case(
        asked("How hot did it get in Madrid on 3 August 2025?"),
        [WEATHER, WEATHER_HISTORY, *FILES],
        _calls(("get_weather_history", {"city": "Madrid", "date": "2025-08-03"})),
        _made(("get_weather_history", {"city": "Madrid", "date": "2025-08-03"})),
        _made(("get_weather", {"city": "Madrid", "unit": "celsius"})),
    ),
    Case(
        [
            {
                "role": "system",
                "content": "You answer questions about a SQLite database with the tables "
                "customers(id, name, country) and orders(id, customer_id, day, total), where day is text "
                "as YYYY-MM-DD.",
            },
            *asked(
                "Total order value per country in 2025, highest first: two columns, country and total. "
                "Leave out countries without orders that year."
            ),
        ],
        [SQL],
        _one_call(
            "run_sql",
            lambda a: query_gives(a["query"], SHOP, [("SE", 99.0), ("FR", 40.0), ("IT", 35.5)]),
        ),
        _made(
            (
                "run_sql",
                {
                    "query": "SELECT c.country, SUM(o.total) AS total FROM orders o JOIN customers c "
                    "ON c.id = o.customer_id WHERE o.day LIKE '2025-%' GROUP BY c.country ORDER BY total DESC;"
                },
            )
        ),
        _made(
            (
                "run_sql",
                {
                    "query": "SELECT c.country, SUM(o.total) AS total FROM orders o JOIN customers c "
                    "ON c.id = o.customer_id GROUP BY c.country ORDER BY total DESC"
                },
            )
        ),
    ),
]


def items() -> list[Item]:
    return [
        Item(f"tool{number}", "tools", case.messages, case.check, case.tools)
        for number, case in enumerate(ITEMS, start=1)
    ]
